# encoding: utf-8
#
# @Author: Alfredo Mejía-Narváez
# @Date: Jan 25, 2023
# @Filename: fluxCalMethod
# @License: BSD 3-Clause
# @Copyright: SDSS-V LVM


import os
import time
import warnings
# from os import listdir
# from os.path import isfile, join
import numpy as np
from scipy import interpolate
from scipy import ndimage
# from scipy.ndimage import median_filter
from scipy.signal import find_peaks
# import re
import pandas as pd

from pathlib import Path
from plotly.subplots import make_subplots
import plotly.graph_objects as go

from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.stats import biweight_location, biweight_scale
from astropy.table import Table
from astropy.time import Time
from astropy.io import fits

from lmfit import minimize, Parameters

from lvmdrp.core.rss import RSS, loadRSS, lvmFFrame
from lvmdrp.core.spectrum1d import Spectrum1D
import lvmdrp.core.fluxcal as fluxcal
from lvmdrp.core import extinction
from lvmdrp.core import fluxref
from lvmdrp.core.astrometry import valid_position
from lvmdrp.core.sky import get_sky_mask_uves, get_z_continuum_mask
from lvmdrp import log

from lvmdrp.core.plot import plt, create_subplots, save_fig
from lvmdrp.core.constants import get_masters_dir
from lvmdrp.qa import quality
from lvmdrp.utils.bitmask import ChannelQuality

description = "provides flux calibration tasks"

# Default PWV value [mm] used when PWV calculation fails for all standard stars
DEFAULT_PWV = 15.0

# fewest good standard stars for STD and MOD, and for MOD if a camera is masked: its stars are lost in all channels
MIN_STANDARDS = 8
MIN_STANDARDS_MASKED = 6

# Telluric-free continuum regions for PWV fitting (wavelengths in Angstroms)
# Regions between these windows contain telluric absorption (O2, H2O bands)
TELLURIC_FREE_REGIONS = {
    'r': [[6750, 6860], [7080, 7145], [7400, 7460]],  # O2 B-band ~6860-7080, H2O ~7145-7400
    'z': [[7780, 7860], [8050, 8085], [8440, 8480]],  # O2 A-band ~7600-7780, H2O ~8085-8440
}

# SCI field stars. The candidates are the Gaia stars with an XP spectrum brighter than SCI_LIM_MAG
# within SCI_MAX_DIST arcsec of a live science fiber and alone in it; the SCI_NSTAR_MAX brightest are
# measured (choose_field_stars).
SCI_LIM_MAG = 14.0
SCI_MAX_DIST = 16.0
SCI_NSTAR_MAX = 40
# Their combination. A star's net/sky flux ratio (SCI{i}{cam}RT headers) says how much an error of the
# background, roughly a fixed absolute error, changes its flux. Stars below SCI_RATIO_FLOOR are not used:
# they come out too bright, even with the background taken from the neighboring fibers. If no star of a
# channel reaches it, those above SCI_RATIO_LAST are used, and the calibration is flagged as unreliable.
# The others are weighted by min(ratio, SCI_RATIO_WEIGHT_CAP)**2, capped so that one bright star doesn't
# dominate. Toward the edge of the fiber a growing fraction of the stars lose light, by amounts that can't
# be predicted: the weight falls as 1 / (1 + (distance / SCI_DIST_SCALE)**4).
SCI_RATIO_FLOOR = 0.5
SCI_RATIO_LAST = 0.2
SCI_RATIO_WEIGHT_CAP = 4.0
SCI_DIST_SCALE = 9.0
# The scatter between stars (%) is not taken to be smaller than this in the expected error: with few
# stars it can be small by chance.
SCI_MIN_SCATTER = 8.0
# MOD: with fewer standard stars their scatter says too little to give an expected error
MOD_ERROR_MIN_STARS = 3

# Exposures that lost light before they ended (lost_light). The spectrum of a standard with a mean below
# this is that of a fiber without light, as in prepare_spec.
LIGHT_MIN_COUNTS = 100
NSTD_SLOTS = 12


def _sci_star_weights(header, colnames, channel):
    """ The weight of each field star in the SCI combination, from its net/sky ratio (SCI{i}{cam}RT)
    and its distance from the center of the fiber (SCI{i}DIS, arcsec) """
    ratios, dists = np.full(len(colnames), np.nan), np.zeros(len(colnames))
    for j, col in enumerate(colnames):
        ratio = header.get(f"{col[:-3]}{channel.upper()}RT")
        ratios[j] = np.nan if ratio is None else ratio
        dists[j] = header.get(f"{col[:-3]}DIS") or 0.0
    used = ratios >= SCI_RATIO_FLOOR
    if not used.any():
        used = ratios >= SCI_RATIO_LAST
    return np.where(used, np.clip(ratios, 0, SCI_RATIO_WEIGHT_CAP) ** 2 / (1 + (dists / SCI_DIST_SCALE) ** 4), 0.0)


def sci_quality(factors, weights, ratios):
    """How well the field stars of one channel measure its calibration.

    Parameters
    ----------
    factors : array-like
        the factor each star gives (any common scale); NaN or not positive: no measurement
    weights : array-like
        the weights of the stars in the combination
    ratios : array-like
        their net/sky flux ratios

    Returns
    -------
    int
        the number of stars used that are above the faint limit (SCI_RATIO_FLOOR)
    float
        the expected error of the combination in %: the robust scatter of the stars, at least
        SCI_MIN_SCATTER, over the square root of the effective number of stars; NaN with fewer than
        :data:`lvmdrp.core.fluxref.SCI_MIN_STARS` stars, whose scatter says little
    """
    factors, weights = np.asarray(factors, dtype=float), np.asarray(weights, dtype=float)
    used = np.isfinite(factors) & (factors > 0) & (weights > 0)
    nstars = int((used & (np.asarray(ratios, dtype=float) >= SCI_RATIO_FLOOR)).sum())
    if nstars < fluxref.SCI_MIN_STARS:
        return nstars, np.nan
    d, w = 100 * np.log(factors[used]), weights[used]
    scatter = max(1.4826 * np.median(np.abs(d - np.median(d))), SCI_MIN_SCATTER)
    return nstars, float(scatter / np.sqrt(w.sum() ** 2 / (w ** 2).sum()))


def _record_sci_quality(header, table, channel):
    """ Write the number of field stars, the expected error and the flag of SCI in a channel into its header """
    cam = channel.upper()
    cols = [c for c in table.colnames if c not in ("mean", "rms")]
    curves = np.vstack([np.asarray(table[c], dtype=float) for c in cols])
    factors = np.full(len(cols), np.nan)
    some = np.isfinite(curves).any(axis=1)
    # the curves of the stars of a channel have the same shape
    factors[some] = np.nanmedian(curves[some], axis=1)
    ratios = [header.get(f"{c[:-3]}{cam}RT", np.nan) for c in cols]
    nstars, error = sci_quality(factors, _sci_star_weights(header, cols, cam), ratios)
    header[f"SCINST{cam}"] = (nstars, f"field stars used by SCI in {channel.lower()}")
    header[f"SCIERR{cam}"] = (round(error, 1) if np.isfinite(error) else -999.9,
                              f"[%] error of SCI in {channel.lower()} expected from its stars")
    header[f"SCIFLG{cam}"] = ("ok" if fluxref.sci_reliable(header, cam) else "unreliable",
                              f"SCI calibration in {channel.lower()}: ok or unreliable")


def sci_common_factor(in_rsss, reference=None):
    """One SCI factor for the three channels of an exposure, when SCI scales the reference curves.

    With a reference (:mod:`lvmdrp.core.fluxref`), each field star gives, in each channel, the
    factor ``SCI{i}{cam}K`` by which the night's reference curve calibrates it
    (:func:`science_sensitivity`). The factor of a channel is the weighted biweight mean of its
    stars' factors (the weights of the SCI combination), written as ``SCIK<cam>``. The level of SCI
    against MOD on that night, if the reference has it, is taken out (``SCILEV<cam>``, in %). The
    factor of the exposure, ``SCIK`` in each file, is the median of the channels that are measured
    reliably (:func:`lvmdrp.core.fluxref.sci_reliable`), or of all if none is, so that all three
    channels keep the colors of the reference.

    Since the channels share the factor, they share the flag: ``SCIFLG<cam>`` is 'ok' in all three if
    at least two channels are measured reliably, else 'unreliable'. Nothing is written if a channel
    did not scale the reference.

    Parameters
    ----------
    in_rsss : list of str
        the resampled frames of the three channels, after :func:`fluxcal_sci_ifu_stars`
    reference : lvmdrp.core.fluxref.FluxReference, optional
        the reference curves, with the level of SCI against MOD

    Returns
    -------
    float or None
        the factor, or None if SCI did not scale the reference (or no star gave a factor)
    """
    headers = [fits.getheader(p) for p in in_rsss]
    if not headers or any(h.get("SCIREFN") is None for h in headers):
        return None
    factors, levels, reliable = {}, {}, {}
    for h in headers:
        cam = str(h["CCD"]).upper()
        cols = [f"SCI{i}SEN" for i in range(1, 100) if f"SCI{i}{cam}K" in h]
        k = np.array([h[f"{c[:-3]}{cam}K"] for c in cols], dtype=float)
        w = _sci_star_weights(h, cols, cam)
        good = np.isfinite(k) & (k > 0) & (w > 0)
        factors[cam] = weighted_biweight_location(k[good], w[good]) if good.any() else np.nan
        levels[cam] = None if reference is None else reference.sci_level(cam, fluxref.night_of(h))
        reliable[cam] = fluxref.sci_reliable(h, cam)
    if reference is not None and any(v is None for v in levels.values()):
        log.warning("the flux-calibration reference has no level of SCI against MOD: SCI is not corrected for it")
        levels = {c: None for c in levels}
    # every channel's factor on the scale of MOD
    scaled = {c: f * np.exp(-(levels[c] or 0.0) / 100) for c, f in factors.items() if np.isfinite(f)}
    used = [f for c, f in scaled.items() if reliable[c]] or list(scaled.values())
    factor = float(np.median(used)) if used else None
    flag = "ok" if sum(reliable.values()) >= 2 else "unreliable"
    for p in in_rsss:
        with fits.open(p, mode="update") as hdus:
            hdr = hdus[0].header
            cam = str(hdr["CCD"]).upper()
            f = factors.get(cam, np.nan)
            hdr[f"SCIK{cam}"] = (round(float(f), 5) if np.isfinite(f) else -999.9, f"SCI factor of the reference in {cam.lower()}")
            if levels[cam] is not None:
                hdr[f"SCILEV{cam}"] = (round(levels[cam], 2), f"[%] level of SCI against MOD taken out in {cam.lower()}")
            hdr[f"SCIFLG{cam}"] = (flag, f"SCI calibration in {cam.lower()}: ok or unreliable")
            if factor is not None:
                hdr["SCIK"] = (round(factor, 5), "SCI factor of the reference, all channels")
    if factor is not None:
        log.info(f"SCI scales the reference by {factor:.4f} "
                 f"({', '.join(f'{c.lower()} {f:.4f}' for c, f in scaled.items())}); {flag}")
    return factor


def _sci_above_limit(reference, factor, night):
    """Whether a SCI that scales the reference has a mean sensitivity above the limit in any channel.

    One answer for the exposure: the channels share the factor, so they must not end with different methods.
    """
    curves = [reference.curve(c, night) for c in reference.curves]
    return any(c is not None and factor * np.nanmean(c) > fluxref.MAX_MEAN_SENSITIVITY for c in curves)


def reference_check(in_rsss, reference, limit=fluxref.CHECK_LIMIT):
    """Check the flux calibrations of an exposure against the reference curves of its night.

    For each channel and method (MOD, STD, SCI) the curve that :func:`apply_fluxcal` would apply is
    compared with the reference (:func:`lvmdrp.core.fluxref.compare_with_reference`): MOD as it is (both
    are free of the atmosphere), STD and SCI against the reference with the telluric transmission of the
    exposure; a SCI that scales the reference is its factor. A shape within the channel or a color
    between channels beyond `limit` fails the method in that channel, and :func:`apply_fluxcal` then uses
    another one. Written into each channel's file: ``FR<M>L<C>``, ``FR<M>S<C>``, ``FR<M>C<C>`` (level,
    shape and color, 100 ln) for method ``<M>`` and channel ``<C>``, ``FRFAIL<C>`` (the methods that
    fail, or 'none'), ``FRREFN<C>`` (the night of the reference).

    Parameters
    ----------
    in_rsss : list of str
        the resampled frames of the three channels, after :func:`fluxcal_standard_stars`,
        :func:`fluxcal_sci_ifu_stars` and :func:`sci_common_factor`
    reference : lvmdrp.core.fluxref.FluxReference or None
        the reference curves; None: no check
    limit : float, optional
        largest shape and color that pass

    Returns
    -------
    dict or None
        ``{channel: {method: dict(level, shape, color, reason)}}``, or None without a reference
    """
    if reference is None:
        return None
    ratios, nights = {}, {}
    for path in in_rsss:
        rss = loadRSS(path)
        header = rss._header
        channel = str(header["CCD"]).lower()[:1]
        night = reference.night(channel, fluxref.night_of(header))
        ref = reference.curve(channel, fluxref.night_of(header), wave=rss._wave)
        if ref is None:
            log.warning(f"no reference curve for {channel}: its flux calibration is not checked")
            continue
        nights[channel] = night
        lsf = np.nanmedian(rss._lsf, axis=0) if rss._lsf.ndim == 2 else rss._lsf
        trans = extinction.telluric_transmissions(rss._wave, lsf, header, [header["SCIAM"]])[float(header["SCIAM"])]
        # the mean curves as apply_fluxcal computes them
        means = {}
        for method, table in (("MOD", rss._fluxcal_mod), ("STD", rss._fluxcal_std)):
            cols = [c for c in table.colnames if c not in ("mean", "rms")]
            curves = table[cols].to_pandas().values
            if method == "MOD":
                curves, _ = _positive_stars(curves)
            means[method] = biweight_location(curves, axis=1, ignore_nan=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios[channel] = {"MOD": (rss._wave, means["MOD"] / ref),
                               "STD": (rss._wave, means["STD"] * trans / ref)}
            sci_factor = header.get("SCIK")
            if header.get("SCIREFN") is not None and sci_factor is not None and sci_factor > 0:
                ratios[channel]["SCI"] = (rss._wave, np.full(rss._wave.size, float(sci_factor)))
            else:
                cols = [c for c in rss._fluxcal_sci.colnames if c not in ("mean", "rms")]
                arr = rss._fluxcal_sci[cols].to_pandas().values
                weights = _sci_star_weights(header, cols, channel)
                lo, _, hi = fluxref.CHECK_BANDS[channel]
                sci = np.full(rss._wave.size, np.nan)
                for k in np.flatnonzero((rss._wave >= lo) & (rss._wave <= hi)):
                    sci[k] = weighted_biweight_location(arr[k, :], weights)
                ratios[channel]["SCI"] = (rss._wave, sci * trans / ref)
    results = fluxref.compare_with_reference(ratios, limit=limit)
    for path in in_rsss:
        with fits.open(path, mode="update") as hdus:
            hdr = hdus[0].header
            channel = str(hdr["CCD"]).lower()[:1]
            if channel not in results:
                continue
            cam = channel.upper()
            failed = []
            for method, row in results[channel].items():
                for q, name in (("L", "level"), ("S", "shape"), ("C", "color")):
                    value = row[name]
                    hdr[f"FR{method}{q}{cam}"] = (round(float(value), 2) if np.isfinite(value) else -999.9,
                                                  f"{method} {name} against the reference in {channel}")
                if row["reason"]:
                    failed.append(method)
                    log.warning(f"{method} in {channel} fails the check against the reference: {row['reason']} "
                                f"(level {row['level']:.1f}, shape {row['shape']:.1f}, color {row['color']:.1f})")
            hdr[f"FRFAIL{cam}"] = (",".join(failed) or "none", f"methods failing the reference check in {channel}")
            hdr[f"FRREFN{cam}"] = (nights[channel], f"night of the reference curve in {channel}")
    return results


def _standard_times(header):
    """ start and end of each acquired standard in s after the start of the exposure, {slot: (start, end)};
    counted from the first standard if the clocks disagree (a standard before the start) """
    times = {}
    for slot in range(1, NSTD_SLOTS + 1):
        if header.get(f"STD{slot}ACQ") in (True, "True", "T"):
            try:
                start = (Time(header[f"STD{slot}T0"]) - Time(header["INTSTART"])).sec
                times[slot] = (start, start + float(header[f"STD{slot}EXP"]))
            except (KeyError, TypeError, ValueError):
                times[slot] = (np.nan, np.nan)
    starts = [t[0] for t in times.values() if np.isfinite(t[0]) and abs(t[0]) < 3600]
    offset = min(starts) if starts and min(starts) < -5 else 0.0
    return {slot: (t[0] - offset, t[1] - offset) for slot, t in times.items()}


def light_from_standards(times, lit, exptime):
    """When the light stopped, from the standards, which are observed one after the other.

    Parameters
    ----------
    times : dict
        start and end of each acquired standard, {slot: (start, end)} in s after the start
    lit : set
        the slots with light
    exptime : float
        the exposure time in s

    Returns
    -------
    float or None
        the time in s between the last standard with light and the next one acquired, which has none;
        None if the standards show no loss: there is no acquired standard without light after the last
        one with light, or only one slot after it, or no standard has light
    """
    lit = sorted(set(lit) & set(times))
    if not lit or NSTD_SLOTS - lit[-1] < 2:
        return None
    dark = [slot for slot in sorted(times) if slot > lit[-1]]
    if not dark:
        return None
    stop = (times[lit[-1]][1] + times[dark[0]][0]) / 2
    return float(stop) if 0 < stop < exptime else None


def lost_light(in_rsss):
    """Find an exposure whose light stopped before it ended.

    Each standard star has its own short exposure, so the MOD and STD calibrations are normal if the
    light stops after some of them, but the science spectra, divided by the whole exposure time, are too
    low. The standards observed after that have no light (:func:`light_from_standards`). The field stars
    are in the science exposure itself, so SCI then is higher than MOD by the light that is missing.

    The loss is taken as real if SCI is reliable and shows at least half of it (in the logarithm).
    Written into the header of each channel:

    - ``LITFLAG``: 'none', 'lost', 'suspected' (the standards show a loss, SCI is not reliable enough to
      tell) or 'unknown' (no standard star with light);
    - ``LITTIME``: how long there was light, in s; the exposure time if no loss was found, -999.9 if
      unknown;
    - ``LITSCI``: SCI over MOD, the median of the channels; -999.9 if not measured.

    'lost' and 'suspected' set the quality flags ``LIGHTLOST`` and ``LIGHTSUSPECT`` of the exposure;
    for 'unknown' the check counts as not made.

    Parameters
    ----------
    in_rsss : list of str
        the resampled frames of the three channels, after :func:`model_selection`,
        :func:`fluxcal_sci_ifu_stars` and :func:`sci_common_factor`

    Returns
    -------
    str
        the flag
    """
    lit, ratios, reliable = set(), [], 0
    for path in in_rsss:
        rss = loadRSS(path)
        header = rss._header
        channel = str(header["CCD"]).lower()[:1]
        times = _standard_times(header)
        for slot in times:
            row = np.flatnonzero(rss._slitmap["orig_ifulabel"] == header.get(f"STD{slot}FIB"))
            if row.size and np.nanmean(rss._data[row[0]]) >= LIGHT_MIN_COUNTS:
                lit.add(slot)
        # the level of SCI and MOD in the channel: the medians of the stars' curves, combined as the curves are
        levels = {}
        for method, table in (("MOD", rss._fluxcal_mod), ("SCI", rss._fluxcal_sci)):
            cols = [c for c in table.colnames if c not in ("mean", "rms")]
            curves, _ = _positive_stars(table[cols].to_pandas().values)
            stars = np.full(len(cols), np.nan)
            some = np.isfinite(curves).any(axis=0)
            stars[some] = np.nanmedian(curves[:, some], axis=0)
            weights = _sci_star_weights(header, cols, channel) if method == "SCI" else np.ones(len(cols))
            levels[method] = weighted_biweight_location(stars, weights)
        level = header.get(f"SCILEV{channel.upper()}", 0.0)
        ratios.append(levels["SCI"] / levels["MOD"] * np.exp(-level / 100))
        reliable += header.get(f"SCIFLG{channel.upper()}") == "ok"
    exptime = float(header["EXPTIME"])
    ratio = float(np.nanmedian(ratios)) if np.isfinite(ratios).any() else np.nan
    stop = light_from_standards(times, lit, exptime)
    flag, light = "none", exptime
    if not lit:
        flag, light = "unknown", -999.9
    elif stop is not None:
        if reliable < 2 or not np.isfinite(ratio):
            flag, light = "suspected", stop
        elif ratio >= np.sqrt(exptime / stop):
            flag, light = "lost", stop
        else:
            log.info(f"the standards after STD{max(lit)} have no light, but SCI / MOD = {ratio:.2f}: no light was lost")
    if flag in ("lost", "suspected"):
        log.warning(f"light {flag}: the standards after STD{max(lit)} have none, {light:.0f} of {exptime:.0f} s "
                    f"with light, SCI / MOD = {ratio:.2f}")
    for path in in_rsss:
        with fits.open(path, mode="update") as hdus:
            hdr = hdus[0].header
            hdr["LITFLAG"] = (flag, "light lost before the end: none, lost, suspected, unknown")
            hdr["LITTIME"] = (round(light, 1), "[s] time with light, from the standard stars")
            hdr["LITSCI"] = (round(ratio, 3) if np.isfinite(ratio) else -999.9, "SCI / MOD sensitivity, median of the channels")
            if flag != "unknown":
                quality.record(hdr, "LIGHTLOST", flag == "lost")
                quality.record(hdr, "LIGHTSUSPECT", flag == "suspected")
    return flag


def _positive_stars(curves):
    """The sensitivity curves with those that are not positive (median <= 0) set to NaN.

    A curve is negative if the spectrum of the star is: its fiber saw less light than the sky model,
    so it holds no star. Such a star must count neither in the mean nor as a good standard.

    Parameters
    ----------
    curves : numpy.ndarray
        One curve per column

    Returns
    -------
    numpy.ndarray
        The curves, a copy
    numpy.ndarray
        Which columns were set to NaN
    """
    curves = np.array(curves, dtype=float)
    some = np.isfinite(curves).any(axis=0)
    bad = np.zeros(curves.shape[1], dtype=bool)
    bad[some] = np.nanmedian(curves[:, some], axis=0) <= 0
    curves[:, bad] = np.nan
    return curves, bad


def mod_quality(curves):
    """How well the standard stars of one channel measure its MOD calibration.

    Parameters
    ----------
    curves : numpy.ndarray
        One sensitivity curve per column; a column of NaN is a star that was not used

    Returns
    -------
    int
        the number of stars used
    float
        the expected error of their mean in %: the scatter of the stars' levels (biweight, of the
        medians over the channel) over the square root of their number; NaN with fewer than
        MOD_ERROR_MIN_STARS stars
    """
    curves = np.asarray(curves, dtype=float)
    used = np.isfinite(curves).any(axis=0)
    nstars = int(used.sum())
    if nstars < MOD_ERROR_MIN_STARS:
        return nstars, np.nan
    levels = np.nanmedian(curves[:, used], axis=0)
    return nstars, float(100 * biweight_scale(levels) / abs(biweight_location(levels)) / np.sqrt(nstars))


def weighted_biweight_location(data, weights, c=6.0):
    """Biweight location combining astropy's outlier-robustness with an external
    per-point prior weight (e.g. from SCI_RATIO_WEIGHT_CAP-capped star/sky ratios).

    A star is down-weighted either for being statistically discordant from the bulk
    (biweight's usual job) or for being physically vulnerable to sky error (the prior),
    whichever is larger -- the two mechanisms are multiplied together, not substituted.
    """
    data = np.asarray(data, dtype=float)
    weights = np.asarray(weights, dtype=float)
    finite = np.isfinite(data) & (weights > 0)
    if not finite.any():
        return np.nan
    data = data[finite]
    weights = weights[finite]
    if data.size == 1:
        return data[0]
    M = np.median(data)
    mad = np.median(np.abs(data - M))
    if mad == 0:
        return M
    u = (data - M) / (c * mad)
    robust_w = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
    w = robust_w * weights
    return M + np.sum(w * (data - M)) / np.sum(w) if np.sum(w) > 0 else M


def weighted_biweight_scale(data, weights, c=9.0):
    """Weighted counterpart to astropy's biweight_scale; see weighted_biweight_location."""
    data = np.asarray(data, dtype=float)
    weights = np.asarray(weights, dtype=float)
    finite = np.isfinite(data) & (weights > 0)
    if finite.sum() < 2:
        return 0.0
    data = data[finite]
    weights = weights[finite]
    M = np.median(data)
    mad = np.median(np.abs(data - M))
    if mad == 0:
        return 0.0
    u = (data - M) / (c * mad)
    mask = np.abs(u) < 1
    if not mask.any():
        return 0.0
    num = np.sum(weights[mask] * (data[mask] - M) ** 2 * (1 - u[mask] ** 2) ** 4)
    den = np.sum(weights[mask] * (1 - u[mask] ** 2) * (1 - 5 * u[mask] ** 2))
    n = np.sum(weights > 0)
    return np.sqrt(n) * np.sqrt(num) / np.abs(den) if den != 0 else 0.0


def _gaia_status(error):
    """Header value (GAIA_MOD, GAIA_STD, GAIA_SCI) for a method whose Gaia data could not be retrieved."""
    return f"unavailable ({error.service})" if error.service else "unavailable"


def _require_gaia(header, method):
    """Stop if the Gaia data that `method` needs could not be retrieved (header GAIA_<method>).

    A Gaia outage must not change the calibration of an exposure: if the method applied (first or
    as a fallback) lacks its Gaia data, the exposure stops, to be reduced again later.
    """
    status = str(header.get(f"GAIA_{method}", "ok"))
    if status.startswith("unavailable"):
        raise fluxcal.GaiaUnavailable(f"{method} flux calibration needs Gaia data that could not be retrieved "
                                      f"(GAIA_{method} = '{status}'); reduce this exposure again later")


def apply_fluxcal(in_rss: str, out_fframe: str, method: str = 'MOD', display_plots: bool = False, reference=None):
    """applies flux calibration to spectrograph-combined data

    Parameters
    ----------
    in_rss : str
        input RSS file
    out_rss : str
        output RSS file
    method : str
        'STD' - apply calibration inferred from standard stars
        'SCI' - apply calibration inferred from field stars in science ifu (fallback if STD not available)
        'MOD' - apply calibration inferred from stellar atmosphere models  (default)
        'NONE' - do not apply flux calibration
    display_plots : bool, optional
    reference : lvmdrp.core.fluxref.FluxReference, optional
        the reference curves; if the field stars were measured against it (header ``SCIREFN`` and
        ``SCIK``, see :func:`sci_common_factor`), SCI is the reference of the night times ``SCIK``,
        with the telluric transmission as for MOD

    Returns
    -------
    rss : RSS
        flux-calibrated RSS object
    """

    assert (method in ['STD', 'SCI', 'MOD', 'NONE']), 'Fluxcal method must be either STD, SCI, MOD or NONE'

    # read all three channels
    log.info(f"loading RSS file {os.path.basename(in_rss)}")
    rss = loadRSS(in_rss)

    # initialize the lvmFFrame object
    fframe = lvmFFrame(data=rss._data, error=rss._error, mask=rss._mask, header=rss._header,
                       wave=rss._wave, lsf=rss._lsf,
                       fluxcal_std=rss._fluxcal_std, fluxcal_sci=rss._fluxcal_sci,
                       fluxcal_mod=rss._fluxcal_mod, slitmap=rss._slitmap)

    expnum = fframe._header["EXPOSURE"]
    channel = fframe._header["CCD"]
    sci_secz = fframe._header["SCIAM"]
    requested = method

    # set masked pixels to NaN
    fframe.apply_pixelmask()
    # load fibermap and filter for current spectrograph
    slitmap = fframe._slitmap

    # apply joint sensitivity curve
    fig, ax = create_subplots(to_display=display_plots, figsize=(10, 5))
    fig.suptitle(f"Flux calibration for {expnum = }, {channel = }")
    log.info(f"computing joint sensitivity curve for channel {channel}")
    # calculate exposure time factors
    # std_exp = np.asarray([fframe._header.get(f"{std_hd[:-3]}EXP", 1.0) for std_hd in fframe._fluxcal.colnames])
    # weights = std_exp / std_exp.sum()
    # TODO: reject sensitivity curves based on the overall shape by normalizing using a median curve
    # calculate the biweight mean sensitivity

    # update the fluxcal extension
    cols = [c for c in fframe._fluxcal_std.colnames if c not in ("mean", "rms")]
    curves = fframe._fluxcal_std[cols].to_pandas().values
    fframe._fluxcal_std["mean"] = biweight_location(curves, axis=1, ignore_nan=True) * u.Unit("erg / (ct cm2)")
    fframe._fluxcal_std["rms"] = biweight_scale(curves, axis=1, ignore_nan=True) * u.Unit("erg / (ct cm2)")

    # a star with a negative sensitivity is not a good standard
    cols = [c for c in fframe._fluxcal_mod.colnames if c not in ("mean", "rms")]
    curves, negative = _positive_stars(fframe._fluxcal_mod[cols].to_pandas().values)
    for i in np.flatnonzero(negative):
        fframe._fluxcal_mod[cols[i]][:] = np.nan
    if negative.any():
        log.warning(f"{negative.sum()} standard stars with a negative MOD sensitivity in {channel}, not used")
        fframe.add_header_comment(f"{negative.sum()} standard stars with a negative MOD sensitivity in {channel}, not used")

    fframe._fluxcal_mod["mean"] = biweight_location(curves, axis=1, ignore_nan=True) * u.Unit("erg / (ct cm2)")
    fframe._fluxcal_mod["rms"] = biweight_scale(curves, axis=1, ignore_nan=True) * u.Unit("erg / (ct cm2)")

    nstars, error = mod_quality(curves)
    fframe.setHdrValue(f"MODNST{channel.upper()}", nstars, f"standard stars used by MOD in {channel}")
    fframe.setHdrValue(f"MODERR{channel.upper()}", round(error, 2) if np.isfinite(error) else -999.9,
                       f"[%] error of MOD in {channel} expected from its stars")

    # SCI: weight each star by its net/sky flux ratio (SCI{i}{cam}RT headers, set in
    # science_sensitivity) rather than combining unweighted -- see SCI_RATIO_FLOOR/
    # SCI_RATIO_WEIGHT_CAP above for the rationale. STD and MOD are left unweighted.
    sci_cols = [c for c in fframe._fluxcal_sci.colnames if c not in ("mean", "rms")]
    sci_arr = fframe._fluxcal_sci[sci_cols].to_pandas().values
    sci_weights = _sci_star_weights(fframe._header, sci_cols, channel)
    sci_mean = np.array([weighted_biweight_location(sci_arr[k, :], sci_weights) for k in range(sci_arr.shape[0])])
    sci_rms = np.array([weighted_biweight_scale(sci_arr[k, :], sci_weights) for k in range(sci_arr.shape[0])])
    fframe.setHdrValue("FLUXREF", "none" if reference is None else reference.name, "flux-calibration reference table")
    # SCI that scales the reference: one factor for the three channels (sci_common_factor) times
    # the reference of the night, free of the atmosphere like MOD
    sci_scaled = False
    sci_factor, ref_night = fframe._header.get("SCIK"), fframe._header.get("SCIREFN")
    if sci_factor is not None and ref_night is not None and 0 < sci_factor < np.inf:
        ref_curve = None if reference is None else reference.curve(channel, int(ref_night), wave=fframe._wave)
        if ref_curve is None or not np.isfinite(ref_curve).any():
            log.warning(f"the reference curve of night {ref_night} is not available: SCI combines its stars' curves")
        else:
            sci_mean = sci_factor * ref_curve
            sci_scaled = True
            log.info(f"SCI: the reference of night {ref_night} times {sci_factor:.4f}")
    fframe._fluxcal_sci["mean"] = sci_mean * u.Unit("erg / (ct cm2)")
    fframe._fluxcal_sci["rms"] = sci_rms * u.Unit("erg / (ct cm2)")

    # check for flux calibration data
    # a method that failed the check against the reference (reference_check): the first that passed
    failed = [m for m in str(fframe._header.get(f"FRFAIL{channel.upper()}", "none")).split(",")
              if m in ("MOD", "STD", "SCI")]
    if method in failed:
        new_method = fluxref.replacement(method, failed)
        log.warning(f"{method} fails the check against the reference in {channel}, using {new_method}")
        rss.add_header_comment(f"{method} fails the check against the reference in {channel}, using {new_method}")
        method = new_method

    # an exposure that lost light before it ended (lost_light): only SCI measures the light that is missing
    light_lost = fframe._header.get("LITFLAG") == "lost" and "SCI" not in failed
    if light_lost and method in ("MOD", "STD"):
        message = f"light only for {fframe._header['LITTIME']:.0f} of {fframe._header['EXPTIME']:.0f} s, using SCI instead of {method}"
        log.warning(message)
        rss.add_header_comment(message)
        method = "SCI"

    if method == "NONE":
        log.info("skipping flux calibration")
        fframe.setHdrValue("FLUXCAL", 'NONE', "flux calibration method")
        quality.record(fframe._header, "FLUXCALNONE", True, channel)
        fframe.writeFitsData(out_fframe)
        return fframe

    # if instructed, use standard stars
    if method == 'STD':
        _require_gaia(fframe._header, 'STD')
        log.info("calculating sensitivity using STD standard stars")

        sens_arr = fframe._fluxcal_std.to_pandas().values[:, :-2]
        sens_ave = fframe._fluxcal_std["mean"].value
        sens_ave_sci = sens_ave

        # fall back to science field if all invalid values
        if (sens_ave == 0).all() or np.isnan(sens_ave).all() or (sens_ave<0).any():
            log.warning("all standard star sensitivities are <=0 or NaN, falling back to SCI stars")
            rss.add_header_comment("all standard star sensitivities are <=0 or NaN, falling back to SCI stars")
            method = 'SCI'
        # fall back to science field if there are too few standard stars
        elif (~np.isnan(sens_arr).all(axis=0)).sum() < MIN_STANDARDS:
            log.warning(f"less than {MIN_STANDARDS} good standard fibers, falling back to science field calibration")
            rss.add_header_comment(f"less than {MIN_STANDARDS} good standard fibers, falling back to science field calibration")
            method = "SCI"

    if method == 'MOD':
        _require_gaia(fframe._header, 'MOD')
        log.info("calculating sensitivity using model stellar spectra")

        sens_arr = fframe._fluxcal_mod.to_pandas().values[:, :-2]
        sens_ave = fframe._fluxcal_mod["mean"].value

        # Incorporate into the sensitivity array the telluric bands absorption
        # for estimated average PWV and given zenith angle

        # Read median PWV from header, use default if missing or invalid (-999.9)
        pwv = fframe._header.get("PWV_MED", -999.9)
        use_default_pwv = not (np.isfinite(pwv) and pwv > 0)

        if use_default_pwv:
            warnings.warn(f"PWV_MED not found or invalid ({pwv}), using default PWV={DEFAULT_PWV} mm")
            pwv = DEFAULT_PWV
            rss.add_header_comment(f"Used default PWV={DEFAULT_PWV} mm for telluric correction")

        log.info(f"Applying telluric correction with PWV = {pwv:.2f} mm")

        # Initialize TelluricCalculator and compute transmission
        telluric_corrector = fluxcal.TelluricCalculator()

        # Use median LSF across all fibers for the telluric correction (in Angstroms)
        # TODO: LSF should be used per fiber
        lsf_median = np.nanmedian(fframe._lsf, axis=0)

        # Compute telluric transmission matched to data wavelength grid with LSF convolution
        # LSF is passed in wavelength units (Angstroms)
        # TODO: need to use LSF per fiber
        telluric_trans_sci = telluric_corrector.match_to_data(fframe._wave, lsf_median, pwv, airmass=sci_secz, lsf_in_wavelength=True)

        # Divide sensitivity curve by atmospheric molecular transmission.
        # MOD is the only one of the three methods (STD/SCI/MOD) that does this.
        # model_selection() derives sens_ave by first dividing telluric absorption
        # OUT of each standard star's own observed spectrum (using a telluric
        # model fit to that star's own PWV/airmass) before comparing it to a
        # telluric-free theoretical stellar atmosphere model -- so the stored
        # FLUXCAL_MOD sensitivity is a genuinely atmosphere-free instrument
        # response, unlike FLUXCAL_STD/FLUXCAL_SCI (see the NOTEs in
        # standard_sensitivity/science_sensitivity). That's why it has to be put
        # back here, but modeled for *this science exposure's own* PWV/secz
        # rather than inheriting whatever telluric conditions applied to the
        # standard stars. Note this re-telluric'd sens_ave_sci is never
        # written back to FLUXCAL_MOD -- it only exists in memory here, applied
        # directly to fframe._data/_sky below.
        sens_ave_sci = sens_ave / telluric_trans_sci
        # sens_arr_sci = sens_arr / telluric_trans_sci[:, np.newaxis] # Not used for the moment

        # fall back to science field if all invalid values
        if (sens_ave == 0).all() or np.isnan(sens_ave).all():
            log.warning("all standard star sensitivities are <=0 or NaN, falling back to SCI stars")
            rss.add_header_comment("all standard star sensitivities are <=0 or NaN, falling back to SCI stars")
            method = 'SCI'
        # fall back to science field if there are too few standard stars
        elif (~np.isnan(sens_arr).all(axis=0)).sum() < (min_standards := fframe._header.get("MODMIN", MIN_STANDARDS)):
            log.warning(f"{(~np.isnan(sens_arr).all(axis=0)).sum()} good standard fibers")
            log.warning(f"less than {min_standards} good standard fibers, falling back to science field calibration")
            rss.add_header_comment(f"less than {min_standards} good standard fibers, falling back to science field calibration")
            method = "SCI"

    # fall back to science ifu field stars if above failed or if instructed to use this method
    if method == 'SCI':
        _require_gaia(fframe._header, 'SCI')
        log.info("calculating sensitivity using SCI field stars")

        sens_arr = fframe._fluxcal_sci.to_pandas().values[:, :-2]
        sens_ave = fframe._fluxcal_sci["mean"].value
        sens_ave_sci = sens_ave

        # fix case of all invalid values
        if (sens_ave == 0).all() or np.isnan(sens_ave).all():
            log.warning("all field star sensitivities are zero or NaN, can't calibrate")
            rss.add_header_comment("all field star sensitivities are zero or NaN, can't calibrate")
            # sens_ave = np.ones_like(sens_ave)
            # sens_rms = np.zeros_like(sens_rms)

    # final check on sensitivities; the replacement curve is also the one applied (sens_ave_sci),
    # so that the curve applied is always that of the method recorded in FLUXCAL
    if method == "STD" and np.nanmean(fframe._fluxcal_std["mean"]) > 1e-12:
        _require_gaia(fframe._header, 'SCI')
        method = "SCI"
        sens_arr = fframe._fluxcal_sci.to_pandas().values[:, :-2]
        sens_ave = fframe._fluxcal_sci["mean"].value
        sens_ave_sci = sens_ave
        log.warning("standard calibration has average sensitivity > 1e-12, falling back to science field calibration")
        rss.add_header_comment("standard calibration has average sensitivity > 1e-12, falling back to science field calibration")
    # SCI: a high sensitivity is no error if the field stars measure it well, as in an exposure that got light
    # for only part of its time. A SCI that scales the reference is replaced only if it is also unreliable,
    # and then in all three channels
    if sci_scaled:
        sci_reliable = fframe._header.get(f"SCIFLG{channel.upper()}") == "ok"
        sci_too_high = not sci_reliable and _sci_above_limit(reference, sci_factor, int(ref_night))
    else:
        sci_reliable = light_lost
        sci_too_high = not light_lost and np.nanmean(fframe._fluxcal_sci["mean"]) > 1e-12
    if method == "SCI" and sci_too_high:
        _require_gaia(fframe._header, 'STD')
        method = "STD"
        sens_arr = fframe._fluxcal_std.to_pandas().values[:, :-2]
        sens_ave = fframe._fluxcal_std["mean"].value
        sens_ave_sci = sens_ave
        log.warning("science field calibration has average sensitivity > 1e-12, falling back to standard calibration")
        rss.add_header_comment("science field calibration has average sensitivity > 1e-12, falling back to standard calibration")
    # SCI that scales the reference is free of the atmosphere: the telluric transmission is put back as for MOD
    if method == "SCI" and sci_scaled:
        lsf_median = np.nanmedian(fframe._lsf, axis=0)
        telluric_corrector = fluxcal.TelluricCalculator()
        telluric_trans_sci = extinction.telluric_transmissions(fframe._wave, lsf_median, fframe._header, [sci_secz],
                                                               telluric_corrector=telluric_corrector)[float(sci_secz)]
        sens_ave_sci = sens_ave / telluric_trans_sci
    # if method == 'MOD':
    #     log.info("flux-calibratimg using model stellar spectra")
    #     sens_arr = fframe._fluxcal_mod.to_pandas().values  # * (std_exp / std_exp.sum())[None]
    #     sens_ave = biweight_location(sens_arr, axis=1, ignore_nan=True)
    #     sens_rms = biweight_scale(sens_arr, axis=1, ignore_nan=True)

    too_high = np.nanmean(sens_ave) > 1e-12 and not (method == "SCI" and sci_reliable)
    if too_high or np.isnan(sens_ave).all() or (sens_ave == 0).all():
        method = "NONE"
        log.warning("template matching, standard and science field calibration yield unreliable average sensitivity, skipping flux calibration")
        rss.add_header_comment("template matching, standard and science field calibration yield unreliable average sensitivity, skipping flux calibration")

    fframe.setHdrValue("FLUXCAL", method, "flux calibration method")
    quality.record(fframe._header, "FLUXCALNONE", method == "NONE", channel)
    quality.record(fframe._header, "FLUXCALFALLBACK", method not in (requested, "NONE"), channel)
    if reference is not None:
        quality.record(fframe._header, "FLUXCALNOREF", f"FRREFN{channel.upper()}" not in fframe._header, channel)
    if method == "MOD" or (method == "SCI" and sci_scaled):
        pwv = fframe._header.get("PWV_MED", -999.9)
        quality.record(fframe._header, "PWVDEFAULT", not (np.isfinite(pwv) and pwv > 0), channel)
    if method == "MOD" and np.isfinite(error):
        quality.record(fframe._header, "MODUNCERTAIN", round(error, 2) >= quality.MIN_UNCERTAIN_MOD_ERROR, channel)
    if method == "SCI" and f"SCIFLG{channel.upper()}" in fframe._header:
        quality.record(fframe._header, "SCIUNRELIABLE",
                       fframe._header[f"SCIFLG{channel.upper()}"] == "unreliable", channel)

    if method == "SCI" and fframe._header.get(f"SCIFLG{channel.upper()}") == "unreliable":
        log.warning(f"the SCI flux calibration applied in {channel} is unreliable")
        fframe.add_header_comment(f"the SCI flux calibration applied in {channel} is unreliable")

    if method != 'NONE':
        ax.set_title(f"flux calibration for {channel = } with {method = }", loc="left")
        table = {"STD": fframe._fluxcal_std, "SCI": fframe._fluxcal_sci, "MOD": fframe._fluxcal_mod}[method]
        for j in range(sens_arr.shape[1]):
            if np.isnan(sens_arr[:, j]).all():
                continue
            star_id = fframe._header.get(f"{table.colnames[j][:-3]}FIB", "unknown")
            ax.plot(fframe._wave, sens_arr[:, j], "-", lw=1, label=star_id)
        ax.plot(fframe._wave, sens_ave, "-r", lw=2, label="mean")
        ax.set_yscale("log")
        ax.set_xlabel(r"wavelength [\AA]")
        ax.set_ylabel(r"sensitivity [$\mathrm{(ergs/s/cm^2/\AA) / (e-/s/\AA)}$]")
        ax.legend(loc="upper right")
        fig.tight_layout()
        save_fig(fig, product_path=out_fframe, to_display=display_plots, figure_path="qa", label="fluxcal")

    # flux-calibrate and extinction correct data, each row at the airmass of its own telescope
    # Note that we assume a constant extinction curve here!
    log.info(f"Extinction correcting science and sky spectra, curve {os.getenv('LVMCORE_DIR')+'/etc/lco_extinction.txt'}")
    ext = extinction.extinction_curve(fframe._wave)
    standards = extinction.standard_airmasses(fframe._header, slitmap)
    secz = extinction.row_airmasses(fframe._header, slitmap, standards=standards)

    # define exposure time factors
    exptimes = np.zeros(len(slitmap))
    exptimes[
        (slitmap["targettype"] == "science") | (slitmap["targettype"] == "SKY")
    ] = fframe._header["EXPTIME"]
    if len(fframe._header["STD*EXP"]) == 0:
        exptimes[slitmap["telescope"] == "Spec"] = fframe._header["EXPTIME"] / 12
        log.warning(f"missing standard stars exposure time, assuming exptime = {fframe._header['EXPTIME'] / 12}s")
        fframe.add_header_comment(f"missing standard stars exposure time, assuming exptime = {fframe._header['EXPTIME'] / 12} s")
    else:
        for std_hd in fframe._fluxcal_std.colnames[:-2]:
            exptime = fframe._header[f"{std_hd[:-3]}EXP"]
            fiberid = fframe._header[f"{std_hd[:-3]}FIB"]
            exptimes[slitmap["orig_ifulabel"] == fiberid] = exptime

    # optionally sky flux calibration
    if method == 'NONE':
        log.info("skipping flux calibration")
        fframe._data /= exptimes[:, None]
        fframe._error /= exptimes[:, None]
        if fframe._sky is not None:
            fframe._sky /= exptimes[:, None]
        if fframe._sky_error is not None:
            fframe._sky_error /= exptimes[:, None]
        fframe.setHdrValue("FLUXCAL", 'NONE', "flux calibration method")
        fframe.setHdrValue("BUNIT", "electron / (Angstrom s)", "physical units of the array values")
    else:
        log.info("flux-calibrating data science and sky spectra, each row at the airmass of its own telescope "
                 f"(Sci {sci_secz:.3f}; all rows: {', '.join(f'{a:.3f}' for a in np.unique(secz))})")
        factor = sens_ave_sci[None, :] * 10 ** (0.4 * ext[None, :] * secz[:, None]) / exptimes[:, None]
        if method == 'MOD' or (method == 'SCI' and sci_scaled):
            # the telluric transmission of each row's own airmass instead of the Science one
            transmissions = extinction.telluric_transmissions(fframe._wave, lsf_median, fframe._header, secz,
                                                             telluric_corrector=telluric_corrector)
            for airmass, transmission in transmissions.items():
                if airmass != sci_secz:
                    factor[secz == airmass] *= telluric_trans_sci / transmission
        # each row and its sky get the same factor, so that the sky stays in the units of its row
        fframe._data *= factor
        fframe._error *= factor
        if fframe._sky is not None:
            fframe._sky *= factor
        if fframe._sky_error is not None:
            fframe._sky_error *= factor
        for slot, airmass in standards.items():
            fframe.setHdrValue(f"STD{slot}AM", round(airmass, 5), f"airmass of standard STD{slot} at STD{slot}T0")
        fframe.setHdrValue(extinction.CONVENTION_KEY, extinction.CONVENTION_ROW, extinction.CONVENTION_COMMENT)
        fframe.setHdrValue("BUNIT", "erg / (Angstrom s cm2)", "physical units of the array values")

    log.info(f"writing output file in {os.path.basename(out_fframe)}")
    fframe.writeFitsData(out_fframe)

    return fframe


def linear_to_logscale(wl, flux):
    wl = np.float64(wl)
    wl_log = np.log(wl)
    wl_log_step = np.min((wl_log-np.roll(wl_log,1))[1:])
    n_elements = np.ceil((np.max(wl_log) - np.min(wl_log))/wl_log_step).astype(int)
    wl_log_regular = np.linspace(np.min(wl_log), np.max(wl_log), n_elements)
    rec = np.isfinite(flux)
    flux_log = np.interp(wl_log_regular, np.log(wl[rec]), flux[rec])
    return wl_log_regular, flux_log

def logscale_to_linear(wl_regular, wl_log, flux_log, shift=0):
    rec = np.isfinite(flux_log)
    #print(np.exp(wl_log[rec]+shift))
    flux = np.interp(wl_regular, np.exp(wl_log[rec]+shift), flux_log[rec])
    return flux

def _min_standards(in_rss):
    """Fewest standard stars for MOD in an exposure: fewer if a camera is masked because it lacks a calibration

    Parameters
    ----------
    in_rss : list of str
        the files of the three channels; a camera masked in one of them costs its stars in all
    """
    for path in in_rss:
        header = fits.getheader(path)
        flags, _ = quality.read(header, header["CCD"][0].lower())
        if ChannelQuality.CALIBMISSING in flags:
            return MIN_STANDARDS_MASKED
    return MIN_STANDARDS


def prepare_spec(in_rss, width=3):
    '''
    Preparation of the standard star spectra for subsequent model matching.
    Read the standard star spectra and errors
    Subtract the master sky, divide by exptime
    Correct for atmospheric extinction
    Convolve to 2.3A (the same as low resolution models)
    Fit continuum (160A median filter) and normalize the spectra
    :param in_rss:
    :param width:
    :return:
    w:
        wavelength array
    gaia_ids:
        gaia_ids (needed for QA plots)
    fibers
        fiber ids (P1-1,P1-2, etc; needed for QA plots)
    std_spectra_all_bands:
        standard star spectra for all bands (uncolvolved, unnormalized, needed for sens. curves), ext. corrected
    normalized_spectra_unconv_all_bands:
        normalized unconvolved std spectra (needed for QA model matching plots), ext. corrected
    normalized_spectra_all_bands:
        normalizes std spectra convolved to 2.3A (needed for model matching), ext. corrected
    std_errors_all_bands:
        error array
    lsf_all_bands:
        LVM spectrograph LSFs for standard star fibers (needed to convolve good res. models before calculation of the sens. curve)
    '''
    w = [] # wavelength arrays
    ext = []
    normalized_spectra_all_bands = []
    normalized_spectra_unconv_all_bands = []
    std_errors_all_bands = []
    lsf_all_bands = []
    std_spectra_all_bands = [] ## contains original std spectra for all stars in ALL band
    std_spectra_orig_all_bands = []
    fibers_all_bands = []
    gaia_ids_all_bands = []
    nns_all_bands = []
    # keys = ['fiber_0', 'good_flux_0', 'fiber_1', 'good_flux_1', 'fiber_2', 'good_flux_2']
    # check_bad_fluxes = {key: [] for key in keys}

    for b in range(len(in_rss)):
        #log.info(f"loading input RSS file '{os.path.basename(in_rss[b])}'")
        rss_tmp = RSS.from_file(in_rss[b])

        # get the list of standards from the header
        try:
            stds = fluxcal.retrieve_header_stars(rss=rss_tmp)
        except KeyError:
            pass
            log.warning(f"no standard star metadata found in '{in_rss}', skipping sensitivity measurement")
            # rss.add_header_comment(f"no standard star metadata found in '{in_rss}', skipping sensitivity measurement")
            # rss.set_fluxcal(fluxcal=res_std, source='std')
            # rss.writeFitsData(in_rss)
            # TODO: fix this, this seems to be copy-pasted from the gaia code
            # return res_std, mean_std, rms_std, rss
            stds = []

        # drop standards with no Gaia XP continuous (BP/RP) spectrum: these can never be
        # downloaded (has_xp_continuous=False is permanent in Gaia DR3) and would otherwise
        # crash the XP spectra fetch later in model_selection()
        if stds:
            no_xp_ids = fluxcal.gaia_ids_without_xp_continuous([s[2] for s in stds])
            if no_xp_ids:
                for s in [s for s in stds if s[2] in no_xp_ids]:
                    log.warning(f"star '{s[2]}' (fiber {s[1]}) has no Gaia XP continuous spectrum "
                                "(has_xp_continuous=False), excluding from flux calibration standards")
                stds = [s for s in stds if s[2] not in no_xp_ids]

        # wavelength array
        w_tmp = rss_tmp._wave
        w.append(w_tmp)

        # Load sky emission line mask (telluric bands are NOT masked - handled in model_selection)
        # channel = rss_tmp._header['CCD']
        m = get_sky_mask_uves(w[b], width=width)

        master_sky = rss_tmp.eval_master_sky()

        # iterate over standard stars
        std_spectra = []  # contains original std spectra for all stars in each band
        std_spectra_orig = []
        normalized_spectra = []
        normalized_spectra_unconv = []
        std_errors = []
        lsf = []
        fibers = []
        gaia_ids = []
        zenith_angles = []
        nns = []

        for s in stds:
            nn, fiber, gaia_id, exptime, secz, zenith_angle = s  # unpack standard star tuple

            # find the fiber with our spectrum of that Gaia star, if it is not in the current spectrograph, continue
            select = rss_tmp._slitmap["orig_ifulabel"] == fiber
            fibidx = np.where(select)[0]

            log.info(f"standard fiber '{fiber}', index '{fibidx}', star '{gaia_id}', exptime '{exptime:.2f}', secz '{secz:.2f}'")

            # subtract sky spectrum and divide by exptime
            spec_tmp = rss_tmp._data[fibidx[0], :]
            error_tmp = rss_tmp._error[fibidx[0], :]
            lsf_tmp = rss_tmp._lsf[fibidx[0], :]
            # check_bad_fluxes[f'fiber_{b}'].append(fiber)
            # without any data if its camera is masked
            if not np.isfinite(spec_tmp).any() or np.nanmean(spec_tmp) < 100:
                log.warning(f"fiber {fiber} @ {fibidx[0]} has counts < 100 e- or is masked, skipping")
                # check_bad_fluxes[f'good_flux_{b}'].append(False)
                if b > 0:
                    for ind_b in range(b):
                        try:
                            idx = fibers_all_bands[ind_b].index(fiber)
                        except ValueError:
                            continue
                        del fibers_all_bands[ind_b][idx]
                        del normalized_spectra_all_bands[ind_b][idx]
                        del normalized_spectra_unconv_all_bands[ind_b][idx]
                        del std_errors_all_bands[ind_b][idx]
                        del lsf_all_bands[ind_b][idx]
                        del std_spectra_all_bands[ind_b][idx]
                        del std_spectra_orig_all_bands[ind_b][idx]
                        del gaia_ids_all_bands[ind_b][idx]
                        del nns_all_bands[ind_b][idx]
                # #rss.add_header_comment(f"fiber {fiber} @ {fibidx[0]} has counts < 100 e-, skipping")
                continue
            if b > 0:
                good_fiber = True
                for ind_b in range(b):
                    try:
                        idx = fibers_all_bands[ind_b].index(fiber)
                    except ValueError:
                        good_fiber = False
                        continue
                if not good_fiber:
                    continue
            gaia_ids.append(gaia_id)
            fibers.append(fiber)
            zenith_angles.append(zenith_angle)
            nns.append(nn)
            # check_bad_fluxes[f'good_flux_{b}'].append(True)

            spec_orig = (rss_tmp._data[fibidx[0],:] - master_sky._data[fibidx[0],:]) / exptime

            # Interpolate over bright sky emission lines and bad pixels
            # Note: telluric bands are NOT masked here - telluric correction is applied later in model_selection()
            mask_bad = ~np.isfinite(spec_orig)
            spec_tmp = fluxcal.interpolate_mask(w_tmp, spec_orig, m | mask_bad, fill_value="extrapolate")

            # extinction correction
            # load extinction curve
            # Note that we assume a constant extinction curve here!
            txt = np.genfromtxt(os.getenv("LVMCORE_DIR") + "/etc/lco_extinction.txt")
            lext, ext = txt[:, 0], txt[:, 1]
            ext = np.interp(w_tmp, lext, ext)

            # correct for extinction
            spec_ext_corr = spec_tmp.copy()
            spec_orig_ext_corr = spec_orig.copy()
            extinction_correction = 10 ** (0.4 * ext * secz)
            spec_ext_corr *= extinction_correction
            spec_orig_ext_corr *= extinction_correction
            pxsize = abs(np.nanmedian(w_tmp - np.roll(w_tmp, -1)))
            lsf_conv = np.sqrt(np.clip(2.3 ** 2 - lsf_tmp ** 2, 0.1, None))/pxsize  # as model spectra were already convolved with lsf=2.3 A,
            # we need to degrade our observed std spectra. Also, convert it to pixels
            mask_bad = ~np.isfinite(spec_tmp)
            mask_lsf = ~np.isfinite(lsf_conv)
            lsf_conv_interpolated = fluxcal.interpolate_mask(w_tmp, lsf_conv, mask_lsf, fill_value="extrapolate")

            # # degrade observed std spectra
            spec_tmp_convolved = fluxcal.lsf_convolve_fast(spec_ext_corr, lsf_conv_interpolated)

            # Obtain continuum with 160A median filter and normalize spectra
            best_continuum = ndimage.filters.median_filter(spec_tmp_convolved, int(160/0.5), mode="nearest")
            error_tmp = 1 / error_tmp**0.5
            std_errors.append(error_tmp / best_continuum)
            normalized_spectra.append(spec_tmp_convolved/best_continuum) # normalized std spestra degraded to 2.3A for all
                                                                        # standards in each channel
            best_continuum = ndimage.filters.median_filter(spec_ext_corr, int(160/0.5), mode="nearest")
            normalized_spectra_unconv.append(spec_ext_corr/best_continuum)
            lsf.append(lsf_tmp) # initial std spec LSF for all standards in each channel
            std_spectra.append(spec_ext_corr)
            std_spectra_orig.append(spec_orig_ext_corr)

        normalized_spectra_all_bands.append(normalized_spectra) # normalized std spectra degraded to 2.3A for all
                                                                        # standards and all channels together
        normalized_spectra_unconv_all_bands.append(normalized_spectra_unconv)
        std_errors_all_bands.append(std_errors)
        lsf_all_bands.append(lsf) # initial std spec LSF for all standards and all channel together
        std_spectra_all_bands.append(std_spectra) # corrected for extinction
        std_spectra_orig_all_bands.append(std_spectra_orig) # original std spectra without masking tellurics
        fibers_all_bands.append(fibers)
        gaia_ids_all_bands.append(gaia_ids)
        nns_all_bands.append(nns)

    # the stars left, in the order of the spectra
    stds = [s for s in stds if s[1] in fibers]

    return (
        w,
        nns_all_bands[0],
        gaia_ids_all_bands[0],
        fibers,
        std_spectra_all_bands,
        normalized_spectra_unconv_all_bands,
        normalized_spectra_all_bands,
        std_errors_all_bands,
        lsf_all_bands,
        std_spectra_orig_all_bands,
        zenith_angles,
        stds
    )


def _residual_function(params, y_obs, valid_mask, za, telluric_corrector,
                       waves, lsfs, return_components=False):
    """Compute residuals between observed and model transmission."""

    pwv = params['pwv'].value

    model_r = telluric_corrector.match_to_data(waves[0], lsfs[0], pwv, za)
    model_z = telluric_corrector.match_to_data(waves[1], lsfs[1], pwv, za)

    resid_r = y_obs[0] - model_r
    resid_z = y_obs[1] - model_z

    if return_components:
        return resid_r, resid_z, model_r, model_z

    resid = np.concatenate((resid_r[valid_mask[0]], resid_z[valid_mask[1]]))
    return resid


def _qa_plot_pwv_calculation(fig_out, wave_channels, y_data, model_trans, residuals,
                             obs_ratio, poly_continuum, regions_info,
                             result, zenith_angle, rms, sky_masks=None,
                             save_png=False, std_info=None):
    """Create QA plot for PWV calculation. Pure visualization - all data pre-computed."""

    # Ensure output directory exists and prepare file paths
    output_path = Path(fig_out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    html_path = output_path.with_suffix('.html')
    png_path = output_path.with_suffix('.png')

    # Create figure with two panels
    fig = make_subplots(rows=2, cols=1,
                        shared_xaxes=False,
                        vertical_spacing=0.075,
                        row_heights=[0.5, 0.5],
                        subplot_titles=('PWV fitting', 'Continuum Fitting'))

    # channel_names = ['r', 'z']
    data_color_masked = 'black'
    data_color_full = 'orange'
    model_color = 'red'
    residual_color = 'gray'

    # Upper panel: PWV fitting
    for ich in range(2):
        wave_ch = wave_channels[ich]

        # Plot good pixels only (black)
        y_good = y_data[ich].copy()
        if sky_masks is not None:
            y_good[sky_masks[ich]] = np.nan
        fig.add_trace(go.Scatter(x=wave_ch, y=y_good, mode='lines',
                                 line=dict(color=data_color_masked, width=1),
                                 name='Data' if ich == 0 else None,
                                 showlegend=(ich == 0)), row=1, col=1)

        # Plot masked pixels only (orange), with edge pixels for visual continuity
        if sky_masks is not None:
            # Expand mask by 1 pixel on each edge for visual continuity
            mask_expanded = sky_masks[ich].copy()
            mask_expanded[1:] |= sky_masks[ich][:-1]   # add left neighbor
            mask_expanded[:-1] |= sky_masks[ich][1:]   # add right neighbor
            y_masked = y_data[ich].copy()
            y_masked[~mask_expanded] = np.nan
            fig.add_trace(go.Scatter(x=wave_ch, y=y_masked, mode='lines',
                                     line=dict(color=data_color_full, width=1),
                                     name='Masked (possibly sky lines cotaminated)' if ich == 0 else None,
                                     showlegend=(ich == 0)), row=1, col=1)

        # Plot best-fit model
        fig.add_trace(go.Scatter(x=wave_ch, y=model_trans[ich], mode='lines',
                                 line=dict(color=model_color, width=1.5),
                                 name='Best-fit' if ich == 0 else None,
                                 showlegend=(ich == 0)), row=1, col=1)

        # Plot residuals
        fig.add_trace(go.Scatter(x=wave_ch, y=residuals[ich], mode='lines',
                                 line=dict(color=residual_color, width=1),
                                 name='Resid.' if ich == 0 else None,
                                 showlegend=(ich == 0)), row=1, col=1)

    # Add zero line
    fig.add_hline(y=0, line=dict(color='indigo', width=1, dash='dot'), row=1, col=1)

    # Lower panel: continuum fitting
    for ich in range(2):
        wave_ch = wave_channels[ich]

        # Plot good pixels only (black)
        obs_good = obs_ratio[ich].copy()
        if sky_masks is not None:
            obs_good[sky_masks[ich]] = np.nan
        fig.add_trace(go.Scatter(x=wave_ch, y=obs_good,
                                 mode='lines', showlegend=(ich == 0),
                                 line=dict(color=data_color_masked, width=1),
                                 name='Obs/Stellar model' if ich == 0 else None,
                                 legend='legend2'), row=2, col=1)

        # Plot masked pixels only (orange), with edge pixels for visual continuity
        if sky_masks is not None:
            mask_expanded = sky_masks[ich].copy()
            mask_expanded[1:] |= sky_masks[ich][:-1]   # add left neighbor
            mask_expanded[:-1] |= sky_masks[ich][1:]   # add right neighbor
            obs_masked = obs_ratio[ich].copy()
            obs_masked[~mask_expanded] = np.nan
            fig.add_trace(go.Scatter(x=wave_ch, y=obs_masked,
                                     mode='lines', showlegend=(ich == 0),
                                     line=dict(color=data_color_full, width=1),
                                     name='Masked (possibly sky lines cotaminated)' if ich == 0 else None,
                                     legend='legend2'), row=2, col=1)

        # Plot polynomial continuum fit
        fig.add_trace(go.Scatter(x=wave_ch, y=poly_continuum[ich],
                                 mode='lines', showlegend=(ich == 0),
                                 line=dict(color=model_color, width=2),
                                 name='Continuum fit' if ich == 0 else None,
                                 legend='legend2'), row=2, col=1)

        # Mark continuum regions
        for region_idx, (wmin, wmax) in enumerate(regions_info[ich]):
            fig.add_vrect(x0=wmin, x1=wmax, fillcolor='gray', opacity=0.1,
                          line_width=0, row=2, col=1, name='Poly fit regions', legend='legend2')

    fig.update_xaxes(title_text="Wavelength (Å)", row=2, col=1)
    fig.update_yaxes(title_text="Obs. spec. / (Template * Mpoly)", row=1, col=1)
    fig.update_yaxes(title_text="Obs. spec. / Template", row=2, col=1)
    fig.update_yaxes(range=[-4 * rms, 1 + 4 * rms], row=1, col=1)

    fig.update_layout(
        legend=dict(orientation='h', xanchor='left', yanchor='bottom',
                    x=0.0, y=0.98, bgcolor='rgba(255, 255, 255, 0.9)',
                    font=dict(size=10)),
        legend2=dict(orientation='h', xanchor='left', yanchor='top',
                     x=0.0, y=0.465, bgcolor='rgba(255, 255, 255, 0.9)',
                     font=dict(size=10)),
        plot_bgcolor='rgba(245, 245, 245, 1)',
        paper_bgcolor='white'
    )

    # Add title with fit results
    pwv_val = result.params['pwv'].value
    pwv_err = result.params['pwv'].stderr if result.params['pwv'].stderr is not None else 0.0
    s_idx, s_fiber, s_gaia_id, s_exptime, s_secz, s_zenith_angle = std_info
    title_text = (
        f"#{s_idx} | {s_fiber} | GAIA ID: {s_gaia_id} | T<sub>EXP</sub> = {s_exptime:.1f}s | "
        f"secz = {s_secz:.2f} | Zenith Angle = {zenith_angle:.1f}°<br>"
        f"<span style='color:red;'>PWV = {pwv_val:.3f} ± {pwv_err:.3f} mm</span> | "
        f"N function evaluations: {result.nfev}"
    )

    fig.update_layout(margin=dict(l=60, r=20, t=60, b=60),
                      title=dict(text=title_text,
                                 x=0.5, xanchor='center',
                                 y=0.987, yanchor='top',
                                 font=dict(size=14, weight=600)),
                      width=1200, height=800)

    # Save to HTML
    fig.write_html(str(html_path), include_plotlyjs='cdn')
    log.info(f"PWV QA plot saved to {html_path}")

    if save_png:
        # Save to PNG using kaleido (if available) which is very slow!
        png_path = output_path.with_suffix('.png')
        try:
            fig.write_image(str(png_path), format='png', width=1200, height=800, scale=1)
            log.info(f"PWV QA plot saved to {png_path}")
        except Exception as e:
            log.warning(f"Could not save PNG file: {e}. Only HTML saved.")


def calc_pwv(wave, spec, lsf, stellar_model, telluric_corrector,
             pwv_init=3.0, pwv_bounds=(0.5, 50.0), zenith_angle=0.0,
             continuum_poly_deg=2, sky_mask_width=3, fig_out=None, std_info=None):
    """
    Estimate precipitable water vapor (PWV) by fitting telluric absorption bands.
    Fits standard star spectra in r and z channels using O2 and H2O absorption
    regions to determine optimal PWV value.

    Args:
        wave: Wavelength arrays for [r_channel, z_channel]
        spec: Observed spectra for [r_channel, z_channel]
        lsf: Line spread functions for [r_channel, z_channel]
        stellar_model: Model stellar spectra for [r_channel, z_channel]
        telluric_corrector: TelluricCalculator instance for telluric transmission calculations
        pwv_init: Initial PWV guess in mm (default: 3.0)
        pwv_bounds: PWV fitting bounds in mm (default: (0.5, 50.0))
        zenith_angle: Observation zenith angle in degrees (default: 0.0)
        continuum_poly_deg: Polynomial degree for continuum fitting (default: 2)
        sky_mask_width: Width for sky emission line masking (default: 3)

    Returns:
        tuple: (pwv_value, pwv_error) in mm
    """

    # Use module-level telluric-free regions
    regions_info = [TELLURIC_FREE_REGIONS['r'], TELLURIC_FREE_REGIONS['z']]

    # Set wavelength range for efficiency (only compute transmission where needed)
    wave_min = TELLURIC_FREE_REGIONS['r'][0][0] - 50
    wave_max = TELLURIC_FREE_REGIONS['z'][-1][1] + 50
    telluric_corrector.set_wave_range(wave_min, wave_max)

    # Build wavelength masks for continuum fitting and full regions
    continuum_masks = []
    full_masks = []
    sky_masks_full = []  # sky masks for full fitting regions

    for ich, regions in enumerate(regions_info):
        wave_ch = wave[ich]

        # Full region spanning all continuum windows
        full_mask = (wave_ch >= regions[0][0]) & (wave_ch <= regions[-1][1])

        # Continuum regions only
        cont_mask = np.zeros(len(wave_ch), dtype=bool)
        for wmin, wmax in regions:
            cont_mask |= (wave_ch >= wmin) & (wave_ch <= wmax)

        # Sky emission line mask (True = masked/bad pixel)
        sky_mask = get_sky_mask_uves(wave_ch, width=sky_mask_width)

        # Apply sky mask to continuum mask (exclude sky lines from continuum fitting)
        cont_mask = cont_mask & ~sky_mask

        continuum_masks.append(cont_mask)
        full_masks.append(full_mask)
        sky_masks_full.append(sky_mask[full_mask])  # sky mask for full region only

    # Compute normalized absorption depth for each channel
    y_data, valid_masks, poly_continuum_fits, obs_stellar_ratios = [], [], [], []

    for ich in range(2):
        cont_msk = continuum_masks[ich]
        full_msk = full_masks[ich]

        # Observed / stellar ratio (for continuum fitting and QA plot)
        obs_stellar_ratio = spec[ich][full_msk] / stellar_model[ich][full_msk]
        obs_stellar_ratios.append(obs_stellar_ratio)

        # Fit polynomial to continuum ratio (only in continuum regions)
        ratio_cont = spec[ich][cont_msk] / stellar_model[ich][cont_msk]
        finite_mask = np.isfinite(ratio_cont)
        poly_coef = np.polyfit(wave[ich][cont_msk][finite_mask],
                               ratio_cont[finite_mask],
                               continuum_poly_deg)
        poly_continuum = np.polyval(poly_coef, wave[ich][full_msk])
        poly_continuum_fits.append(poly_continuum)

        # Normalized absorption depth (1.0 = no absorption)
        normalized_depth = obs_stellar_ratio / poly_continuum
        y_data.append(normalized_depth)
        # Valid mask: finite values AND not masked by sky lines
        valid_masks.append(np.isfinite(normalized_depth) & ~sky_masks_full[ich])

    # Setup and run PWV optimization
    params = Parameters()
    params.add('pwv', value=pwv_init, min=pwv_bounds[0], max=pwv_bounds[1])

    wave_channels = [wave[0][full_masks[0]], wave[1][full_masks[1]]]
    lsf_channels = [lsf[0][full_masks[0]], lsf[1][full_masks[1]]]

    result = minimize(_residual_function, params, method='leastsq',
                      args=(y_data, valid_masks, zenith_angle, telluric_corrector,
                            wave_channels, lsf_channels))

    if fig_out is not None:
        # Get best-fit model and residuals
        resid_r, resid_z, model_r, model_z = _residual_function(
            result.params, y_data, valid_masks, zenith_angle,
            telluric_corrector, wave_channels, lsf_channels,
            return_components=True
        )

        # Prepare data for QA plot
        model_trans = [model_r, model_z]
        residuals = [resid_r, resid_z]

        # Calculate RMS for Y-axis scaling
        rms = np.nanstd(np.concatenate(residuals))

        # Call pure visualization function
        _qa_plot_pwv_calculation(
            fig_out, wave_channels, y_data, model_trans, residuals,
            obs_stellar_ratios, poly_continuum_fits, regions_info,
            result, zenith_angle, rms, sky_masks=sky_masks_full,
            save_png=False, std_info=std_info)

    # Reset wavelength range to full model
    telluric_corrector.reset_wave_range()

    pwv_value = result.params['pwv'].value
    pwv_stderr = result.params['pwv'].stderr
    # lmfit returns None for stderr when error estimation fails
    if pwv_stderr is None:
        pwv_stderr = np.nan
    return pwv_value, pwv_stderr


def model_selection(in_rss, GAIA_CACHE_DIR=None, width=3, plot=True):
    """ Selection of the stellar atmosphere model spectra (POLLUX database, AMBRE library)
    The model spectra: -1.5 <= Z <= 0.75; 3 <= logg <= 5; 5500 <0 Teff <= 8000; microturb_vel = 1.0; O/Fe = 0.0
    Read file with models that contains:
    - good res. (0.3A), non-normalized models - will be used to get the sensitivity curves
    - logscale, low-resolution (convolved to 2.3A), normalized models - will be used for model matching
    - model parameters
    Correct observed standard spectrum for the atmospheric extinction
    Fit continuum to observed (corrected for the extinction) standard spectra (in 3 channels separately)
    Normalise observed standard spectra and stitch 3 channels together
    Find the vel. shift relative to template model
    Shift the standard star spectrum in logscale and find the best-fit model using chi-square
    Mask regions with high chi-square values and find the best-fit model using chi-square
    Find the conversion coefficient between model units and Gaia units:
        Read the best-fit model with good resolution, non-normalised
        Convolve with Gaia LSF
        Calculate median fot stdflux/model_convolved_to_gaia - we will use this coefficient
    QA plots
    Calculate the sensitivity curves

    :param in_rss:
    :param GAIA_CACHE_DIR:
    :param width:
    :return:
    """
    # TODO: think about uniting this code and the fluxcal code that iterates over cameras?
    # TODO: find a place under the calib directory structure for the stellar models
    # TODO: telluric list should go in lvmcore
    # models_dir = '/Users/amejia/Downloads/stellar_models/'
    models_dir = os.path.join(get_masters_dir(), "stellar_models")
    telluric_file = os.path.join(os.getenv("LVMCORE_DIR"), 'etc', 'telluric_lines.txt')  # wavelength regions with Telluric
    # absorptions based on KPNO data (unknown source) with a 1% transmission threshold this file is used as a mask for
    # the fit of standard stars - from Alfredo.
    # https://github.com/desihub/desispec/blob/main/py/desispec/data/arc_lines/telluric_lines.txt
    telluric_tab = Table.read(telluric_file, format='ascii.fixed_width_two_line')

    with fits.open(name=models_dir + '/lvm-models_AMBRE_for_LVM_3000_11000-all.fits') as model:
        model_good = model['FLUX'].data
        model_wave = model['WAVE'].data
        model_norm = model['FLUX_NORM'].data
        # model_norm_wave = model['WAVE_LOG'].data
        model_info = pd.DataFrame(model['MODEL_INFO'].data)
    model_names = model_info['Model_name'].to_list()
    n_models = len(model_names)
    log.info(f'Number of models: {n_models}')

    # Initialize TelluricCalculator to handle atmospheric transmission calculations
    skymodel_path = os.path.join(models_dir, 'lvm-model_transmission_Palace_SkyModel_step0.2-all.fits')
    telluric_corrector = fluxcal.TelluricCalculator(skymodel_path)

    GAIA_CACHE_DIR = "./" if GAIA_CACHE_DIR is None else GAIA_CACHE_DIR
    log.info(f"Using Gaia CACHE DIR '{GAIA_CACHE_DIR}'")

    min_standards = _min_standards(in_rss)

    # Prepare the spectra
    (w, nns, gaia_ids, fibers, std_spectra_all_bands, normalized_spectra_unconv_all_bands,
     normalized_spectra_all_bands, std_errors_all_bands, lsf_all_bands,
     std_spectra_orig_all_bands, zenith_angles, std_info) = prepare_spec(in_rss, width=width)
    # only the stars that were kept, so that std_info[i] is the star of nns[i]
    std_info = [star for star in std_info if star[0] in nns]

    # download or load from cache Gaia stellar parameters
    stellar_params = fluxcal.get_stellar_params(source_ids=gaia_ids)
    # load Gaia BP-RP spectrum from cache, or download from webapp; if Gaia does not answer,
    # write empty MOD tables and say so in the headers (apply_fluxcal stops if MOD is then needed)
    try:
        wave_xp, spectra_xp = fluxcal.get_xp_spectra_from_ids(source_ids=gaia_ids, cache_dir=GAIA_CACHE_DIR)
    except fluxcal.GaiaUnavailable as e:
        log.warning(f"model (MOD) sensitivity not measured: {e}")
        for path in in_rss:
            rss = RSS.from_file(path)
            label = rss._header['CCD']
            colnames = [f"{std_fib[:-3]}SEN" for std_fib in rss._header["STD*FIB"]] or [f"STD{i}SEN" for i in range(1, 16)]
            res_mod = Table(np.full(rss._wave.size, np.nan, dtype=list(zip(colnames, ["f8"] * len(colnames)))))
            rss.setHdrValue("GAIA_MOD", _gaia_status(e), "Gaia data for MOD: ok or unavailable")
            rss.setHdrValue("GAIAPAR", stellar_params.attrs.get("source", "table"), "source of the standards' Gaia parameters")
            rss.setHdrValue(f"MODSENM{label}", -999.9, f"Mean model sensitivity in {label.lower()}")
            rss.setHdrValue(f"MODSENR{label}", -999.9, f"Mean model sensitivity rms in {label.lower()}")
            rss.set_fluxcal(fluxcal=res_mod, source='mod')
            rss.writeFitsData(path)
        return

    # Stitch wavelength arrays in brz together
    wave_b = np.round(w[0],1)
    wave_r = np.round(w[1],1)
    wave_z = np.round(w[2], 1)
    mask_b_norm = (wave_b < min(wave_r))
    mask_r_norm = (wave_r <= 7540)
    mask_z_norm = (wave_z > 7540)
    std_wave_all = np.concatenate((wave_b[mask_b_norm], wave_r[mask_r_norm], wave_z[mask_z_norm]))

    # mask only tellurics - used for calculation of conversion from model to Gaia units
    mask_tellurics = np.zeros_like(std_wave_all, dtype=bool)
    for i in range(len(telluric_tab)):
        mask_tellurics = mask_tellurics | ((std_wave_all > telluric_tab['Start'][i] - 10) & (
                    std_wave_all < telluric_tab['End'][i] + 10))

    # table with masks for tellurics, overlaps between channels, and bluest part og the spectra - used for model matching
    br_overlap_start = 5775
    br_overlap_end = 5825
    rz_overlap_start = 7520 #7520
    rz_overlap_end = 7580 #7570
    mask_line_start = 8620
    mask_line_end = 8690
    mask_for_fit = telluric_tab
    mask_for_fit['Start'] = mask_for_fit['Start'] - 10
    mask_for_fit['End'] = mask_for_fit['End'] + 10
    mask_for_fit.add_row([3500,3800]) #mask the bluest part of the spectra
    mask_for_fit.add_row([br_overlap_start, br_overlap_end])
    mask_for_fit.add_row([rz_overlap_start, rz_overlap_end])
    mask_for_fit.add_row([mask_line_start, mask_line_end])

    model_to_gaia_median = []
    best_fit_models = []
    gaia_flux_interpolated = []
    pwv_values, pwv_errors = [], []
    chi2_values = []
    stack_stellar_model, stack_telluric_trans = [], []

    # Loop over standard stars, stitch normalized spectra in brz together
    for i, nn in enumerate(nns):
        std_norm_unconv = np.concatenate((normalized_spectra_unconv_all_bands[0][i][mask_b_norm],
                                          normalized_spectra_unconv_all_bands[1][i][mask_r_norm],
                                          normalized_spectra_unconv_all_bands[2][i][mask_z_norm]))
        std_normalized_all_convolved = np.concatenate((normalized_spectra_all_bands[0][i][mask_b_norm],
                                             normalized_spectra_all_bands[1][i][mask_r_norm],
                                             normalized_spectra_all_bands[2][i][mask_z_norm]))
        std_errors_normalized_all = np.concatenate((std_errors_all_bands[0][i][mask_b_norm],
                                                    std_errors_all_bands[1][i][mask_r_norm],
                                                    std_errors_all_bands[2][i][mask_z_norm]))
        # lsf_all (initial std lsf) - will be used to convolve good res models for sens curve calculation
        lsf_all = np.concatenate((lsf_all_bands[0][i][mask_b_norm],
                                             lsf_all_bands[1][i][mask_r_norm],
                                             lsf_all_bands[2][i][mask_z_norm]))
        log_std_wave_all, flux_std_unconv_logscale = linear_to_logscale(std_wave_all, std_norm_unconv)
        log_std_wave_all, flux_std_logscale = linear_to_logscale(std_wave_all, std_normalized_all_convolved)
        log_std_wave_all, log_std_errors_normalized_all = linear_to_logscale(std_wave_all, std_errors_normalized_all)

        # mask tellurics, channels overlaps, and bluest part of the spectra in log scale
        mask_good = np.zeros_like(log_std_wave_all, dtype=bool)
        for wave_masks in range(len(mask_for_fit)):
            mask_good = mask_good | ((log_std_wave_all > np.log(mask_for_fit['Start'][wave_masks]))
                                     & (log_std_wave_all < np.log(mask_for_fit['End'][wave_masks])))
        mask_good = ~mask_good & np.isfinite(flux_std_logscale) #~mask_tellurics_log & ~mask_wave

        # canonical f-type model: Teff=6500, logg=4, Fe/H=-1.5 or something like that
        # Check the possible velocity offsets IN LOGSCALE
        # Now we use the model template with Teff=6250, logg=3.5, Fe/H=-0.5
        template_index =  model_info.index[(model_info['Teff'] == 6250) & (model_info['logg']==3.5) & (model_info['Z']==0.5)][0]
        template = model_norm[template_index]
        log_model_wave_all = log_std_wave_all
        flux_model_logscale = template

        log_shift_full = fluxcal.derive_vecshift(flux_std_logscale[mask_good], flux_model_logscale[mask_good],
                                            max_ampl=3)*np.median(log_std_wave_all - np.roll(log_std_wave_all, 1))
        vel_shift_full = log_shift_full * 299792.458
        flux_std_logscale_shifted = np.interp((log_std_wave_all - log_shift_full), log_std_wave_all, flux_std_logscale)

        best_id, chi2_bestfit, chi2_wave_bestfit_0 = chi2_model_matching(flux_std_logscale_shifted,
                                                                            log_std_errors_normalized_all,
                                                                            model_norm, mask_good)
        log.info(f'Initial chi2={chi2_bestfit:.2f}, initial model {best_id}')
        mask_chi2 = ~np.zeros_like(chi2_wave_bestfit_0, dtype=bool)

        chi2_threshold = 20
        peak_width = 10
        peaks, properties = find_peaks(chi2_wave_bestfit_0, height=chi2_threshold, width=[1, peak_width])
        for peak in peaks:
            width = int(properties["widths"][np.where(peaks == peak)][0])  # Use detected width
            start = max(0, peak - width)
            end = min(len(chi2_wave_bestfit_0), peak + width)
            mask_chi2[start:end] = False

        combined_mask = np.zeros_like(mask_good, dtype=bool)
        combined_mask[mask_good] = mask_chi2
        mask_upd = mask_good & combined_mask

        best_id, chi2_bestfit, chi2_wave_bestfit = chi2_model_matching(flux_std_logscale_shifted,
                                                                         log_std_errors_normalized_all,
                                                                         model_norm, mask_upd)

        npix_masked = len(chi2_wave_bestfit_0) - len(chi2_wave_bestfit)
        log.info(f'Masked {npix_masked} pixels')
        log.info(f'After additional masking {chi2_bestfit:.2f}')
        # per pixel fitted (chi2_bestfit is divided by the number of all pixels)
        npix_fitted = np.isfinite(chi2_wave_bestfit).sum()
        chi2_values.append(np.nansum(chi2_wave_bestfit) / npix_fitted if npix_fitted else np.nan)

        log.info(f"GAIA id:{gaia_ids[i]}. Best model is: {best_id}, {model_names[best_id]}")
        best_fit_models.append(model_names[best_id])

        # Conversion coefficient model to gaia units
        model_flux = model_good[best_id]

        #######################################################################
        # Rebin and convolve bestfit stellar model for all below calculations
        #######################################################################

        # LSF in pixels for brz channels
        lsf_pixels = [
            lsf_all_bands[q][i] / np.diff( fluxcal.edges_from_centers(w[q]) ) for q in range(3)
        ]

        # Account for the velocity shift determined above
        model_wave_ref = model_wave / (1.0 - vel_shift_full / 299792.45)

        stellar_model = [
            fluxcal.rebin_and_convolve(w[q], model_wave_ref, model_flux, lsf_pixels[q]) for q in [0, 1, 2]
        ]
        stack_stellar_model.append(stellar_model)

        #######################################################################
        # PWV calculation
        #######################################################################

        # Path to QA Plotly plot for PWV calculation (without extension)
        fig_out_pwv = in_rss[0].replace('lvm-hobject-b', 'qa/pwv_calc/lvm-hobject').replace('.fits', f"_pwv_std{i}")

        # Prepare data for r and z channels, which will be used to estimate PWV
        spec_rz = [
            std_spectra_orig_all_bands[1][i],
            std_spectra_orig_all_bands[2][i]
        ]

        try:
            t_start = time.time()
            # use only r and z channels
            pwv, pwv_err = calc_pwv(w[1:], spec_rz, lsf_pixels[1:], stellar_model[1:],
                                    telluric_corrector,
                                    zenith_angle=zenith_angles[i], fig_out=fig_out_pwv,
                                    std_info=std_info[i])
            log.info(f"Estimated for star # {i} GAIA ID {gaia_ids[i]} PWV = {pwv:.2f} +/- {pwv_err:.2f} mm ({time.time() - t_start:.2f} sec)")

            # Calculate telluric transmission for all channels
            telluric_trans = [
                telluric_corrector.match_to_data(w[k], lsf_pixels[k], pwv, zenith_angles[i]) for k in range(3)
            ]

        except Exception as e:
            warnings.warn(f"Failed to calculate PWV for star # {i} GAIA ID {gaia_ids[i]}: {e}")
            pwv = np.nan
            pwv_err = np.nan
            telluric_trans = [ np.ones_like(w[k]) for k in range(3) ] # dummy unity values

        pwv_values.append(pwv)
        pwv_errors.append(pwv_err)
        stack_telluric_trans.append(telluric_trans)


        #######################################################################
        # Preparation for QA plots
        #######################################################################

        # resample model to the same step
        model_flux_resampled = np.interp(std_wave_all, model_wave, model_flux)
        good_model_to_std_lsf = np.sqrt(lsf_all ** 2 - 0.3 ** 2) # to degrade good resolution model to std lsf for plots
        # if wave vector provided, it converts LSF from wavelengths to pixels
        model_convolved_spec_lsf = fluxcal.lsf_convolve_fast(model_flux_resampled, good_model_to_std_lsf, std_wave_all)
        best_continuum = ndimage.filters.median_filter(model_convolved_spec_lsf, int(160/0.5), mode="nearest")
        model_norm_convolved_spec_lsf = model_convolved_spec_lsf / best_continuum
        log_std_wave_all_tmp, log_model_norm_convolved_spec_lsf = linear_to_logscale(std_wave_all, model_norm_convolved_spec_lsf)
        # model_shifted_norm_convolved_spec_lsf = logscale_to_linear(std_wave_all, log_std_wave_all_tmp,
        #                                                            log_model_norm_convolved_spec_lsf, log_shift_full)

        # Gaia LSF
        gaia_lsf_path = os.getenv("LVMCORE_DIR") + "/etc/Gaia_BPRP_resolution.txt"
        gaia_lsf_table_tmp = Table.read(gaia_lsf_path, format='ascii',
                                        names=['wavelength', 'resolution'])
        # gaia_lsf_table_tmp['wavelength'][len(gaia_lsf_table_tmp['wavelength']) - 1] = gaia_lsf_table_tmp['wavelength'][
        #                                                                                   len(
        #                                                                                       gaia_lsf_table_tmp[
        #                                                                                           'wavelength']) - 1] * 10
        gaia_lsf_table_tmp['linewidth'] = gaia_lsf_table_tmp['wavelength'] / gaia_lsf_table_tmp['resolution']
        # gaia_lsf_table_bp = gaia_lsf_table_tmp[0:10]
        # gaia_lsf_table_rp = gaia_lsf_table_tmp[10:17]
        # wave_bprp_mean = (max(gaia_lsf_table_bp['wavelength']) + min(gaia_lsf_table_rp['wavelength'])) / 2
        # mask_wl_bp = (std_wave_all < wave_bprp_mean)
        # mask_wl_rp = (std_wave_all >= wave_bprp_mean)
        # gaia_lsf_bp = np.interp(std_wave_all[mask_wl_bp], gaia_lsf_table_bp['wavelength'], gaia_lsf_table_bp['linewidth'])
        # gaia_lsf_rp = np.interp(std_wave_all[mask_wl_rp], gaia_lsf_table_rp['wavelength'], gaia_lsf_table_rp['linewidth'])
        # gaia_lsf = np.concatenate((gaia_lsf_bp, gaia_lsf_rp))

        # fit the continuum to Gaia spec
        gw = wave_xp.copy()
        gf = spectra_xp.copy()[i]
        stdflux = np.interp(std_wave_all, gw, gf)  # interpolate to our wavelength grid
        gaia_flux_interpolated.append(stdflux)

        # Keep Eugenia's implementation for a reference after a minor bug fix
        # (missing GAIA LSF conversion to pixels).
        # gaia_lsf_pix = gaia_lsf / np.diff(fluxcal.edges_from_centers(std_wave_all))
        # model_convolved_to_gaia = fluxcal.lsf_convolve(model_flux_resampled, gaia_lsf/0.5_pix, gw)
        # model_to_gaia = stdflux / model_convolved_to_gaia
        # model_to_gaia_median.append(np.median(model_to_gaia))


        # In the block below, we rebin the stellar template spectrum to the GAIA
        # wavelength grid, then convolve it with the GAIA LSF.

        # Rebin the model spectrum to the GAIA wavelength grid.
        # The GAIA grid (gw) extends beyond the model range, the extended parts are filled with np.nan.
        model_flux_gaia_rebinned = fluxcal.fluxconserve_rebin(gw, model_wave, model_flux)

        # Replace nan by 0.0 to make possible convolution
        # TODO: must be fixed when stellar templates grid will be extended
        model_flux_gaia_rebinned[~np.isfinite(model_flux_gaia_rebinned)] = 0.0

        # Interpolate GAIA LSF to the extended grid
        gaia_lsf_gw_ang = np.interp(gw, gaia_lsf_table_tmp['wavelength'], gaia_lsf_table_tmp['linewidth'])

        # Convert GAIA LSF in Angstroms to pixels of GAIA spectrum
        gaia_lsf_gw_pix = gaia_lsf_gw_ang / np.diff( fluxcal.edges_from_centers(gw) )
        model_flux_gaia_convolved = fluxcal.lsf_convolve_fast(model_flux_gaia_rebinned, gaia_lsf_gw_pix)

        model2gaia_factor = np.median(gf / model_flux_gaia_convolved)
        model_to_gaia_median.append(model2gaia_factor)


        # prepare dictionaries to plot QA plots for model matching
        fig_path = in_rss[0]
        fiber_params = {'i': i, 'fiber_id': fibers[i]}
        gaia_params = {
            'gaia_id': gaia_ids[i],
            'gaia_Teff': stellar_params.loc[gaia_ids[i], 'teff_gspspec'],
            'gaia_logg': stellar_params.loc[gaia_ids[i], 'logg_gspspec'],
            'gaia_z': stellar_params.loc[gaia_ids[i], 'mh_gspspec']
        }
        model_params = {
            'model_name': model_names[best_id],
            'model_Teff': model_info['Teff'][best_id],
            'model_logg': model_info['logg'][best_id],
            'model_z': model_info['Z'][best_id]
        }
        matching_params = {
            'vel_shift': vel_shift_full,
            'log_vel_shift': log_shift_full,
            'npix_masked': npix_masked,
            'peaks': peaks,
            'properties': properties,
            'chi2_threshold': chi2_threshold,
            'chi2_bestfit': chi2_bestfit,
            'chi2_wave_bestfit': chi2_wave_bestfit,
            'chi2_wave_bestfit_0': chi2_wave_bestfit_0,
            'model_flux_gaia_convolved': model_flux_gaia_convolved,
            'model2gaia_factor': model2gaia_factor
        }
        mask_dict = {
            'mask_for_fit': mask_for_fit,
            'mask_good': mask_good,
            'mask_chi2': mask_chi2
        }
        wave_arrays = {
            'std_wave_all': std_wave_all,
            'log_std_wave_all': log_std_wave_all,
            'log_model_wave_shifted': log_model_wave_all + log_shift_full,
            'gaia_wave': gw
        }

        if plot:
            qa_model_matching(fig_path,
                              fiber_params = fiber_params,
                              gaia_params=gaia_params,
                              model_params=model_params,
                              matching_params=matching_params,
                              wave_arrays=wave_arrays,
                              stdflux=stdflux,
                              flux_std_unconv_logscale=flux_std_unconv_logscale,
                              log_std_errors_normalized_all=log_std_errors_normalized_all,
                              model_flux_resampled=model_flux_resampled,
                              log_model_norm_convolved_spec_lsf = log_model_norm_convolved_spec_lsf,
                              model_flux_gaia_convolved=model_flux_gaia_convolved,
                              mask_dict=mask_dict)

    # calculating sensitivity curves by channels
    for n_chan, chan in enumerate('brz'):
        # load input RSS
        log.info(f"loading input RSS file '{os.path.basename(in_rss[n_chan])}'")
        rss = RSS.from_file(in_rss[n_chan])
        rss.setHdrValue("GAIA_MOD", "ok", "Gaia data for MOD: ok or unavailable")
        rss.setHdrValue("GAIAPAR", stellar_params.attrs.get("source", "table"), "source of the standards' Gaia parameters")

        # define dummy sensitivity array in (ergs/s/cm^2/A) / (e-/s/A) for standard star fibers
        colnames = [f"{std_fib[:-3]}SEN" for std_fib in rss._header["STD*FIB"]]
        if len(colnames) == 0:
            NSTD = 15
            colnames = [f"STD{i}SEN" for i in range(1, NSTD + 1)]
        res_mod = Table(np.full(w[n_chan].size, np.nan, dtype=list(zip(colnames, ["f8"] * len(colnames)))))
        # mean_mod, rms_mod = np.full(w.size, np.nan), np.full(w.size, np.nan)
        if plot:
            plt.subplot
            fig1 = plt.figure(1)
            frame1 = fig1.add_axes((0.1, 0.3, 0.8, 0.6))
            frame1.set_xticklabels([])

        for i, nn in enumerate(nns):
            if np.isnan(model_to_gaia_median[i]):
                continue

            # Telluric absorption correction on unmasked spectrum
            std_telluric_corrected = std_spectra_orig_all_bands[n_chan][i] / stack_telluric_trans[i][n_chan]

            # Mask bad pixels and sky emission lines AFTER telluric correction
            mask_bad = ~np.isfinite(std_telluric_corrected)
            mask_skylines = get_sky_mask_uves(w[n_chan], width=3)
            std_masked = fluxcal.interpolate_mask(
                w[n_chan], std_telluric_corrected, mask_bad | mask_skylines, fill_value="extrapolate"
            )

            # Calculate sensitivity curve using masked spectrum
            sens_tmp = stack_stellar_model[i][n_chan] * model_to_gaia_median[i] / std_masked

            # Filter and interpolate sensitivity curve
            wgood, sgood = fluxcal.filter_channel(w[n_chan], sens_tmp, 3, method='savgol')
            s = interpolate.make_smoothing_spline(wgood, sgood, lam=1e4)
            sens0 = s(w[n_chan]).astype(np.float32)

            # Calculate flux normalization using telluric-corrected masked spectrum
            lvmflux = fluxcal.spec_to_LVM_flux(chan, w[n_chan], std_masked * sens0)
            gaia_flux = fluxcal.spec_to_LVM_flux(chan, std_wave_all, gaia_flux_interpolated[i])
            sens_coef = gaia_flux / lvmflux
            #print(f'lvmflux={lvmflux}, gaia_flux={gaia_flux}, converted to gaia flux = {lvmflux*sens_coef}')

            res_mod[f"STD{nn}SEN"] = sens0 * sens_coef
            sens = sens0 * sens_coef

            # fig_path = in_rss[n_chan]
            if plot:
                plt.plot(wgood, sgood * sens_coef, ".k", markersize=2, zorder=-999)
                plt.plot(w[n_chan], sens, linewidth=1, zorder=-999, label = fibers[i])
                plt.legend()

            # add PWV values and errors into header
            s_idx, s_fiber, s_gaia_id, *_ = std_info[i]
            pwv_val = -999.9 if np.isnan(pwv_values[i]) else pwv_values[i]
            pwv_err_val = -999.9 if np.isnan(pwv_errors[i]) else pwv_errors[i]
            rss.setHdrValue(f"S{s_idx}_PWV", pwv_val, f"PWV value for GAIA {s_gaia_id} {s_fiber}")
            rss.setHdrValue(f"S{s_idx}_PWVE", pwv_err_val, "PWV error")

            chi2 = chi2_values[i]
            rss.setHdrValue(f"S{nn}_CHI2", round(float(chi2), 3) if np.isfinite(chi2) else -999.9,
                            f"chi2 per pixel of the model fit of STD{nn}")

        # Add PWV averaged values into header
        pwv_mean = np.nanmean(np.asarray(pwv_values))
        pwv_median = np.nanmedian(np.asarray(pwv_values))
        pwv_std = np.nanstd(np.asarray(pwv_values))
        pwv_mean_err = np.nanmean(np.asarray(pwv_errors))
        pwv_median_err = np.nanmedian(np.asarray(pwv_errors))

        # Use -999.9 placeholder for NaN values to maintain FITS header consistency
        # Default PWV fallback is handled in apply_fluxcal() when PWV_MED is invalid
        if np.isnan(pwv_mean):
            warnings.warn("All PWV calculations failed, PWV values set to -999.9")
            rss.add_header_comment("PWV calculation failed for all stars")
            rss._header.add_history("PWV calculation failed - values set to -999.9")
        pwv_mean = -999.9 if np.isnan(pwv_mean) else pwv_mean
        pwv_median = -999.9 if np.isnan(pwv_median) else pwv_median
        pwv_std = -999.9 if np.isnan(pwv_std) else pwv_std
        pwv_mean_err = -999.9 if np.isnan(pwv_mean_err) else pwv_mean_err
        pwv_median_err = -999.9 if np.isnan(pwv_median_err) else pwv_median_err

        rss.setHdrValue("MODMIN", min_standards, "fewest standard stars for MOD")
        rss.setHdrValue("PWV_MEAN", pwv_mean, "Mean PWV value (-999.9 if failed)")
        rss.setHdrValue("PWV_MED", pwv_median, "Median PWV value (-999.9 if failed)")
        rss.setHdrValue("PWV_STD", pwv_std, "Std dev of PWV (-999.9 if failed)")
        rss.setHdrValue("PWVE_MNE", pwv_mean_err, "Mean of PWV errors (-999.9 if failed)")
        rss.setHdrValue("PWVE_MED", pwv_median_err, "Median of PWV errors (-999.9 if failed)")

        res_mod_pd = res_mod.to_pandas().values
        rms_mod = biweight_scale(res_mod_pd, axis=1, ignore_nan=True)
        mean_mod = biweight_location(res_mod_pd, axis=1, ignore_nan=True)

        label = rss._header['CCD']
        mean_mod_band = np.nanmean(mean_mod[1000:3000])
        rms_mod_band = np.nanmean(rms_mod[1000:3000])
        mean_mod_band = -999.9 if np.isnan(mean_mod_band) else mean_mod_band
        rms_mod_band = -999.9 if np.isnan(rms_mod_band) else rms_mod_band
        rss.setHdrValue(f"MODSENM{label}", mean_mod_band, f"Mean model sensitivity in {chan}")
        rss.setHdrValue(f"MODSENR{label}", rms_mod_band, f"Mean model sensitivity rms in {chan}")
        log.info(f"Mean model sensitivity in {chan} : {mean_mod_band}")

        if plot:
            plt.ylabel(r"sensitivity [$\mathrm{(ergs/s/cm^2/\AA) / (e-/s/\AA)}$]")
            plt.xlabel(r"wavelength [\AA]")
            plt.ylim(1e-14, 0.1e-11)
            plt.semilogy()
            fig1.add_axes((0.1, 0.1, 0.8, 0.2))
            plt.plot([w[n_chan][0], w[n_chan][-1]], [0.05, 0.05], color="k", linewidth=1, linestyle="dotted")
            plt.plot([w[n_chan][0], w[n_chan][-1]], [-0.05, -0.05], color="k", linewidth=1, linestyle="dotted")
            plt.plot([w[n_chan][0], w[n_chan][-1]], [0.1, 0.1], color="k", linewidth=1, linestyle="dashed")
            plt.plot([w[n_chan][0], w[n_chan][-1]], [-0.1, -0.1], color="k", linewidth=1, linestyle="dashed")
            plt.plot(w[n_chan], rms_mod / mean_mod)
            plt.plot(w[n_chan], -rms_mod / mean_mod)
            plt.ylim(-0.2, 0.2)
            plt.ylabel("relative residuals")
            plt.xlabel(r"wavelength [\AA]")
            save_fig(plt.gcf(), product_path=in_rss[n_chan], to_display=False, figure_path="qa", label="fluxcal_mod")

        # update sensitivity extension
        log.info(f'appending FLUXCAL_MOD table to {in_rss[n_chan]}')
        rss.set_fluxcal(fluxcal=res_mod, source='mod')
        rss.writeFitsData(in_rss[n_chan])

    return

def chi2_model_matching(std_spectra, std_errors, model_norm, mask):
    """
    Find best-fit model with chi-square
    :param std_spectra:
    :param std_errors:
    :param model_norm:
    :param mask:
    :return:
    best_id:
        id of the best fit model
    chi2_bestfit:
        reduced chi square
    chi2_wave_bestfit:
        chi2 values by wavelength
    """
    chi2 = [np.nansum((std_spectra[mask] - model_norm[model_ind][mask]) ** 2 / (std_errors[mask] ** 2
                                                            + (0.05 * model_norm[model_ind][mask]) ** 2)) /
                                                            len(std_spectra) for model_ind in range(len(model_norm))]
    best_id = np.argmin(chi2)
    chi2_bestfit = np.nansum((std_spectra[mask] - model_norm[best_id][mask]) ** 2 / (std_errors[mask] ** 2 + (0.05 *
                                                            model_norm[best_id][mask]) ** 2)) / len(std_spectra)
    chi2_wave_bestfit = (std_spectra[mask] - model_norm[best_id][mask]) ** 2 / (std_errors[mask] ** 2 + (0.05 *
                                                            model_norm[best_id][mask]) ** 2)
    return best_id, chi2_bestfit, chi2_wave_bestfit

def qa_model_matching(fig_path, fiber_params=None, gaia_params=None, model_params=None, matching_params=None,
                      wave_arrays=None, stdflux=None, flux_std_unconv_logscale=None,
                      log_std_errors_normalized_all=None, model_flux_resampled=None,
                      log_model_norm_convolved_spec_lsf=None, model_flux_gaia_convolved=None, mask_dict=None):

    plt.figure(figsize=(14, 27))

    plt.subplot(611)
    plt.title(label=f'Gaia ID: {gaia_params["gaia_id"]}. Model: {model_params["model_name"]}', fontsize=14)
    plt.plot(wave_arrays['log_std_wave_all'], flux_std_unconv_logscale, label=f'Observed standard spectrum from fiber '
                                                               f'{fiber_params["fiber_id"]}, continuum normalized', linewidth=1)
    sigma1 = flux_std_unconv_logscale + log_std_errors_normalized_all  # flux_std_logscale
    sigma2 = flux_std_unconv_logscale - log_std_errors_normalized_all
    # plt.plot(log_std_wave_all, sigma2, '--', color='grey', lw=0.1)
    # plt.plot(log_std_wave_all, sigma1, '--', color='grey', lw=0.1)
    # plt.fill_between(log_std_wave_all, sigma1, sigma2, alpha=0.2, color='blue')

    plt.plot(wave_arrays['log_model_wave_shifted'], log_model_norm_convolved_spec_lsf,
             label='Best-fit model spectrum, continuum normalized and convolved with std LSF', alpha=0.7, linewidth=1)  # shifted
    sigma1_model = log_model_norm_convolved_spec_lsf + (0.05 * log_model_norm_convolved_spec_lsf)
    sigma2_model = log_model_norm_convolved_spec_lsf - (0.05 * log_model_norm_convolved_spec_lsf)

    for n_mask, mask_box in enumerate(mask_dict["mask_for_fit"]):
        if n_mask == 0:
            plt.axvspan(np.log(mask_box[0]), np.log(mask_box[1]), alpha=0.2, color='grey',
                        label='Mask used for model matching')
        else:
            plt.axvspan(np.log(mask_box[0]), np.log(mask_box[1]), alpha=0.2, color='grey')

    xlim = [8.18, 9.2]
    # xlim = [3600,9800] model_params[2]
    ylim = [0.0, 1.6]

    # for n_mask, mask_box in enumerate(mask_chi2):
    #     if n_mask == 0:
    #         plt.axvspan(np.log(mask_box[0]), np.log(mask_box[1]), alpha=0.2, color='red',
    #                     label='Chi square mask')
    #     else:
    #         plt.axvspan(np.log(mask_box[0]), np.log(mask_box[1]), alpha=0.2, color='red')

    for n_peak, peak in enumerate(matching_params["peaks"]):
        if n_peak == 0:
            width = int(matching_params["properties"]["widths"][np.where(matching_params["peaks"] == peak)][0])  # Use detected width
            start = max(0, peak - width)
            end = min(len(matching_params["chi2_wave_bestfit_0"]) - 1, peak + width)
            plt.axvspan(wave_arrays['log_std_wave_all'][mask_dict['mask_good']][start],
                        wave_arrays['log_std_wave_all'][mask_dict['mask_good']][end],
                        ymin=ylim[0], ymax=ylim[1], alpha=0.2, color='red', label='Chi square mask')
        else:
            width = int(matching_params["properties"]["widths"][np.where(matching_params["peaks"] == peak)][0])  # Use detected width
            start = max(0, peak - width)
            end = min(len(matching_params["chi2_wave_bestfit_0"]) - 1, peak + width)
            plt.axvspan(wave_arrays['log_std_wave_all'][mask_dict['mask_good']][start],
                        wave_arrays['log_std_wave_all'][mask_dict['mask_good']][end],
                        ymin=ylim[0], ymax=ylim[1], alpha=0.2, color='red')

    plt.text((xlim[1] - xlim[0]) * 0.05 + xlim[0], (ylim[1] - ylim[0]) * 0.9 + ylim[0], f'Best-fit model: '
                                                                                        f'Teff = {model_params["model_Teff"]}, '
                                                                                        f'log(g) = {model_params["model_logg"]}, '
                                                                                        f'[Fe/H] = {model_params["model_z"]},'
                                                                                        f'Vel. correction = '
                                                                                        f'{matching_params["vel_shift"]:.2f} km/s',
             size=14)
    plt.text((xlim[1] - xlim[0]) * 0.15 + xlim[0], (ylim[1] - ylim[0]) * 0.82 + ylim[0],
             f'Reduced chi2 = {matching_params["chi2_bestfit"]:.4f}', size=14)
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.xlabel(r"wavelength [\AA]", size=14)
    plt.ylabel("Normalized Flux", size=14)
    show_wl = np.arange(3500, 10000, 500)
    plt.xticks(np.log(show_wl), labels=show_wl.astype(str), size=14)
    plt.yticks(fontsize=14)
    plt.legend(loc="lower right", fontsize=14)

    plt.subplot(612)
    plt.plot(wave_arrays['log_std_wave_all'][mask_dict['mask_good']][mask_dict['mask_chi2']] +
             matching_params["log_vel_shift"], matching_params["chi2_wave_bestfit"],
             label=f'chi2, threshold for masking chi2 = {matching_params["chi2_threshold"]}; '
                   f'{matching_params["npix_masked"]} pixels were masked', linewidth=1)
    for n_mask, mask_box in enumerate(mask_dict['mask_for_fit']):
        if n_mask == 0:
            plt.axvspan(np.log(mask_box[0]), np.log(mask_box[1]), alpha=0.2, color='grey')
        else:
            plt.axvspan(np.log(mask_box[0]), np.log(mask_box[1]), alpha=0.2, color='grey')
            # mask_chi2[start:end] = True

            # plt.fill_between(log_std_wave_all[mask_good]+log_shift_full, -1,
            #                  1.1*np.max(chi2_wave_bestfit), where=(chi2_wave_bestfit_0 >= chi2_threshold), color='gray', alpha=0.2)

    ylim = [-1, 1.1 * np.max(matching_params["chi2_wave_bestfit"])]

    for peak in matching_params["peaks"]:
        width = int(matching_params["properties"]["widths"][np.where(matching_params["peaks"] == peak)][0])  # Use detected width
        start = max(0, peak - width)
        end = min(len(matching_params["chi2_wave_bestfit_0"]) - 1, peak + width)
        plt.axvspan(wave_arrays['log_std_wave_all'][mask_dict['mask_good']][start],
                    wave_arrays['log_std_wave_all'][mask_dict['mask_good']][end],
                    ymin=ylim[0], ymax=ylim[1], alpha=0.2, color='red')

    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.xlabel(r"wavelength [\AA]", size=14)
    plt.ylabel("Chi2", size=14)
    show_wl = np.arange(3500, 10000, 500)
    plt.xticks(np.log(show_wl), labels=show_wl.astype(str), size=14)
    plt.yticks(fontsize=14)
    plt.legend(fontsize=14)

    plt.subplot(613)
    plt.plot(wave_arrays['log_std_wave_all'], flux_std_unconv_logscale, linewidth=1)
    plt.plot(wave_arrays['log_std_wave_all'], sigma2, '--', color='grey', lw=0.1)
    plt.plot(wave_arrays['log_std_wave_all'], sigma1, '--', color='grey', lw=0.1)
    plt.fill_between(wave_arrays['log_std_wave_all'], sigma1, sigma2, alpha=0.2, color='blue')

    plt.plot(wave_arrays['log_model_wave_shifted'], log_model_norm_convolved_spec_lsf, alpha=0.7, linewidth=1)
    plt.plot(wave_arrays['log_model_wave_shifted'], sigma2_model, '--', color='grey', lw=0.1)
    plt.plot(wave_arrays['log_model_wave_shifted'], sigma1_model, '--', color='grey', lw=0.1)
    plt.fill_between(wave_arrays['log_model_wave_shifted'], sigma1_model, sigma2_model, alpha=0.2, color='orange')
    # plt.plot(log_std_wave_all-log_shift_b, flux_model_logscale, label='Model shifted')
    for mask_box in mask_dict['mask_for_fit']:
        plt.axvspan(np.log(mask_box[0]), np.log(mask_box[1]), alpha=0.2, color='grey')
    plt.plot(wave_arrays['log_std_wave_all'][mask_dict['mask_good']][mask_dict['mask_chi2']] + matching_params["log_vel_shift"],
             matching_params["chi2_wave_bestfit"] / 100, label='chi2/100', linewidth=1)

    # xlim = [np.min(log_std_wave_all), 8.2]
    # xlim = [8.24, 8.38]
    xlim = [np.log(3900),np.log(4200)]
    # ylim = [0.1,1.6]
    ylim = [-0.1, 1.6]
    # show_wl = np.arange(3700, 4400, 100)
    show_wl = np.arange(3900, 4200, 100)

    for peak in matching_params["peaks"]:
        width = int(matching_params["properties"]["widths"][np.where(matching_params["peaks"] == peak)][0])  # Use detected width
        start = max(0, peak - width)
        end = min(len(matching_params["chi2_wave_bestfit_0"]) - 1, peak + width)
        plt.axvspan(wave_arrays['log_std_wave_all'][mask_dict['mask_good']][start],
                    wave_arrays['log_std_wave_all'][mask_dict['mask_good']][end],
                    ymin=ylim[0], ymax=ylim[1], alpha=0.2, color='red')

    plt.legend(fontsize=14)
    # show_wl = np.arange(5000, 6000, 100)
    plt.xticks(np.log(show_wl), labels=show_wl.astype(str), size=14)
    plt.yticks(fontsize=14)
    plt.text((xlim[1] - xlim[0]) * 0.03 + xlim[0], (ylim[1] - ylim[0]) * 0.9 + ylim[0], 'b channel', size=14)
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.xlabel(r"wavelength [\AA]", size=14)
    plt.ylabel("Normalized Flux", size=14)

    plt.subplot(614)
    plt.plot(wave_arrays['log_std_wave_all'], flux_std_unconv_logscale, label='Observed', linewidth=1)
    # plt.plot(log_model_wave_all, flux_model_logscale, label='Model')
    plt.plot(wave_arrays['log_std_wave_all'], sigma2, '--', color='grey', lw=0.1)
    plt.plot(wave_arrays['log_std_wave_all'], sigma1, '--', color='grey', lw=0.1)
    plt.fill_between(wave_arrays['log_std_wave_all'], sigma1, sigma2, alpha=0.2, color='blue')

    plt.plot(wave_arrays['log_std_wave_all'] + matching_params["log_vel_shift"], log_model_norm_convolved_spec_lsf,
             label='Model shifted', alpha=0.7, linewidth=1)
    plt.plot(wave_arrays['log_model_wave_shifted'], sigma2_model, '--', color='grey', lw=0.1)
    plt.plot(wave_arrays['log_model_wave_shifted'], sigma1_model, '--', color='grey', lw=0.1)
    plt.fill_between(wave_arrays['log_model_wave_shifted'], sigma1_model, sigma2_model, alpha=0.2, color='orange')

    for mask_box in mask_dict['mask_for_fit']:
        plt.axvspan(np.log(mask_box[0]), np.log(mask_box[1]), alpha=0.2, color='grey')
    plt.plot(wave_arrays['log_std_wave_all'][mask_dict['mask_good']][mask_dict['mask_chi2']] + matching_params["log_vel_shift"],
             matching_params["chi2_wave_bestfit"] / 100, label='chi2/100', linewidth=1)
    # plt.axvline(x=np.log(6563), color='grey', linewidth=0.5, linestyle='--')
    # plt.legend()
    # xlim = [8.66, 8.92] #~whole channel
    # xlim = [8.69, 8.8]
    xlim = [np.log(6400), np.log(6600)]
    # ylim = [0.2, 1.5]
    ylim = [-0.1, 1.5]
    # show_wl = np.arange(5700, 6700, 100)
    show_wl = np.arange(6400, 6600, 100)

    for peak in matching_params["peaks"]:
        width = int(matching_params["properties"]["widths"][np.where(matching_params["peaks"] == peak)][0])  # Use detected width
        start = max(0, peak - width)
        end = min(len(matching_params["chi2_wave_bestfit_0"]) - 1, peak + width)
        plt.axvspan(wave_arrays['log_std_wave_all'][mask_dict['mask_good']][start],
                    wave_arrays['log_std_wave_all'][mask_dict['mask_good']][end],
                    ymin=ylim[0], ymax=ylim[1], alpha=0.2, color='red')
    plt.xticks(np.log(show_wl), labels=show_wl.astype(str), size=14)
    plt.yticks(fontsize=14)
    plt.text((xlim[1] - xlim[0]) * 0.03 + xlim[0], (ylim[1] - ylim[0]) * 0.9 + ylim[0], 'r channel', size=14)
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.xlabel(r"wavelength [\AA]", size=14)
    plt.ylabel("Normalized Flux", size=14)

    plt.subplot(615)
    plt.plot(wave_arrays['log_std_wave_all'], flux_std_unconv_logscale, label='Observed', linewidth=1)
    plt.plot(wave_arrays['log_std_wave_all'], sigma2, '--', color='grey', lw=0.1)
    plt.plot(wave_arrays['log_std_wave_all'], sigma1, '--', color='grey', lw=0.1)
    plt.fill_between(wave_arrays['log_std_wave_all'], sigma1, sigma2, alpha=0.2, color='blue')
    # plt.plot(log_model_wave_all, flux_model_logscale, label='Model')

    plt.plot(wave_arrays['log_model_wave_shifted'], log_model_norm_convolved_spec_lsf, label='Model shifted', alpha=0.7,
             linewidth=1)
    plt.plot(wave_arrays['log_model_wave_shifted'], sigma2_model, '--', color='grey', lw=0.1)
    plt.plot(wave_arrays['log_model_wave_shifted'], sigma1_model, '--', color='grey', lw=0.1)
    plt.fill_between(wave_arrays['log_model_wave_shifted'], sigma1_model, sigma2_model, alpha=0.2, color='orange')

    for mask_box in mask_dict['mask_for_fit']:
        plt.axvspan(np.log(mask_box[0]), np.log(mask_box[1]), alpha=0.2, color='grey')
    plt.plot(wave_arrays['log_std_wave_all'][mask_dict['mask_good']][mask_dict['mask_chi2']] + matching_params["log_vel_shift"],
             matching_params["chi2_wave_bestfit"] / 100, label='chi2/100', linewidth=1)
    # if do_mask:
    #     plt.fill_between(log_std_wave_all[mask_good] + log_shift_full, chi2_wave_bestfit.min(),
    #                  chi2_wave_bestfit.max(), where=(chi2_wave_bestfit_0 >= chi2_threshold), color='gray',
    #                  alpha=0.2,
    #                  label="Masked Region")
    # plt.legend()
    # xlim = [9.035, 9.1]
    xlim = [np.log(8400), np.log(8650)]
    ylim = [-0.1, 1.5]
    # show_wl = np.arange(8300, 9500, 100)
    show_wl = np.arange(8400, 8650, 100)

    for peak in matching_params["peaks"]:
        width = int(matching_params["properties"]["widths"][np.where(matching_params["peaks"] == peak)][0])  # Use detected width
        start = max(0, peak - width)
        end = min(len(matching_params["chi2_wave_bestfit_0"]) - 1, peak + width)
        plt.axvspan(wave_arrays['log_std_wave_all'][mask_dict['mask_good']][start],
                    wave_arrays['log_std_wave_all'][mask_dict['mask_good']][end],
                    ymin=ylim[0], ymax=ylim[1], alpha=0.2, color='red')

    plt.xticks(np.log(show_wl), labels=show_wl.astype(str), size=14)
    plt.yticks(fontsize=14)
    plt.text((xlim[1] - xlim[0]) * 0.03 + xlim[0], (ylim[1] - ylim[0]) * 0.9 + ylim[0], 'z channel', size=14)
    plt.xlim(xlim)
    plt.ylim(ylim)
    plt.xlabel(r"wavelength [\AA]", size=14)
    plt.ylabel("Normalized Flux", size=14)
    # plt.ylabel(size=14)

    plt.subplot(616)
    # plt.plot(std_wave_all, normalized_std_on_gaia_cont_single_tmp, linewidth=1.5,
    #          label='Continuum from GAIA spectrum * observed absorptions')
    # plt.plot(std_wave_all, model_convolved_spec_lsf * np.median(model_to_gaia), label='Best-fit model',
    #          linewidth=1.5, alpha=0.7)
    # plt.plot(std_wave_all, std_norm_unconv)
    # plt.plot(std_wave_all, model_shifted_norm_convolved_spec_lsf)
    # plt.plot(std_wave_all, std_norm_unconv/model_shifted_norm_convolved_spec_lsf, label='Observed normalised/model normalised')
    plt.plot(wave_arrays['std_wave_all'], model_flux_resampled * matching_params["model2gaia_factor"], label='Model', linewidth=1)
    plt.plot(wave_arrays['gaia_wave'], model_flux_gaia_convolved * matching_params["model2gaia_factor"], label='Model, convolved with Gaia LSF',
             linewidth=1)

    teff_val = float(np.ma.filled(gaia_params["gaia_Teff"], np.nan))
    logg_val = float(np.ma.filled(gaia_params["gaia_logg"], np.nan))
    feh_val = float(np.ma.filled(gaia_params["gaia_z"], np.nan))

    plt.plot(wave_arrays['std_wave_all'], stdflux,
             label=f'Gaia, Teff={teff_val:.0f}, logg={logg_val:.1f}, [Fe/H]={feh_val:.1f}',
             linewidth=1)
    # plt.plot(log_std_wave_all+log_shift_full, log_model_norm_convolved_spec_lsf, label='Model shifted', alpha=0.7)
    # plt.plot(log_std_wave_all+log_shift_z, flux_model_logscale, label='Model shifted')
    # for mask_box in mask_for_fit:
    #    plt.axvspan((mask_box[0]), (mask_box[1]), alpha=0.2, color='grey')
    plt.legend(fontsize=14)
    plt.xlim(3500, 10000)
    # plt.gca().set_ylim(bottom=0)
    # plt.ylim(0.5, 1.6)
    plt.xlabel(r"wavelength [\AA]", size=14)
    plt.ylabel(r"Flux, $\mathrm{erg/s/cm^2/\AA}$", size=14)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)

    # plt.show()
    # fig_path = in_rss[0]
    fig_path = f"{fig_path.replace('lvm-hobject-b', 'lvm-hobject')}"
    save_fig(plt.gcf(), product_path=fig_path, to_display=False, figure_path="qa/model_matching",
                 label=f"matching_std{fiber_params['i']}")

    return

# TODO: can be removed
def calc_sensitivity_from_model(wl, obs_spec, spec_lsf, model_wave, model_flux=[], model_to_gaia_median=1, model_log_shift=0):
    """
    Calculate the sensitivity curves using the model spectra
    First convert model spectra to log scale, apply the "velocity shift" found in the model_selection function in log
    spece, and convert back to linear space. After that the sensitivity curve is calculated.
    :param wl: wavelength array for the observed spectrum
    :param obs_spec: observed standard spectum (sky-subtracted and corrected for extinction)
    :param spec_lsf: spectrograph lsf
    :param best_model: model to use in calculation
    :param model_to_gaia_median: coefficient from model to GAIA units
    :param model_log_shift: shift of the model spectra relative to observed in log space
    :return: sensitivity curve
    """

    # read the best-fit model and convolve with spectrograph LSF
    # model_dir = '/Users/amejia/Downloads/stellar_models/'
    # models_dir = os.path.join(MASTERS_DIR, "stellar_models")

    # apply the model shift relative to observed spectra in log space
    log_model_wave, flux_model_logscale = linear_to_logscale(model_wave, model_flux)
    flux_model_shifted = logscale_to_linear(model_wave, log_model_wave, flux_model_logscale, shift=model_log_shift)

    #resample model to the same step
    model_flux_resampled = np.interp(wl, model_wave, flux_model_shifted)
    spec_lsf = np.sqrt(spec_lsf**2 - 0.3**2) # as model spectra were already convolved with lsf=0.3, we need to account for this

    # convolve model to spec lsf after vel. shift
    model_convolved_spec_lsf = fluxcal.lsf_convolve_fast(model_flux_resampled, spec_lsf, wl)
    # first multiply to model_to_gaia_median to be able to compare sens. curve with STD and SCI methods
    sens = model_convolved_spec_lsf * model_to_gaia_median / obs_spec

    return sens


def standard_sensitivity(stds, rss, GAIA_CACHE_DIR, ext, res, plot=False, width=3):
    # load the sky masks
    channel = rss._header['CCD']
    w = rss._wave

    m = get_sky_mask_uves(w, width=width)
    m2 = None
    if channel == "z":
        m2 = get_z_continuum_mask(w)

    master_sky = rss.eval_master_sky()

    # load Gaia BP-RP spectrum from cache, or download from webapp
    _, _, gaia_ids, _, _, _ = zip(*stds)
    wave_xp, spectra_xp = fluxcal.get_xp_spectra_from_ids(source_ids=gaia_ids, cache_dir=GAIA_CACHE_DIR)

    # iterate over standard stars, derive sensitivity curve for each
    for i, s in enumerate(stds):
        nn, fiber, gaia_id, exptime, secz, _ = s  # unpack standard star tuple

        # find the fiber with our spectrum of that Gaia star, if it is not in the current spectrograph, continue
        select = rss._slitmap["orig_ifulabel"] == fiber
        fibidx = np.where(select)[0]

        log.info(f"standard fiber '{fiber}', index '{fibidx}', star '{gaia_id}', exptime '{exptime:.2f}', secz '{secz:.2f}'")

        # subtract sky spectrum and divide by exptime
        spec = rss._data[fibidx[0], :]
        # lsf = rss._lsf[fibidx[0], :]
        # without any data if its camera is masked
        if not np.isfinite(spec).any() or np.nanmean(spec) < 100:
            log.warning(f"fiber {fiber} @ {fibidx[0]} has counts < 100 e- or is masked, skipping")
            rss.add_header_comment(f"fiber {fiber} @ {fibidx[0]} has counts < 100 e- or is masked, skipping")
            continue

        spec = (rss._data[fibidx[0],:] - master_sky._data[fibidx[0],:])/exptime  #TODO: check exptime?

        # interpolate over bright sky lines
        spec = fluxcal.interpolate_mask(w, spec, m, fill_value="extrapolate")
        if channel == "z":
            spec = fluxcal.interpolate_mask(w, spec, ~m2, fill_value="extrapolate")

        # correct for extinction
        spec *= 10 ** (0.4 * ext * secz)

        # TODO: fit continuum to instrumental std spectrum (stdflux) and normalize
        # TODO: mask telluric absorption lines from stdflux
        # TODO: match gaia spectrum and stdflux against a set of theoretical stellar templates
        # TODO: downgrade best fit template to instrumental LSF and calculate sensitivity curve (after lifting telluric mask)

        # NOTE: because of the above, `sens` (and FLUXCAL_STD) is NOT an
        # atmosphere-free instrument response -- extinction is removed (above),
        # but telluric absorption from *this star's own* observation is left in,
        # uncorrected, and applied to the science data as-is in apply_fluxcal.
        # This differs from the MOD method (model_selection), which explicitly
        # divides out a telluric model fit to each standard star's own
        # conditions before deriving its sensitivity, and apply_fluxcal then
        # re-injects a fresh telluric model fit to the *science exposure's own*
        # PWV/airmass. STD's approach implicitly assumes the standard star's
        # telluric conditions are a good stand-in for the science exposure's --
        # not corrected for any mismatch. SCI (science_sensitivity) has the same
        # gap: it never removes or re-derives telluric absorption either.

        # divide to find sensitivity and smooth
        # Here we can choose if we want to use Gaia or model spectra to get the sensitivity curves
        # if mode == "GAIA":
        # sens = stdflux / spec
        # else:
        #     sens = calc_sensitivity_from_model(w, spec, spec_lsf=lsf, best_model=model_list[i],
        #                                        model_to_gaia_median=model_coef[i], model_log_shift = model_log_shifts[i])
        # if mode == "GAIA":
        # wgood, sgood = fluxcal.filter_channel(w, sens, 2)
        # else:
        #     if channel == 'b':
        #         wgood, sgood = fluxcal.filter_channel(w, sens, 3, method='savgol')
        #     elif channel == 'r':
        #         wgood, sgood = fluxcal.filter_channel(w, sens, 3, method='savgol')
        #     else:
        #         wgood = w[np.isfinite(sens)]
        #         sgood = sens[np.isfinite(sens)]

        # sens_gaia = stdflux / spec
        # wgood_gaia, sgood_gaia = fluxcal.filter_channel(w, sens_gaia, 2)
        #
        # # if mode == "GAIA":
        # s = interpolate.make_smoothing_spline(wgood_gaia, sgood_gaia, lam=1e4)
        # else:
        #     if channel == 'b':
        #         win = 150
        #     elif channel == 'r':
        #         win = 70
        #     else:
        #         win = 15
        #     s = interpolate.make_smoothing_spline(wgood, sgood, lam=win)
        # s_gaia = interpolate.make_smoothing_spline(wgood_gaia, sgood_gaia, lam=win)

        # divide to find sensitivity and smooth
        stdflux = np.interp(w, wave_xp, spectra_xp[i])  # interpolate to our wavelength grid
        sens = stdflux / spec
        wgood, sgood = fluxcal.filter_channel(w, sens, 2)
        s = interpolate.make_smoothing_spline(wgood, sgood, lam=1e4)
        res[f"STD{nn}SEN"] = s(w).astype(np.float32) * u.Unit("erg / (ct cm2)")

        # caluculate SDSS g band magnitudes for QC
        mAB_std = np.round(fluxcal.spec_to_LVM_mAB(channel, w, stdflux), 2)
        mAB_obs = np.round(fluxcal.spec_to_LVM_mAB(channel, w[np.isfinite(spec)], spec[np.isfinite(spec)]), 2)
        # update input file header
        label = channel.upper()
        rss.setHdrValue(f"STD{nn}{label}AB", mAB_std, f"Gaia AB mag in {channel}-band")
        rss.setHdrValue(f"STD{nn}{label}IN", mAB_obs, f"obs AB mag in {channel}-band")
        log.info(f"AB mag in LVM_{channel}: Gaia {mAB_std:.2f}, instrumental {mAB_obs:.2f}")

        # if plot:
        #     # fig = plt.figure(figsize=(16, 6))
        #     # plt.plot(wgood, sgood, ".k", markersize=2, zorder=-999)
        #     plt.plot(w, sens, ".k", markersize=2, zorder=-999)
        #     plt.plot(w, res[f"STD{nn}SEN"], label='sens. curve (after shift correction)')
        #     #plt.plot(w, s_gaia(w).astype(np.float32), linewidth=2, color='red', label='old sensitivity curve')
        #     # plt.ylim(0, 0.1e-11)
        #     # plt.legend()
        #     # plt.show()
        if plot:
            plt.plot(wgood, sgood, ".k", markersize=2, zorder=-999)
            plt.plot(w, res[f"STD{nn}SEN"], linewidth=1)
    return rss, res


def select_field_stars(stars, fiber_ra, fiber_dec, lim_mag, n_max, r_cut=16.0, r_fiber=35.3/2, flux_frac=0.1):
    """Choose the field stars for SCI by matching them to fibers first.

    A star is a candidate if it has an XP spectrum, is brighter than ``lim_mag`` and lies
    within ``r_cut`` of a fiber center. It is kept if no other star with at least
    ``flux_frac`` of its flux lies within ``r_fiber`` of that fiber's center. Of those kept,
    the ``n_max`` brightest are returned.

    Args:
        stars (pandas.DataFrame): every star in the IFU at least 2.5 log(1/flux_frac) mag
            fainter than ``lim_mag`` (`fluxcal.GaiaXPSpectra.fetch_field_stars`).
        fiber_ra (array-like): right ascensions of the live science fiber centers, in degrees.
        fiber_dec (array-like): declinations of the live science fiber centers, in degrees.
        lim_mag (float): faintest G magnitude of a star used.
        n_max (int): most stars returned.
        r_cut (float): largest star-fiber distance, in arcsec.
        r_fiber (float): fiber radius on the sky, in arcsec.
        flux_frac (float): smallest flux, relative to the star, of another star that spoils it.

    Returns:
        pandas.DataFrame: the stars kept, brightest first, index from 0, with the fiber index
        (into ``fiber_ra``) and the distance (arcsec) added as ``fiber`` and ``fiber_dist``.
    """
    dmag = -2.5 * np.log10(flux_frac)
    cand = stars[stars["has_xp_continuous"] & (stars["phot_g_mean_mag"] < lim_mag)]
    if len(cand) == 0 or len(fiber_ra) == 0:
        return cand.iloc[0:0].assign(fiber=[], fiber_dist=[]).reset_index(drop=True)
    fibers = SkyCoord(np.asarray(fiber_ra, dtype=float), np.asarray(fiber_dec, dtype=float), unit="deg")
    cpos = SkyCoord(cand["ra"].values, cand["dec"].values, unit="deg")
    fib, sep, _ = cpos.match_to_catalog_sky(fibers)
    on = sep.arcsec < r_cut
    cand = cand[on].assign(fiber=fib[on], fiber_dist=sep.arcsec[on])
    if len(cand) == 0:
        return cand.reset_index(drop=True)

    # other stars of any kind within the fiber of each candidate
    allpos = SkyCoord(stars["ra"].values, stars["dec"].values, unit="deg")
    centers = fibers[cand["fiber"].values]
    ic, ia, _, _ = allpos.search_around_sky(centers, r_fiber * u.arcsec)
    gmag_all = stars["phot_g_mean_mag"].values
    sid_all = stars["source_id"].values
    gmag_c = cand["phot_g_mean_mag"].values
    sid_c = cand["source_id"].values
    other = (sid_all[ia] != sid_c[ic]) & (gmag_all[ia] <= gmag_c[ic] + dmag)
    spoiled = np.zeros(len(cand), dtype=bool)
    spoiled[ic[other]] = True
    kept = cand[~spoiled].sort_values("phot_g_mean_mag").head(n_max).reset_index(drop=True)
    log.info(f"field stars: {len(stars)} in the IFU, {len(on)} candidates with G < {lim_mag}, "
             f"{int(on.sum())} within {r_cut}\" of a live fiber, {int((~spoiled).sum())} alone in "
             f"their fiber, {len(kept)} used")
    return kept


def choose_field_stars(expnum, ra, dec, slitmap, cache_dir, ignore_cache=False):
    """The field stars that SCI measures in an exposure, and the stars of its field.

    Both lists are in the Gaia cache: the stars of the field (`fluxcal.GaiaXPSpectra.fetch_field_stars`),
    and those chosen (`fluxcal.field_star_list_name`), which `drp gaia-cache` reads to know which XP
    spectra the exposure needs. The reduction and `drp cache-sci-xp` both choose the stars here.

    Args:
        expnum (int): exposure number.
        ra (float): right ascension of the center of the science IFU, in degrees.
        dec (float): its declination, in degrees.
        slitmap (Table): fibers with ``targettype``, ``fibstatus``, ``fiberid``, ``ra`` and ``dec``.
        cache_dir (str): the Gaia cache.
        ignore_cache (bool): ask Gaia for the stars of the field again.

    Returns:
        tuple: the stars of the field and the stars chosen (pandas.DataFrame; the chosen ones with
        their ``fiberid`` and ``fiber_dist``, in arcsec).
    """
    live = slitmap[(slitmap["targettype"] == "science") & (slitmap["fibstatus"] == 0)]
    gaia = fluxcal.GaiaXPSpectra(cache_dir=cache_dir)
    stars = gaia.fetch_field_stars(expnum, ra, dec, lim_mag=fluxcal.FIELD_STARS_LIM_MAG, ignore_cache=ignore_cache)
    chosen = select_field_stars(stars, live["ra"], live["dec"], lim_mag=SCI_LIM_MAG, n_max=SCI_NSTAR_MAX,
                                r_cut=SCI_MAX_DIST)
    chosen["fiberid"] = np.asarray(live["fiberid"], dtype=int)[chosen["fiber"].to_numpy(dtype=int)]
    gaia.cache_field_star_list(expnum, chosen)
    return stars, chosen


def local_background(rss, fibidx, live, stars, gmag, pitch=37.1, dmag=2.5, min_fibers=3):
    """Background under a field star from the fibers around its own.

    The median, wavelength by wavelength, of the live science fibers in the ring around the
    star's fiber (centers within 1.2 fiber pitches), leaving out fibers that hold a star
    brighter than the field star's G + ``dmag``; if fewer than ``min_fibers`` are left, the
    next ring is added (2.2 pitches).

    Args:
        rss (RSS): the frame.
        fibidx (int): index of the star's fiber in the frame.
        live (Table): the live science fibers of the slitmap (fiberid, ra, dec).
        stars (pandas.DataFrame): Gaia stars in the IFU (ra, dec, phot_g_mean_mag), to G + ``dmag`` at least.
        gmag (float): G magnitude of the field star.
        pitch (float): distance between fiber centers, in arcsec.
        dmag (float): stars brighter than ``gmag + dmag`` spoil a background fiber.
        min_fibers (int): fewest background fibers wanted.

    Returns:
        tuple: the background spectrum (numpy.ndarray) and the number of fibers used.
    """
    fid = fibidx + 1
    lpos = SkyCoord(np.asarray(live["ra"], dtype=float), np.asarray(live["dec"], dtype=float), unit="deg")
    own = np.where(np.asarray(live["fiberid"]) == fid)[0]
    if own.size == 0:
        return None, 0
    dist = lpos[own[0]].separation(lpos).arcsec
    bright = stars[stars["phot_g_mean_mag"] < gmag + dmag]
    spoiled = np.zeros(len(live), dtype=bool)
    if len(bright):
        spos = SkyCoord(bright["ra"].values, bright["dec"].values, unit="deg")
        idx, sep, _ = spos.match_to_catalog_sky(lpos)
        spoiled[idx[sep.arcsec < 35.3 / 2]] = True
    for rmax in (1.2 * pitch, 2.2 * pitch):
        ring = np.where((dist > 1) & (dist < rmax) & ~spoiled)[0]
        if ring.size >= min_fibers:
            break
    if ring.size == 0:
        return None, 0
    rows = np.asarray(live["fiberid"])[ring] - 1
    data = rss._data[rows, :].astype(float)
    if rss._mask is not None:
        data = np.where(rss._mask[rows, :], np.nan, data)
    return np.nanmedian(data, axis=0), ring.size


def science_sensitivity(rss, res_sci, ext, GAIA_CACHE_DIR, width=3, plot=False, reference=None):
    '''
    Scale the (assumed known) average sensitivity function of LVMi using GAIA XP spectra of
    bright stars found in the science IFU. Scaling is based on a "broad band" Gaussian filter
    in b,r,i channels.

    The stars are matched to the live fibers first (:func:`choose_field_stars`). The background of
    each is the median of the fibers around its own (:func:`local_background`). Its flux is not
    corrected for its distance from the center of the fiber: the combination gives stars near the
    edge less weight.

    With a reference (:class:`lvmdrp.core.fluxref.FluxReference`) the curve scaled is the
    reference of the night, free of the atmosphere: each star's factor ``SCI{i}{cam}K`` is its
    Gaia flux in the band over its observed flux calibrated with the reference and the telluric
    transmission of the exposure, and its curve is that factor times the reference. Without one,
    or if the reference has no curve for the night, the fixed mean curves of lvmcore are scaled.

    Without a position of the science telescope (``SCIRA``, ``SCIDEC`` missing or 0, 0) the stars in
    the field are not known, and no star is measured.
    '''

    prop_cycle = plt.rcParams['axes.prop_cycle']
    colors = prop_cycle.by_key()['color']

    # get data from lvmFrame
    fluxes = rss._data
    obswave = rss._wave
    header = rss._header
    slitmap = rss._slitmap
    cfib = slitmap[slitmap['fiberid']==975]  # central fiber (in spectrograph 2, xpmm=ypmm=0)
    ra = cfib['ra'].value[0]
    dec = cfib['dec'].value[0]
    # ra = header['POSCIRA']
    # dec = header['POSCIDE']
    expnum = header['EXPOSURE']
    exptime = header['EXPTIME']
    channel = header['CCD']
    secz = header["SCIAM"]

    if not valid_position(header.get("SCIRA"), header.get("SCIDEC")):
        log.warning(f"the science telescope has no position for {expnum = }, skipping science field calibration")
        rss.add_header_comment("no position of the science telescope: no SCI flux calibration")
        return rss, res_sci

    m = get_sky_mask_uves(obswave, width=width)
    m2 = None
    if channel == "z":
        m2 = get_z_continuum_mask(obswave)

    # the stars on live fibers and alone in them, brightest first, with their XP spectra (potentially cached)
    stars, r = choose_field_stars(expnum, ra, dec, slitmap, cache_dir=GAIA_CACHE_DIR)
    gwave, calibrated_spectra = fluxcal.get_xp_spectra_from_ids([int(s) for s in r["source_id"]],
                                                                convert_to_cgs=True, cache_dir=GAIA_CACHE_DIR)
    if len(calibrated_spectra) == 0:
        log.warning(f"no Gaia stars with XP spectra found in the science IFU alone on a fiber for {expnum = }, skipping science field calibration")
        return rss, res_sci

    # read the mean sensitivity curve
    mean_sens = fluxcal.get_mean_sens_curves(os.getenv("LVMCORE_DIR") + "/sensitivity")

    # or the reference curve of the night, with the telluric transmission of the exposure
    ref_sens = None
    if reference is not None:
        night = fluxref.night_of(header)
        ref_sens = reference.curve(channel, night, wave=obswave)
        if ref_sens is None or not np.isfinite(ref_sens).any():
            log.warning(f"the flux-calibration reference has no {channel} curve for night {night}: "
                        "SCI scales the fixed mean curve")
            ref_sens = None
        else:
            ref_night = reference.night(channel, night)
            if rss._lsf is None:
                log.warning("no LSF: SCI scales the reference without the telluric transmission")
                transmission = np.ones_like(obswave, dtype=float)
            else:
                lsf_median = np.nanmedian(rss._lsf, axis=0) if rss._lsf.ndim == 2 else rss._lsf
                transmission = extinction.telluric_transmissions(obswave, lsf_median, header, [secz])[float(secz)]
            rss.setHdrValue("SCIREFN", ref_night, "night of the reference curve SCI scales")
            log.info(f"SCI scales the reference curve of night {ref_night}")

    live = slitmap[(slitmap["targettype"] == "science") & (slitmap["fibstatus"] == 0)]
    master_sky = rss.eval_master_sky()

    for i in range(len(calibrated_spectra)):
        data = r.loc[i]
        gflux = calibrated_spectra[i]
        fibidx = int(data["fiberid"]) - 1

        # skip star if the fiber is dead
        if rss._mask[fibidx].all():
            continue

        log.info(f"science fiberid '{data['fiberid']}', star '{data['source_id']}', secz '{secz:.2f}'")

        # background under the star, from the fibers around it
        bg, nbg = local_background(rss, fibidx, live, stars, data['phot_g_mean_mag'])
        if bg is None:
            log.info(f"no background fibers around star '{data['source_id']}', dropped")
            continue

        # net star flux relative to the sky level of the field: a systematic error of the
        # background is roughly a fixed absolute error, so it matters little for a star
        # far above the sky but can dominate one whose true flux is comparable to
        # or below it.
        sky_level = np.nanmedian(master_sky._data[fibidx, :])
        net_level = np.nanmedian(fluxes[fibidx, :] - bg)
        star_sky_ratio = net_level / sky_level if sky_level else np.nan

        obsflux = fluxes[fibidx, :] - bg  # observed flux of star
        # pixels replaced by interpolation below: there the flux is the continuum, without telluric absorption
        interpolated = ~np.isfinite(obsflux) | m | (~m2 if channel == "z" else False)
        obsflux = fluxcal.interpolate_mask(obswave, obsflux, ~np.isfinite(obsflux))
        # interpolate over bright sky lines
        obsflux = fluxcal.interpolate_mask(obswave, obsflux, m, fill_value="extrapolate")
        if channel == "z":
            obsflux = fluxcal.interpolate_mask(obswave, obsflux, ~m2, fill_value="extrapolate")

        # correct for extinction
        obsflux *= 10 ** (0.4 * ext * secz)
        obsflux /= exptime

        # NOTE: no telluric correction here either -- same gap as
        # standard_sensitivity (see its NOTE near the "mask telluric
        # absorption lines" TODO). This scalar broadband ratio dilutes the
        # effect of narrow telluric bands somewhat, but the shared
        # mean_sens[channel] curve applied below is not telluric-corrected
        # for this exposure's own conditions -- unlike MOD, which is.
        # (With a reference, the telluric transmission is put back below.)

        if ref_sens is not None:
            # the factor of the reference: Gaia over the star calibrated with the reference
            lvmflux = fluxcal.spec_to_LVM_flux(channel, obswave,
                                               obsflux * ref_sens / np.where(interpolated, 1.0, transmission))
            factor = fluxcal.spec_to_LVM_flux(channel, gwave, gflux) / lvmflux
            sens = factor * ref_sens
            rss.setHdrValue(f"SCI{i+1}{channel.upper()}K", round(float(factor), 5) if np.isfinite(factor) else -999.9,
                            f"field star {i+1} factor of the reference in {channel}")
            lvmflux = fluxcal.spec_to_LVM_flux(channel, obswave, obsflux)
        else:
            # calculate the normalization of the average (known) sensitivity curve in a broad band
            lvmflux = fluxcal.spec_to_LVM_flux(channel, obswave, obsflux)
            sens = fluxcal.spec_to_LVM_flux(channel, gwave, gflux) / lvmflux
            sens *= np.interp(obswave, mean_sens[channel]['wavelength'], mean_sens[channel]['sens'])
        res_sci[f"SCI{i+1}SEN"] = sens.astype(np.float32) * u.Unit("erg / (ct cm2)")
        # reject sensitivity that yield negative instrumental magnitude
        if lvmflux <= 0:
            res_sci[f"SCI{i+1}SEN"][:] = np.nan

        mAB_std = np.round(fluxcal.spec_to_LVM_mAB(channel, gwave, gflux), 2)
        mAB_obs = np.round(fluxcal.spec_to_LVM_mAB(channel, obswave, obsflux), 2)
        # update input file header
        cam = channel.upper()
        rss.setHdrValue(f"SCI{i+1}{cam}AB", mAB_std, f"Gaia AB mag in {channel}-band")
        rss.setHdrValue(f"SCI{i+1}{cam}IN", mAB_obs, f"obs AB mag in {channel}-band")
        rss.setHdrValue(f"SCI{i+1}ID", data['source_id'], f"field star {i+1} Gaia source ID")
        rss.setHdrValue(f"SCI{i+1}FIB", int(data["fiberid"]), f"field star {i+1} fiber id")
        rss.setHdrValue(f"SCI{i+1}DIS", round(float(data["fiber_dist"]), 2), f"[arcsec] star {i+1} distance from fiber center")
        rss.setHdrValue(f"SCI{i+1}NBG", nbg, f"field star {i+1} number of background fibers")
        rss.setHdrValue(f"SCI{i+1}RA", data['ra'], f"field star {i+1} RA")
        rss.setHdrValue(f"SCI{i+1}DE", data['dec'], f"field star {i+1} DEC")
        rss.setHdrValue(f"SCI{i+1}{cam}RT", round(float(star_sky_ratio), 3), f"field star {i+1} net/sky flux ratio in {channel}-band")
        log.info(f"AB mag in LVM_{channel}: Gaia {mAB_std:.2f}, instrumental {mAB_obs:.2f}")

        # calibrate and plot against the stars for debugging:
        if plot:
            plt.plot(obswave, np.interp(obswave, gwave, gflux)/obsflux, '.',
                     color=colors[i%len(colors)] , markersize=2, zorder=-999)
            plt.plot(obswave, res_sci[f"SCI{i+1}SEN"], color=colors[i%len(colors)], linewidth=2)

    return rss, res_sci


def fluxcal_standard_stars(in_rss, plot=True, GAIA_CACHE_DIR=None):
    """
    Create sensitivity functions for LVM data using the 12 spectra of stars observed through
    the Spec telescope.

    Uses Gaia BP-RP spectra for calibration. To be replaced or extended by using fitted stellar
    atmmospheres.

    mode = 'GAIA' (old behavior) or 'model' (uses stellar atmosphere models)
    """
    GAIA_CACHE_DIR = "./" if GAIA_CACHE_DIR is None else GAIA_CACHE_DIR
    log.info(f"Using Gaia CACHE DIR '{GAIA_CACHE_DIR}'")

    # load input RSS
    log.info(f"loading input RSS file '{os.path.basename(in_rss)}'")
    rss = RSS.from_file(in_rss)
    label = rss._header['CCD']
    channel = label.lower()

    # wavelength array
    w = rss._wave

    # define dummy sensitivity array in (ergs/s/cm^2/A) / (e-/s/A) for standard star fibers
    colnames = [f"{std_fib[:-3]}SEN" for std_fib in rss._header["STD*FIB"]]
    if len(colnames) == 0:
        NSTD = 15
        colnames = [f"STD{i}SEN" for i in range(1, NSTD + 1)]
    res_std = Table(np.full(w.size, np.nan, dtype=list(zip(colnames, ["f8"] * len(colnames)))), units=[u.Unit("erg / (ct cm2)")]*len(colnames))
    mean_std, rms_std = np.full(w.size, np.nan), np.full(w.size, np.nan)

    # load extinction curve
    # Note that we assume a constant extinction curve here!
    txt = np.genfromtxt(os.getenv("LVMCORE_DIR") + "/etc/lco_extinction.txt")
    lext, ext = txt[:, 0], txt[:, 1]
    ext = np.interp(w, lext, ext)

    # get the list of standards from the header
    try:
        stds = fluxcal.retrieve_header_stars(rss=rss)
    except KeyError:
        log.warning(f"no standard star metadata found in '{in_rss}', skipping sensitivity measurement")
        rss.add_header_comment(f"no standard star metadata found in '{in_rss}', skipping sensitivity measurement")
        mean_std_band = -999.9
        rms_std_band = -999.9
        rss.setHdrValue(f"STDSENM{label}", mean_std_band, f"mean stdstar sensitivity in {channel}")
        rss.setHdrValue(f"STDSENR{label}", rms_std_band, f"mean stdstar sensitivity rms in {channel}")
        rss.set_fluxcal(fluxcal=res_std, source='std')
        rss.writeFitsData(in_rss)
        return res_std, mean_std, rms_std, rss

    # drop standards with no Gaia XP continuous (BP/RP) spectrum: these can never be
    # downloaded (has_xp_continuous=False is permanent in Gaia DR3) and would otherwise
    # crash the XP spectra fetch in standard_sensitivity()
    no_xp_ids = fluxcal.gaia_ids_without_xp_continuous([s[2] for s in stds])
    if no_xp_ids:
        for s in [s for s in stds if s[2] in no_xp_ids]:
            log.warning(f"star '{s[2]}' (fiber {s[1]}) has no Gaia XP continuous spectrum "
                        "(has_xp_continuous=False), excluding from flux calibration standards")
        stds = [s for s in stds if s[2] not in no_xp_ids]

    # early stop if not standards exposed in current spectrograph
    if len(stds) == 0:
        log.warning(f"no standard stars found in '{in_rss}', skipping sensitivity measurement")
        rss.add_header_comment(f"no standard stars found in '{in_rss}', skipping sensitivity measurement")
        mean_std_band = -999.9
        rms_std_band = -999.9
        rss.setHdrValue(f"STDSENM{label}", mean_std_band, f"mean stdstar sensitivity in {channel}")
        rss.setHdrValue(f"STDSENR{label}", rms_std_band, f"mean stdstar sensitivity rms in {channel}")
        rss.set_fluxcal(fluxcal=res_std, source='std')
        rss.writeFitsData(in_rss)
        return res_std, mean_std, rms_std, rss

    if plot:
        plt.subplot
        fig1 = plt.figure(1)
        frame1 = fig1.add_axes((0.1, 0.3, 0.8, 0.6))
        frame1.set_xticklabels([])

    # standard fibers sensitivity curves
    try:
        rss, res_std = standard_sensitivity(stds, rss, GAIA_CACHE_DIR, ext, res_std, plot=plot)
    except fluxcal.GaiaUnavailable as e:
        # no standard-star sensitivities; apply_fluxcal stops if STD is then needed
        log.warning(f"standard-star (STD) sensitivity not measured: {e}")
        if plot:
            plt.close(fig1)
        rss.setHdrValue("GAIA_STD", _gaia_status(e), "Gaia data for STD: ok or unavailable")
        rss.setHdrValue(f"STDSENM{label}", -999.9, f"mean stdstar sensitivity in {channel}")
        rss.setHdrValue(f"STDSENR{label}", -999.9, f"mean stdstar sensitivity rms in {channel}")
        rss.set_fluxcal(fluxcal=res_std, source='std')
        rss.writeFitsData(in_rss)
        return res_std, mean_std, rms_std, rss
    rss.setHdrValue("GAIA_STD", "ok", "Gaia data for STD: ok or unavailable")
    res_std_pd = res_std.to_pandas().values

    rms_std = biweight_scale(res_std_pd, axis=1, ignore_nan=True)
    mean_std = biweight_location(res_std_pd, axis=1, ignore_nan=True)

    mean_std_band = np.nanmean(mean_std[1000:3000])
    rms_std_band = np.nanmean(rms_std[1000:3000])
    mean_std_band = -999.9 if np.isnan(mean_std_band) else mean_std_band
    rms_std_band = -999.9 if np.isnan(rms_std_band) else rms_std_band
    rss.setHdrValue(f"STDSENM{label}", mean_std_band, f"mean stdstar sensitivity in {channel}")
    rss.setHdrValue(f"STDSENR{label}", rms_std_band, f"mean stdstar sensitivity rms in {channel}")
    log.info(f"Mean stdstar sensitivity in {channel} : {mean_std_band}")

    if plot:
        plt.ylabel(r"sensitivity [$\mathrm{(ergs/s/cm^2/\AA) / (e-/s/\AA)}$]")
        plt.xlabel(r"wavelength [\AA]")
        plt.ylim(1e-14, 0.1e-11)
        plt.semilogy()
        fig1.add_axes((0.1, 0.1, 0.8, 0.2))
        plt.plot([w[0], w[-1]], [0.05, 0.05], color="k", linewidth=1, linestyle="dotted")
        plt.plot([w[0], w[-1]], [-0.05, -0.05], color="k", linewidth=1, linestyle="dotted")
        plt.plot([w[0], w[-1]], [0.1, 0.1], color="k", linewidth=1, linestyle="dashed")
        plt.plot([w[0], w[-1]], [-0.1, -0.1], color="k", linewidth=1, linestyle="dashed")
        plt.plot(w, rms_std / mean_std)
        plt.plot(w, -rms_std / mean_std)
        plt.ylim(-0.2, 0.2)
        plt.ylabel("relative residuals")
        plt.xlabel(r"wavelength [\AA]")
        save_fig(plt.gcf(), product_path=in_rss, to_display=False, figure_path="qa", label="fluxcal_std")

    # update sensitivity extension
    log.info(f'appending FLUXCAL_STD table to {in_rss}')
    rss.set_fluxcal(fluxcal=res_std, source='std')
    rss.writeFitsData(in_rss)

    return res_std, mean_std, rms_std, rss


def fluxcal_sci_ifu_stars(in_rss, plot=True, GAIA_CACHE_DIR=None, reference=None):
    """
    Scale the (assumed known) average sensitivity function using XP spectra of stars
    found in the science IFU. Create a calibration table analogue to the one returned
    by `fluxcal_standards`.

    Uses Gaia BP-RP spectra for calibration. To be replaced or extended by using fitted stellar
    atmmospheres.

    With ``reference`` (:class:`lvmdrp.core.fluxref.FluxReference`), the curve scaled is the
    reference of the night instead of the fixed mean curve (see :func:`science_sensitivity`).

    The header records how well the stars measure the calibration of the channel: ``SCINST<C>``
    the number of stars used, ``SCIERR<C>`` the error expected from their scatter (%), and
    ``SCIFLG<C>``, 'ok' or 'unreliable'.
    """
    GAIA_CACHE_DIR = "./" if GAIA_CACHE_DIR is None else GAIA_CACHE_DIR
    log.info(f"Using Gaia CACHE DIR '{GAIA_CACHE_DIR}'")

    # load input RSS
    log.info(f"loading input RSS file '{os.path.basename(in_rss)}'")
    rss = RSS.from_file(in_rss)

    # wavelength array
    w = rss._wave

    # define dummy sensitivity array in (ergs/s/cm^2/A) / (e-/s/A) for standard star fibers
    colnames = [f"SCI{i}SEN" for i in range(1, SCI_NSTAR_MAX + 1)]
    res_sci = Table(np.full(w.size, np.nan, dtype=list(zip(colnames, ["f8"] * len(colnames)))), units=[u.Unit("erg / (ct cm2)")]*len(colnames))
    mean_sci, rms_sci = np.full(w.size, np.nan), np.full(w.size, np.nan)

    # load extinction curve
    # Note that we assume a constant extinction curve here!
    txt = np.genfromtxt(os.getenv("LVMCORE_DIR") + "/etc/lco_extinction.txt")
    lext, ext = txt[:, 0], txt[:, 1]
    ext = np.interp(w, lext, ext)

    if plot:
        plt.subplot
        fig1 = plt.figure(1)
        frame1 = fig1.add_axes((0.1, 0.3, 0.8, 0.6))
        frame1.set_xticklabels([])

    # science fibers with Gaia stars sensitivity curves
    try:
        rss, res_sci = science_sensitivity(rss, res_sci, ext, GAIA_CACHE_DIR, plot=plot, reference=reference)
    except fluxcal.GaiaUnavailable as e:
        # no field-star sensitivities; apply_fluxcal stops if SCI is then needed
        log.warning(f"field-star (SCI) sensitivity not measured: {e}")
        if plot:
            plt.close(fig1)
        label = rss._header['CCD']
        rss.setHdrValue("GAIA_SCI", _gaia_status(e), "Gaia data for SCI: ok or unavailable")
        rss.setHdrValue(f"SCISENM{label}", -999.9, f"mean scistar sensitivity in {label.lower()}")
        rss.setHdrValue(f"SCISENR{label}", -999.9, f"mean scistar sensitivity rms in {label.lower()}")
        _record_sci_quality(rss._header, res_sci, label)
        rss.set_fluxcal(fluxcal=res_sci, source='sci')
        rss.writeFitsData(in_rss)
        return res_sci, mean_sci, rms_sci, rss
    rss.setHdrValue("GAIA_SCI", "ok", "Gaia data for SCI: ok or unavailable")
    rms_sci = biweight_scale(res_sci.to_pandas().values, axis=1, ignore_nan=True)
    mean_sci = biweight_location(res_sci.to_pandas().values, axis=1, ignore_nan=True)

    label = rss._header['CCD']
    channel = label.lower()
    mean_sci_band = np.nanmean(mean_sci[1000:3000])
    rms_sci_band = np.nanmean(rms_sci[1000:3000])
    mean_sci_band = -999.9 if np.isnan(mean_sci_band) else mean_sci_band
    rms_sci_band = -999.9 if np.isnan(rms_sci_band) else rms_sci_band
    rss.setHdrValue(f"SCISENM{label}", mean_sci_band, f"mean scistar sensitivity in {channel}")
    rss.setHdrValue(f"SCISENR{label}", rms_sci_band, f"mean scistar sensitivity rms in {channel}")
    log.info(f"Mean scistar sensitivity in {channel} : {mean_sci_band}")
    _record_sci_quality(rss._header, res_sci, channel)

    if plot:
        plt.ylabel(r"sensitivity [$\mathrm{(ergs/s/cm^2/\AA) / (e-/s/\AA)}$]")
        plt.xlabel(r"wavelength [\AA]")
        plt.ylim(1e-14, 0.1e-11)
        plt.semilogy()
        fig1.add_axes((0.1, 0.1, 0.8, 0.2))
        plt.plot([w[0], w[-1]], [0.05, 0.05], color="k", linewidth=1, linestyle="dotted")
        plt.plot([w[0], w[-1]], [-0.05, -0.05], color="k", linewidth=1, linestyle="dotted")
        plt.plot([w[0], w[-1]], [0.1, 0.1], color="k", linewidth=1, linestyle="dashed")
        plt.plot([w[0], w[-1]], [-0.1, -0.1], color="k", linewidth=1, linestyle="dashed")
        plt.plot(w, rms_sci / mean_sci)
        plt.plot(w, -rms_sci / mean_sci)
        plt.ylim(-0.2, 0.2)
        plt.ylabel("relative residuals")
        plt.xlabel(r"wavelength [\AA]")
        save_fig(plt.gcf(), product_path=in_rss, to_display=False, figure_path="qa", label="fluxcal_sciifu")

    # update sensitivity extension
    log.info(f'appending FLUXCAL_SCI table to {in_rss}')
    rss.set_fluxcal(fluxcal=res_sci, source='sci')
    rss.writeFitsData(in_rss)

    return res_sci, mean_sci, rms_sci, rss

# TODO: can be removed
def correct_tellurics(wave, std_spec, std_spec_orig, lsf, in_rss, chan, plot=False):
    """
    Do we need airmass correction?
    :param std_spec:
    :param lsf:
    :return:
    """
    if plot:
        plt.plot(wave, std_spec_orig, label='orig')
        plt.plot(wave, std_spec, label='interpolated')
        plt.legend()

    std_telluric_corrected = std_spec.copy()
    log.warning("Tellurics correction is not implemented yet. Skipping correction.")
    return std_telluric_corrected

    telluric_file = os.path.join(os.getenv("LVMCORE_DIR"), "etc", "skytable.fits")
    # telluric_lines = '/Users/jane/Science/LVMFluxCalib/notebooks/atmabs.txt'  # wavelength regions with Telluric
    # absorptions based on KPNO data (unknown source) with a 1% transmission threshold this file is used as a mask for
    # the fit of standard stars - from Alfredo.
    # https://github.com/desihub/desispec/blob/main/py/desispec/data/arc_lines/telluric_lines.txt
    # telluric_lines_tab = Table.read(telluric_lines, format='ascii.fixed_width_two_line')

    with fits.open(telluric_file) as hdul:
        data = hdul[1].data
        # hdr = hdul[1].header
    telluric_table = Table(data)
    telluric_table['lam'] *= 10
    tell_continuum = ndimage.filters.median_filter(telluric_table.as_array()['trans'], int(1500 / 1), mode="nearest")
    telluric_table['trans_norm'] = telluric_table['trans'] / tell_continuum

    # if chan == 'b':
    #     xlim = [3600,5800]
    # elif chan == 'r':
    #     xlim = [6850,7050]
    # elif chan == 'z':
    #     xlim = [7580,7720]

    # fig = plt.figure(figsize=(15, 10))
    # plt.subplot(211)
    # plt.plot(telluric_table['lam'], telluric_table['trans_norm'], label='normalized tellurics convolved with LVM LSF')
    # plt.xlabel('Wavelength, $\AA$')
    # plt.ylabel('Flux')
    # plt.xlim(xlim)
    # for mask_box in telluric_lines_tab:
    #     plt.axvspan((mask_box[0]), (mask_box[1]), alpha=0.2, color='grey')
    #
    # plt.subplot(212)
    # plt.plot(wave, std_spec)
    # plt.xlabel('Wavelength, $\AA$')
    # plt.ylabel('Flux')
    # plt.xlim(xlim)
    # for mask_box in telluric_lines_tab:
    #     plt.axvspan((mask_box[0]), (mask_box[1]), alpha=0.2, color='grey')

    # fig_path = in_rss[0]
    # fig_path = f"{fig_path.replace('lvm-hobject-b', 'lvm-hobject')}"
    # save_fig(plt.gcf(), product_path=fig_path, to_display=False, figure_path="qa/telluric_correction",
    #          label=f"matching_std{0}_tmp")

    return std_telluric_corrected


def correctTelluric_drp(in_rss, out_rss, telluric_spectrum, airmass="AIRMASS"):
    """
    Corrects the wavelength calibrated RSS for the effect of telluric absoroption using
    a transmission spectrum generated from a star.

    Parameters
    --------------
    in_rss : string
            Input RSS FITS file
    out_rss : string
            Output RSS FITS file with the corrected spectra
    telluric_spectrum : string
            FITS file of the telluric transmission spectrum
    airmass : string or string of float, optional with default: 'AIRMASS'
            Airmass for the target observation.
            Either a corresponding header keyword or a float value may be used.

    Examples
    ----------------
    user:> lvmdrp rss correctTelluric in_rss.fits out_rss.fits TELL_SPEC.fits
    user:> lvmdrp rss correctTelluric in_rss.fits out_rss.fits TELL_SPEC.fits  1.4
    """
    rss = loadRSS(in_rss)
    telluric = Spectrum1D()
    telluric.loadFitsData(telluric_spectrum)
    telluric._mask = None
    telluric._error = None

    try:
        airmass = rss.getHdrValue(airmass)
    except KeyError:
        airmass = float(airmass)
    if len(rss._wave.shape) == 1:
        telluric_resamp = telluric.resampleSpec(rss._wave)
        rss_corr = rss * (1.0 / (telluric_resamp ** (airmass)))

    elif len(rss._wave.shape) == 2:
        rss_corr = rss
        for i in range(len(rss._fibers)):
            spec = rss[i]
            telluric_resamp = telluric.resampleSpec(spec._wave)
            rss_corr[i] = spec * (1.0 / (telluric_resamp ** (airmass)))
    rss_corr.writeFitsData(out_rss)


# -------------------------------------------------------------------------------------------------
