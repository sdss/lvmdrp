#!/usr/bin/env python
# encoding: utf-8

import os
from copy import deepcopy as copy
from multiprocessing import Pool, cpu_count
from typing import List, Tuple, Dict

import matplotlib
import matplotlib.gridspec as gridspec
import numpy
import yaml
import warnings
import bottleneck as bn
from tqdm import tqdm
from astropy import units as u
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS
from astropy.stats import biweight_location, biweight_scale
from numpy import polynomial
from scipy import interpolate, ndimage

from lvmdrp.utils.decorators import skip_on_missing_input_path, skip_if_drpqual_flags
from lvmdrp.core.constants import CONFIG_PATH, ARC_LAMPS, REF_SKYLINES, SKYLINES_FIBERFLAT
from lvmdrp.core.cube import Cube
from lvmdrp.core.tracemask import TraceMask
from lvmdrp.core.image import loadImage
from lvmdrp.core.passband import PassBand
from lvmdrp.core.plot import (plt, create_subplots, save_fig,
                              plot_error,
                              plot_wavesol_coeffs, plot_wavesol_residuals,
                              plot_wavesol_spec, plot_wavesol_wave,
                              plot_wavesol_lsf,
                              slit)
from lvmdrp.core.rss import RSS, _read_pixwav_map, loadRSS, lvmFrame, lvmFFrame, lvmCFrame, lvmArc
from lvmdrp.core.spectrum1d import Spectrum1D, _spec_from_lines, _cross_match_float
from lvmdrp.core.fluxcal import galExtinct
from lvmdrp.utils import flatten
from lvmdrp import log


description = "Provides Methods to process Row Stacked Spectra (RSS) files"

__all__ = [
    "determine_wavelength_solution",
    "measure_arc_lines",
    "fit_wavelength_solution",
    "create_pixel_table",
    "combine_rsss",
    "checkPixTable_drp",
    "correctPixTable_drp",
    "resample_wavelength",
    "includePosTab_drp",
    "join_spec_channels"
]


DONE_PASS = "gi"
DONE_MAGS = numpy.asarray([22, 21])
DONE_LIMS = numpy.asarray([1.7, 5.0])


def _linear_model(pars, xdata):
    """simple linear model

    Parameters
    ----------
    pars : array_like
        2-tuple for slope and y-offset
    xdata : array_like
        x-values to evaluate the model

    Returns
    -------
    array_like
        evaluated linear model
    """
    return pars[0] * xdata + pars[1]


def _illumination_correction(fiberflat, apply_correction=True):
    # define fiberflat spectrograph id
    specid = int(fiberflat._header["SPEC"][-1])
    # load fibermap and select fibers
    fibermap = Table(fiberflat._slitmap)
    fibermap = fibermap[fibermap["spectrographid"] == specid]

    # define fiber IDs for each telescope
    sci_fibers = fibermap["ifulabel"] == f"Sci{specid}"
    skw_fibers = fibermap["ifulabel"] == f"SkyW{specid}"
    ske_fibers = fibermap["ifulabel"] == f"SkyE{specid}"
    std_fibers = fibermap["ifulabel"] == f"Std{specid}"

    # define data and set to NaN bad pixels
    data = copy(fiberflat._data)
    data[(fiberflat._mask)|(data <= 0)] = numpy.nan

    # compute median factors
    sci_factor = bn.nanmedian(data[sci_fibers, 1000:3000])
    skw_factor = bn.nanmedian(data[skw_fibers, 1000:3000])
    ske_factor = bn.nanmedian(data[ske_fibers, 1000:3000])
    std_factor = bn.nanmedian(data[std_fibers, 1000:3000])
    norm = numpy.mean([sci_factor, skw_factor, ske_factor, std_factor])
    sci_factor /= norm
    skw_factor /= norm
    ske_factor /= norm
    std_factor /= norm

    # apply correction if requested
    if apply_correction:
        fiberflat[sci_fibers] *= sci_factor
        fiberflat[skw_fibers] *= skw_factor
        fiberflat[ske_fibers] *= ske_factor
        fiberflat[std_fibers] *= std_factor

    return fiberflat, dict(zip(("Sci", "SkyW", "SkyE", "Std"), (sci_factor, skw_factor, ske_factor, std_factor)))


def _make_arcline_axes(display_plots, pixel, ref_lines, ifiber, unit="e-", ncols=3, fig_shape=(5,6)):
    nlines = len(pixel)
    nrows = int(numpy.ceil(nlines / ncols))
    fig, axs = create_subplots(to_display=display_plots,
                               nrows=nrows, ncols=ncols,
                               figsize=(fig_shape[0]*ncols, fig_shape[1]*nrows),
                               layout="tight")
    fig.suptitle(f"Gaussian fitting for fiber {ifiber}")
    fig.supylabel(f"Counts ({unit}/pixel)", fontsize="x-large")
    fig.supxlabel("X (pixel)", fontsize="x-large")
    for i, ax in zip(range(nlines), axs):
        ax.set_title(f"line {ref_lines[i]:.2f} (Ang)", fontsize="large")

    return fig, axs


def _get_exposed_std_rss(rss, ref_fibers=None, return_nonexposed=False, plot=False, threshold=0.1):
    """Returns exposed standard fibers given an RSS

    The exposed standard fiber is taken from the CALIBFIB header keyword when
    available. Otherwise, a standard fiber is considered exposed if its 99th
    flux percentile is above `threshold` times the median of the same
    statistic in the reference (science) fibers.

    Parameters
    ----------
    rss : lvmdrp.core.rss.RSS
        RSS object, either of a single spectrograph or stacked
    ref_fibers : array_like, optional
        reference fibers to test for illumination against, by default None
    return_nonexposed : bool, optional
        return non-exposed fibers as well, by default False
    plot : bool, optional
        if True, make plots showing standard fiber levels with respect to reference fibers
    threshold : float, optional
        fraction of the reference fibers level above which a standard fiber is exposed, by default 0.1

    Returns
    -------
    array_like
        list of indices of exposed standard fibers
    array_like
        list of indices of non-exposed standard fibers, only if `return_nonexposed==True`
    """
    # get standard fiber positions
    slitmap = rss._slitmap
    if rss._fibers != len(slitmap):
        slitmap = slitmap[slitmap["spectrographid"] == int(rss._header["SPEC"][-1])]
    std_fibers = numpy.where(slitmap["telescope"] == "Spec")[0]
    std_names = numpy.asarray(slitmap["orig_ifulabel"][std_fibers]).astype(str)

    calibfib = rss._header.get("CALIBFIB")
    if calibfib is not None and str(calibfib) in std_names:
        select_exposed = std_names == str(calibfib)
    else:
        # offset standard fibers to get science fibers
        if ref_fibers is None:
            ref_fibers = std_fibers + 5

        # calculate per-fiber levels
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            levels = numpy.nanpercentile(numpy.where(rss._mask, numpy.nan, rss._data) if rss._mask is not None else rss._data, q=99, axis=1)
        ref_level = bn.nanmedian(levels[ref_fibers])
        select_exposed = levels[std_fibers] > threshold * ref_level

        # make plots to show levels of standard fibers with respect to reference fibers
        if plot:
            fig, ax = plt.subplots(figsize=(15,5), layout="constrained")
            ax.axhline(ref_level, ls="--", lw=1, color="tab:blue", label="reference fibers")
            ax.axhline(threshold * ref_level, ls=":", lw=1, color="tab:red", label="threshold")
            ax.plot(numpy.arange(std_fibers.size), levels[std_fibers], "o", color="tab:purple")
            ax.set_xticks(numpy.arange(std_fibers.size))
            ax.set_xticklabels(std_names)
            ax.set_xlabel("Std. Fibers")
            ax.set_ylabel(f"99th percentile ({rss._header['BUNIT']})")
            ax.legend(loc=1)

    std_exposed_idx = std_fibers[select_exposed]
    if return_nonexposed:
        return std_exposed_idx, std_fibers[~select_exposed]
    return std_exposed_idx


def _mask_unlit_std_fibers(rss):
    """Masks non-exposed standard fibers so that they do not bias combinations of RSS frames"""
    exposed, nonexposed = _get_exposed_std_rss(rss, return_nonexposed=True)
    slitmap = rss._slitmap
    if rss._fibers != len(slitmap):
        slitmap = slitmap[slitmap["spectrographid"] == int(rss._header["SPEC"][-1])]
    log.info(f"  for expnum = {rss._header.get('EXPOSURE')} found {len(exposed)} exposed standard fibers: {slitmap['orig_ifulabel'][exposed].tolist()}")
    rss._data[nonexposed] = numpy.nan
    if rss._error is not None:
        rss._error[nonexposed] = numpy.nan
    if rss._mask is not None:
        rss._mask[nonexposed] = True
    return rss


def mergeRSS_drp(files_in, file_out, mergeHdr="1"):
    """
    Different RSS are merged into a common file by extending the number of fibers.

    Note that the number of spectral pixel need to be the same and that all input RSS
    must have the same extensions.

    Parameters
    ----------
    files_in : string
        Comma-separates name of RSS FITS files to be merged into a signal RSS
    file_out : string
        Name of the merged RSS FITS file
    mergeHdr : string of integer (0 or 1), optional with default: '1'
        Flag to indicate if the header of the input RSS files are also merger and stored
        in the merged RSS. 1 if yes, 0 if not

    Examples
    --------
    user:> lvmdrp rss mergeRSS RSS1.fits,RSS2.fits,RSS3.fits RSS_OUT.fits
    """

    files = files_in.split(",")

    for i in range(len(files)):
        if i == 0:
            rss = loadRSS(files[i])
        else:
            rss_add = loadRSS(files[i])
            if mergeHdr == "0":
                rss.append(rss_add, append_hdr=False)
            else:
                rss.append(rss_add, append_hdr=True)
    rss.writeFitsData(file_out)


def _get_reference_lines(lamps, camera):
    """Returns reference arc lines for the given set of lamps and camera

    Reads the pixel-wavelength map for the combination of lamps. If no such map
    exists, the maps for the individual lamps are read and concatenated.

    Parameters
    ----------
    lamps : set[str]
        Arc lamps (lower case) that were on
    camera : str
        Camera name (e.g., b1)

    Returns
    -------
    ref_fiber : int
        Reference fiber of the pixel-wavelength map
    pixel : numpy.ndarray
        Pixel positions of the reference lines
    ref_lines : numpy.ndarray
        Reference wavelengths of the lines
    use_line : numpy.ndarray
        Boolean selection of lines to use
    """
    ilamps = [lamp.lower() for lamp in ARC_LAMPS]
    lamps_label = "_".join(sorted(lamps, key=lambda x: ilamps.index(x)))
    _, ref_fiber, pixel, ref_lines, use_line = _read_pixwav_map(lamps_label, camera)
    # if no reference file for combined lamps exist, read individual files
    if ref_fiber is None:
        pixel_list, ref_lines_list, use_line_list = [], [], []
        for lamp in lamps:
            log.info(f"loading reference lines for {lamp = } in {camera = }")
            _, ref_fiber, pixel, ref_lines, use_line = _read_pixwav_map(lamp, camera)

            # remove masked lines
            pixel_list.append(pixel[use_line])
            ref_lines_list.append(ref_lines[use_line])
            use_line_list.append(use_line[use_line])

        # combine all reference lines into a long array
        pixel = numpy.concatenate(pixel_list)
        ref_lines = numpy.concatenate(ref_lines_list)
        use_line = numpy.concatenate(use_line_list)

        # a line in the maps of two lamps (e.g. neon lines in the HgNe map) is kept once
        _, first = numpy.unique(numpy.round(ref_lines, 3), return_index=True)
        if first.size < ref_lines.size:
            log.info(f"dropping {ref_lines.size - first.size} lines found in the maps of more than one lamp")
            keep = numpy.sort(first)
            pixel, ref_lines, use_line = pixel[keep], ref_lines[keep], use_line[keep]

    return ref_fiber, pixel, ref_lines, use_line


def _select_lamps_lines(pixel, ref_lines, use_line, lamps, camera, atol=0.1):
    """Selects the given reference lines that belong to the given lamps

    Lines are assigned to lamps by matching their wavelengths to the
    pixel-wavelength maps of each arc lamp. Lines not found in any of the maps
    are kept. If any of the given lamps has no map, all lines are kept.

    Parameters
    ----------
    pixel, ref_lines, use_line : numpy.ndarray
        Pixel positions, reference wavelengths and selection of the given lines
    lamps : set[str]
        Arc lamps (lower case) that were on
    camera : str
        Camera name (e.g., z1)
    atol : float, optional
        Tolerance (in Angstrom) for matching wavelengths, by default 0.1

    Returns
    -------
    pixel, ref_lines, use_line : numpy.ndarray
        Selected lines
    """
    in_lamps = numpy.zeros(ref_lines.size, dtype=bool)
    in_any = numpy.zeros(ref_lines.size, dtype=bool)
    for lamp in ARC_LAMPS:
        lamp = lamp.lower()
        _, lamp_fiber, _, lamp_lines, _ = _read_pixwav_map(lamp, camera)
        if lamp_fiber is None:
            if lamp in lamps:
                log.warning(f"no pixel-to-wavelength map for {lamp = } in {camera = }, using all given lines")
                return pixel, ref_lines, use_line
            continue
        match = numpy.isclose(ref_lines[:, None], lamp_lines[None], atol=atol).any(axis=1)
        in_any |= match
        if lamp in lamps:
            in_lamps |= match

    select = in_lamps | ~in_any
    log.info(f"selected {select.sum()} out of {select.size} given lines for {lamps = } in {camera = }")
    return pixel[select], ref_lines[select], use_line[select]


def _prepare_arc(arc, cont_niter, cont_thresh, cont_box_range):
    """Subtracts continuum, masks non-exposed standard fibers and invalid pixels in an extracted arc"""
    # subtract continuum
    if cont_niter > 0:
        log.info(f"fitting and subtracting continuum with parameters: {cont_niter = }, {cont_thresh = }, {cont_box_range = }")
        arc, _, _ = arc.subtract_continuum(niter=cont_niter, thresh=cont_thresh, median_box_range=cont_box_range)

    # mask std fibers since they are not regularly illuminated during arc exposures
    log.info("determining exposed standard fiber")
    arc = _mask_unlit_std_fibers(arc)

    # replace NaNs
    mask = arc._mask | numpy.isnan(arc._data) | numpy.isnan(arc._error)
    mask |= (arc._data < 0.0) | (arc._error <= 0.0)
    arc._data[mask] = 0.0
    arc._error[mask] = numpy.inf

    return arc


def _combine_arc_lines(flux, cent, fwhm, masked, min_fraction=0.5, min_lines=3):
    """Combines arc line measurements from several exposures

    A fiber keeps a line only if it was measured in at least ``min_fraction`` of the arcs able to
    measure that line, that is, the largest number of arcs measuring it in any fiber (all arcs when
    all lamps are on, fewer for arcs with single lamps). A line measured in only one or a few arcs
    is dropped from that fiber, so that a single wrong measurement cannot pull the fit.

    Line centroids of each exposure are first aligned per fiber to the median
    centroids across exposures, to remove relative shifts along the dispersion
    axis (e.g., thermal). The combined centroids are then shifted back by the
    median offset of the exposures, so that the wavelength zero point corresponds
    to the typical exposure. Only exposures with at least ``min_lines`` lines in
    the fiber count, because an offset from one or two lines is not reliable; if
    there is none, all exposures with lines in the fiber count. With the median,
    a single bad arc cannot move the zero point (e.g., an arc taken with a warm
    detector or after the instrument moved).

    Parameters
    ----------
    {flux, cent, fwhm} : numpy.ndarray
        Line fluxes, centroids and FWHMs with shape (narcs, nfibers, nlines)
    masked : numpy.ndarray
        Boolean mask of lines with shape (narcs, nfibers, nlines)
    min_fraction : float, optional
        Smallest fraction of the arcs able to measure a line in which a fiber must have measured it
        for the line to be kept in that fiber, by default 0.5
    min_lines : int, optional
        Smallest number of lines an arc must have measured in a fiber for its offset to count in the
        zero point of that fiber, by default 3

    Returns
    -------
    {flux, cent, fwhm} : numpy.ndarray
        Combined line fluxes, centroids and FWHMs with shape (nfibers, nlines)
    masked : numpy.ndarray
        Combined mask with shape (nfibers, nlines)
    offsets : numpy.ndarray
        Centroid offsets (in pixels) of each exposure and fiber with shape (narcs, nfibers)
    """
    # drop the lines a fiber measured in fewer than min_fraction of the arcs able to measure them
    measured = ~masked & numpy.isfinite(cent)
    count = measured.sum(axis=0)
    needed = numpy.maximum(numpy.ceil(min_fraction * count.max(axis=0)), 1)
    rare = (count > 0) & (count < needed[None, :])
    if rare.any():
        log.info(f"dropping {rare.sum()} of {(count > 0).sum()} fiber lines, measured in fewer than {min_fraction:.0%} "
                 f"of the arcs able to measure them")
    masked = masked | rare[None, :, :]

    flux = numpy.where(masked, numpy.nan, flux)
    cent = numpy.where(masked, numpy.nan, cent)
    fwhm = numpy.where(masked, numpy.nan, fwhm)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        ref_cent = bn.nanmedian(cent, axis=0)
        offsets = bn.nanmedian(cent - ref_cent[None], axis=2)

        # zero point: median offset of the arcs with enough lines in the fiber (any lines if there is no such arc)
        nmeasured = numpy.isfinite(cent).sum(axis=2)
        counts = nmeasured >= min_lines
        counts = numpy.where(counts.any(axis=0)[None], counts, nmeasured > 0)
        zero_point = numpy.nan_to_num(bn.nanmedian(numpy.where(counts, offsets, numpy.nan), axis=0), nan=0.0)
        offsets = numpy.nan_to_num(offsets, nan=0.0)

        cent = bn.nanmedian(cent - offsets[:, :, None], axis=0) + zero_point[:, None]
        fwhm = bn.nanmedian(fwhm, axis=0)
        flux = bn.nanmedian(flux, axis=0)

    masked = numpy.isnan(flux) | numpy.isnan(cent) | numpy.isnan(fwhm)
    return flux, cent, fwhm, masked, offsets


def _correct_lines_from_neighbors(ref_lines, flux, cent, fwhm, masked, blocks=None, nneighbors=4, nsigma=6.0, min_shift=0.15,
                                  poly_disp=6):
    """Corrects line positions that do not agree with the same line in the neighboring fibers

    The position of each line is predicted from a straight line (median of the slopes between pairs) through
    the closest fibers of the same fiber block, after removing the offset of the fiber (median over its lines).
    A measured position is replaced if it is off by more than ``nsigma`` times the scatter of that line in all
    fibers, and more than ``min_shift``. A line missing in a fiber (masked) but measured in its neighbors is
    filled in. A line measured in a fiber but in none of its neighbors is dropped: it is usually a false detection
    where the line falls on bad pixels (e.g., Ne 6598.95 on the bad columns of r2). The predicted position is used instead of rejecting the line, because without its first or last
    line the solution is extrapolated, with errors several times larger.

    The neighbors can be the wrong ones. A predicted position is used only if it does not spoil the fit of the
    solution to the lines of the fiber: the RMS can grow at most to twice its value, or to 0.02 Angstrom. (A wrong
    first or last line hardly changes the RMS, so the fit alone cannot tell which of the two positions is right.)

    Parameters
    ----------
    ref_lines : numpy.ndarray
        Reference wavelengths, shape (nlines,)
    flux, cent, fwhm, masked : numpy.ndarray
        Combined line measurements and their mask, shape (nfibers, nlines)
    blocks : array_like, optional
        Fiber block of each fiber. By default all fibers are taken as one block
    nneighbors : int, optional
        Number of fibers used on each side, by default 4. At least 4 of them must have measured the line
    nsigma, min_shift : float, optional
        Disagreement for a line to be replaced, in units of its scatter and in pixels, by default 6 and 0.15
    poly_disp : int, optional
        Degree of the wavelength solution, by default 6. Fibers with too few lines to fit it are left as they are

    Returns
    -------
    flux, cent, fwhm, masked : numpy.ndarray
        Corrected line measurements, where the lines corrected have the median flux and FWHM of the neighbors
    replaced, filled, dropped : numpy.ndarray[bool]
        Lines replaced, filled in and dropped, shape (nfibers, nlines)
    """
    flux, cent, fwhm, masked = flux.copy(), cent.copy(), fwhm.copy(), masked.copy()
    measured = numpy.where(masked, numpy.nan, cent).astype(float)
    nfibers, nlines = measured.shape
    blocks = numpy.zeros(nfibers, dtype=int) if blocks is None else numpy.asarray(blocks)
    poly_disp = abs(poly_disp)
    enough = numpy.isfinite(measured).sum(axis=1) > poly_disp + 1

    def _rms(positions):
        good = numpy.isfinite(positions)
        poly = polynomial.Polynomial.fit(positions[good], ref_lines[good], deg=poly_disp)
        return numpy.sqrt(numpy.mean((poly(positions[good]) - ref_lines[good]) ** 2))

    # closest fibers of each fiber, and the lines it measured alone among those with enough lines
    neighbors = {}
    dropped = numpy.zeros_like(masked)
    for i in numpy.flatnonzero(enough):
        near = numpy.arange(max(0, i - nneighbors), min(nfibers, i + nneighbors + 1))
        near = near[(near != i) & (blocks[near] == blocks[i])]
        if near.size >= 4:
            neighbors[i] = near
        live = near[enough[near]]
        if live.size >= 4:
            alone = numpy.isfinite(measured[i]) & ~numpy.isfinite(measured[live]).any(axis=0)
            if numpy.isfinite(measured[i]).sum() - alone.sum() > poly_disp + 1:
                dropped[i] = alone
    measured[dropped] = numpy.nan
    masked = masked | dropped

    predicted = numpy.full(measured.shape, numpy.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for i, near in neighbors.items():
            pos, dist = measured[near], (near - i)[:, None].astype(float)
            a, b = numpy.triu_indices(near.size, 1)
            slope = numpy.nanmedian((pos[a] - pos[b]) / (dist[a] - dist[b]), axis=0)
            pred = numpy.nanmedian(pos - slope * dist, axis=0)
            pred[numpy.isfinite(pos).sum(axis=0) < 4] = numpy.nan
            predicted[i] = pred + numpy.nanmedian(measured[i] - pred)
        shift = numpy.abs(measured - predicted)
        scatter = 1.4826 * numpy.nanmedian(shift, axis=0)

    wrong = shift > numpy.maximum(nsigma * scatter, min_shift)
    missing = numpy.isnan(measured) & numpy.isfinite(predicted)
    replaced, filled = numpy.zeros_like(masked), numpy.zeros_like(masked)
    for i in numpy.flatnonzero((wrong | missing).any(axis=1)):
        position = measured[i].copy()
        # wrong lines first, starting with the largest disagreement
        lines = sorted(numpy.flatnonzero(wrong[i]), key=lambda j: -shift[i, j]) + list(numpy.flatnonzero(missing[i]))
        for j in lines:
            trial = position.copy()
            trial[j] = predicted[i, j]
            if _rms(trial) < max(2 * _rms(position), 0.02):
                position = trial
                (replaced if wrong[i, j] else filled)[i, j] = True
        for j in numpy.flatnonzero(replaced[i] | filled[i]):
            near = neighbors[i][~masked[neighbors[i], j]]
            cent[i, j] = position[j]
            flux[i, j], fwhm[i, j] = numpy.nanmedian(flux[near, j]), numpy.nanmedian(fwhm[near, j])

    masked = masked & ~filled
    return flux, cent, fwhm, masked, replaced, filled, dropped


def _get_poly_cls(kind, header=None):
    """Returns the numpy polynomial class for the given kind, falling back to 'poly' for invalid kinds"""
    classes = {"poly": polynomial.Polynomial, "legendre": polynomial.Legendre, "chebyshev": polynomial.Chebyshev}
    if kind not in classes:
        log.warning(f"invalid polynomial kind '{kind}'. Falling back to 'poly'")
        if header is not None:
            header.add_comment(f"invalid polynomial kind '{kind}'. Falling back to 'poly'")
        kind = "poly"
    return classes[kind]


def _get_arc_lamps(arc):
    """Returns the set of arc lamps (lower case) that were on during the given arc exposure"""
    onlamp = ["ON", True, 'T', 1]
    return {lamp.lower() for lamp in ARC_LAMPS if arc._header.get(lamp, "OFF") in onlamp}


def _measure_arc(arc, qa_path, ref_fiber=319, pixel=[], ref_lines=[], use_line=[],
                 cont_niter=3, cont_thresh=0.999, cont_box_range=(50, 300),
                 cc_correction=True, cc_max_shift=30, cc_guess=(1.0, 0.0), cc_max_stretch=0.05,
                 aperture=12, fwhm_guess=3.0, bg_guess=0.0,
                 flux_range=[100.0, numpy.inf], cent_range=[-2.0, 2.0], fwhm_range=[1.5, 4.5], bg_range=[-1e3, 1e4],
                 negative=False, plot_fibers=[], display_plots=False):
    """Measures the arc lines in a single extracted arc

    The cross-correlation searches stretches within a factor 1 +/- ``cc_max_stretch``
    and shifts within ``cc_max_shift`` pixels of ``cc_guess`` (stretch, shift).

    Returns
    -------
    ref_lines : numpy.ndarray
        Reference wavelengths of the measured lines, sorted by pixel position
    flux, cent_wave, fwhm, masked, bkg : numpy.ndarray
        Line fluxes, centroids, FWHMs (pixels), rejection mask and local backgrounds, shape (nfibers, nlines)
    parc : lvmdrp.core.rss.RSS
        Continuum subtracted arc used in the line measurements
    pixel : numpy.ndarray
        Guess pixel positions of the lines after cross-correlation correction
    mhat, bhat : float
        Stretch and shift of the cross-correlation correction
    """
    camera = arc._header["CCD"]
    lamps = _get_arc_lamps(arc)
    if len(lamps) == 0:
        raise ValueError(f"no arc lamps were on during exposure {arc._header.get('EXPOSURE')}")

    parc = _prepare_arc(copy(arc), cont_niter, cont_thresh, cont_box_range)
    unit = parc._header["BUNIT"]

    # read reference lines for the lamps in this arc
    if len(pixel) == 0 or len(ref_lines) == 0 or len(use_line) == 0:
        ref_fiber_, pixel, ref_lines, use_line = _get_reference_lines(lamps, camera)
    else:
        log.info(f"using given reference lines: {ref_lines}")
        ref_fiber_ = ref_fiber
        pixel, ref_lines, use_line = _select_lamps_lines(numpy.asarray(pixel), numpy.asarray(ref_lines), numpy.asarray(use_line, dtype=bool), lamps, camera)

    # remove bad lines and sort them by pixel position
    sort = numpy.argsort(pixel[use_line])
    pixel, ref_lines = pixel[use_line][sort], ref_lines[use_line][sort]

    # apply cc correction to lines if needed
    mhat, bhat = 1.0, 0.0
    if cc_correction or ref_fiber != ref_fiber_:
        log.info(f"running cross matching on all {pixel.size} identified lines")
        # the lines are moved to the guess, and the cross-match finds the remaining stretch and shift
        stretch_guess, shift_guess = cc_guess
        pix_spec = _spec_from_lines(stretch_guess * pixel + shift_guess, sigma=2.5/2.354, wavelength=parc._pixels)

        # cross-match spectrum and pixwav map
        stretch_min, stretch_max, stretch_steps = 1.0 - cc_max_stretch, 1.0 + cc_max_stretch, 10000
        cc, bhat, mhat = _cross_match_float(
            ref_spec=pix_spec,
            obs_spec=parc._data[ref_fiber],
            stretch_factors=numpy.linspace(stretch_min, stretch_max, stretch_steps),
            shift_range=[-cc_max_shift, cc_max_shift],
            normalize_spectra=False,
        )
        if mhat == stretch_min or mhat == stretch_max:
            log.warning(f"boundary of stretch factors: {mhat = } ({stretch_min, stretch_max = })")
        mhat, bhat = mhat * stretch_guess, mhat * shift_guess + bhat
        log.info(f"max CC = {cc:.2f} for strech = {mhat:.8f} and shift = {bhat:.8f}")

    # correct initial pixel map by shifting
    pixel = mhat * pixel + bhat

    if negative:
        log.info("flipping arc along flux direction")
        parc = -1 * parc + bn.nanmedian(parc._data)

    # measure the ARC lines with individual Gaussian across the CCD
    log.info(f"fitting arc lines for each fiber for {ref_fiber = } with parameter ranges:")
    log.info(f"   {flux_range = } {unit}")
    log.info(f"   {cent_range = } pixel")
    log.info(f"   {fwhm_range = } pixel")
    log.info(f"   {bg_range   = } {unit}")
    axs_fibers = {}
    for ifiber in [ref_fiber] + list(plot_fibers):
        axs_fibers[ifiber] = _make_arcline_axes(display_plots, pixel=pixel, ref_lines=ref_lines, ifiber=ifiber)
    _, flux, cent_wave, fwhm, masked, bkg = parc.measureArcLines(
        ref_fiber,
        pixel,
        aperture=aperture,
        fwhm_guess=fwhm_guess,
        bg_guess=bg_guess,
        flux_range=flux_range,
        cent_range=cent_range,
        fwhm_range=fwhm_range,
        bg_range=bg_range,
        axs=axs_fibers,
        return_bg=True,
    )
    for ifiber, (fig, axs) in axs_fibers.items():
        save_fig(fig, product_path=qa_path, to_display=display_plots, figure_path="qa", label=f"lines_fitting_{ifiber:04d}")

    parc.setHdrValue(f"HIERARCH {camera} WAVE CC STRETCH", mhat, "Arc lines CC stretch")
    parc.setHdrValue(f"HIERARCH {camera} WAVE CC SHIFT", bhat, "Arc lines CC shift [pix]")
    parc.setHdrValue(f"HIERARCH {camera} WAVE REFFIB", ref_fiber, "Arc lines reference fiber")
    parc.setHdrValue(f"HIERARCH {camera} WAVE APERTURE", aperture, "Arc lines fitting window [pix]")

    return ref_lines, flux, cent_wave, fwhm, masked, bkg, parc, pixel, mhat, bhat


def _fit_wavelength_lsf(ref_lines, flux, cent_wave, fwhm, masked, pixels, header, qa_path,
                        ref_fiber=319, flux_range=[100.0, numpy.inf],
                        poly_disp=6, poly_fwhm=4, poly_cros=0, poly_kinds=['poly', 'poly', 'poly'],
                        arc=None, pixel=None, aperture=12, mhat=1.0, bhat=0.0, display_plots=False):
    """Fits wavelength and LSF polynomial solutions to the given arc lines measurements

    Parameters
    ----------
    ref_lines : numpy.ndarray
        Reference wavelengths of the lines, shape (nlines,)
    flux, cent_wave, fwhm, masked : numpy.ndarray
        Line fluxes, centroids, FWHMs (pixels) and rejection mask, shape (nfibers, nlines)
    pixels : numpy.ndarray
        Pixel array along the dispersion axis
    header : astropy.io.fits.Header
        Header to update with the fitting statistics and to use in the output traces
    qa_path : str
        Product path used to name the QA plots
    arc, pixel, aperture, mhat, bhat : optional
        Arc RSS and reference lines guess positions used in the reference spectrum QA plot

    Returns
    -------
    wave_trace, fwhm_trace : lvmdrp.core.tracemask.TraceMask
        Wavelength and LSF (FWHM in Angstrom) traces
    fwhm_wave : numpy.ndarray
        FWHM of the lines in Angstrom, shape (nfibers, nlines)
    """
    # convert parameters to the correct type
    kind_disp, kind_fwhm, kind_cros = poly_kinds.split(",") if isinstance(poly_kinds, str) else poly_kinds

    nfibers, nlines = cent_wave.shape
    fibers = numpy.arange(nfibers)
    cent_wave = numpy.where(masked, numpy.nan, cent_wave)
    fwhm = numpy.where(masked, numpy.nan, fwhm)

    # setup storage array
    wave_coeffs = numpy.zeros((nfibers, numpy.abs(poly_disp) + 1))
    lsf_coeffs = numpy.zeros((nfibers, numpy.abs(poly_fwhm) + 1))
    wave_sol = numpy.zeros((nfibers, pixels.size), dtype=numpy.float32)
    wave_rms = numpy.zeros(nfibers, dtype=numpy.float32)
    lsf_sol = numpy.zeros((nfibers, pixels.size), dtype=numpy.float32)
    lsf_rms = numpy.zeros(nfibers, dtype=numpy.float32)

    # smooth the FWHM values for each ARC line in cross-dispersion direction
    if poly_cros != 0:
        log.info(f"smoothing FWHM of guess lines along cross-dispersion axis using {poly_cros}-deg polynomials")
        cros_cls = _get_poly_cls(kind_cros, header)
        for i in range(nlines):
            select = numpy.logical_and(numpy.logical_not(masked[:, i]), flux[:, i] > flux_range[0])
            fwhm_med = ndimage.median_filter(numpy.fabs(fwhm[select, i]), 4)
            try:
                poly = cros_cls.fit(fibers[select], fwhm_med, deg=poly_cros)
            except (ValueError, numpy.linalg.LinAlgError) as e:
                log.error(f'Failed to fit {kind_cros} for arc line {i}: {e}')
                continue
            fwhm[:, i] = poly(fibers)

    # Determine the wavelength solution
    log.info(f"fitting wavelength using {poly_disp}-deg polynomials")
    wave_cls = _get_poly_cls(kind_disp, header)
    good_fibers = numpy.ones(nfibers, dtype="bool")
    for i in fibers:
        good_lines = ~masked[i]
        if good_lines.sum() <= poly_disp + 1:
            log.warning(f"fiber {i} has {good_lines.sum()} (< {poly_disp + 1 = }) good lines")
            header.add_comment(f"fiber {i} has {good_lines.sum()} (< {poly_disp + 1 = }) good lines")
            good_fibers[i] = False
            continue

        wave_poly = wave_cls.fit(cent_wave[i, good_lines], ref_lines[good_lines], deg=poly_disp)

        wave_coeffs[i, :] = wave_poly.convert().coef
        wave_sol[i, :] = wave_poly(pixels)
        wave_rms[i] = bn.nanstd(wave_poly(cent_wave[i, good_lines]) - ref_lines[good_lines])

    if not good_fibers.any():
        raise ValueError(f"no fibers with enough good lines (> {poly_disp + 1}) to fit wavelength solutions")

    log.info(
        "finished wavelength fitting with median "
        f"RMS = {bn.nanmedian(wave_rms):g} Angstrom "
        f"({bn.nanmedian(wave_rms[:,None]/numpy.diff(wave_sol, axis=1)):g} pix)"
    )

    # Determine LSF solution
    log.info(f"fitting LSF solutions using {poly_fwhm}-deg polynomials")
    fwhm_cls = _get_poly_cls(kind_fwhm, header)

    # Estimate the spectral resolution pattern
    dwave = numpy.fabs(numpy.gradient(wave_sol, axis=1))
    fwhm_wave = numpy.ones_like(fwhm) * numpy.nan
    for i in fibers:
        good_lines = ~masked[i]
        if good_lines.sum() <= poly_fwhm + 1:
            log.warning(f"fiber {i} has {good_lines.sum()} (< {poly_fwhm + 1 = }) good lines")
            header.add_comment(f"fiber {i} has {good_lines.sum()} (< {poly_fwhm + 1 = }) good lines")
            good_fibers[i] = False
            continue

        # evaluate pixel width in measured arc line positions
        dw = numpy.interp(cent_wave[i, good_lines], pixels, dwave[i])
        fwhm_wave[i, good_lines] = dw * fwhm[i, good_lines]

        fwhm_poly = fwhm_cls.fit(cent_wave[i, good_lines], fwhm_wave[i, good_lines], deg=poly_fwhm)

        lsf_coeffs[i, :] = fwhm_poly.convert().coef
        lsf_sol[i, :] = fwhm_poly(pixels)
        lsf_rms[i] = bn.nanstd(fwhm_wave[i, good_lines] - fwhm_poly(cent_wave[i, good_lines]))

    log.info(
        "finished LSF fitting with median "
        f"RMS = {bn.nanmedian(lsf_rms):g} Angstrom "
        f"({bn.nanmedian(lsf_rms[:,None]/numpy.gradient(wave_sol, axis=1)):g} pix)"
    )

    # create plot of reference spectrum and wavelength fitting residuals
    fig, (ax_spec, ax_res) = create_subplots(to_display=display_plots, nrows=2, ncols=1, sharex=True, figsize=(15, 7), layout="constrained")
    ax_res = plot_wavesol_residuals(ref_fiber, ref_waves=ref_lines,
                                lines_pixels=cent_wave, poly_cls=wave_cls,
                                coeffs=wave_coeffs, ax=ax_res, labels=True)
    if arc is not None:
        ax_spec = plot_wavesol_spec(ref_fiber, ref_pixels=pixel if pixel is not None else cent_wave[ref_fiber],
                                    aperture=aperture, mhat=mhat, bhat=bhat, arc=arc, ax=ax_spec, labels=True)
    save_fig(fig, product_path=qa_path, to_display=display_plots, figure_path="qa", label="residuals_wave")

    # plot wavelength fitting minus linear term
    fig_wave = plt.figure(figsize=(16, 10), layout="constrained")
    gs = gridspec.GridSpec(10, poly_disp + 1, figure=fig_wave)

    ax_sol_wave = fig_wave.add_subplot(gs[:5, :])
    ax_sol_wave = plot_wavesol_wave(xpix=pixels, ref_waves=ref_lines,
                                    lines_pixels=cent_wave, wave_poly=wave_cls,
                                    wave_coeffs=wave_coeffs, ax=ax_sol_wave, labels=True)

    ax_coe_wave, ax_coe_lsf = [], []
    for i in range(poly_disp + 1):
        ax_coe_wave.append(fig_wave.add_subplot(gs[5:, i], sharey=None if i == 0 else ax_coe_wave[-1]))
        ax_coe_wave[-1].tick_params(labelleft=i == 0)
    ax_coe_wave = plot_wavesol_coeffs(fibers[good_fibers], coeffs=wave_coeffs[good_fibers], axs=ax_coe_wave, labels=True)
    save_fig(fig_wave, product_path=qa_path, to_display=display_plots, figure_path='qa', label="fit_wave")

    # plot LSF fitting minus linear term
    fig_lsf = plt.figure(figsize=(16, 10), layout="constrained")
    gs = gridspec.GridSpec(10, poly_fwhm + 1, figure=fig_lsf)

    ax_sol_lsf = fig_lsf.add_subplot(gs[:5, :])
    ax_sol_lsf = plot_wavesol_lsf(xpix=pixels, lsf=fwhm, lines_pixels=cent_wave,
                                  wave_poly=wave_cls, wave_coeffs=wave_coeffs, lsf_poly=fwhm_cls,
                                  lsf_coeffs=lsf_coeffs, ax=ax_sol_lsf, labels=True)

    for i in range(poly_fwhm + 1):
        ax_coe_lsf.append(fig_lsf.add_subplot(gs[5:, i], sharey=None if i == 0 else ax_coe_lsf[-1]))
        ax_coe_lsf[-1].tick_params(labelleft=i == 0)
    ax_coe_lsf = plot_wavesol_coeffs(fibers[good_fibers], coeffs=lsf_coeffs[good_fibers], axs=ax_coe_lsf, color="tab:red", labels=True)
    save_fig(fig_lsf, product_path=qa_path, to_display=display_plots, figure_path='qa', label="fit_lsf")

    # update header
    camera = header.get("CCD", "")
    header[f"HIERARCH {camera} WAVE DISP POLY"] = (poly_disp, "Order of the dispersion polynomial")
    header[f"HIERARCH {camera} WAVE DISP RMS MEDIAN"] = (bn.nanmedian(wave_rms), "Median RMS of disp sol")
    header[f"HIERARCH {camera} WAVE DISP RMS MIN"] = (bn.nanmin(wave_rms), "Min RMS of disp sol")
    header[f"HIERARCH {camera} WAVE DISP RMS MAX"] = (bn.nanmax(wave_rms), "Max RMS of disp sol")
    header[f"HIERARCH {camera} WAVE FWHM POLY"] = (poly_fwhm, "Order of the resolution polynomial")
    header[f"HIERARCH {camera} WAVE FWHM RMS MEDIAN"] = (bn.nanmedian(lsf_rms), "Median RMS of FWHM sol")
    header[f"HIERARCH {camera} WAVE FWHM RMS MIN"] = (bn.nanmin(lsf_rms), "Min RMS of FWHM sol")
    header[f"HIERARCH {camera} WAVE FWHM RMS MAX"] = (bn.nanmax(lsf_rms), "Max RMS of FWHM sol")

    mask = numpy.zeros((nfibers, pixels.size), dtype=bool)
    mask[(~good_fibers)|(wave_coeffs==0).all(axis=1)] = True
    wave_trace = TraceMask(data=wave_sol, mask=mask, coeffs=wave_coeffs, header=header.copy())
    wave_trace._samples = Table(data=cent_wave, names=ref_lines)
    wave_trace._header["IMAGETYP"] = "wave"
    mask = numpy.zeros((nfibers, pixels.size), dtype=bool)
    mask[(~good_fibers)|(lsf_coeffs==0).all(axis=1)] = True
    fwhm_trace = TraceMask(data=lsf_sol, mask=mask, coeffs=lsf_coeffs, header=header.copy())
    fwhm_trace._samples = Table(data=fwhm, names=ref_lines)
    fwhm_trace._header["IMAGETYP"] = "lsf"

    wave_trace.interpolate_coeffs()
    fwhm_trace.interpolate_coeffs()
    wave_trace.eval_coeffs()
    fwhm_trace.eval_coeffs()

    return wave_trace, fwhm_trace, fwhm_wave


def _combine_lvmarcs_lines(lvmarcs):
    """Returns the measured lines of several lvmArc objects in the union of their reference lines

    Returns
    -------
    ref_lines : numpy.ndarray
        Union of the reference wavelengths, sorted by the median line position
    flux, cent, fwhm, masked : numpy.ndarray
        Line measurements with shape (narcs, nfibers, nlines). Lines missing in an arc are masked
    """
    lines = [lvmarc.get_lines() for lvmarc in lvmarcs]
    ref_lines = numpy.unique(numpy.concatenate([alines[0] for alines in lines]))
    line_index = {wave: j for j, wave in enumerate(ref_lines)}

    narcs, nfibers, nlines = len(lvmarcs), lvmarcs[0]._fibers, ref_lines.size
    flux = numpy.full((narcs, nfibers, nlines), numpy.nan, dtype=numpy.float32)
    cent = numpy.full((narcs, nfibers, nlines), numpy.nan, dtype=numpy.float32)
    fwhm = numpy.full((narcs, nfibers, nlines), numpy.nan, dtype=numpy.float32)
    masked = numpy.ones((narcs, nfibers, nlines), dtype=bool)
    for iarc, (aref_lines, acent, afwhm, aflux, amask) in enumerate(lines):
        icols = [line_index[wave] for wave in aref_lines]
        cent[iarc][:, icols] = acent
        fwhm[iarc][:, icols] = afwhm
        flux[iarc][:, icols] = aflux
        masked[iarc][:, icols] = amask

    # sort lines by position
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        sort = numpy.argsort(bn.nanmedian(numpy.where(masked, numpy.nan, cent).reshape(-1, nlines), axis=0))
    return ref_lines[sort], flux[..., sort], cent[..., sort], fwhm[..., sort], masked[..., sort]


def _find_warm_arcs(lvmarcs, max_temperature=-80.0):
    """Finds the arcs taken while the detector was warm

    The detectors are normally at -90 to -115 degrees Celsius. In a warm one the dark current saturates the
    frame, and the few lines that can be measured are at the wrong positions. Arcs without a temperature in
    their header are not judged. If all the arcs are warm they are all kept, with a warning.

    Parameters
    ----------
    lvmarcs : list[lvmdrp.core.rss.lvmArc]
        Arcs with line measurements, all of the same camera
    max_temperature : float, optional
        Highest detector temperature (``CCDTEMP1``) of a good arc in degrees Celsius, by default -80

    Returns
    -------
    numpy.ndarray[bool]
        Arcs to leave out, shape (narcs,)
    """
    temperatures = numpy.full(len(lvmarcs), numpy.nan)
    for iarc, lvmarc in enumerate(lvmarcs):
        try:
            temperatures[iarc] = float(lvmarc._header.get("CCDTEMP1"))
        except (TypeError, ValueError):
            pass

    warm = temperatures > max_temperature
    keep_all = warm.all()
    for iarc in numpy.flatnonzero(warm):
        log.warning(f"arc {lvmarcs[iarc]._header.get('EXPOSURE')} was taken with a warm detector "
                    f"({temperatures[iarc]:+.0f} C), {'kept in' if keep_all else 'left out of'} the combination")
    if keep_all:
        log.warning("all the arcs were taken with a warm detector: keeping all")
        warm[:] = False
    return warm


def _check_arcs(lvmarcs, min_lines_fraction=0.5, warn_shift=0.25, max_shift=0.5, max_reject=1/3, min_lines=3):
    """Finds the arcs that do not agree with the others of the same set

    Two quantities are compared:

    - the number of lines measured in all fibers, with the median of the arcs taken with the same lamps
      and exposure time (at least three, and at least one line per fiber on average, otherwise not judged)
    - the shift along the dispersion axis (median over fibers), with the median of all the arcs (at least three)

    An arc is rejected if it measured fewer than ``min_lines_fraction`` of the lines or is shifted by more than
    ``max_shift``. Smaller shifts, above ``warn_shift``, are only reported. If more than ``max_reject`` of the arcs
    would be rejected it is not clear which ones are wrong, so all are kept, with a warning.

    Parameters
    ----------
    lvmarcs : list[lvmdrp.core.rss.lvmArc]
        Arcs with line measurements, all of the same camera
    min_lines_fraction : float, optional
        Smallest fraction of the expected number of lines, by default 0.5
    warn_shift, max_shift : float, optional
        Shifts in pixels above which an arc is reported and rejected, by default 0.25 and 0.5
    max_reject : float, optional
        Largest fraction of the arcs that can be rejected, by default 1/3
    min_lines : int, optional
        Smallest number of lines in a fiber to use its shift, by default 3

    Returns
    -------
    rejected : numpy.ndarray[bool]
        Arcs to leave out, shape (narcs,)
    fractions, shifts : numpy.ndarray
        Fraction of the expected lines and shift in pixels of each arc, NaN where not judged, shape (narcs,)
    """
    narcs = len(lvmarcs)
    fractions, shifts = numpy.full(narcs, numpy.nan), numpy.full(narcs, numpy.nan)
    if narcs < 3:
        return numpy.zeros(narcs, dtype=bool), fractions, shifts

    _, _, cent, _, masked = _combine_lvmarcs_lines(lvmarcs)
    cent = numpy.where(masked, numpy.nan, cent)
    nmeasured = numpy.isfinite(cent).sum(axis=2)

    nlines = nmeasured.sum(axis=1)
    setups = [(frozenset(_get_arc_lamps(lvmarc)), lvmarc._header.get("EXPTIME")) for lvmarc in lvmarcs]
    for setup in set(setups):
        same = numpy.array([other == setup for other in setups])
        expected = numpy.median(nlines[same])
        if same.sum() >= 3 and expected >= cent.shape[1]:
            fractions[same] = nlines[same] / expected

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        offsets = bn.nanmedian(cent - bn.nanmedian(cent, axis=0)[None], axis=2)
        shifts = bn.nanmedian(numpy.where(nmeasured >= min_lines, offsets, numpy.nan), axis=1)
        if numpy.isfinite(shifts).sum() >= 3:
            shifts = shifts - bn.nanmedian(shifts)
        else:
            shifts[:] = numpy.nan

    rejected = (fractions < min_lines_fraction) | (numpy.abs(shifts) > max_shift)
    suspect = rejected | (numpy.abs(shifts) > warn_shift)
    keep_all = rejected.sum() > max_reject * narcs
    for iarc in numpy.flatnonzero(suspect):
        action = "left out of" if rejected[iarc] and not keep_all else "kept in"
        log.warning(f"arc {lvmarcs[iarc]._header.get('EXPOSURE')} does not agree with the others, {action} the combination: "
                    f"{fractions[iarc]:.0%} of the expected lines, shifted by {shifts[iarc]:+.2f} pixel")
    if keep_all:
        log.warning(f"{rejected.sum()} of {narcs} arcs do not agree with the others, not clear which are wrong: keeping all")
        rejected[:] = False
    return rejected, fractions, shifts


def _make_lvmarc(arc, ref_lines, cent_wave, fwhm, flux, masked, bkg=None, wave_trace=None, lsf_trace=None, header=None):
    """Returns an lvmArc from a continuum subtracted arc (see `_prepare_arc`) and its line measurements"""
    return lvmArc(data=arc._data, error=arc._error, mask=arc._mask, header=header if header is not None else arc._header,
                  ref_wave=ref_lines, cent_line=cent_wave, fwhm_line=fwhm, flux_line=flux, mask_line=masked, bkg_line=bkg,
                  wave_trace=wave_trace, lsf_trace=lsf_trace, slitmap=arc._slitmap)


def _measure_and_fit_arc(arc, qa_path, measure_kws, fit_kws, display_plots=False):
    """Measures lines in a single arc and fits its wavelength/LSF solutions, returning an lvmArc"""
    ref_lines, flux, cent_wave, fwhm, masked, bkg, parc, pixel, mhat, bhat = _measure_arc(
        arc, qa_path=qa_path, display_plots=display_plots, **measure_kws)

    # fit individual wavelength/LSF solutions
    header = parc._header.copy()
    try:
        wave_trace, lsf_trace, _ = _fit_wavelength_lsf(
            ref_lines, flux, cent_wave, fwhm, masked, pixels=parc._pixels, header=header, qa_path=qa_path,
            ref_fiber=measure_kws.get("ref_fiber", 319), flux_range=measure_kws.get("flux_range", [100.0, numpy.inf]),
            arc=parc, pixel=pixel, aperture=measure_kws.get("aperture", 12), mhat=mhat, bhat=bhat,
            display_plots=display_plots, **fit_kws)
    except Exception as e:
        log.warning(f"failed fitting individual wavelength/LSF solutions for exposure {arc._header.get('EXPOSURE')}: {e}")
        wave_trace, lsf_trace = None, None

    # store the continuum subtracted arc used in the measurements
    try:
        return _make_lvmarc(parc, ref_lines, cent_wave, fwhm, flux, masked, bkg=bkg,
                            wave_trace=wave_trace, lsf_trace=lsf_trace, header=header)
    except ValueError as e:
        # e.g. polynomials fitted to few lines that cannot be evaluated across the detector
        log.warning(f"individual wavelength/LSF solutions of exposure {arc._header.get('EXPOSURE')} "
                    f"cannot be stored, keeping only the line measurements: {e}")
        return _make_lvmarc(parc, ref_lines, cent_wave, fwhm, flux, masked, bkg=bkg, header=header)


def _fit_from_lvmarcs(lvmarcs, out_wave, out_lsf, ref_fiber=319, flux_range=[100.0, numpy.inf], display_plots=False, **fit_kws):
    """Combines the line measurements of the given lvmArcs and fits the master wavelength/LSF solutions

    Arcs taken with a warm detector (see `_find_warm_arcs`), and arcs that do not agree with the others (see
    `_check_arcs`), are left out and recorded in the header.
    """
    warm = _find_warm_arcs(lvmarcs)
    left_out = [lvmarc._header.get("EXPOSURE") for lvmarc, reject in zip(lvmarcs, warm) if reject]
    lvmarcs = [lvmarc for lvmarc, reject in zip(lvmarcs, warm) if not reject]

    rejected, _, _ = _check_arcs(lvmarcs)
    left_out += [lvmarc._header.get("EXPOSURE") for lvmarc, reject in zip(lvmarcs, rejected) if reject]
    lvmarcs = [lvmarc for lvmarc, reject in zip(lvmarcs, rejected) if not reject]

    ref_lines, flux, cent_wave, fwhm, masked = _combine_lvmarcs_lines(lvmarcs)

    # combine line measurements from all arcs
    narcs = len(lvmarcs)
    flux, cent_wave, fwhm, masked, offsets = _combine_arc_lines(flux, cent_wave, fwhm, masked)
    for iarc, lvmarc in enumerate(lvmarcs):
        log.info(f"arc {lvmarc._header.get('EXPOSURE')} line centroid offsets: median = {bn.nanmedian(offsets[iarc]):.4f} pixel, "
                 f"range = [{bn.nanmin(offsets[iarc]):.4f}, {bn.nanmax(offsets[iarc]):.4f}] pixel")

    # correct the lines that do not agree with the neighboring fibers
    slitmap = lvmarcs[0]._slitmap
    blocks, fiberids = None, numpy.arange(flux.shape[0]) + 1
    if slitmap is not None:
        slitmap = slitmap[slitmap["spectrographid"] == int(lvmarcs[0]._header["SPEC"][-1])]
        fiberids = numpy.asarray(slitmap["fiberid"])
        blocks = numpy.asarray(slitmap["blockid"]) if "blockid" in slitmap.colnames else None
    measured_cent = cent_wave
    flux, cent_wave, fwhm, masked, replaced, filled, dropped = _correct_lines_from_neighbors(
        ref_lines, flux, cent_wave, fwhm, masked, blocks=blocks, poly_disp=fit_kws.get("poly_disp", 6))
    log.info(f"lines corrected from the neighboring fibers: {replaced.sum()} replaced, {filled.sum()} filled in, "
             f"{dropped.sum()} dropped")
    for i, j in numpy.argwhere(replaced):
        log.info(f"fiber {fiberids[i]}, line {ref_lines[j]:.2f} replaced: measured {measured_cent[i, j] - cent_wave[i, j]:+.2f} pixel "
                 "from the position given by its neighbors")
    for i, j in numpy.argwhere(dropped):
        log.info(f"fiber {fiberids[i]}, line {ref_lines[j]:.2f} dropped: measured in none of its neighbors")

    # combine arcs for QA, masking non-exposed standard fibers
    arc = RSS()
    arc.combineRSS([copy(lvmarc) for lvmarc in lvmarcs], method="median", normalize=narcs > 1, normalize_percentile=99)
    header = arc._header.copy()
    header["NFRAMES"] = (narcs, "Number of exposures combined")
    # drop keywords of the individual exposures (and their older PIPE names) inherited from the first arc
    camera = header.get("CCD", "")
    for pattern in (f"{camera} WAVE CC *", f"{camera} WAVE REFFIB", "PIPE ARC *", "PIPE DISP *", "PIPE FWHM *"):
        for key in list(header[pattern].keys()) if "*" in pattern else [pattern]:
            header.remove(key, ignore_missing=True, remove_all=True)
    header[f"HIERARCH {camera} WAVE NREJECT"] = (len(left_out), "Number of arcs left out")
    if left_out:
        header[f"HIERARCH {camera} WAVE REJECT"] = (",".join(map(str, left_out)), "Arcs left out")
    header[f"HIERARCH {camera} WAVE NREPLACE"] = (int(replaced.sum()), "Lines replaced from neighbor fibers")
    header[f"HIERARCH {camera} WAVE NFILL"] = (int(filled.sum()), "Missing lines filled from neighbor fibers")
    header[f"HIERARCH {camera} WAVE NDROP"] = (int(dropped.sum()), "Lines dropped, in no neighbor fiber")

    wave_trace, fwhm_trace, fwhm_wave = _fit_wavelength_lsf(
        ref_lines, flux, cent_wave, fwhm, masked, pixels=arc._pixels, header=header, qa_path=out_wave,
        ref_fiber=ref_fiber, flux_range=flux_range, arc=arc, display_plots=display_plots, **fit_kws)

    # list the combined arc exposures in the FRAMES extension
    for trace in (wave_trace, fwhm_trace):
        trace.setIndividualFrames([lvmarc._header for lvmarc in lvmarcs])

    log.info(f"writing wavelength/LSF to '{out_wave}' and '{out_lsf}'")
    wave_trace.writeFitsData(out_wave)
    fwhm_trace.writeFitsData(out_lsf)

    arc._header = header
    return ref_lines, masked, cent_wave, fwhm_wave, arc, wave_trace, fwhm_trace


@skip_on_missing_input_path(["in_arc"])
def measure_arc_lines(in_arc: str, out_arc: str,
                      cont_niter: int = 3, cont_thresh: float = 0.999, cont_box_range: Tuple[int] = (50, 300),
                      ref_fiber: int = 319, pixel: List[float] = [], ref_lines: List[float] = [],
                      use_line: List[bool] = [],
                      cc_correction: bool = True,
                      cc_max_shift: int = 30,
                      cc_guess: Tuple[float, float] = (1.0, 0.0),
                      cc_max_stretch: float = 0.05,
                      aperture: int = 12,
                      fwhm_guess: float = 3.0,
                      bg_guess: float = 0.0,
                      flux_range: List[float] = [100.0, numpy.inf],
                      cent_range: List[float] = [-2.0, 2.0],
                      fwhm_range: List[float] = [1.5, 4.5],
                      bg_range: List[float] = [-1e3, 1e4],
                      poly_disp: int = 6, poly_fwhm: int = 4,
                      poly_cros: int = 0, poly_kinds: list = ['poly', 'poly', 'poly'],
                      negative: bool = False,
                      plot_fibers: List[int] = [],
                      display_plots: bool = False) -> lvmArc:
    """Measures the arc lines in a single extracted arc exposure

    Fits Gaussian + const profiles to the reference arc lines of the lamps
    that were on, in each fiber, and fits individual wavelength and LSF
    solutions for this exposure. The results are stored in an lvmArc product
    containing the continuum subtracted arc used in the measurements and the
    line centroids, FWHMs, fluxes and rejection mask. If the
    individual solutions cannot be fitted (e.g., too few lines), the lvmArc is
    still written with the line measurements, so that they can be combined
    with other exposures using `fit_wavelength_solution`.

    Parameters
    ----------
    in_arc : str
        Path to the extracted arc exposure
    out_arc : str
        Path to the output lvmArc product
    cc_guess : tuple[float, float], optional
        Stretch and shift (pixels) around which the cross-correlation correction
        searches, by default (1.0, 0.0)
    cc_max_stretch : float, optional
        Largest relative change of stretch from `cc_guess` searched, by default 0.05

    See `determine_wavelength_solution` for the description of the rest of the parameters.

    Returns
    -------
    lvmdrp.core.rss.lvmArc
        Arc product with line measurements and individual solutions
    """
    log.info(f"reading arc from '{in_arc}'")
    arc = RSS.from_file(in_arc)

    measure_kws = dict(ref_fiber=ref_fiber, pixel=pixel, ref_lines=ref_lines, use_line=use_line,
                       cont_niter=cont_niter, cont_thresh=cont_thresh, cont_box_range=cont_box_range,
                       cc_correction=cc_correction, cc_max_shift=cc_max_shift, cc_guess=cc_guess,
                       cc_max_stretch=cc_max_stretch, aperture=aperture,
                       fwhm_guess=fwhm_guess, bg_guess=bg_guess, flux_range=flux_range, cent_range=cent_range,
                       fwhm_range=fwhm_range, bg_range=bg_range, negative=negative, plot_fibers=plot_fibers)
    fit_kws = dict(poly_disp=poly_disp, poly_fwhm=poly_fwhm, poly_cros=poly_cros, poly_kinds=poly_kinds)
    lvmarc = _measure_and_fit_arc(arc, qa_path=out_arc, measure_kws=measure_kws, fit_kws=fit_kws, display_plots=display_plots)

    log.info(f"writing arc lines measurements to '{out_arc}'")
    lvmarc.writeFitsData(out_arc)
    return lvmarc


def fit_wavelength_solution(in_arcs: List[str]|str, out_wave: str, out_lsf: str,
                            ref_fiber: int = 319,
                            flux_range: List[float] = [100.0, numpy.inf],
                            poly_disp: int = 6, poly_fwhm: int = 4,
                            poly_cros: int = 0, poly_kinds: list = ['poly', 'poly', 'poly'],
                            display_plots: bool = False):
    """Fits the master wavelength and LSF solutions from the lines measured in several arcs

    Reads the line measurements stored in the given lvmArc products, aligns
    the line centroids of each exposure to remove relative shifts along the
    dispersion axis (e.g., thermal), combines the measurements and fits
    polynomial wavelength and LSF solutions to each fiber.

    Parameters
    ----------
    in_arcs : list[str]|str
        Path or list of paths to lvmArc products (see `measure_arc_lines`)
    out_wave : str
        Path to output wavelength trace file
    out_lsf : str
        Path to output LSF trace file
    ref_fiber : int, optional
        Reference fiber used in the QA plots, by default 319
    flux_range : list[float], optional
        Minimum line flux used when smoothing FWHMs along the cross-dispersion axis, by default [100.0, inf]
    poly_disp : int, optional
        Polynomial degree for fiber wavelength solution fitting, by default 6
    poly_fwhm : int, optional
        Polynomial degree for fiber LSF solution fitting, by default 4
    poly_cros : int, optional
        Polynomial degree for cross-dispersion smoothing of FWHM(pixel) ( = 0 no smoothing), by default 0
    poly_kinds : list[str], optional
        Polynomial kinds for wavelength, LSF and cross-dispersion fitting, by default ['poly', 'poly', 'poly']
    display_plots : bool, optional
        If True, the results are plotted and displayed

    Returns
    -------
    ref_lines : np.ndarray[float], nlines
        Reference lines used during the fitting
    masked : np.ndarray[bool], nfibers x nlines
        Masked reference arc lines for each fiber after combining
    cent_wave : np.ndarray[float], nfibers x nlines
        Combined pixel positions of reference arc lines for each fiber
    fwhm_wave : np.ndarray[float], nfibers x nlines
        FWHM (in Angstrom) of reference arc lines for each fiber
    arc : lvmdrp.core.rss.RSS
        Median combination of the arcs, used for QA
    wave_trace : lvmdrp.core.tracemask.TraceMask
        Trace object for wavelength solution
    fwhm_trace : lvmdrp.core.tracemask.TraceMask
        Trace object for LSF solution
    """
    in_arcs = [in_arcs] if isinstance(in_arcs, str) else in_arcs
    lvmarcs = []
    for in_arc in in_arcs:
        if not os.path.isfile(in_arc):
            log.error(f"missing lvmArc '{in_arc}', skipping")
            continue
        log.info(f"reading arc lines from '{in_arc}'")
        lvmarcs.append(lvmArc.from_file(in_arc))
    if len(lvmarcs) == 0:
        raise FileNotFoundError(f"no lvmArc products found in {in_arcs = }")

    return _fit_from_lvmarcs(lvmarcs, out_wave=out_wave, out_lsf=out_lsf, ref_fiber=ref_fiber, flux_range=flux_range,
                             poly_disp=poly_disp, poly_fwhm=poly_fwhm, poly_cros=poly_cros, poly_kinds=poly_kinds,
                             display_plots=display_plots)


def determine_wavelength_solution(in_arcs: List[str]|str, out_wave: str, out_lsf: str,
                                  cont_niter: int = 3, cont_thresh: float = 0.999, cont_box_range: Tuple[int] = (50, 300),
                                  ref_fiber: int = 319, pixel: List[float] = [], ref_lines: List[float] = [],
                                  use_line: List[bool] = [],
                                  cc_correction: bool = True,
                                  cc_max_shift: int = 30,
                                  aperture: int = 12,
                                  fwhm_guess: float = 3.0,
                                  bg_guess: float = 0.0,
                                  flux_range: List[float] = [100.0, numpy.inf],
                                  cent_range: List[float] = [-2.0, 2.0],
                                  fwhm_range: List[float] = [1.5, 4.5],
                                  bg_range: List[float] = [-1e3, 1e4],
                                  poly_disp: int = 6, poly_fwhm: int = 4,
                                  poly_cros: int = 0, poly_kinds: list = ['poly', 'poly', 'poly'],
                                  negative: bool = False,
                                  arcs_combination: str = "measurements",
                                  out_arcs: List[str] = None,
                                  plot_fibers: List[int] = [],
                                  display_plots: bool = False):
    """
    Solves for the wavelength and the LSF using polynomial fitting

    Fits Gaussian + const profiles to a set of previously identified arc lines,
    then for each fiber fits a polynomial function for line(pix) vs
    line(ref_wave) to get the wavelength solution. This wavelength solution is
    used to estimate the instrumental resolution for each measured arc line.
    Similarly, a polynomial fitting is performed to each fiber in the plane
    FWHM(wave) vs line(wave).

    This is a convenience wrapper around `measure_arc_lines` and
    `fit_wavelength_solution`, running both steps in memory.

    Parameters
    ----------
    in_arcs : list[str]|str
        Path or a list of paths to extracted arc exposures
    out_wave : str
        Path to output wavelength trace file
    out_lsf : str
        Path to output LSF trace file
    cont_niter : int, optional
        Number of iterations for the continuum fitting, by default 3
    cont_thresh : float, optional
        Threshold above which pixels get rejected in the continuum fitting, by default 0.999
    cont_box_range : tuple[int], optional
        range of box sizes in adaptive median filtering for the continuum fitting, by default (50, 300)
    ref_fiber : int, optional
        Reference fiber used in line identification, by default 319
    pixel : list[float], optional
        Pixel positions for reference arc lines, by default []
    ref_lines : list[float], optional
        Wavelengths for reference arc lines, by default []
    use_line : list[bool], optional
        List of boolean selection for given `pixel` and `ref_lines`, by default []
    cc_correction : bool, optional
        Perform cross-correlation correction to reference arc lines to account for instrumental shifts, by default True
    cc_max_shift : int, optional
        Maximum shift in pixels to reference lines, by default 30
    aperture : int, optional
        Range of pixels around arc lines guess centroid within which the Gaussian fitting will be performed, by default 12
    fwhm_guess : float, optional
        Guess for the FWHM (in pixel) of the arc lines during the Gaussian fitting, by default 3.0
    bg_guess : float, optional
        Guess for the local background around each arc line during Gaussian fitting, by default 0.0
    flux_range : list[float], optional
        Range within which the integrated flux of arc lines is allowed to be during Gaussian fitting, by default [100.0, inf]
    cent_range : list[float], optional
        Range of arc line centroids (in pixel) within which a line centroid is expected to be during Gaussian fitting, by default [-2.0, 2.0]
    fwhm_range : list[float], optional
        Range of FWHM (in pixel) allowed for arc lines during Gaussian fitting, by default [1.5, 4.5]
    bg_range : list[float], optional
        Range local background level allowed for arc lines during Gaussian fitting, by default [-1e3, 1e4]
    poly_disp : int, optional
        Polynomial degree for fiber wavelength solution fitting, by default 6
    poly_fwhm : int, optional
        Polynomial degree for fiber LSF solution fitting, by default 4
    poly_cros : int, optional
        Polynomial degree for cross-dispersion smoothing of FWHM(pixel) ( = 0 no smoothing), by default 0
    poly_kinds : list[str], optional
        Polynomial kinds for wavelength, LSF and cross-dispersion fitting, by default ['poly', 'poly', 'poly']
    negative : bool, optional
        Assume absorption spectra, by default False
    arcs_combination : str, optional
        How to combine multiple arcs: 'measurements' fits the lines in each arc
        individually and combines the line centroids and widths, 'pixels' sums
        the arcs before fitting the lines, by default 'measurements'
    out_arcs : list[str], optional
        Paths to write the lvmArc products of each arc (or of the summed arc if
        `arcs_combination='pixels'`), by default None (not written)
    plot_fibers : list[int], optional
        When debug_mode == True, this will show additional plots on the fitting of the listed fibers
    display_plots : bool, optional
        If True, the results are plotted and displayed

    Returns
    -------
    ref_lines : np.ndarray[float], nlines
        Reference lines used during the Gaussian fitting
    masked : np.ndarray[bool], nfibers x nlines
        Masked reference arc lines for each fiber after Gaussian fitting
    cent_wave : np.ndarray[float], nfibers x nlines
        Pixel positions of reference arc lines for each fiber
    fwhm_wave : np.ndarray[float], nfibers x nlines
        FWHM (in Angstrom) of reference arc lines for each fiber
    arc : lvmdrp.core.rss.RSS
        Arc used for QA of the wavelength and LSF solutions
    wave_trace : lvmdrp.core.tracemask.TraceMask
        Trace object for wavelength solution
    fwhm_trace :
        Trace object for LSF solution
    """
    if arcs_combination not in {"measurements", "pixels"}:
        raise ValueError(f"invalid value for {arcs_combination = }, expected either 'measurements' or 'pixels'")

    in_arcs = [in_arcs] if isinstance(in_arcs, str) else in_arcs
    if not isinstance(in_arcs, (list, tuple)):
        raise ValueError(f"wrong type for {in_arcs = }, it can be either a string or a list or tuple of")

    iarcs = []
    for in_arc in in_arcs:
        log.info(f"reading arc from '{in_arc}'")
        arc = RSS.from_file(in_arc)
        if len(_get_arc_lamps(arc)) == 0:
            log.error("no arc lamps were on during this exposure")
            continue
        iarcs.append(arc)

    # combine RSS objects in pixel space, masking non-exposed standard fibers
    if arcs_combination == "pixels" and len(iarcs) > 1:
        log.info(f"measuring arc lines in {len(iarcs)} arcs combined in pixel space")
        arc = RSS()
        arc.combineRSS([_mask_unlit_std_fibers(copy(iarc)) for iarc in iarcs], method="sum")
        # several standard fibers may be exposed in the sum, detect them from the data
        arc._header.remove("CALIBFIB", ignore_missing=True)
        iarcs = [arc]
    else:
        log.info(f"measuring arc lines in {len(iarcs)} individual arcs")

    measure_kws = dict(ref_fiber=ref_fiber, pixel=pixel, ref_lines=ref_lines, use_line=use_line,
                       cont_niter=cont_niter, cont_thresh=cont_thresh, cont_box_range=cont_box_range,
                       cc_correction=cc_correction, cc_max_shift=cc_max_shift, aperture=aperture,
                       fwhm_guess=fwhm_guess, bg_guess=bg_guess, flux_range=flux_range, cent_range=cent_range,
                       fwhm_range=fwhm_range, bg_range=bg_range, negative=negative, plot_fibers=plot_fibers)
    fit_kws = dict(poly_disp=poly_disp, poly_fwhm=poly_fwhm, poly_cros=poly_cros, poly_kinds=poly_kinds)
    lvmarcs = []
    for iarc, arc in enumerate(iarcs):
        qa_path = out_arcs[iarc] if out_arcs is not None else out_wave
        lvmarc = _measure_and_fit_arc(arc, qa_path=qa_path, measure_kws=measure_kws, fit_kws=fit_kws, display_plots=display_plots)
        if out_arcs is not None:
            log.info(f"writing arc lines measurements to '{out_arcs[iarc]}'")
            lvmarc.writeFitsData(out_arcs[iarc])
        lvmarcs.append(lvmarc)

    return _fit_from_lvmarcs(lvmarcs, out_wave=out_wave, out_lsf=out_lsf, ref_fiber=ref_fiber, flux_range=flux_range,
                             display_plots=display_plots, **fit_kws)


# method to apply shift in wavelength table based on comparison to skylines
def shift_wave_skylines(in_frame: str, out_frame: str, dwave: float = 8.0, skylinedict: Dict[str, float] = REF_SKYLINES, display_plots: bool = False):
    """
    Applies shift to wavelength map extension based on sky line centroid measurements

    Parameters
    ----------
    in_frame : string
        Input RSS FITS file
    out_frame : string
        Output RSS FITS file with the shifted wavelength maps
    dwave : float, optional
        Wavelength window used to locate the sky line, by default 8.0
    skylinedict : dict[str, list[float]], optional
        Dictionary containing the list of reference sky lines per channel, by default REF_SKYLINES
    display_plots: bool, optional
        Display plots on screen, by default False
    """

    # print('************************************************')
    # print('***** CORRECTING WAVELENGTH USING SKYLINES *****')
    # print('************************************************')
    log.info("correcting wavelength using skylines")



    lvmframe = lvmFrame.from_file(in_frame)
    channel = lvmframe._header["CCD"][0]
    fiberid = lvmframe._slitmap['fiberid'].data
    # selection of which fibers belong to which spectrograph
    sel1 = lvmframe._slitmap['spectrographid'].data==1
    sel2 = lvmframe._slitmap['spectrographid'].data==2
    sel3 = lvmframe._slitmap['spectrographid'].data==3
    skylines = numpy.asarray(skylinedict[channel])

    # measure offsets
    snr = numpy.nan_to_num(lvmframe._data / lvmframe._error, nan=0, posinf=0, neginf=0)
    offsets = numpy.ones((len(skylines), numpy.shape(lvmframe._data)[0])) * numpy.nan
    fiber_offset = numpy.ones(lvmframe._data.shape[0]) * numpy.nan
    iterator = tqdm(range(lvmframe._fibers), total=lvmframe._fibers, desc=f"measuring offsets using {len(skylines)} sky line(s)", ascii=True, unit="fiber")
    for ifiber in iterator:
        # skip dead/non-exposed fibers
        spec = lvmframe.getSpec(ifiber)
        if spec._mask.all() or lvmframe._slitmap[ifiber]["telescope"] == "Spec" or lvmframe._slitmap[ifiber]["fibstatus"] in [1, 2]:
            continue

        # skip fibers with low S/N
        sky_snr = numpy.asarray([numpy.trapezoid(snr[ifiber, (w-dwave//2<spec._wave)&(spec._wave<w+dwave//2)], dx=0.6) for w in skylines]).round(2)
        if numpy.any(sky_snr < 10):
            log.warning(f"skipping fiber {ifiber} with S/N < 10 around sky lines {sky_snr = }")
            continue

        guess_shift = spec._wave[[numpy.nanargmax(spec._data*((spec._wave>=skyline-dwave//2)&(skyline+dwave//2>=spec._wave))) for skyline in skylines]] - skylines
        guess_shift = numpy.median(guess_shift)

        # skip fits with failed sky line measurements
        fwhm_guess = numpy.nanmean(numpy.interp(skylines, lvmframe._wave[ifiber], lvmframe._lsf[ifiber]))
        flux, sky_wave, fwhm, bg = spec.fitSepGauss(skylines+guess_shift, dwave, fwhm_guess, 0.0, [0, numpy.inf], [-2.5, 2.5], [fwhm_guess - 1.5, fwhm_guess + 1.5], [0.0, numpy.inf])
        if numpy.any(flux / bg < 0.7) or numpy.isnan([flux, sky_wave, fwhm]).any():
            continue

        offsets[:, ifiber] = sky_wave - skylines
        fiber_offset[ifiber] = bn.nanmedian(offsets[:,ifiber], axis=0)

    # split per spectrographs
    specoffset = numpy.asarray(numpy.split(offsets, 3, axis=1))
    # fit smooth function to each spectrograph trend
    fiber_offset_mod = fiber_offset.copy()
    for spec_offset, spec in zip(numpy.split(fiber_offset, 3), [sel1, sel2, sel3]):
        mask = numpy.isfinite(spec_offset)
        if mask.sum() <= 0.5*spec.sum():
            log.warning(f"<50% of the fibers have good wavelength offsets measurements: {mask.sum()} fibers, assuming zero offset")
            lvmframe.add_header_comment(f"<50% of the fibers have good wavelength offsets measurements: {mask.sum()} fibers, assuming zero offset")
            fiber_offset_mod[spec] = 0.0
            continue
        t = numpy.linspace(
            fiberid[spec][mask][len(fiberid[spec][mask]) // 10],
            fiberid[spec][mask][-1 * len(fiberid[spec][mask]) // 10],
            10
        )
        median_offset = ndimage.median_filter(spec_offset[mask], 8)
        tck = interpolate.splrep(fiberid[spec][mask], median_offset, task=-1, t=t)
        fiber_offset_mod[spec] = interpolate.splev(fiberid[spec], tck)

    # Average offsets for different skylines in each channel, apply to trace, and write them in header
    meanoffset = numpy.nanmean(specoffset, axis=(1, 2)).round(4)
    meanoffset = numpy.nan_to_num(meanoffset)
    log.info(f'Applying the offsets [Angstroms] in [1,2,3] spectrographs with means: {meanoffset}')
    lvmframe._wave_trace['COEFF'].data[:,0] -= fiber_offset_mod
    lvmframe._header[f'HIERARCH {channel.upper()}1 WAVE SKYOFF'] = (meanoffset[0], f'avg. sky line offset in {channel}1 [Angstrom]')
    lvmframe._header[f'HIERARCH {channel.upper()}2 WAVE SKYOFF'] = (meanoffset[1], f'avg. sky line offset in {channel}2 [Angstrom]')
    lvmframe._header[f'HIERARCH {channel.upper()}3 WAVE SKYOFF'] = (meanoffset[2], f'avg. sky line offset in {channel}3 [Angstrom]')

    wave_trace = TraceMask.from_coeff_table(lvmframe._wave_trace)
    lvmframe._wave = wave_trace.eval_coeffs()

    # write updated wobject
    log.info(f"writing updated wobject file '{os.path.basename(out_frame)}'")
    lvmframe.writeFitsData(out_frame)

    # Make QA plots showing offsets for each sky line in each spectrograph
    fig, ax = plt.subplots()
    ax.hlines(+0.05, 1, 1944, linestyle=':', color='black', alpha=0.3)
    ax.hlines(-0.05, 1, 1944, linestyle=':', color='black', alpha=0.3)

    colors = plt.cm.coolwarm(numpy.linspace(0, 1, len(skylines)))
    for i in range(len(skylines)):
        ax.plot(fiberid[sel1], ndimage.median_filter(offsets[i,sel1], 5), color=colors[i], lw=1, alpha=0.7)
        ax.plot(fiberid[sel2], ndimage.median_filter(offsets[i,sel2], 5), color=colors[i], lw=1, alpha=0.7)
        ax.plot(fiberid[sel3], ndimage.median_filter(offsets[i,sel3], 5), color=colors[i], lw=1, alpha=0.7)
    ax.hlines(meanoffset[0], 1, 648, linestyle='-', color='tab:red', label='Spec1')
    ax.hlines(meanoffset[1], 1+648, 2*648, linestyle='-', color='tab:green', label='Spec2')
    ax.hlines(meanoffset[2], 1+2*648, 1944, linestyle='-', color='tab:blue', label='Spec3')
    ax.plot(fiberid[sel1], fiber_offset_mod[sel1], color='0.2')
    ax.plot(fiberid[sel2], fiber_offset_mod[sel2], color='0.2')
    ax.plot(fiberid[sel3], fiber_offset_mod[sel3], color='0.2')
    ax.hlines(0, 1, 1944, linestyle='--', color='black', alpha=0.3)
    ax.legend()
    # ax.set_ylim(-0.4,0.4)
    ax.set_title(f'{lvmframe._header["EXPOSURE"]} - {channel} - {numpy.round(skylines, 2)}')
    ax.set_xlabel('Fiber ID')
    ax.set_ylabel(r'$\Delta \lambda [\AA]$')

    save_fig(
        fig,
        product_path=out_frame,
        to_display=display_plots,
        figure_path="qa",
        label=f"skylineshift_{channel}")



# TODO:
# * merge arc_wave and arc_lsfs into lvmArc product, change variable name to in_arc
# @skip_on_missing_input_path(["in_rss", "in_waves", "in_lsfs"])
# @skip_if_drpqual_flags(["EXTRACTBAD", "BADTRACE"], "in_rss")
def create_pixel_table(in_rss: str, out_rss: str, in_waves: str, in_lsfs: str, calculate_heliorv: bool = True, apply_heliorv: bool = False):
    """Applies the wavelength and the spectral resolution (LSF) to an RSS

    Additionally barycentric correction in velocity can be applied if
    information is supplied as input parameter or in the header of the input
    RSS.

    Parameters
    ----------
    in_rss : string
        Input RSS FITS file
    out_rss : string
        Output RSS FITS file with the wavelength and spectral resolution pixel
        table added as extensions
    in_waves : string
        RSS FITS file containing the wavelength solutions
    in_lsfs : string, optional with default: ''
        RSS FITS file containing the spectral resolution (LSF in FWHM)
    calculate_heliorv : bool, optional
        Calculates per-telescope heliocentric velocity corrections
    apply_heliorv : bool, optional

    """
    log.info(f"loading RSS for wavelength calibration: {in_rss}")
    rss = RSS.from_file(in_rss)

    # set wavelength and LSF traces
    log.info("adding wavelength and LSF solutions")
    wave_traces = [TraceMask.from_file(in_wave) for in_wave in in_waves]
    wave_trace = TraceMask.from_spectrographs(*wave_traces)
    rss.set_wave_trace(wave_trace)
    rss.set_wave_array()

    lsf_traces = [TraceMask.from_file(in_lsfs) for in_lsfs in in_lsfs]
    lsf_trace = TraceMask.from_spectrographs(*lsf_traces)
    rss.set_lsf_trace(lsf_trace)
    rss.set_lsf_array()

    # add calibrations used to header
    for wave_trace, in_wave in zip(wave_traces, in_waves):
        camera = wave_trace._header["CCD"]
        rss.add_header_comment(f"{in_wave}, wavelength used for {camera}")
    for lsf_trace, in_lsf in zip(lsf_traces, in_lsfs):
        camera = lsf_trace._header["CCD"]
        rss.add_header_comment(f"{in_lsf}, LSF used for {camera}")

    # set header keywords for heliocentric velocity corrections
    log.info("calculating heliocentric velocity corrections")
    helio_rvs = rss.get_helio_rv(apply_heliorv)
    log.info(f"heliocentric velocities [km/s]: {helio_rvs}")

    log.info(f"writing output RSS to {out_rss}")
    rss.writeFitsData(out_rss)

    return rss


def checkPixTable_drp(
    in_rss, ref_lines, logfile, blocks="15", init_back="100.0", aperture="10"
):
    """
    Measures the offset in dispersion axis between the target and the calibration RSS.

    It compares the wavelength of emission lines (i.e. night sky line) in the
    RSS as measured by Gaussian fitting with their reference wavelength. The
    offset in pixels is computed and stored in a log file for future
    processing.

    Parameters
    ----------
    in_rss : string
        Input RSS FITS file
    ref_lines : string
        Comma-separated list of emission lines to be fit in the RSS for each fiber
    logfile : string
        Output ASCII logfile that stores the position and deviation from the
        expected wavelength for each reference emission line
    blocks: string of integer, optional  with default: '20'
        Number of fiber blocks over which the fitted central wavelength are
        averaged to increase the accuary of the measurement. The actual number
        of fibers per block is roughly the total number of fibers divided by
        the number of blocks.
    init_back : string of float, optional with default: '100.0'
        The initial guess for a constant background level included in the
        Gaussian model. If this parameter is empty, no background level is
        fitted and set to zero instead.
    aperture : string of integer (>0), optional with default: '10'
        Number of pixel used for the fitting of each emission line centered on
        the pixel position of the line's expected wavelength

    Examples
    --------
    user:> lvmdrp rss checkPixTable RSS_IN.fits 4500.0,5577.4,6300.3 OFFSETWAVE.log
    user:> lvmdrp rss checkPixTable RSS_IN.fits 4500.0,5577.4,6300.3 OFFSETWAVE.log /
    > aperture=14
    """
    centres = numpy.array(ref_lines.split(",")).astype("float")
    init_back = float(init_back)
    aperture = float(aperture)
    nblocks = int(blocks)
    rss = RSS.from_file(in_rss)
    fit_wave = numpy.zeros((len(rss), len(centres)), dtype=numpy.float32)
    good_fiber = numpy.zeros(len(rss), dtype="bool")
    offset_pix = numpy.zeros((len(rss), len(centres)), dtype=numpy.float32)
    log = open(logfile, "a")
    log.write("%s\n" % (in_rss))

    for i in range(len(rss)):
        spec = rss[i]
        disp_pix = spec._wave[1:] - spec._wave[:-1]
        numpy.insert(disp_pix, 0, disp_pix[0])

        plot = False
        if i == -1:
            plot = True
        else:
            plot = False
        out = spec.fitSepGauss(
            centres, aperture, init_back=init_back, plot=plot, warning=False
        )
        good_fiber[i] = out[0] != 0.0
        fit_wave[i, :] = out[len(centres) : 2 * len(centres)]
        for j in range(len(centres)):
            idx = numpy.argmin(numpy.abs(fit_wave[i, j] - spec._wave))
            offset_pix[i, j] = (fit_wave[i, j] - centres[j]) / disp_pix[idx]

    blocks = numpy.array_split(numpy.arange(0, len(rss)), nblocks)
    blocks_good = numpy.array_split(good_fiber, nblocks)
    for j in range(len(centres)):
        log.write(
            "%.3f %.3f %.3f %.3f \n"
            % (
                centres[j],
                bn.median(fit_wave[good_fiber, j]),
                bn.median(fit_wave[good_fiber, j]) - centres[j],
                numpy.std(fit_wave[good_fiber, j]),
            )
        )
        for i in range(len(blocks)):
            log.write(" %.3f" % numpy.mean(blocks[i]))
        log.write("\n")
        for i in range(len(blocks)):
            if numpy.sum(blocks_good[i]) > 0:
                log.write(
                    " %.3f" % bn.median(offset_pix[blocks[i][blocks_good[i]], j])
                )
            else:
                log.write(" 0.0")
        log.write("\n")
        for i in range(len(blocks)):
            if numpy.sum(blocks_good[i]) > 0:
                log.write(
                    " %.3f"
                    % (
                        bn.median(fit_wave[blocks[i][blocks_good[i]], j])
                        - centres[j]
                    )
                )
            else:
                log.write(" 0.0")
        log.write("\n")

    off_disp_median = bn.median(offset_pix[good_fiber, :])
    off_disp_rms = numpy.std(offset_pix[good_fiber, :])
    off_disp_median = (
        float("%.4f" % off_disp_median)
        if numpy.isfinite(off_disp_median)
        else str(off_disp_median)
    )
    off_disp_rms = (
        float("%.4f" % off_disp_rms)
        if numpy.isfinite(off_disp_rms)
        else str(off_disp_rms)
    )
    rss.setHdrValue(
        "HIERARCH PIPE FLEX XOFF", off_disp_median, "flexure offset in x-direction"
    )
    rss.setHdrValue(
        "HIERARCH PIPE FLEX XRMS", off_disp_rms, "flexure rms in x-direction"
    )
    rss.writeFitsHeader(in_rss)
    log.close()


def correctPixTable_drp(
    in_rss,
    out_rss,
    logfile,
    ref_id,
    smooth_poly_cross="",
    smooth_poly_disp="",
    poly_disp="6",
    verbose="0",
):
    """
    Corrects the RSS wavelength vectors for offsets in dispersion axis due to flexures

    The offfsets need to be determined beforehand via the checkPixTable task.
    The offsets can be smoothed and/or extrapolated along the dispersion axis,
    but a global median offset is strongly recommended due to measurement
    inaccuracies.

    Parameters
    --------------
    in_rss : string
        Input RSS FITS file
    out_rss : string
        Output RSS FITS file with corrected wavelength pixel table
    logfile : string
        Input ASCII logfile containing the previously measured offset for
        certain reference emission line in dispersion direction
    ref_id : string
        Reference ID under which the offsets are stored in the logfile for this
        specific RSS
    smooth_poly_cross : string of integer, optional with default: ''
        Degree of the polynomial which is used to smooth the offset value for
        each reference emission line as a function of fiber number (i.e. along
        cross-disperion direction on the CCD) (positiv: normal polynomial,
        negative: Legandre polynomial) No smoothing is performed if this
        parameter is empty.
    smooth_poly_disp : string of integer, optional with default: ''
        Degree of the polynomial which is used to extrapolated the offsets
        along the wavelength direction for each block of fibers individually.
        (positiv: normal polynomial, negative: Legandre polynomial) A median
        value of all measured shifts is used if this parameter is empty.
    poly_disp : string of integer (>0), optional with default: '6'
        Degree of polynomial used to construct the wavelength solution. This is
        needed to properly shift the wavelength table according to the offset
        in pixel units.
    verbose: string of integer (0 or 1), optional  with default: 1
        Show information during the processing on the command line (0 - no, 1 -
        yes)

    Examples
    --------
    user:> lvmdrp rss correctPixTable RSS_in.fits RSS_out.fits OFFSETWAVE.log /
    > RSS_REF_ID poly_disp=7
    """

    poly_disp = int(poly_disp)
    verbose = int(verbose)

    rss = loadRSS(in_rss)
    log = open(logfile, "r")
    log_lines = log.readlines()
    m = 0
    offsets = []
    for i in range(len(log_lines)):
        if ref_id in log_lines[i]:
            ref_wave = []
            offsets = []
            m = 1
        if m == 1 and len(log_lines[i].split()) == 4:
            ref_wave.append(float(log_lines[i].split()[0]))
            fibers = numpy.array(log_lines[i + 1].split()).astype("float")
            offset_pix = numpy.array(log_lines[i + 2].split()).astype("float")
            # offset_wave = numpy.array(log_lines[i + 3].split()).astype("float")

            if smooth_poly_cross == "":
                offsets.append(offset_pix)

            else:
                smooth_poly_cross = int(smooth_poly_cross)
                spec = Spectrum1D(data=offset_pix, wave=fibers)
                spec.smoothPoly(
                    order=smooth_poly_cross, ref_base=numpy.arange(rss._fibers)
                )
                if verbose == 1:
                    plt.plot(fibers, offset_pix, "o")
                    plt.plot(numpy.arange(rss._fibers), spec._data)
                offsets.append(spec._data)

        if len(log_lines[i].split()) == 1 and (ref_id not in log_lines[i]) and m == 1:
            m = 0
    if verbose == 1:
        plt.show()
    offsets = numpy.array(offsets)
    ref_wave = numpy.array(ref_wave)
    for i in range(rss._fibers):
        spec = rss[i]
        if smooth_poly_disp == "":
            off = bn.median(offsets.flatten())
        else:
            smooth_poly_disp = int(smooth_poly_disp)
            if smooth_poly_disp == "":
                off = bn.median(offsets[i])
            else:
                off = Spectrum1D(wave=ref_wave, data=offsets[:, i])
                off.smoothPoly(smooth_poly_disp, ref_base=spec._wave)
                if i == -1:
                    plt.plot(ref_wave, offsets[:, i], "ok")
                    plt.plot(off._wave, off._data, "-r")
                    plt.show()
                off = off._data
        new_wave = Spectrum1D(spec._pixels + off, spec._wave)
        new_wave.smoothPoly(poly_disp, ref_base=spec._pixels)
        spec._wave = new_wave._data
        rss[i] = spec
    rss.writeFitsData(out_rss)

# TODO: aplicar correccion a la solucion de longitud de onda comparando lineas de cielo
# TODO: hacer esto antes de hacer el rasampling en wl
@skip_on_missing_input_path(["in_rss"])
@skip_if_drpqual_flags(["BADTRACE", "EXTRACTBAD"], "in_rss")
def resample_wavelength(in_rss: str, out_rss: str, method: str = "spline",
                        wave_range: Tuple[float,float] = None, wave_disp: float = None,
                        convert_to_density: bool = False, display_plots: bool = False) -> RSS:
    """Resamples the RSS wavelength solutions to a common wavelength solution

    A common wavelength solution is computed for the RSS by resampling the
    wavelength solution of each fiber to a common wavelength grid. The
    resampling is performed using a linear or spline interpolation scheme.

    Parameters
    ----------
    in_rss : string
        Input RSS FITS file where the wavelength is stored as a pixel table
    out_rss : string
        Output RSS FITS file with a common wavelength solution
    method : string, optional with default: 'spline'
        Interpolation scheme used for the spectral resampling of the data.
        Available options are:
            - linear
            - spline
    wave_range : string of float, optional with default: None
        Wavelength range of the common resampled wavelength solution. If the
        parameter is empty, the wavelength range of the input RSS is used.
    wave_disp : string of float, optional with default: None
        Dispersion per pixel for the common resampled wavelength solution.
        The "optimal" dispersion will be used if the parameter is empty.
    convert_to_density : string of boolean, optional with default: False
        If True, the resampled RSS will be converted to density units.
    display_plots : bool, optional
        If True, display plots to screen, by default False

    Returns
    -------
    RSS : lvmdrp.core.rss.RSS
        Resampled RSS with a common wavelength solution
    """

    # load input RSS
    log.info(f"reading target data from '{os.path.basename(in_rss)}'")
    rss = loadRSS(in_rss)

    # define wavelength grid
    if wave_range is None or len(wave_range) < 2:
        start_wave = numpy.min(rss._wave)
        end_wave = numpy.max(rss._wave)
        wave_range = (start_wave, end_wave)
    if wave_disp is None:
        wave_disp = numpy.min(rss._wave[:, 1:] - rss._wave[:, :-1])
    log.info(f"using wavelength range {wave_range = } angstrom and {wave_disp = } angstrom pixel size")

    # resample the wavelength solution
    log.info("resampling the spectra ...")
    new_rss = rss.rectify_wave(wave_range=wave_range, wave_disp=wave_disp, method=method, return_density=convert_to_density)

    # create error propagation plot
    fig = plt.figure(figsize=(15, 5), layout="constrained")
    gs = gridspec.GridSpec(1, 14, figure=fig)

    ax_1 = fig.add_subplot(gs[0, :-4])
    ax_2 = fig.add_subplot(gs[0, -4:])
    dlambda = numpy.gradient(rss._wave, axis=1)
    ref_value = numpy.percentile(dlambda / numpy.sqrt(dlambda), q=[25, 50, 75])
    plot_error(frame=new_rss, axs=[ax_1, ax_2], counts_threshold=(3000, 60000), ref_value=ref_value, labels=True)
    save_fig(fig, product_path=out_rss, to_display=display_plots, figure_path="qa", label="resampled_error")

    # write output RSS
    log.info(f"writing resampled RSS to '{os.path.basename(out_rss)}'")
    new_rss.writeFitsData(out_rss)

    return new_rss


def match_resolution(in_rss, out_rss, target_fwhm=None, min_fwhm=0.1, plot_fibers=[0,300,600,900,1200,1400,1700], display_plots=False):
    """
    Homogenise the LSF of the RSS to a common spectral resolution (FWHM)

    This routine downgrades the RSS LSF with a Gaussian kernel of the
    corresponding width. A pixel table with the spectral resolution needs to be
    present in the RSS. If the spectral resolution is higher than than the
    target spectral resolution for certain pixel, the spectra is degraded to
    `min_fwhm` value.

    Parameters
    ----------
    in_rss : string
        Input RSS FITS file with a pixel table for the spectral resolution
    out_rss : string
        Output RSS FITS file with a homogenised spectral resolution
    target_fwhm : float, optional
        Spectral resolution in FWHM Agnstroms to which the RSS will be homogenised, by default None
    min_fwhm : float, optional
        Minimum spectral resolution in FWHM allowed, by default 0.1 Angstrom
    plot_fibers : list[int], optional
        List of fiber indices to plot, by default [0,300,600,900,1200,1400,1700]
    display_plots : bool, optional
        Show plot on screen or not, by default False

    Returns
    -------
    new_rss : lvmdrp.core.rss.RSS
        New RSS with homogenised LSF
    """
    rss = RSS.from_file(in_rss)
    camera = rss._header["CCD"]
    expnum = rss._header["EXPOSURE"]

    new_rss = rss.match_lsf(target_fwhm, min_fwhm=min_fwhm)
    new_rss._lsf = None
    new_rss.setHdrValue("HIERARCH WAVE RES", target_fwhm, "spectral resolution (FWHM) [Angstrom]")
    new_rss.writeFitsData(out_rss)

    if plot_fibers:
        fig, ax = create_subplots(to_display=display_plots, figsize=(15,5), layout="constrained")
        fig.suptitle(f"Matched LSF for {camera = }, {expnum = }")
        for ifiber in plot_fibers:
            wave = rss._wave if len(rss._wave.shape) == 1 else rss._wave[ifiber]
            ln, = ax.step(wave, rss._data[ifiber], lw=1, where="mid", alpha=0.5)
            ax.step(wave, new_rss._data[ifiber], lw=1, where="mid", color=ln.get_color(), label=ifiber)
        ax.legend(loc=1, frameon=False, title="Fiber Idx", ncols=7)
        save_fig(fig, to_display=display_plots, product_path=out_rss, figure_path="qa", label="match_res")

    return new_rss


# TODO: for twilight fiber flats, normalize the individual flats before combining to
# remove the time dependence
def create_fiberflat(in_rsss: List[str], out_rsss: List[str], median_box: int = 0,
                     gaussian_kernel: int = 5,
                     poly_deg: int = 0, poly_kind: str = "poly",
                     clip_range: List[float] = None,
                     wave_range: List[float] = None,
                     illumination_corr: bool = False,
                     display_plots: bool = False) -> RSS:
    """computes a fiberflat from a wavelength calibrated continuum exposure

    This function computes a fiberflat from a extracted and wavelength calibrated
    continuum exposure. The fiberflat is computed by dividing the continuum
    exposure by the median spectrum of the continuum exposure. The fiberflat
    can be smoothed with a median filter and a gaussian kernel. The fiberflat
    can be fitted with a polynomial along the dispersion axis for each fiber
    individually. The fiberflat can be clipped to a given range of relative
    transmission values.


    Parameters
    ----------
    in_rss : list
        paths to a extracted and wavelength calibrated continuum exposures for one spectrograph channel
    out_rss : list
        paths to the outputs fiberflat
    median_box : int, optional
        size along dispersion direction (angstroms) of the median box, by default 0
    gaussian_kernel : int, optional
        standard deviation of the Gaussian kernel along dispersion direction (angstroms), by default 5
    poly_deg : int, optional
        polynomial degree used to fit the fiberflat, by default 0
    poly_kind : str, optional
        type of polynomial used to fit the fiberflat, by default "poly"
    clip_range : List[float], optional
        range of valid values for the fiber flat, by default None
    wave_range : List[float], optional
        wavelength range where the median spectrum is computed, by default None
    illumination_corr : bool, optional
        whether to apply an illumination correction to the fiberflat, by default False
    display_plots : bool, optional
        whether to display or not the diagnostic plots, by default False

    Returns
    -------
    RSS
        computed fiberflat spectrograph-combined
    """
    # read continuum exposure
    wave, data, error, mask = [], [], [], []
    headers = []
    fibers = []
    j = 1
    for in_rss in in_rsss:
        log.info(f"reading continuum exposure from {os.path.basename(in_rss)}")
        rss = loadRSS(in_rss)
        wave.append(rss._wave)
        data.append(rss._data)
        error.append(rss._error)
        mask.append(rss._mask)
        fibers.append(numpy.zeros(rss._fibers) + j)
        headers.append(rss._header)
        j += 1
    rss = RSS(wave=numpy.vstack(wave), data=numpy.vstack(data), error=numpy.vstack(error), mask=numpy.vstack(mask))
    rss._data = numpy.clip(rss._data, 0, None)
    fibers = numpy.vstack(fibers).flatten()

    # extract useful metadata
    channel = headers[0]["CCD"][0]
    unit = headers[0]["BUNIT"]

    # wavelength calibration check
    if rss._wave is None:
        log.error(f"RSS {os.path.basename(in_rss)} has not been wavelength calibrated")
        return None
    else:
        wdelt = numpy.diff(rss._wave, axis=1).mean()

    # copy original data into output fiberflat object
    fiberflat = copy(rss)
    fiberflat._error = None

    # apply median smoothing to data
    if median_box > 0:
        median_box_pix = int(median_box / wdelt)
        log.info(f"applying median smoothing with box size {[1, median_box]} angstroms ({[1, median_box_pix]} pixels)")
        fiberflat._data = ndimage.filters.median_filter(fiberflat._data, (1, median_box_pix))

    # calculate median spectrum
    log.info(f"caculating normalization in full wavelength range ({fiberflat._wave.min():.2f} - {fiberflat._wave.max():.2f} angstroms)")
    norm = bn.nanmedian(fiberflat._data, axis=0)
    norm_wave = bn.nanmedian(fiberflat._wave, axis=0)

    # clip wavelength range for median spectrum
    if wave_range is not None:
        log.info(f"limiting wavelength range to {wave_range[0]:.2f} - {wave_range[1]:.2f} angstroms")
        wave_select = (wave_range[0] <= norm_wave) & (norm_wave <= wave_range[1])
        norm[~wave_select] = numpy.nan

    # normalize fibers where norm has valid values
    log.info(f"computing fiberflat across {fiberflat._fibers} fibers and {(~numpy.isnan(norm)).sum()} wavelength bins")
    normalized = fiberflat._data / norm[None, :]
    fiberflat._data = normalized
    fiberflat._mask |= normalized <= 0

    # apply clipping
    if clip_range is not None:
        log.info(f"cliping fiberflat to range {clip_range[0]:.2f} - {clip_range[1]:.2f}")
        fiberflat._data = numpy.clip(fiberflat._data, clip_range[0], clip_range[1])

    # apply gaussian smoothing
    if gaussian_kernel > 0:
        gaussian_kernel_pix = int(gaussian_kernel / wdelt)
        log.info(f"applying gaussian smoothing with kernel size {gaussian_kernel} angstroms ({gaussian_kernel_pix} pixels)")
        for ifiber in range(rss._fibers):
            spec = fiberflat.getSpec(ifiber)
            spec.smoothSpec(gaussian_kernel_pix, method="gauss")
            fiberflat._data[ifiber, :] = spec._data

    # polynomial smoothing
    if poly_deg != 0:
        log.info(f"applying polynomial fitting with degree {poly_deg} and kind '{poly_kind}'")
        for ifiber in range(fiberflat._fibers):
            spec = fiberflat.getSpec(ifiber)
            spec.smoothPoly(deg=poly_deg, poly_kind=poly_kind)
            fiberflat._data[ifiber, :] = spec._data

    # interpolate masked pixels in fiberflat
    for ifiber in range(fiberflat._fibers):
        wave, data, mask = fiberflat._wave[ifiber], fiberflat._data[ifiber], fiberflat._mask[ifiber]
        mask |= ~numpy.isfinite(data)
        if numpy.sum(~mask) == 0:
            continue
        fiberflat._data[ifiber, mask] = interpolate.interp1d(wave[~mask], data[~mask], bounds_error=False, assume_sorted=True)(wave[mask])
        fiberflat._mask[ifiber, mask] = False

    # create diagnostic plots
    log.info("creating diagnostic plots for fiberflat")
    fig, axs = create_subplots(to_display=display_plots, nrows=3, ncols=1, figsize=(12, 15), sharex=True)
    # plot original continuum exposure, fiberflat and corrected fiberflat per fiber
    colors = plt.cm.Spectral(numpy.linspace(0, 1, fiberflat._fibers))
    rss._data[rss._mask] = numpy.nan
    stdev_ori = biweight_scale(rss._data, axis=0, ignore_nan=True)[1950:2050].mean()
    stdev_new = biweight_scale(rss._data/fiberflat._data, axis=0, ignore_nan=True)[1950:2050].mean()
    log.info(f"flatfield statistics: {stdev_ori = :.2f}, {stdev_new = :.2f} ({stdev_new/stdev_ori*100:.2f}%)")
    for ifiber in range(fiberflat._fibers):
        # input data
        axs[0].step(rss._wave[ifiber], rss._data[ifiber], color=colors[ifiber], alpha=0.5, lw=1)
        # fiberflat
        axs[1].step(fiberflat._wave[ifiber], fiberflat._data[ifiber], lw=1, color=colors[ifiber])
        # corrected fiberflat
        axs[2].step(fiberflat._wave[ifiber], rss._data[ifiber] / fiberflat._data[ifiber], lw=1, color=colors[ifiber])
    # plot median spectrum
    axs[0].step(norm_wave, norm, color="0.1", lw=2, label="median spectrum")
    axs[2].step(norm_wave, norm, color="0.1", lw=2, label="median spectrum")
    # add labels and titles and set axis limits
    ymax = bn.nanmean(norm) + bn.nanstd(rss._data) * 3
    axs[0].set_ylim(0, ymax)
    axs[0].set_ylabel(f"counts ({unit})")
    axs[0].set_title("median spectrum", loc="left")
    axs[1].set_ylim(0, 3.0)
    axs[1].set_ylabel("relative transmission")
    axs[1].set_title("fiberflat", loc="left")
    axs[2].set_ylim(0, ymax)
    axs[2].set_ylabel(f"corr. counts ({unit})")
    axs[2].set_title("corrected fiberflat", loc="left")
    axs[2].set_xlabel("wavelength (angstroms)")
    fig.suptitle(f"fiberflat creation for {channel = }", fontsize=16)
    # display/save plots
    save_fig(
        fig,
        product_path=out_rsss[0],
        to_display=display_plots,
        figure_path="qa",
        label="fiberflat"
    )

    for i in range(len(in_rsss)):
        log.info(f"writing fiberflat to {os.path.basename(out_rsss[i])}")
        spec_mask = (fibers == (i+1))
        wave_cam = fiberflat._wave[spec_mask, :]
        data_cam = fiberflat._data[spec_mask, :]
        mask_cam = fiberflat._mask[spec_mask, :]

        fiberflat_cam = RSS(wave=wave_cam, data=data_cam, mask=mask_cam, header=headers[i])

        # apply illumination correction if requested
        if illumination_corr:
            _, factors = _illumination_correction(fiberflat_cam, apply_correction=True)
            log.info(f"telescope illumination correction factors: {factors}")

        # perform some statistic about the fiberflat
        if fiberflat_cam._mask is not None:
            select = numpy.logical_not(fiberflat_cam._mask)
        else:
            select = fiberflat_cam._data == fiberflat_cam._data
        min = bn.nanmin(fiberflat_cam._data[select])
        max = bn.nanmax(fiberflat_cam._data[select])
        mean = bn.nanmean(fiberflat_cam._data[select])
        median = bn.nanmedian(fiberflat_cam._data[select])
        std = bn.nanstd(fiberflat_cam._data[select])
        log.info(f"fiberflat statistics: {min = :.3f}, {max = :.3f}, {mean = :.2f}, {median = :.2f}, {std = :.3f}")

        fiberflat_cam.setHdrValue(
            "HIERARCH PIPE FLAT MIN", float("%.3f" % (min)), "Mininum fiberflat value"
        )
        fiberflat_cam.setHdrValue(
            "HIERARCH PIPE FLAT MAX", float("%.3f" % (max)), "Maximum fiberflat value"
        )
        fiberflat_cam.setHdrValue(
            "HIERARCH PIPE FLAT AVR", float("%.2f" % (mean)), "Mean fiberflat value"
        )
        fiberflat_cam.setHdrValue(
            "HIERARCH PIPE FLAT MED", float("%.2f" % (median)), "Median fiberflat value"
        )
        fiberflat_cam.setHdrValue(
            "HIERARCH PIPE FLAT STD", float("%.3f" % (std)), "rms of fiberflat values"
        )
        fiberflat_cam._header["BUNIT"] = "dimensionless"
        fiberflat_cam._header["IMAGETYP"] = "fiberflat"
        fiberflat_cam.writeFitsData(out_rsss[i])

    return fiberflat


def correctTraceMask_drp(trace_in, trace_out, logfile, ref_file, poly_smooth=""):
    """
    Corrects the trace mask of the central fiber position for possible offsets
    in cross-dispersion direction due to flexure effects with respect to the
    calibration frames taken for this object. The offfsets need to be
    determined beforehand via the offsetTrace task. The offsets can be smoothed
    and/or extrapolated along the dispersion axis.

    Parameters
    ----------
    trace_in : string
        Input RSS FITS file containing the traces of the fiber position on the CCD
    trace_out : string
        Output RSS FITS file with offset corrected fiber position traces
    logfile : string
        Input ASCII logfile containing the previously measured offset for
        certain reference emission line in cross-dispersion direction
    ref_file : string
        Reference file under which the offsets are stored in the logfile for
        this specific RSS
    poly_smooth: string of integer, optional with default: ''
        Degree of the polynomial which is used to smooth/extrapolate the
        offsets as a function of wavelength (positiv: normal polynomial,
        negative: Legandre polynomial) No smoothing is performed if this
        parameter is empty an a median offset is used instead.

    Examples
    --------
    user:> lvmdrp rss correctTraceMask TRACE_IN.fits TRACE_OUT.fits OFFSET_TRACE.log /
     > REF_File_name

    user:> lvmdrp rss correctTraceMask TRACE_IN.fits TRACE_OUT.fits OFFSET_TRACE.log /
    > REF_File_name poly_smooth= -6
    """
    log = open(logfile, "r")
    log_lines = log.readlines()
    i = 0
    while i < len(log_lines):
        split = log_lines[i].split()
        z = 1
        if len(split) == 1 and split[0] == ref_file:
            offsets = []
            lines = []
            cross_pos = []
            disp_pos = []
            while i + z < len(log_lines):
                split1 = log_lines[i + z].split()
                split2 = log_lines[i + z + 1].split()
                split3 = log_lines[i + z + 2].split()
                if len(split1) > 1:
                    offsets.append(numpy.array(split3[1:]).astype("float32"))
                    cross_pos.append(numpy.array(split1[1:]).astype("float32"))
                    disp_pos.append(numpy.array(split2[1:]).astype("float32"))
                    lines.append(float(split3[0]))
                else:
                    # incomplete = False
                    break
                z += 3
            break
        i += 1

        log.close()
    offsets = numpy.array(offsets)
    cross_pos = numpy.array(cross_pos)
    disp_pos = numpy.array(disp_pos)
    trace = TraceMask.from_file(trace_in)

    if poly_smooth == "":
        trace = trace + (bn.median(offsets.flatten()) * -1)
    else:
        split_trace = trace.split(offsets.shape[1], axis="y")
        offset_trace = TraceMask()
        offset_trace.createEmpty(data_dim=trace._data.shape)
        for j in range(len(split_trace)):
            offset_spec = Spectrum1D(wave=disp_pos[:, j], data=offsets[:, j])
            wave = numpy.arange(trace._data.shape[1])
            offset_spec.smoothPoly(
                order=int(poly_smooth),
                start_wave=wave[0],
                end_wave=wave[-1],
                ref_base=wave,
            )
            if j > 0:
                corr_trace = split_trace[j] + (offset_spec * -1)
                offset_trace.append(corr_trace)
            else:
                offset_trace = split_trace[j] + (offset_spec * -1)

        trace = offset_trace

    trace.writeFitsData(trace_out)


def apply_fiberflat(in_rss: str, out_frame: str, in_flat: str,
                    sky_cwaves: Dict[str, float] = SKYLINES_FIBERFLAT,
                    dwave: float = 10.0,
                    fiber_radius: float = 1.0, oversampling_factor: int = 100,
                    groupby: str = "spec", coadd_method="fit",
                    norm_method=lambda x: biweight_location(x, ignore_nan=True),
                    display_plots: bool = False) -> RSS:
    """applies fiberflat correction to target RSS file

    This function applies a fiberflat correction to a target RSS file. The
    fiberflat correction is computed by the create_fiberflat function. The
    fiberflat correction is applied by dividing the target RSS by the fiberflat
    RSS. The fiberflat RSS needs to have the same number of fibers and the same
    wavelength grid as the target RSS.

    Parameters
    ----------
    in_rss : str
        input RSS file path to be corrected
    out_frame : str
        output lvmFrame file path with fiberflat correction applied
    in_flat : str
        input RSS file path to the fiberflat
    clip_below : float, optional
        minimum relative transmission considered. Values below will be masked, by default 0.0

    Returns
    -------
    RSS
        fiberflat corrected RSS
    """
    # load target data
    log.info(f"reading target data from {os.path.basename(in_rss)}")
    rss = RSS.from_file(in_rss)
    channel = rss._header["CCD"][0]
    sky_cwave = sky_cwaves[channel]

    # load fiberflat
    log.info(f"reading fiberflat from {in_flat}")
    mflat = RSS.from_file(in_flat)
    if mflat._wave is None:
        mflat.set_wave_trace(rss._wave_trace)
        mflat.set_wave_array()

    # check if fiberflat has the same number of fibers as the target data
    if rss._fibers != mflat._fibers:
        log.error(f"number of fibers in target data ({rss._fibers}) and fiberflat ({mflat._fibers}) do not match")
        raise RuntimeError(f"number of fibers in target data ({rss._fibers}) and fiberflat ({mflat._fibers}) do not match")

    # check if fiberflat has the same wavelength grid as the target data
    if not numpy.isclose(rss._wave, mflat._wave).all():
        log.warning("target data and fiberflat have different wavelength grids")
        rss.add_header_comment("target data and fiberflat have different wavelength grids")
    if not mflat._header.get(f"{channel} FIBERFLAT SKYCORR", False):
        warnings.warn("Using a master fiber flat without spectrograph-to-spectrograph correction")

    # apply flatfield and measure sky lines
    rss /= mflat
    skyline_slit = rss.fit_lines_slit(cwaves=sky_cwave, dwave=dwave, fiber_radius=1.0, select_fibers="Sci")

    fig = plt.figure(figsize=(14,3*2))
    fig.suptitle(f"Fiber flatfield correction for {channel = } around sky line @ {sky_cwave:.2f} Angstroms", fontsize="xx-large")
    gs_gra = gridspec.GridSpec(2, 5, hspace=0.01, wspace=0.01, left=0.07, right=0.99, figure=fig)
    gs_cor = gridspec.GridSpec(2, 5, hspace=0.5, wspace=0.01, left=0.07, right=0.99, figure=fig)
    axs = [fig.add_subplot(gs_gra[0, j]) for j in range(5)]
    rss.fit_ifu_gradient(cwave=sky_cwave, dwave=dwave, groupby=groupby,
                         fiber_radius=fiber_radius, oversampling_factor=oversampling_factor,
                         guess_coeffs=[1,0,0,0], fixed_coeffs=[3], coadd_method=coadd_method,
                         norm_method=norm_method, axs=axs)
    ax_cor = fig.add_subplot(gs_cor[-1, :])
    ax_cor.set_title(f"Flatfielded skyline @ {sky_cwave:.2f}+/-{dwave:.2f} Angstroms", loc="left")
    ax_cor.set_xlabel("Fiber ID", fontsize="large")
    ax_cor.set_ylabel("Normalized counts", fontsize="large")
    ax_cor.set_ylim(0.92, 1.08)
    slit(x=rss._slitmap["fiberid"].data, y=skyline_slit, data=rss._data, ax=ax_cor)
    save_fig(fig, out_frame, to_display=display_plots, figure_path="qa", label="fiberflat_correction")

    # update pixel mask
    rss._mask = numpy.isnan(rss._data)|numpy.isnan(rss._error)

    # create lvmFrame
    log.info(f"writing lvmFrame to {os.path.basename(out_frame)}")
    lvmframe = lvmFrame(
        data=rss._data,
        error=rss._error,
        mask=rss._mask,
        cent_trace=rss._cent_trace,
        width_trace=rss._width_trace,
        wave_trace=rss._wave_trace,
        lsf_trace=rss._lsf_trace,
        slitmap=rss._slitmap,
        superflat=mflat._data
    )
    lvmframe.set_header(orig_header=rss._header.copy(), flatname=os.path.basename(in_flat))
    lvmframe.writeFitsData(out_frame)

    return rss, lvmframe


def combine_rsss(in_rsss, out_rss, method="mean", normalize=False, normalize_percentile=75, mask_unlit_std=False):
    """combines the given RSS list to a single RSS using a statistic

    Parameters
    ----------
    in_rsss : array_like
        list of RSS file paths
    out_rss : str
        output RSS file path
    method : str, optional
        statistic to use for combining the RSS objects, by default "mean"
    normalize : bool, optional
        scale each RSS to a common level before combining, by default False
    normalize_percentile : float, optional
        percentile of each RSS used to compute the normalization factor, by default 75
    mask_unlit_std : bool, optional
        mask non-exposed standard fibers in each RSS before combining, so that
        they do not bias the combination, by default False
    """
    rss_list = []
    if mask_unlit_std:
        log.info(f"identifying exposed standard fibers in {len(in_rsss)} RSSs:")
    for i in in_rsss:
        # load subimages from disc and append them to a list
        rss = loadRSS(i)
        if mask_unlit_std:
            rss = _mask_unlit_std_fibers(rss)
        rss_list.append(rss)
    # combined_header = combineHdr(rss_list)
    combined_rss = RSS()
    combined_rss.combineRSS(rss_list, method=method, normalize=normalize, normalize_percentile=normalize_percentile)
    # combined_rss.setHeader(header=combined_header._header)
    # write out FITS file
    combined_rss.writeFitsData(out_rss)


def apertureFluxRSS_drp(
    in_rss, center_x, center_y, arc_radius, hdr_prefix, flux_type="mean,3900,4600"
):
    """combines a selection of fibers within a set aperture into a single spectrum

    Parameters
    ----------
    in_rss : str
        intput RSS file path
    center_x : float
        X coordinate of the aperture center
    center_y : float
        Y coordinate of the aperture center
    arc_radius : float
        aperture radius in spaxels
    hdr_prefix : str
        header prefix
    flux_type : str, optional
        collapse resulting spectrum, by default "mean,3900,4600"
    """
    flux_type = flux_type.split(",")
    center_x = float(center_x)
    center_y = float(center_y)
    arc_radius = float(arc_radius)
    # load subimages from disc and append them to a list
    rss = loadRSS(in_rss)

    spec = rss.createAperSpec(center_x, center_y, arc_radius)
    if flux_type[0] == "mean" or flux_type[0] == "sum" or flux_type[0] == "median":
        start_wave = float(flux_type[1])
        end_wave = float(flux_type[2])
        flux_spec = spec.collapseSpec(
            method=flux_type[0], start=start_wave, end=end_wave
        )

        rss.setHdrValue(
            hdr_prefix + " APER FLUX",
            flux_spec[0],
            flux_type[0] + " flux from %.0f to %.0f" % (start_wave, end_wave),
        )
        rss.setHdrValue(
            hdr_prefix + " APER ERROR",
            flux_spec[1],
            flux_type[0] + " error from %.0f to %.0f" % (start_wave, end_wave),
        )
    else:
        passband = PassBand()
        passband.loadTxtFile(
            flux_type[0], wave_col=int(flux_type[1]), trans_col=int(flux_type[2])
        )
        flux_spec = passband.getFluxPass(spec)
        #  print flux_spec
        rss.setHdrValue(
            hdr_prefix + " APER FLUX",
            float("%.3f" % flux_spec[0]),
            flux_type[0].split("/")[-1].split(".")[0]
            + " band flux (%.1farcsec diameter)" % (2 * arc_radius),
        )
        if flux_spec[1] is not None:
            rss.setHdrValue(
                hdr_prefix + " APER ERR",
                float("%.3f" % flux_spec[1]),
                flux_type[0].split("/")[-1].split(".")[0]
                + " band error (%.1farcsec diameter)" % (2 * arc_radius),
            )
    rss.writeFitsData(in_rss)


def matchFluxRSS_drp(
    rsss,
    center_x,
    center_y,
    arc_radius,
    hdr_prefixes,
    start_wave="3800",
    end_wave="4600",
    polyorder="2",
    verbose="0",
):
    """matches the flux level of the given RSS list within an aperture

    Parameters
    ----------
    rsss : array_like
        input RSS file paths
    center_x : float
        X coordinate of fiber center
    center_y : float
        Y coordinate of fiber center
    arc_radius : float
        aperture radius in spaxels
    hdr_prefixes : str
        header prefix
    start_wave : str, optional
        initial wavelength value, by default "3800"
    end_wave : str, optional
        final wavelength value, by default "4600"
    polyorder : str, optional
        polynomial degree, by default "2"
    verbose : str, optional
        whether to show information and plots or not, by default "0"
    """
    verbose = int(verbose)
    list_rss = rsss.split(",")
    center_x = float(center_x)
    center_y = float(center_y)
    if start_wave != "":
        start_wave = float(start_wave)
    else:
        start_wave = None
    if end_wave != "":
        end_wave = float(end_wave)
    else:
        end_wave = None
    hdr_prefixes = hdr_prefixes.split(",")
    arc_radius = float(arc_radius)
    polyorder = int(polyorder)
    specs = []
    fluxes = []
    for i in range(len(list_rss)):
        # load subimages from disc and append them to a list
        rss = loadRSS(list_rss[i])
        specs.append(rss.createAperSpec(center_x, center_y, arc_radius))
        fluxes.append(bn.median(specs[i]._data))

    order = numpy.argsort(fluxes)
    #   print fluxes, order
    for i in range(len(list_rss)):
        rss = loadRSS(list_rss[i])
        ratio = specs[order[-1]] / specs[i]
        coeff = ratio.smoothPoly(
            order=polyorder, start_wave=start_wave, end_wave=end_wave
        )
        rss = rss * ratio
        rss._data = rss._data.astype(numpy.float32)
        rss._error = rss._error.astype(numpy.float32)
        if start_wave is not None:
            rss.setHdrValue(
                hdr_prefixes[i] + " RELFLUX START",
                start_wave,
                "Start wave for poly fit",
            )
        if end_wave is not None:
            rss.setHdrValue(
                hdr_prefixes[i] + " RELFLUX END", end_wave, "End wave for poly fit"
            )
        for m in range(len(coeff)):
            rss.setHdrValue(
                hdr_prefixes[i] + " RELFLUX POLY%i" % (m),
                "%.3E" % (coeff[len(coeff) - 1 - m]),
                "Polynomial coefficient",
            )

        rss.writeFitsData(list_rss[i])
        if verbose == 1:
            plt.plot(specs[i]._wave, (specs[order[-1]] / specs[i])._data, "-k")
            plt.plot(specs[i]._wave, ratio._data, "-r")
            # plt.plot((specs[i])._data,'-k')
            # plt.plot((specs[i]*ratio)._data,'-r')
    if verbose == 1:
        plt.show()


def includePosTab_drp(in_rss, position_table, offset_x="0.0", offset_y="0.0"):
    """
    Adds an ASCII file position table as a FITS table extension to the RSS file.
    An offset may be applied to the fiber positions in x and y direction independently.

    Parameters
    ----------
    in_rss : string
        Input RSS FITS file for which the position table will be added
    position_table : string
        Input position table ASCII file name
    offset_x : string of float, optional with default: '0.0'
        Offset applied to the fiber positions in x direction before being added
        to the RSS.
    offset_y : string of float, optional with default: '0.0'
        Offset applied to the fiber positions in y direction before being added
        to the RSS.

    Examples
    --------
    user:> lvmdrp rss includePosTab RSS.fits POSTAB.txt
    user:> lvmdrp rss includePosTab RSS.fits POSTAB.txt  offset_x=-5.0 offset_y=3.0
    """
    offset_x = float(offset_x)
    offset_y = float(offset_y)
    rss = RSS.from_file(in_rss)
    rss.loadTxtPosTab(position_table)
    rss.offsetPosTab(offset_x, offset_y)
    rss.writeFitsData(in_rss)


def copyPosTab_drp(in_rss, out_rss):
    """
    Copies the position table FITS extension from one RSS to another RSS FITS file.

    Parameters
    ----------
    in_rss : string
        Input RSS FITS file from which the position table will be taken.
    out_rss : string
        Output RSS FITS file (must already exist) in which the position table
        will be added.

    Examples
    --------
    user:> lvmdrp rss copyPosTab RSS1.fits RSS2.fits
    """
    rss1 = RSS.from_file(in_rss)
    rss2 = RSS.from_file(out_rss)
    rss2._shape = rss1._shape
    rss2._size = rss1._size

    rss2._arc_position_x = rss1._arc_position_x
    rss2._arc_position_y = rss1._arc_position_y
    rss2._good_fibers = rss1._good_fibers
    rss2._fiber_type = rss1._fiber_type
    rss2.writeFitsData(out_rss)


def offsetPosTab_drp(in_rss, offset_x, offset_y):
    """
    Applies an offset to the fiber positions in x and y direction independently.

    Parameters
    ----------
    in_rss : string
        Input RSS FITS file in which the position table will be changed by fiber offsets
    offset_x : string of float, optional with default: '0.0'
        Offset applied to the fiber positions in x direction.
    offset_y : string of float, optional with default: '0.0'
        Offset applied to the fiber positions in y direction.

    Examples
    --------
    user:> lvmdrp rss offsetPosTab RSS.fits offset_x=-5.0 offset_y=3.0
    """
    offset_x = float(offset_x)
    offset_y = float(offset_y)
    rss = RSS.from_file(in_rss)
    rss.offsetPosTab(offset_x, offset_y)
    rss.writeFitsData(in_rss)


def rotatePosTab_drp(in_rss, angle="0.0"):
    """
    Applies an offset to the fiber positions in x and y direction independently.

    Parameters
    ----------
    in_rss : string
        Input RSS FITS file in which the position table will be rotated around
        the bundle zero-point 0,0 by an angle
    angle : string of float, optional with default: '0.0'
        Angle applied to rotate the fiber positions counter-clockwise

    Examples
    --------
    user:> lvmdrp rss  RSS.fits rotate=152.0
    """
    angle = float(angle)
    rss = loadRSS(in_rss)
    new_pos = rss.rotatePosTab(angle)
    rss.setPosTab(new_pos)
    rss.writeFitsData(in_rss)


def createCube_drp(
    in_rss,
    cube_out,
    position_x="",
    position_y="",
    ref_pos_wave="",
    int_ref="1",
    mode="inverseDistance",
    resolution="1.0",
    sigma="1.0",
    radius_limit="5.0",
    min_fibers="3",
    slope="2",
    bad_threshold="0.01",
    replace_error="1e10",
    flip_x="0",
    flip_y="0",
    full_field="0",
    store_cover="0",
    parallel="auto",
    verbose="0",
):
    """create cube from given RSS

    Parameters
    ----------
    in_rss : str
        input RSS file path
    cube_out : str
        output cube file path
    position_x : str, optional
        input RSS file path for X coordinates, by default ""
    position_y : str, optional
        input RSS file path for Y coordinates, by default ""
    ref_pos_wave : str, optional
        reference wavelength, by default ""
    int_ref : str, optional
        reference kind, by default "1"
    mode : str, optional
        metric to use, by default "inverseDistance"
    resolution : str, optional
        spatial resolution, by default "1.0"
    sigma : str, optional
        standard deviation for the Gaussian weights, by default "1.0"
    radius_limit : str, optional
        maximum radius value, by default "5.0"
    min_fibers : str, optional
        minimum number of fibers, by default "3"
    slope : str, optional
        sharpness of the Gaussian weights, by default "2"
    bad_threshold : str, optional
        fraction of bad spaxels, by default "0.01"
    replace_error : str, optional
        error replacement for bad spaxels, by default "1e10"
    flip_x : str, optional
        whether to flip positions along X axis, by default "0"
    flip_y : str, optional
        whether to flip positions along Y axis, by default "0"
    full_field : str, optional
        whether to use the whole field or not, by default "0"
    store_cover : str, optional
        whether to store the cover or not, by default "0"
    parallel : str, optional
        whether to run in parallel or not, by default "auto"
    verbose : str, optional
        whether to show information and plots or not, by default "0"
    """
    resolution = float(resolution)
    sigma = float(sigma)
    radius_limit = float(radius_limit)
    min_fibers = int(min_fibers)
    slope = float(slope)
    bad_threshold = float(bad_threshold)
    flip_x = int(flip_x)
    flip_y = int(flip_y)
    int_ref = int(int_ref)
    replace_error = float(replace_error)
    verbose = int(verbose)
    store_cover = bool(store_cover)
    if position_x == "":
        pos_x = None
    else:
        # pos_x = Spectrum1D()
        # pos_x.loadFitsData(position_x)
        pos_x = loadRSS(position_x)
    if position_y == "":
        pos_y = None
    else:
        # pos_y = Spectrum1D()
        # pos_y.loadFitsData(position_y)
        pos_y = loadRSS(position_y)
    if ref_pos_wave != "":
        ref_pos_wave = float(ref_pos_wave)
    else:
        ref_pos_wave = None
    rss = loadRSS(in_rss)
    if flip_x == 1:
        rss._arc_position_x = -1 * rss._arc_position_x
    if flip_y == 1:
        rss._arc_position_y = -1 * rss._arc_position_y

    if int(full_field) == 0:
        full_field = False
    elif int(full_field) == 1:
        full_field = True

    if parallel == "auto":
        cpus = cpu_count()
    else:
        cpus = int(parallel)

    if pos_x is not None and pos_y is not None and ref_pos_wave is not None:
        idx = numpy.argmin(numpy.fabs(pos_x._wave - ref_pos_wave))
        ref_x = pos_x._data[0, idx]
        ref_y = pos_y._data[0, idx]
        if int_ref == 1:
            ref_x = numpy.rint(ref_x)
            ref_y = numpy.rint(ref_y)
        offset_x = (pos_x._data - ref_x) * -1
        if flip_x == 1:
            offset_x = offset_x * -1
        offset_y = (pos_y._data - ref_y) * -1
        if flip_y == 1:
            offset_y = offset_y * -1

        if verbose == 1:
            print(ref_x, ref_y)
            plt.plot(pos_x._wave, offset_x[0, :], "-k")
            plt.plot(pos_y._wave, offset_y[0, :], "-b")
            plt.show()

        if rss._shape == "C":
            if full_field:
                min_x = (
                    numpy.min(rss._arc_position_x + numpy.min(offset_x)) - rss._size[0]
                )
                max_x = (
                    numpy.max(rss._arc_position_x + numpy.max(offset_x)) + rss._size[0]
                )
                min_y = (
                    numpy.min(rss._arc_position_y + numpy.min(offset_y)) - rss._size[1]
                )
                max_y = (
                    numpy.max(rss._arc_position_y + numpy.max(offset_y)) + rss._size[1]
                )
            else:
                min_x = numpy.min(rss._arc_position_x) - rss._size[0]
                max_x = numpy.max(rss._arc_position_x) + rss._size[0]
                min_y = numpy.min(rss._arc_position_y) - rss._size[1]
                max_y = numpy.max(rss._arc_position_y) + rss._size[1]
                dim_x = numpy.rint(float(max_x - min_x) / resolution)
                dim_y = numpy.rint(float(max_y - min_y) / resolution)
            if int_ref == 2:
                ref_x = numpy.argsort(
                    numpy.fabs(
                        min_x + numpy.arange(dim_x) * resolution - offset_x[0, idx]
                    )
                )[0]
                ref_y = numpy.argsort(
                    numpy.fabs(
                        min_y + numpy.arange(dim_y) * resolution - offset_y[0, idx]
                    )
                )[0]
                off_x = (min_x + numpy.arange(dim_x)[ref_x] * resolution) - offset_x[
                    0, idx
                ]
                off_y = (min_y + numpy.arange(dim_y)[ref_y] * resolution) - offset_y[
                    0, idx
                ]
                offset_x = offset_x + off_x
                offset_y = offset_y + off_y
                ref_x += 1
                ref_y += 1
            dim_x = int(dim_x)
            dim_y = int(dim_y)
            min_x = float(min_x)
            min_y = float(min_y)
            max_x = float(max_x)
            max_y = float(max_y)

        elif rss._shape == "R":
            if not full_field:
                min_x = numpy.round(numpy.min(rss._arc_position_x), 4)
                max_x = numpy.round(numpy.max(rss._arc_position_x), 4)
                min_y = numpy.round(numpy.min(rss._arc_position_y), 4)
                max_y = numpy.round(numpy.max(rss._arc_position_y), 4)
                dim_x = (
                    numpy.round(numpy.rint(float(max_x - min_x) / resolution), 4) + 1
                )
                dim_y = (
                    numpy.round(numpy.rint(float(max_y - min_y) / resolution), 4) + 1
                )
                dim_x = int(dim_x)
                dim_y = int(dim_y)
                min_x = float(min_x)
                min_y = float(min_y)
            else:
                min_x = numpy.round(
                    numpy.min(
                        rss._arc_position_x[:, numpy.newaxis] + offset_x * resolution
                    ),
                    4,
                )
                max_x = numpy.round(
                    numpy.max(
                        rss._arc_position_x[:, numpy.newaxis] + offset_x * resolution
                    ),
                    4,
                )
                min_y = numpy.round(
                    numpy.min(
                        rss._arc_position_y[:, numpy.newaxis] + offset_y * resolution
                    ),
                    4,
                )
                max_y = numpy.round(
                    numpy.max(
                        rss._arc_position_y[:, numpy.newaxis] + offset_y * resolution
                    ),
                    4,
                )
                dim_x = (
                    numpy.round(numpy.rint(float(max_x - min_x) / resolution), 4) + 1
                )
                dim_y = (
                    numpy.round(numpy.rint(float(max_y - min_y) / resolution), 4) + 1
                )
                dim_x = int(dim_x)
                dim_y = int(dim_y)
                min_x = float(min_x)
                min_y = float(min_y)

        # needed to make sure the the c-code is compiled
        dummy_rss = RSS(
            data=numpy.zeros((rss._fibers, 2), dtype=numpy.float32),
            error=numpy.zeros((rss._fibers, 2), dtype=numpy.float32),
            mask=numpy.zeros((rss._fibers, 2), dtype=bool),
            wave=rss._wave[:2],
            shape=rss._shape,
            size=rss._size,
            arc_position_x=rss._arc_position_x,
            arc_position_y=rss._arc_position_y,
            good_fibers=rss._good_fibers,
            fiber_type=rss._fiber_type,
        )
        dummy_rss.createCubeInterDAR_new(
            offset_x,
            offset_y,
            min_x,
            max_x,
            min_y,
            max_y,
            dim_x,
            dim_y,
            mode=mode,
            sigma=sigma,
            resolution=resolution,
            radius_limit=radius_limit,
            min_fibers=min_fibers,
            slope=slope,
            bad_threshold=bad_threshold,
            full_field=full_field,
            replace_error=replace_error,
            store_cover=store_cover,
        )
    # set the dimension for the final array\

    if cpus > 1:
        pool = Pool(cpus)
        threads = []
        part_rss = rss.splitRSS(cpus)
        if pos_x is not None and pos_y is not None and ref_pos_wave is not None:
            offset_x = RSS(data=offset_x, wave=rss._wave)
            offset_y = RSS(data=offset_y, wave=rss._wave)
            part_offsets_x = offset_x.splitRSS(cpus)
            part_offsets_y = offset_y.splitRSS(cpus)

        data = []
        error = []
        error_weight = []
        mask = []
        cover = []

        for i in range(cpus):
            if pos_x is not None and pos_y is not None and ref_pos_wave is not None:
                threads.append(
                    pool.apply_async(
                        part_rss[i].createCubeInterDAR_new,
                        args=(
                            part_offsets_x[i]._data,
                            part_offsets_y[i]._data,
                            min_x,
                            max_x,
                            min_y,
                            max_y,
                            dim_x,
                            dim_y,
                            mode,
                            sigma,
                            radius_limit,
                            resolution,
                            min_fibers,
                            slope,
                            bad_threshold,
                            full_field,
                            replace_error,
                            store_cover,
                        ),
                    )
                )
            else:
                threads.append(
                    pool.apply_async(
                        part_rss[i].createCubeInterpolation,
                        args=(
                            mode,
                            sigma,
                            radius_limit,
                            resolution,
                            min_fibers,
                            slope,
                            bad_threshold,
                            replace_error,
                            store_cover,
                        ),
                    )
                )
        pool.close()
        pool.join()

        for i in range(cpus):
            cube = threads[i].get()
            if i == 0:
                header = cube._header
            data.append(cube._data)
            error.append(cube._error)
            error_weight.append(cube._error_weight)
            mask.append(cube._mask)
            cover.append(cube._cover)

        data = numpy.concatenate(data)
        if rss._error is not None:
            error = numpy.concatenate(error)
            error_weight = numpy.concatenate(error_weight)
        else:
            error = None
            error_weight = None
        mask = numpy.concatenate(mask)
        if store_cover and mode == "inverseDistance":
            cover = numpy.concatenate(cover)
        else:
            cover = None

        cube = Cube(
            data=data,
            error=error,
            mask=mask,
            wave=rss._wave,
            error_weight=error_weight,
            header=header,
            cover=cover,
        )
    else:
        if pos_x is not None and pos_y is not None and ref_pos_wave is not None:
            # print(rss.getHdrValue('CRVAL1'), rss.getHdrValue('CDELT1'))
            cube = rss.createCubeInterDAR_new(
                offset_x,
                offset_y,
                min_x,
                max_x,
                min_y,
                max_y,
                dim_x,
                dim_y,
                mode=mode,
                sigma=sigma,
                resolution=resolution,
                radius_limit=radius_limit,
                min_fibers=min_fibers,
                slope=slope,
                bad_threshold=bad_threshold,
                replace_error=replace_error,
                store_cover=store_cover,
            )
        else:
            # print(pos_x,pos_y,ref_pos_wave,'test')
            cube = rss.createCubeInterpolation(
                mode=mode,
                sigma=sigma,
                resolution=resolution,
                radius_limit=radius_limit,
                min_fibers=min_fibers,
                slope=slope,
                bad_threshold=bad_threshold,
                replace_error=replace_error,
                store_cover=store_cover,
            )

    #   Cube.writeFitsData('dat_'+cube_out, extension_data=0)
    #  Cube.writeFitsData('err_'+cube_out, extension_error=0)
    #  Cube.writeFitsData('mask_'+cube_out, extension_mask=0)
    if pos_x is not None and pos_y is not None and ref_pos_wave is not None:
        cube.setHdrValue("CRPIX1", ref_x, "Ref pixel for WCS")
        cube.setHdrValue("CRPIX2", ref_y, "Ref pixel for WCS")
    cube.writeFitsData(cube_out)


def correctGalExtinct_drp(in_rss, out_rss, Av, Rv="3.1", verbose="0"):
    """
    Corrects the wavelength calibrated RSS for the effect of galactic extinction using
    the galactic extinction curve from Cardelli et al. (1989).

    Parameters
    ----------
    in_rss : string
        Input RSS FITS file
    out_rss : string
        Output RSS FITS file with the corrected spectra
    Av : string of float
        V-band galactic extinction in magnitudes along the line of sight
    Rv : string of float, optional with default: '3.1'
        average E(B-V)/A(V) ratio
    verbose: string of integer (0 or 1), optional  with default: 1
        Show information during the processing on the command line (0 - no, 1 - yes)

    Examples
    --------
    user:> lvmdrp rss correctGalExtinct RSS_IN.fits RSS_OUT.fits 0.33
    """

    Av = float(Av)
    Rv = float(Rv)

    verbose = int(verbose)
    rss = loadRSS(in_rss)

    if len(rss._wave.shape) == 1:
        galExtCurve = galExtinct(rss._wave, Rv)
        Alambda = galExtCurve * Av
        if verbose == 1:
            plt.plot(1.0 / 10 ** (Alambda._data / -2.5))
            plt.show()
        rss_corr = rss * (1.0 / 10 ** (Alambda / -2.5))
    rss_corr.writeFitsData(out_rss)


def splitFile_drp(
    in_rss, data="", error="", mask="", wave="", fwhm="", position_table=""
):
    """
    Copies the different extension of the RSS into separate files.

    Parameters
    ----------
    in_rss : string
        Input RSS FITS file
    data : string, optional with default: ''
        Ouput FITS file name containing only the data RSS in its primary extension
    error : string, optional with default: ''
        Ouput FITS file name containing only the error RSS in its primary extension
    mask : string, optional with default: ''
        Ouput FITS file name containing only the bad pixel mask RSS in its
        primary extension
    wave : string, optional with default: ''
        Ouput FITS file name containing only the wavelength RSS in its primary extension
    fwhm : string, optional with default: ''
        Ouput FITS file name containing only the spectral resolution RSS in its
        primary extension
    position_table : string, optional with default: ''
        Ouput ASCII file of the position table in E3D format

    Examples
    ----------------
    user:> lvmdrp rss splitFile RSS_IN.fits DATA_RSS.fits
    user:> lvmdrp rss splitFile RSS_IN.fits mask=MASK_RSS.fits position_table=POSTAB.txt
    """
    rss = loadRSS(in_rss)

    if data != "" and rss._data is not None:
        rss.writeFitsData(data, extension_data=0, include_PT=False)

    if error != "" and rss._error is not None:
        rss.writeFitsData(error, extension_error=0, include_PT=False)

    if mask != "" and rss._mask is not None:
        rss.writeFitsData(mask, extension_mask=0, include_PT=False)

    if position_table != "" and rss._arc_position_x is not None:
        rss.writeTxtPosTab(position_table)


def maskFibers_drp(in_rss, out_rss, fibers, replace_error="1e10"):
    """masks fibers in the given RSS

    Parameters
    ----------
    in_rss : str
        input RSS file path
    out_rss : str
        output RSS file path
    fibers : array_like
        list of fibers to mask
    replace_error : str, optional
        replacement for masked error pixels, by default "1e10"
    """
    replace_error = float(replace_error)
    mask_fibers = fibers.split(",")

    rss = loadRSS(in_rss)
    for i in range(len(mask_fibers)):
        mfibers = mask_fibers[i].split("-")
        if len(mfibers) == 2:
            for f in range(int(mfibers[0]), int(mfibers[1]) + 1, 1):
                rss.maskFiber(f + 1, replace_error=replace_error)
        else:
            rss.maskFiber(int(mask_fibers[i]) - 1, replace_error=replace_error)
    rss.writeFitsData(out_rss)


def maskNAN_drp(in_rss, replace_error="1e12"):
    """mask NaN values in given RSS

    Parameters
    ----------
    in_rss : str
        input RSS file path
    replace_error : str, optional
        replacement for masked error pixels, by default "1e12"
    """
    rss = loadRSS(in_rss)
    select = numpy.isnan(rss._data)
    if numpy.sum(select) > 0:
        for i in range(rss._fibers):
            if numpy.sum(select[i, :]):
                rss._data[i, :] = 0
                if rss._error is not None:
                    rss._error[i, :] = float(replace_error)
                if rss._mask is not None:
                    rss._mask[i, :] = True
        rss.writeFitsData(in_rss)


def registerSDSS_drp(
    in_rss,
    out_rss,
    sdss_file,
    sdss_field,
    filter,
    ra,
    dec,
    hdr_prefix,
    search_box="20.0,2.6",
    step="1.0,0.2",
    offset_x="0.0",
    offset_y="0.0",
    quality_figure="",
    angle_key="SPA",
    parallel="auto",
    verbose="0",
):
    """
    Copies the different extension of the RSS into separate files.

    Parameters
    ----------
    in_rss : string
        Input RSS FITS file
    out_rss : string
        Output RSS FITS file
    sdss_file : string
        Original SDSS file in a given filter band that contains the object
        given in in_rss
    sdss_field : string
        Corresponding SDSS field calibration field for photometric calibration
    filter : string
        Filter response curve correponding to the SDSS file and covered by the
        data. The number of columns containing the wavelength and transmission
        are followed comma separated
    ra : string of float
        Right ascension of reference point to center the IFU in degrees
    dec: string of float
        Declination of reference point to center the IFU in degrees
    hdr_prefix : string
        Prefix for the FITS keywords in which the measurement parameters are
        stored. Need to start with 'HIERARCH'
    search_box : string list of floats with default '20.0,2.6'
        Search box size for subsequent iterations to construct the chi-square
        plane of the matching
    step : string list of floats with default '1.0,0.2'
        Sampling for subsequent iterations to construct the chi-square plane of
        the matching
    offset_x : string of float with default '0.0'
        Inital guess for the offset in x (right ascension ) direction
    offset_y : string of float with default '0.0'
        Inital guess for the offset in y (declination ) direction
    quality_figure : string with default  ''
        Name of the output quality control figure. If empty no figure will be produced
    parallel: either string of integer (>0) or  'auto', optional with default: 'auto'
        Number of CPU cores used in parallel for the computation. If set to
        auto, the maximum number of CPUs for the given system is used.
    verbose: string of integer (0 or 1), optional  with default: 1
        Show information during the processing on the command line (0 - no, 1 - yes)

    Examples
    ----------------
    user:> lvmdrp rss registerSDSS RSS_IN.fits RSS_OUT.fits SDSS_r_IMG.fits /
    > SDSS_FIELD.fit sloan_r.dat,0,1 234.0 20.3 'HIERARCH TEST'

    user:> lvmdrp rss registerSDSS RSS_IN.fits RSS_OUT.fits SDSS_r_IMG.fits /
    > SDSS_FIELD.fit sloan_r.dat,0,1 234.0 20.3 'HIERARCH TEST'  search_box=20,2 /
    > step=2,0.5 quality_figure='test.png' parralel=3 verbose=1
    """

    search_box = numpy.array(search_box.split(",")).astype(numpy.float32)
    step = numpy.array(step.split(",")).astype(numpy.float32)
    offset_x = float(offset_x)
    offset_y = float(offset_y)
    verbose = int(verbose)

    rss = loadRSS(in_rss)

    filter = filter.split(",")
    posTab = rss.getPositionTable()
    # fiber_area = numpy.pi * posTab._size[0] ** 2
    img = loadImage(sdss_file)
    sdssimg = img.calibrateSDSS(sdss_field)
    spa = -1 * img.getHdrValue(angle_key)
    scale = 0.396
    # sdssimg._header.verify('fix')
    wcs = WCS(sdssimg._header)
    pix_coordinates = flatten(wcs.world_to_pix(ra, dec))
    passband = PassBand()
    passband.loadTxtFile(filter[0], wave_col=int(filter[1]), trans_col=int(filter[2]))

    best_offset_x = offset_x
    best_offset_y = offset_y
    for i in range(len(search_box)):
        if verbose == 1:
            print("Start iteration %d" % (i + 1))
            print(
                "Searchbox %.2f arcsec with sampling of %.2f arcsec"
                % (search_box[i], step[i])
            )
        if i > 0:
            offset_x = best_offset_x
            offset_y = best_offset_y
        (
            offsets_xIFU,
            offsets_yIFU,
            chisq,
            scale_flux,
            AB_flux,
            valid_fibers,
        ) = rss.registerImage(
            sdssimg,
            passband,
            search_box[i],
            step[i],
            pix_coordinates[0] + 1,
            pix_coordinates[1] + 1,
            scale,
            spa,
            offset_x,
            offset_y,
            parallel=parallel,
        )
        # idx = numpy.indices(chisq.shape)
        # select_valid = numpy.max(valid_fibers)-2<valid_fibers
        # select_best=numpy.min(chisq[select_valid])==chisq
        select_best = numpy.min(chisq) == chisq
        best_offset_x = offsets_xIFU[select_best][0]
        best_offset_y = offsets_yIFU[select_best][0]
        best_chisq = chisq[select_best][0]
        best_scale = scale_flux[select_best][0]
        best_valid = valid_fibers[select_best][0]

        if verbose == 1:
            print("Best offset in RA: %.2f" % (-1 * best_offset_x))
            print("Best offset in DEC: %.2f" % (-1 * best_offset_y))
            print("Minimum Chi-square: %.1f" % (best_chisq))
            print("Valid fibers: %.1f" % (best_valid))
            print("Photometric scale factor: %.3f" % (best_scale))

    rss = loadRSS(in_rss)
    if rss._size is not None:
        rss.offsetPosTab(-1 * best_offset_x, -1 * best_offset_y)
    rss = rss * best_scale
    rss._data = rss._data.astype(numpy.float32)
    # rss_error = rss._error.astype(numpy.float32)
    rss.setHdrValue(
        hdr_prefix + " PIPE OFFX",
        float("%.2f" % (best_offset_x)),
        "IFU RA offset from ref coordinate",
    )
    rss.setHdrValue(
        hdr_prefix + " PIPE OFFY",
        float("%.2f" % (best_offset_y)),
        "IFU DEC offset from ref coordinate",
    )
    rss.setHdrValue(
        hdr_prefix + " PIPE CHISQ",
        float("%.2f" % (best_chisq)),
        "CHISQ of image matching",
    )
    rss.setHdrValue(
        hdr_prefix + " PIPE VALIDFIB",
        int("%d" % (best_valid)),
        "Valid fibers for image matching",
    )
    rss.setHdrValue(
        hdr_prefix + " PIPE PHOTSCL",
        float("%.3f" % (best_scale)),
        "photometric scale factor",
    )
    rss.writeFitsData(out_rss)

    if quality_figure != "" or verbose == 1:
        flux = sdssimg.extractApertures(
            posTab,
            pix_coordinates[0],
            pix_coordinates[1],
            scale,
            angle=spa,
            offset_arc_x=best_offset_x,
            offset_arc_y=best_offset_y,
        )

        fig = plt.figure(figsize=(16, 6))
        ax1 = fig.add_axes([0.01, 0.08, 0.3, 0.79])
        ax2 = fig.add_axes([0.32, 0.08, 0.3, 0.79])
        x_pos = rss._arc_position_x + best_offset_x
        y_pos = rss._arc_position_y + best_offset_y
        select_nan = numpy.isnan(AB_flux)
        norm = matplotlib.colors.LogNorm(
            vmin=numpy.min(AB_flux[numpy.logical_not(select_nan)]),
            vmax=numpy.max(AB_flux[numpy.logical_not(select_nan)]),
        )
        XY = numpy.hstack(
            ((x_pos).ravel()[:, numpy.newaxis], (y_pos).ravel()[:, numpy.newaxis])
        )
        circ = matplotlib.collections.CircleCollection(
            [60] * len(y_pos),
            offsets=XY,
            transOffset=ax1.transData,
            norm=norm,
            cmap=matplotlib.cm.gist_stern_r,
        )

        AB_flux[select_nan] = 1e-30
        circ.set_array(AB_flux.ravel())
        ax1.add_collection(circ)
        ax1.autoscale_view()
        ax1.set_xlim(-40, 40)
        ax1.set_ylim(-40, 40)
        ax1.set_xticks([])
        ax1.set_yticks([])
        ax1.set_title("CALIFA r band", fontsize=18, fontweight="bold")

        XY = numpy.hstack(
            ((x_pos).ravel()[:, numpy.newaxis], (y_pos).ravel()[:, numpy.newaxis])
        )
        circ2 = matplotlib.collections.CircleCollection(
            [60] * len(y_pos),
            offsets=XY,
            transOffset=ax2.transData,
            norm=norm,
            cmap=matplotlib.cm.gist_stern_r,
        )
        select_nan = numpy.isnan(flux[0])
        flux[0][select_nan] = 1e-30
        circ2.set_array((flux[0] / best_scale).ravel())
        ax2.add_collection(circ2)
        ax2.autoscale_view()
        ax2.set_xlim(-40, 40)
        ax2.set_ylim(-40, 40)
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.set_title("SDSS best-match CALIFA map", fontsize=18, fontweight="bold")

        ax3 = fig.add_axes([0.66, 0.08, 0.35, 0.83])
        norm = matplotlib.colors.LogNorm(
            vmin=100.0 / float(best_valid), vmax=numpy.max(chisq)
        )
        chi_map = ax3.imshow(
            chisq.T,
            origin="lower",
            interpolation="nearest",
            norm=norm,
            extent=[
                offsets_xIFU[0, 0] - step[i] / 2.0,
                offsets_xIFU[-1, 0] + step[i] / 2.0,
                offsets_yIFU[0, 0] - step[i] / 2.0,
                offsets_yIFU[0, -1] + step[i] / 2.0,
            ],
        )
        ax3.plot(best_offset_x, best_offset_y, "ok", ms=8)
        plt.colorbar(chi_map, ax=ax3, pad=0.0)
        ax3.set_xlabel("offset in RA [arcsec]", fontsize=18)
        ax3.set_ylabel("offset in DEC [arcsec]", fontsize=18)
        ax3.minorticks_on()
        for line in (
            ax3.xaxis.get_ticklines()
            + ax3.yaxis.get_ticklines()
            + ax3.xaxis.get_minorticklines()
            + ax3.yaxis.get_minorticklines()
        ):
            line.set_markeredgewidth(2.0)
        ax3.set_title(
            r"$\mathbf{\chi^2}$ matching for offsets", fontsize=18, fontweight="bold"
        )
        ax3.set_xlim(
            [offsets_xIFU[0, 0] - step[i] / 2.0, offsets_xIFU[-1, 0] + step[i] / 2.0]
        )
        ax3.set_ylim(
            [offsets_yIFU[0, 0] - step[i] / 2.0, offsets_yIFU[0, -1] + step[i] / 2.0]
        )
        if quality_figure != "":
            plt.savefig(quality_figure)
        if verbose == 1:
            plt.show()


def DAR_registerSDSS_drp(
    in_rss,
    sdss_file,
    sdss_field,
    ra,
    dec,
    out_prefix,
    ref_wave,
    coadd="150",
    step="150",
    smooth_poly="3",
    resolution="0.3,0.05",
    guess_x="0.0",
    guess_y="0.0",
    start_wave="",
    end_wave="",
    parallel="auto",
    verbose="0",
):
    resolution = numpy.array(resolution.split(",")).astype(numpy.float32)
    search_box = resolution * 5
    guess_x = float(guess_x)
    guess_y = float(guess_y)
    coadd = int(coadd)
    step = int(step)
    smooth_poly = int(smooth_poly)
    ref_wave = float(ref_wave)
    verbose = int(verbose)

    if start_wave == "":
        start_wave = None
    else:
        start_wave = float(start_wave)
    if end_wave == "":
        end_wave = None
    else:
        end_wave = float(end_wave)

    rss = loadRSS(in_rss)
    posTab = rss.getPositionTable()
    fiber_area = numpy.pi * posTab._size[0] ** 2
    img = loadImage(sdss_file)
    sdssimg = img.calibrateSDSS(sdss_field)
    spa = -1 * img.getHdrValue("spa")
    scale = 0.396
    wcs = WCS(sdssimg._header)
    pix_coordinates = wcs.world_to_pixel(ra, dec)
    steps = int(numpy.rint(rss._res_elements / step))
    mean_wave = numpy.zeros(steps)
    position_x = numpy.zeros(steps, dtype=numpy.float32)
    position_y = numpy.zeros(steps, dtype=numpy.float32)

    passbands = []
    for m in range(steps):
        filter = numpy.zeros(rss._res_elements)
        filter[step * m : step * (m + 1)] = 1.0
        select_wave = filter > 0.0
        mean_wave[m] = numpy.mean(rss._wave[select_wave])
        passbands.append(PassBand(wave=rss._wave, data=filter))

    diff = (mean_wave - ref_wave) ** 2
    select_start = diff == numpy.min(diff)
    idx_pass = numpy.arange(steps)
    select_pass = idx_pass[select_start][0]
    passband = passbands[select_pass]
    (flux_rss, error_rss) = passband.getFluxRSS(rss)
    flux_rss = flux_rss * fiber_area
    error_rss = error_rss * fiber_area

    # rss_mag = passband.fluxToMag(flux_rss)
    # AB_flux = 10 ** (rss_mag / -2.5)
    # AB_eflux = error_rss * (AB_flux / flux_rss)
    # good_rss = flux_rss / error_rss > 3.0
    for i in range(len(search_box)):
        result = rss.registerImage(
            sdssimg,
            passband,
            search_box[i],
            resolution[i],
            pix_coordinates[0],
            pix_coordinates[1],
            scale,
            spa,
            guess_x,
            guess_y,
            parallel=parallel,
        )
        guess_x = result[0]
        guess_y = result[1]
    position_x[select_start] = guess_x
    position_y[select_start] = guess_y

    select_blue = mean_wave < mean_wave[select_start]
    select_red = mean_wave > mean_wave[select_start]
    for m in range(idx_pass[select_blue][-1], idx_pass[select_blue][0] - 1, -1):
        result = rss.registerImage(
            sdssimg,
            passbands[m],
            search_box[-1],
            resolution[-1],
            pix_coordinates[0],
            pix_coordinates[1],
            scale,
            spa,
            position_x[m + 1],
            position_y[m + 1],
            parallel=parallel,
        )
        position_x[m] = result[0]
        position_y[m] = result[1]

    for m in range(idx_pass[select_red][0], idx_pass[select_red][-1] + 1, 1):
        result = rss.registerImage(
            sdssimg,
            passbands[m],
            search_box[-1],
            resolution[-1],
            pix_coordinates[0],
            pix_coordinates[1],
            scale,
            spa,
            position_x[m - 1],
            position_y[m - 1],
            parallel=parallel,
        )
        position_x[m] = result[0]
        position_y[m] = result[1]

    spec_y = Spectrum1D(data=position_y, wave=mean_wave)
    spec_x = Spectrum1D(data=position_x, wave=mean_wave)
    spec_x.smoothPoly(
        order=smooth_poly, ref_base=rss._wave, start_wave=start_wave, end_wave=end_wave
    )
    spec_y.smoothPoly(
        order=smooth_poly, ref_base=rss._wave, start_wave=start_wave, end_wave=end_wave
    )
    spec_x.writeFitsData(out_prefix + ".cent_x.fits")
    spec_y.writeFitsData(out_prefix + ".cent_y.fits")
    if verbose == 1:
        plt.plot(mean_wave, position_x, "ob")
        plt.plot(spec_x._wave, spec_x._data, "-b")
        plt.plot(mean_wave, position_y, "ok")
        plt.plot(spec_y._wave, spec_y._data, "-k")
        plt.show()


def stack_spectrographs(in_rsss: List[str], out_rss: str) -> RSS:
    """Stacks the given RSS list spectrograph-wise

    Given a list of RSS files, this function stacks them spectrograph-wise
    (i.e. the RSS objects are stacked along the fiber ID axis). The output
    RSS object will have the full set of fibers (i.e. 1944).

    Parameters
    ----------
    in_rsss : List[str]
        list of RSS file paths
    out_rss : str
        output RSS file path

    Returns
    -------
    RSS
        stacked RSS object
    """

    rsss = [loadRSS(in_rss) for in_rss in in_rsss]

    log.info(f"stacking frames in {','.join([os.path.basename(in_rss) for in_rss in in_rsss])} along fiber ID axis")
    try:
        rss_out = RSS.from_spectrographs(*rsss)
    except TypeError as e:
        log.error(f'Cannot stack spectrographs: {e}')
        return

    # write output
    log.info(f"writing stacked RSS to {os.path.basename(out_rss)}")
    rss_out.writeFitsData(out_rss)

    return rss_out


def join_spec_channels(in_fframes: List[str], out_cframe: str, use_weights: bool = True):
    """Stitch together the three RSS channels (brz) into a single RSS.

    Given a list of three rss files (one per channel), this function
    stitches them together into a single RSS file. The output RSS file
    will have the same number of fibers as the input RSS files, but
    the wavelength range will be the union of the wavelength ranges
    of the input RSS files.

    Parameters
    ----------
    in_rsss : array_like
        list of RSS file paths for each spectrograph channel
    out_rss : str
    use_weights : bool, optional
        use inverse variance weights for channel combination, by default True

    Returns
    -------
    RSS
        combined RSS
    """

    # read all three channels
    log.info(f"loading RSS files: {', '.join([os.path.basename(in_rss) for in_rss in in_fframes])}")
    fframes = [lvmFFrame.from_file(in_rss) for in_rss in in_fframes]
    # set masked pixels to NaN
    [fframe.apply_pixelmask() for fframe in fframes]

    # combine channels
    new_rss = RSS.from_channels(*fframes, use_weights=use_weights)

    cframe = lvmCFrame(data=new_rss._data, error=new_rss._error, mask=new_rss._mask, header=new_rss._header,
                       wave=new_rss._wave, lsf=new_rss._lsf,
                       fluxcal_std=new_rss._fluxcal_std, fluxcal_sci=new_rss._fluxcal_sci, fluxcal_mod=new_rss._fluxcal_mod, slitmap=new_rss._slitmap)

    # write output RSS
    if out_cframe is not None:
        log.info(f"writing output RSS to {os.path.basename(out_cframe)}")
        cframe.writeFitsData(out_cframe)

    return cframe

# TODO: from Law+2016
# 	* normalize each fiber to unity
# 	* merge all fiber spectra into a single (supersampled) spectrum
# 	* fit with a basis-spline function, this is the superflat
# 	* evaluate the fitted function in the individual fiber wavelengths
# 	* normalize each evaluated superflat by the individual fiberflat
# 	* fit each normalized fiber with a bspline
# 	* interpolate across bad pixels
def createMasterFiberFlat_drp(
    in_fiberflat,
    out_masterflat,
    weighted=True,
    degree=3,
    smooth=3,
    start_wave=None,
    end_wave=None,
):
    """create mater fiberflat from RSS fiberflat

    Parameters
    ----------
    in_fiberflat : str
        input RSS file path
    out_masterflat : str
        output RSS file path
    weighted : bool, optional
        whether to use errors as weights or not, by default True
    degree : int, optional
        degree of the B-spline, by default 3
    smooth : int, optional
        degree of the smoothing B-spline, by default 3
    start_wave : float, optional
        initial wavelength value, by default None
    end_wave : float, optional
        final wavelength value, by default None
    """
    fiberflat = RSS.from_file(in_fiberflat)

    if len(fiberflat._wave.shape) == 1:
        # cannot create master flat with homogeneous wavelength sampled RSS
        return None
    else:
        superflat = fiberflat.create1DSpec()
        print(superflat)

        # good pixels in superflat
        good_pix = superflat._data > 0

        # define weights
        if weighted:
            weights = 1 / superflat._error[good_pix]
        else:
            weights = None

        knots, coeffs, deg = interpolate.splrep(
            superflat._wave[good_pix],
            superflat._data[good_pix],
            w=weights,
            s=None,
            k=degree,
            xb=start_wave,
            xe=end_wave,
        )
        print(knots, coeffs, deg)
        superflat_func = interpolate.BSpline(knots, coeffs, deg, extrapolate=False)
        print(superflat_func)

        fiberflats = []
        for ifiber in range(fiberflat._fibers):
            print(ifiber)
            fiber = fiberflat.getSpec(ifiber)
            select = numpy.logical_not(fiber._mask)
            wave_ori = fiber._wave

            norm = superflat_func(fiber._wave[select]) * (1 / fiber[select])
            norm.smoothSpec(smooth, method="BSpline")
            norm = norm.resampleSpec(wave_ori)
            fiberflats.append(norm)

        master_fiberflat = RSS.from_spectra1d(fiberflats)

        master_fiberflat.writeFitsData(out_masterflat)


@skip_on_missing_input_path(["in_std", "in_sky", "in_biases", "in_fiberflat", "in_arc", "ref_values"])
def quickQuality(
    in_sci,
    in_std,
    in_sky,
    in_biases,
    in_fiberflat,
    in_arc,
    out_report,
    ref_values,
    pct_level=98,
):
    """builds a quality report from the quick DRP outputs

    Parameters
    ----------
    in_std : str
        input RSS file path for standard stars
    in_sky : str
        input RSS file path for sky
    in_biases : array_like
        list of input image file path for biases
    in_fiberflat : str
        input RSS file path for fiberflat
    in_arc : str
        input RSS file path for arc
    out_report : str
        output file path for final report
    ref_values : str
        input YAML file contaning the reference values
    pct_level : int, optional
        percentile used in report, by default 98
    """
    # TODO: load reference values for qualitative quality flags
    ref_values = yaml.safe_load(open(ref_values, "r"))

    # load passbands
    responses = []
    for passband in DONE_PASS:
        # read passband
        response = PassBand()
        # TODO: use a combination of broadbands (avoid emission line contamination) and narrowbands around specific lines
        response.loadTxtFile(
            os.path.join(CONFIG_PATH, f"{passband}_passband.txt"),
            wave_col=1,
            trans_col=2,
        )
        responses.append(response)
    npassband = len(responses)

    # bias quality
    # 	- exposure name
    # 	- percentile counts in each quadrant and channel
    # 	- temperature of specs room (need for a bias?)
    # 	- UT (of observation or reduction?)
    # 	- qualitative quality (GOOD, BAD)
    frame_name = []
    avg_count, std_count, pct_count = [], [], []
    temps, times, flags = [], [], []
    for in_bias in in_biases:
        bias_img = loadImage(in_bias)

        # extract frame name
        frame_name = os.path.basename(in_bias).split(".")[0]
        _, camera, expnum = frame_name.split("-")
        frame_name.append(frame_name)

        # compute statistics
        quads_avg, quads_std, quads_pct = [], [], []
        for section in bias_img._header[f"{camera.upper()} AMP? TRIMSEC"]:
            quad = bias_img.getSection(section)
            quads_avg.append(numpy.mean(quad._data))
            quads_std.append(numpy.std(quad._data))
            quads_pct.append(numpy.percentile(quad._data, q=pct_level))
        avg_count.append(quads_avg)
        std_count.append(quads_std)
        pct_count.append(quads_pct)

        # extract other quantities
        temps.append(bias_img["TRUSTEMP"])
        times.append(Time(bias_img["DATE-OBS"], scale="tai"))
        # TODO: set quality flags
        flags.append("GOOD")

    # build bias table
    bias_table = Table(
        data={
            "frame_name": frame_name,
            "avg_count": numpy.asarray(avg_count),
            "std_count": numpy.asarray(std_count),
            f"{pct_level}p_count": numpy.asarray(pct_count),
            "temp": numpy.asarray(temps),
            "time": numpy.asarray(times),
            "flag": numpy.asarray(flags),
        },
        names=[
            "frame_name",
            "avg_count",
            "std_count",
            f"{pct_level}p_count",
            "temp",
            "time",
            "flag",
        ],
        units=[None, u.electron, u.electron, u.electron, u.Celsius, "UT", None],
    )

    # fiberflat
    # 	- exposure name
    # 	- fiber recovery (good/total)
    # 	- exp. time
    # 	- temperature of specs room
    # 	- UT
    # 	- median flux in e- in all given passpands
    # 	- quality (GOOD, BAD)
    # arc
    # 	- exposure name
    # 	- exp. time
    # 	- temperature of specs room
    # 	- UT
    # 	- wavelength center for each channel
    # 	- quality (GOOD, BAD)
    # std
    # 	- exposure name
    # 	- fiber recovery (good/total)
    # 	- exp. time
    # 	- temperature of specs room
    # 	- UT
    # 	- sky level for each channel
    # 	- S/N**2 for each channel
    # 	- quality (GOOD, BAD)
    frame_name, fiber_flavor = [], []
    flx, err, snr, sn2, mag = [], [], [], [], []
    temps, times, rfibs, expos, flags = [], [], [], [], []
    for kind, in_fiber in zip(
        ["flat", "arc", "sci", "std", "sky"],
        [in_fiberflat, in_arc, in_sci, in_std, in_sky],
    ):
        rss = loadRSS(in_fiber)
        snr_rss = copy(rss)
        snr_rss._data = rss._data / rss._error

        # extract frame name
        frame_name = os.path.basename(in_fiber).split(".")[0]
        frame_name.extend([frame_name] * rss._fibers)
        # extract fiber flavor
        fiber_flavor.extend([kind] * rss._fibers)
        # extract passband fluxes, errors and SN2
        flx_pass = numpy.zeros((rss._fibers, npassband))
        err_pass = numpy.zeros((rss._fibers, npassband))
        mag_pass = numpy.zeros((rss._fibers, npassband))
        snr_pass = numpy.zeros((rss._fibers, npassband))
        sn2_pass = numpy.zeros((rss._fibers, npassband))
        for i in enumerate(responses):
            flx_pass[:, i], err_pass[:, i], _, _, _ = responses[i].getFluxRSS(rss)
            snr_pass[:, i], _, _, _, _ = responses[i].getFluxRSS(snr_rss)
            mag_pass[:, i] = responses[i].fluxToMag(flx_pass)
            snr_pass[:, i] = snr_pass
            sn2_pass[:, i] = snr_pass**2
        flx.extend(flx_pass)
        err.extend(err_pass)
        snr.extend(snr_pass)
        sn2.extend(sn2_pass)
        mag.extend(mag_pass)

        # extract other quantities
        temps.extend([rss._header["TRUSTEMP"]] * rss._fibers)
        times.extend([Time(rss._header["OBS-TIME"], scale="tai")] * rss._fibers)
        rfibs.extend(rss._good_fibers / rss._fibers)
        expos.extend([rss._header["EXPTIME"]] * rss._fibers)
        # TODO: set quality flags
        flags.extend(["GOOD"] * rss._fibers)

        # calculations specific to each image type
        if kind == "flat":
            # TODO: calculate fiber transparency
            # 	- pull flat information from past (fiducial) fiberflats
            # 	- calculate fiber ratio between two consecutive (in time) flats
            # 	- calculate the median/mean statistic
            pass
        elif kind == "arc":
            # TODO:
            # 	- fraction of lines detected vs expected
            # 	- lines used to calculate wavelength solution
            # 	- distribution of polynomial coefficients for wavelength
            # 	- distribution of polynomial coefficients for LSF
            pass
        elif kind == "std":
            # TODO:
            # 	- calculate flux for each fiber
            # 	- calculate magnitud for each fiber
            # 	- calculate SN2 for each spec/channel
            pass
        elif kind == "sky":
            # TODO:
            # 	- calculate sky flux in passbands
            pass
        else:
            pass

    # build fibers table
    fiber_table = Table(
        data={
            "frame_name": frame_name,
            "fiber_flavor": fiber_flavor,
            "flx": flx,
            "err": err,
            "snr": snr,
            "sn2": sn2,
            "temp": temps,
            "time": times,
            "fibers_frac": rfibs,
            "exp_time": expos,
            "flag": flags,
        },
        unit=[
            None,
            None,
            u.electron,
            u.electron,
            None,
            None,
            u.Celcius,
            "UT",
            None,
            u.second,
            None,
        ],
    )

    # observation depth
    # depth = numpy.zeros(len(DONE_PASS))
    # for i, passband in enumerate(DONE_PASS):
    #     std_table = fiber_table[fiber_table["fiber_flavor"] == "std"]
    #     model = partial(_linear_model, xdata=std_table["mag"])
    #     res = least_squares(lambda pars: model(pars) - std_table["snr"], x0=(1, 0))

    #     depth[i] = _linear_model(res.x, DONE_MAGS[i]) ** 2

    # dump all tables in a multi-extension FITS
    metadata = fits.PrimaryHDU()
    # metadata["DONE"] = ((depth >= DONE_LIMS).all(), "is this tile ID done?")
    report_fits = fits.HDUList(
        [metadata] + [fits.table_to_hdu(bias_table), fits.table_to_hdu(fiber_table)]
    )
    report_fits[0].name = "BIAS"
    report_fits[1].name = "FLAT/ARC/STD/SKY"
    report_fits.writeto(out_report, overwrite=True)
