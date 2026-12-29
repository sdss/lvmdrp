#!/usr/bin/env python3

"""
Run the sky spectral decomposition on a median-stacked LVM frame.

The decomposition is `lvmskyml.decomposition.solar_lsf.SkyDecompPalaceCorrSolarBlueLSF`
(fit model ``palacecorr-aijc-vnf-split-zodi-lsf-spline2d-solarblue``): the
telluric split-zodi fit with ridge-corrected PALACE OH line strengths, whose
blue-channel LSF is either fitted from the solar lines (``--blue-lsf solar``)
or held at the survey-wide empirical reference (``--blue-lsf reference``).

The ``peak_memory_mb`` result column is NaN unless ``LVMSKY_MEASURE_PEAK_MEMORY=1``
is set: allocation tracing makes each fit ~2.8x slower.

Usage:
    lvmskyml decompose <data_file> [data_root] [options]

Example:
    lvmskyml decompose lvmsframe_median_stack.fits --blue-lsf reference --n-workers 8
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
# clarabel (Rust QP solver) and any other Rust/Rayon library ignore OMP_NUM_THREADS.
os.environ["RAYON_NUM_THREADS"] = "1"
os.environ["POLARS_MAX_THREADS"] = "1"
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["TBB_NUM_THREADS"] = "1"

import argparse
import hashlib
import json
import queue as queue_mod
import time
import traceback
import warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import multiprocessing as mp

import numpy as np
from astropy.io import fits
from tqdm import tqdm

from lvmskyml.decomposition.result_io import results_to_fits
from lvmskyml.decomposition.lsf_reference import (
    BUNDLED_CALIBRATION,
    load_fiber_references,
    mean_reference,
    survey_calibration_manifest,
)
from lvmskyml.decomposition.moon_zodi_model import (
    DEFAULT_DATA_ROOT as DEFAULT_MOON_ZODI_DATA_ROOT,
    SKYFAR_LINEAR_RIDGE_LAMBDA,
    SKYFAR_LINEAR_RIDGE_PALACE_OH_SUFFIX,
    file_sha256,
    validate_decomposition_data_root,
    wave_sha256,
)
from lvmskyml.decomposition.fit import SPLIT_ZODI_CONTINUUM_DEFAULTS, peak_memory_requested

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # threadpoolctl is optional; env vars are the fallback.
    threadpool_limits = None


def _clamp_native_threads(n=1):
    """Force every loaded thread pool (BLAS/OpenMP/Rayon/TBB/etc.) to `n` threads."""
    # Redundant with the env vars but catches lazy imports and fork-inherited pools.
    for var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "POLARS_MAX_THREADS",
        "NUMBA_NUM_THREADS",
        "TBB_NUM_THREADS",
    ):
        os.environ[var] = str(n)
    if threadpool_limits is not None:
        threadpool_limits(limits=n)


_clamp_native_threads(1)


_WORKER_DECOMPOSER = None
_WORKER_FACTOR = 1.0
_WORKER_HDU = None
_WORKER_FLUX = {}
_WORKER_INPUT_IVAR = {}
_WORKER_INPUT_MASK = {}
_WORKER_LSF = {}
_WORKER_META = None
_WORKER_PROGRESS_QUEUE = None
_WORKER_EXPOSURE_SECONDS = 900.0
_WORKER_WAVE = None
_WORKER_LOG_WAVE = None  # log(wave), for the reversal colour test
_WORKER_TELLURIC_CALCULATOR = None
_WORKER_DECOMPOSER_KWARGS = {}
_WORKER_SCIENCE_LINE_MASK = None
_WORKER_SCIENCE_LINE_FWHM = None
_WORKER_SENS_ABS = None  # absolute sensitivity on _WORKER_WAVE, when weighting
_WORKER_COMPACT_CACHE_DIR = None
_WORKER_RUN_FINGERPRINT = None
_WORKER_BLUE_REFERENCE_FILE = None
_WORKER_BLUE_REFERENCE = {}
_WORKER_BLUE_REFERENCE_SET = None
_WORKER_FIBER_ROLE = None
# FIBER_ROLE values (lvmskyml.medians.stack.FIBER_ROLE_CODES) of each stacked kind.
FIBER_ROLE_OF_KIND = {"sci": 1, "sky1": 2, "sky2": 3}
_PWV_FALLBACK_REPORTED = False

# Match lvmdrp.functions.fluxCalMethod.DEFAULT_PWV for invalid or missing PWV_MED.
DRP_DEFAULT_PWV_MM = 15.0

# --- per-pixel fit weights -------------------------------------------------
# Used when the input stack carries no IVAR: photon-noise weights from
# `lvmskyml.decomposition.pixel_weights`, the same noise model as the training loss.
#
# The weights are normalised to mean 1 over the good pixels of a row, so exptime,
# the fibre count and the flux factor cancel: only the shape of flux*sens(lambda)
# and the variance floor remain, and `moon_smooth_lambda`, `zodi_smooth_lambda` and
# `line_weight`, which are set for unit weights, keep their meaning.
#
# The weights change the moon/zodi partition and can raise the number of reversed
# first fits; the reversal retry below handles those rows.
FIT_PIXEL_WEIGHT_FLOOR_FRAC = 0.05
FIT_PIXEL_WEIGHT_EXPTIME_S = 900.0
# Per-arm fibre-count column; it only matters when the weights are not normalised.
FIT_PIXEL_WEIGHT_FIBRE_COLUMN = {
    "sci": "fibers_sci_used",
    "sky1": "fibers_sky_near_used",
    "sky2": "fibers_sky_far_used",
}


class _FailedInputError(ValueError):
    """Known bad input that must fail only its own row, not the whole chunk.

    Every subclass is caught by `_fit_worker_row` and turned into a
    same-schema NaN row through `failed_input_result`, so the row is recorded
    with `fit_status=failed_input` and its reason instead of aborting the
    worker.
    """


class _InvalidAirmassError(_FailedInputError):
    """Known bad-coordinate input that should fail only its own row."""


class _UnusableLSFError(_FailedInputError):
    """A row whose detector LSF has no pixel `_sanitised_lsf_row` can use."""

FIT_MODEL = "palacecorr-aijc-vnf-split-zodi-lsf-spline2d-solarblue"
# File-name form of FIT_MODEL.
FIT_MODEL_SUFFIX = "_palacecorr_aijc_vnf_split_zodi_lsf_spline2d_solarblue"
# The OH line strengths: SkyFar ridge-corrected PALACE populations.
PALACE_OH_SUFFIX = SKYFAR_LINEAR_RIDGE_PALACE_OH_SUFFIX
# Blue-channel LSF: "solar" fits it from the solar lines in the Moon/Zodi
# continuum; "reference" holds it at the empirical survey-wide reference of
# bundled CSV profiles (per fiber, or a shared selected-fiber mean for a median).
# A directory with the FITS form of the reference (SURVEY_LSF_REFERENCE) can be
# given instead.  R/Z are fitted in situ either way.
BLUE_LSF_CHOICES = ("solar", "reference")
DEFAULT_LSF_CALIBRATION_DIR = BUNDLED_CALIBRATION
SURVEY_LSF_REFERENCE = Path("survey") / "lsf_survey.fits"
# Refinement-cycle limit; the cycles stop earlier on convergence.
N_REFINEMENT_CYCLES = 30


def _fit_model_primary_meta(blue_lsf="reference", lsf_reference_file=None):
    metadata = {
        "DECOMPM": FIT_MODEL,
        "ZODICORR": (SPLIT_ZODI_ZODI_CORRECTION, "Leinert zodi correction used by the anchor"),
        "OHFILE": f"pmd_popmodel_OH{PALACE_OH_SUFFIX}.dat",
        "OHRIDGE": SKYFAR_LINEAR_RIDGE_LAMBDA,
    }
    if blue_lsf == "reference":
        if lsf_reference_file is None:
            lsf_reference_file = _survey_lsf_reference_file(blue_lsf, None)
        metadata["BLUELSF"] = "survey_reference"
        metadata["LSFREF"] = (str(lsf_reference_file), "blue LSF reference file")
        metadata["LSFREFSH"] = (file_sha256(lsf_reference_file), "sha256 of LSFREF")
        csv_reference = Path(lsf_reference_file).name == "manifest.json"
        metadata["LSFSRC"] = "csv" if csv_reference else "fits"
        metadata["LSFMEAN"] = "selected_fiber_equal_mean" if csv_reference else "legacy_fiber_equal_mean"
    else:
        metadata["BLUELSF"] = "solar_continuum_joint"
    return metadata


def _survey_lsf_reference_file(blue_lsf, lsf_calibration):
    """The survey reference file a `--blue-lsf reference` run uses, else None."""
    if blue_lsf not in BLUE_LSF_CHOICES:
        raise ValueError(f"blue_lsf must be one of {BLUE_LSF_CHOICES}, got {blue_lsf!r}")
    if blue_lsf == "solar":
        return None
    path = Path(DEFAULT_LSF_CALIBRATION_DIR if lsf_calibration is None else lsf_calibration)
    root = path.expanduser().resolve()
    path = root / "manifest.json" if (root / "manifest.json").is_file() else root / SURVEY_LSF_REFERENCE
    if not path.is_file():
        raise FileNotFoundError(f"Survey LSF reference not found: {path}")
    if path.name == "manifest.json":
        survey_calibration_manifest(path.parent)
    return path


# Continuum defaults, taken from lvmskyml.decomposition.fit.SPLIT_ZODI_CONTINUUM_DEFAULTS.
SPLIT_ZODI_N_KNOTS_DEFAULT = SPLIT_ZODI_CONTINUUM_DEFAULTS["n_zodi_spline_knots"]
SPLIT_ZODI_SMOOTH_LAMBDA_DEFAULT = SPLIT_ZODI_CONTINUUM_DEFAULTS["zodi_smooth_lambda"]
MOON_SMOOTH_LAMBDA_DEFAULT = SPLIT_ZODI_CONTINUUM_DEFAULTS["moon_smooth_lambda"]
# Identifiability constraints of the split moon/zodi continuum.  Without them the
# two families are degenerate in a way that the fit quality does not show: their
# colours come out in the wrong order, the moon family keeps flux with the Moon below
# the horizon, and the fitted zodi follows the lunar illumination.
#   * The ratio bounds on adjacent knots fix the colour ordering and stop a spline
#     from vanishing in mid-band.
#   * The bracket on the moon fraction fixes dark time.
#   * The absolute Leinert anchor fixes the zodi amplitude.
# They are not interchangeable.  Their cost is a slightly larger residual rms, mostly
# with a bright Moon.

# Retry on reversal.  In a reversed row (fitted moon continuum redder than the fitted
# zodi) the two families have swapped roles.  This is an error of shape assignment:
# the data barely distinguish the two branches, and a refit with a tighter shape bound
# (moon_ratio_bound = zodi_ratio_bound) restores the order with nearly unchanged
# amplitudes.  At 0.85 the median chi2 of such rows rises by about 3%, at 0.95 by about
# 8%.  Only reversed rows are refitted.
# The `reliability` column records the retry and flags a row that stays reversed.
SPLIT_ZODI_REVERSAL_RETRY_BOUND = 0.85
# Test geometry, as in lvmskyml.prediction.row_filters.split_zodi_reversal_diagnostics
# and lvmskyml.decomposition.reliability: only rows whose moon share of the moon+zodi
# continuum lies inside [frac, 1 - frac] carry ordering information.
SPLIT_ZODI_REVERSAL_MIN_COMPONENT_FRAC = 0.05
SPLIT_ZODI_REVERSAL_MIN_SEPARATION = 0.0
SPLIT_ZODI_AMP_PRIOR_TOL = SPLIT_ZODI_CONTINUUM_DEFAULTS["amp_prior_tol"]

# Bracket on the ratios of the diffuse species.  HO2, FeO and O2Ac are individually
# unidentifiable in the LVM band: without a bracket log10(FeO/HO2) spreads over about
# 10 dex and differs by about 0.6 dex between the three arms of one exposure, which is
# fitting noise, and in dark time it leaks into the zodi.  The bracket acts on the
# split between the species and hardly changes the sum of zodi and diffuse.
#
# The nominal values are flux shares (HO2, FeO, O2Ac), the geometric median of a fitted
# corpus.  The PALACE reference shares fit worse: PALACE is calibrated for Cerro
# Paranal, and LVM observes from Las Campanas.  Re-measure them if the basis changes.
#
# With c >= 0 a ratio bound makes the block all-positive or all-zero, so a row whose
# fit prefers HO2 = 0 can lose its entire diffuse block.
# `lvmskyml.prediction.row_filters.diffuse_zeroed_keep_mask` removes such rows.
SPLIT_ZODI_DIFFUSE_RATIO_BOUND_DEX = SPLIT_ZODI_CONTINUUM_DEFAULTS[
    "diffuse_ratio_bound_dex"
]
SPLIT_ZODI_DIFFUSE_RATIO_NOMINAL = SPLIT_ZODI_CONTINUUM_DEFAULTS[
    "diffuse_ratio_nominal"
]

# Moon-gated upper bound on the diffuse block relative to OH.  The diffuse species are
# mesospheric chemiluminescence and cannot depend on the Moon, but their templates
# absorb scattered moonlight, so the fitted diffuse/OH ratio rises with the moon
# fraction.  OH itself does not depend on the Moon and serves as the normaliser.
#
# The bound applies to the sum of the three species.  A bound on FeO alone would be
# limited by the species-ratio bracket.
#
# The centre is the dark-time median of log10(A_diffuse/A_OH), where there is no
# moonlight to leak.  The bound is one-sided and applies only above a moon-fraction
# gate, because the dark-time scatter (robust sigma 0.216 dex) is real and clipping it
# costs blue chi2.  The width of 0.15 dex, about 0.7 of that sigma, also acts on rows
# just above the gate, where a width of 0.25 dex hardly acts; it may clip some real
# variation there.
#
# To measure this ratio, integrate the stored COMP_* planes.  The stored OH
# coefficients refer to the convolved stick basis and not to `matrix_oh`, while the
# diffuse coefficients refer to `matrix_diffuse`, so a ratio built from the two
# matrices is wrong by a factor of about 5.
SPLIT_ZODI_DIFFUSE_OH_CENTRE_LOG10 = SPLIT_ZODI_CONTINUUM_DEFAULTS[
    "diffuse_oh_centre_log10"
]
SPLIT_ZODI_DIFFUSE_OH_BOUND_DEX = SPLIT_ZODI_CONTINUUM_DEFAULTS[
    "diffuse_oh_bound_dex"
]
# Absolute calibration of the Leinert anchor.  The anchor brackets the fitted zodi
# total to [Z/kappa_z, kappa_z * Z], where Z is this factor times the prediction of
# `lvmskyml.decomposition.moon_zodi_model._physics_only_model`, whose absolute
# normalisation is not calibrated and is too low.
#
# The factor is the ratio of fitted to predicted zodi in moon-down rows, where there is
# no moonlight to leak: 1.61 with a scatter of 0.274 dex, from a likelihood that treats
# rows on the bounds as censored.  The rows inside the bracket alone would bias it
# toward 1.  The offset is multiplicative, not additive.
#
# It is applied to the zodi total only.  The moon fraction is a ratio of two fluxes with
# the same conversion, so a common factor cancels there.
#
# kappa_z = 2.0 (`zodi_amp_bound`) is about 1.1 sigma of the dark-time scatter, so it
# bounds the zodi without setting it.  A narrower bracket pins most dark-time rows to a
# bound; a wider one lets the zodi absorb moonlight with a bright Moon.
#
# On a bound the fitted zodi equals kappa_z times the calibrated prediction, so
# correlations of the fitted zodi with geometry partly measure the constraint.
SPLIT_ZODI_ZODI_PRIOR_CALIBRATION = 1.6
# Empirical correction to the Leinert zodi that the anchor is built from: a key of
# `ZODI_LEINERT_CORRECTIONS` in moon_zodi_model.py.  The default is a function of
# ecliptic latitude and of longitude from the Sun; "none" is the uncorrected Leinert
# model.
#
# The environment variable LVMSKY_ZODI_CORRECTION overrides it.  A module global set at
# run time in the parent would not reach spawned workers, but they inherit the
# environment.
#
# The value is written to the primary header as ZODICORR and enters the run
# fingerprint.  `lvmskyml.prediction.moon_model_cache` reads ZODICORR and refuses a
# decomposition built under a different correction: the zodi-ceiling rule of the
# prediction assumes pinned zodi = S x zodi_po with one fitted S, which only holds if
# both use the same anchor.  After a change, repeat the decomposition, rebuild the cache
# and retrain.
SPLIT_ZODI_ZODI_CORRECTION = os.environ.get("LVMSKY_ZODI_CORRECTION", "lvm-ecl-2026-09")
from lvmskyml.decomposition.moon_zodi_model import ZODI_LEINERT_CORRECTIONS as _ZLC  # noqa: E402
if SPLIT_ZODI_ZODI_CORRECTION not in _ZLC:
    raise ValueError(f"SPLIT_ZODI_ZODI_CORRECTION={SPLIT_ZODI_ZODI_CORRECTION!r} is not one of "
                     f"{sorted(_ZLC)}")
# Interior-knot count of the moon spline.  The ratio bounds above are per adjacent knot
# pair, so the same bound is looser with more knots: changing the number of knots
# changes how much colour freedom each family has.
MOON_N_KNOTS_DEFAULT = SPLIT_ZODI_CONTINUUM_DEFAULTS["n_spline_knots"]

# --- Science emission-line mask -------------------------------------------
# Nebular lines from the science field are not sky, and the basis has no component for
# them, so without a mask the QP absorbs them into the OH lines, the only narrow-line
# family at these wavelengths.
#
# Masked pixels get IVAR = 0.  SkyDecomp._fit_design selects on
# `np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)`, so they leave the QP, chi2, the
# dof count and R2 together, and the wavelength grid does not change.
#
# At the widths below (1.5 x FWHM, +/-2.04 A at Halpha) the mask covers about 0.7% of
# the pixels and removes about 1% of the OH model flux.  The width is a sensitive
# setting: a wider window adds very little line flux and quickly removes the support of
# OH components near Halpha and [NII]6583.
#
# Both lines of the [NII], [OIII] and [SII] doublets are masked: an unmasked weaker
# partner (1/3 of the brighter line for [NII] and [OIII]) would leave the contamination
# in the fit.
SCIENCE_EMISSION_LINES = (
    ("[OII]3726", 3726.03),
    ("[OII]3729", 3728.82),
    ("Hbeta", 4861.33),
    ("[OIII]4959", 4958.91),
    ("[OIII]5007", 5006.84),
    ("[NII]6548", 6548.05),
    ("Halpha", 6562.80),
    ("[NII]6583", 6583.45),
    ("[SII]6716", 6716.44),
    ("[SII]6731", 6730.82),
)
# Half-width = max(MIN, FWHM_MULTIPLE * FWHM(lambda)) + lambda * v/c, scaled from the
# detector FWHM at each line.
#
# 1.5 x FWHM masks the bright core, which holds nearly all the contaminating flux, and
# leaves the wings in.  A Doppler shift moves the core itself, so the windows are shifted
# by a velocity measured per row from Halpha instead of being widened; the widening term
# SCIENCE_LINE_MASK_VELOCITY_KM_S is therefore 0 by default.
#
# The centroid must be measured against a sky reference: OH lines lie directly under
# Halpha (6555.5-6563.0 A) and pull the centroid of the raw science flux to the blue.
# Rows without detectable nebular Halpha keep the rest-frame windows.
SCIENCE_LINE_MASK_FWHM_MULTIPLE = 1.5
SCIENCE_LINE_MASK_VELOCITY_KM_S = 0.0
SCIENCE_LINE_MASK_MIN_HALF_WIDTH_A = 2.0
# Limits of the per-row Halpha velocity.  One velocity per row applies to all lines and
# all three arms: the shift is a property of the emitting gas, and with a common shift
# the three fits exclude the same pixels, which keeps their coefficients comparable.
SCIENCE_LINE_MASK_MAX_SHIFT_KM_S = 300.0
SCIENCE_LINE_MASK_CENTRE_MIN_SNR = 5.0
_C_KM_S = 299792.458


def measure_halpha_velocity(
    wave,
    flux_sci,
    flux_sky=None,
    max_shift_km_s=SCIENCE_LINE_MASK_MAX_SHIFT_KM_S,
    min_snr=SCIENCE_LINE_MASK_CENTRE_MIN_SNR,
    search_half_width_a=12.0,
):
    """Nebular Halpha velocity of one row, in km/s, or 0.0 if not measurable.

    ``flux_sky`` is a sky-fibre spectrum used to cancel the OH lines that lie
    directly under Halpha; without it (``None``) the velocity is biased to the
    blue by up to tens of km/s.  The sky is scaled by the ratio of positive
    flux in the window, capped at 1, so the subtraction removes at most the
    observed sky spectrum.

    Returns 0.0, which leaves the windows at rest, whenever the line is not
    convincingly detected, the centroid lands outside the search window, or
    the implied shift exceeds ``max_shift_km_s``.  A spurious shift would move
    the mask off the line.
    """
    wave = np.asarray(wave, dtype=np.float64)
    lam0 = 6562.80
    lo, hi = lam0 - float(search_half_width_a), lam0 + float(search_half_width_a)
    i0, i1 = np.searchsorted(wave, [lo, hi])
    if int(i1) - int(i0) < 5:
        return 0.0
    sl = slice(int(i0), int(i1))
    w = wave[sl]
    y = np.asarray(flux_sci, dtype=np.float64)[sl]
    if flux_sky is not None:
        sky = np.asarray(flux_sky, dtype=np.float64)[sl]
        num = float(np.nansum(np.clip(y, 0.0, None)))
        den = float(np.nansum(np.clip(sky, 0.0, None)))
        if den > 0.0:
            y = y - min(num / den, 1.0) * sky
    # Local continuum from sidebands either side of the Halpha/[NII] complex.
    cw = (np.abs(wave - lam0) > 25.0) & (np.abs(wave - lam0) <= 70.0)
    base = np.asarray(flux_sci, dtype=np.float64)[cw]
    cont = float(np.nanmedian(base)) if np.any(np.isfinite(base)) else 0.0
    net = y - cont
    good = np.isfinite(net)
    if not np.any(good):
        return 0.0
    pos = np.where(good & (net > 0.0), net, 0.0)
    total = float(pos.sum())
    if total <= 0.0:
        return 0.0
    # Detection test against the scatter of the negative excursions, which is
    # what the window looks like when there is no line.
    neg = net[good & (net < 0.0)]
    noise = float(np.std(neg)) if neg.size >= 3 else 0.0
    peak = float(np.nanmax(pos))
    if noise > 0.0 and peak < float(min_snr) * noise:
        return 0.0
    centroid = float((pos * w).sum() / total)
    if not np.isfinite(centroid) or centroid <= lo or centroid >= hi:
        return 0.0
    v = (centroid - lam0) / lam0 * _C_KM_S
    if not np.isfinite(v) or abs(v) > float(max_shift_km_s):
        return 0.0
    return v


def science_line_mask(
    wave,
    lsf_fwhm=None,
    lines=SCIENCE_EMISSION_LINES,
    fwhm_multiple=SCIENCE_LINE_MASK_FWHM_MULTIPLE,
    velocity_km_s=SCIENCE_LINE_MASK_VELOCITY_KM_S,
    min_half_width_a=SCIENCE_LINE_MASK_MIN_HALF_WIDTH_A,
    centre_velocity_km_s=0.0,
):
    """Boolean mask over ``wave``, True where a science emission line sits.

    Each window is centred on ``lambda * (1 + centre_velocity_km_s/c)``
    (normally the per-row Halpha velocity from ``measure_halpha_velocity``,
    applied to every line) and has half-width
    ``max(min_half_width_a, fwhm_multiple * FWHM(lambda)) + lambda * v/c``.

    ``lsf_fwhm`` is the detector LSF FWHM in Angstrom, as in the LSF_* arrays
    of the input FITS.  It is not the Gaussian sigma of ``--lsf-sigma``, which
    differs by a factor of 2.35.  A per-pixel array, a scalar, or ``None`` are
    all accepted; ``None`` (or an array with no usable pixel near a line) falls
    back to ``min_half_width_a``.

    Returns ``(mask, widths)``, ``widths`` being the per-line half-width in
    Angstrom so the caller can report what is masked.
    """
    wave = np.asarray(wave, dtype=np.float64)
    fwhm = None
    if lsf_fwhm is not None:
        arr = np.asarray(lsf_fwhm, dtype=np.float64)
        if arr.ndim == 0:
            arr = np.full(wave.shape, float(arr))
        if arr.shape == wave.shape:
            fwhm = arr
    mask = np.zeros(wave.shape, dtype=bool)
    widths = {}
    shift = 1.0 + float(centre_velocity_km_s) / _C_KM_S
    for name, lam in lines:
        centre = float(lam) * shift
        half = float(min_half_width_a)
        if fwhm is not None:
            near = np.abs(wave - centre) <= 25.0
            usable = near & np.isfinite(fwhm) & (fwhm > 0)
            if np.any(usable):
                half = max(half,
                           float(fwhm_multiple) * float(np.median(fwhm[usable])))
        half += float(lam) * float(velocity_km_s) / _C_KM_S
        widths[name] = half
        mask |= (wave >= centre - half) & (wave <= centre + half)
    return mask, widths


def _science_mask_lsf_reference(wave, lsf_by_role):
    """Median detector FWHM only where the science-line mask needs it."""
    wave = np.asarray(wave, dtype=np.float64)
    reference = np.full(wave.shape, np.nan, dtype=np.float64)
    for _, wavelength in SCIENCE_EMISSION_LINES:
        use = np.abs(wave - float(wavelength)) <= 25.0
        arm_medians = []
        for values in lsf_by_role.values():
            values = np.asarray(values)
            arm_medians.append(
                values[use]
                if values.ndim == 1
                else np.nanmedian(values[:, use], axis=0)
            )
        if arm_medians:
            reference[use] = np.nanmedian(np.vstack(arm_medians), axis=0)
    return reference



def _validate_csv_membership(hdul):
    """CSV median references require explicit physical-fiber membership."""
    meta = hdul["META"].data
    names = set(meta.dtype.names or ())
    if {"fiberid", "telescope"} <= names:
        return
    if "FIBER_ROLE" not in hdul:
        raise ValueError("CSV median decomposition requires FIBER_ROLE")
    from lvmskyml.medians.stack import N_FIBERS
    roles = np.asarray(hdul["FIBER_ROLE"].data)
    if roles.shape != (len(meta), N_FIBERS) or not np.isin(roles, (0, 1, 2, 3)).all():
        raise ValueError("Invalid FIBER_ROLE shape or role codes")
    for kind, column in FIT_PIXEL_WEIGHT_FIBRE_COLUMN.items():
        if column in names and not np.array_equal(
                (roles == FIBER_ROLE_OF_KIND[kind]).sum(axis=1), np.asarray(meta[column])):
            raise ValueError(f"FIBER_ROLE counts differ from META {column}")


def init_worker(
    wave,
    lsf_sigma,
    base_dir,
    factor,
    data_file,
    progress_queue=None,
    n_refinement_cycles=N_REFINEMENT_CYCLES,
    worker_counter=None,
    pin_cpu=False,
    diagnose_threads=False,
    exposure_seconds=900.0,
    compact_cache_dir=None,
    run_fingerprint=None,
    kinds=("sci", "sky1", "sky2"),
    lsf_reference_file=None,
):
    """Initialise the decomposer settings and the input arrays of one worker."""
    global \
        _WORKER_DECOMPOSER, \
        _WORKER_FACTOR, \
        _WORKER_HDU, \
        _WORKER_FLUX, \
        _WORKER_INPUT_IVAR, \
        _WORKER_INPUT_MASK, \
        _WORKER_LSF, \
        _WORKER_META, \
        _WORKER_PROGRESS_QUEUE, \
        _WORKER_EXPOSURE_SECONDS, \
        _WORKER_WAVE, \
        _WORKER_TELLURIC_CALCULATOR, \
        _WORKER_DECOMPOSER_KWARGS, \
        _WORKER_SCIENCE_LINE_MASK, \
        _WORKER_SCIENCE_LINE_FWHM, \
        _WORKER_LOG_WAVE, \
        _WORKER_SENS_ABS, \
        _WORKER_COMPACT_CACHE_DIR, \
        _WORKER_RUN_FINGERPRINT, \
        _WORKER_BLUE_REFERENCE_FILE, \
        _WORKER_BLUE_REFERENCE, \
        _WORKER_BLUE_REFERENCE_SET, \
        _WORKER_FIBER_ROLE, \
        _PWV_FALLBACK_REPORTED

    _clamp_native_threads(1)

    worker_rank = 0
    if worker_counter is not None:
        with worker_counter.get_lock():
            worker_rank = int(worker_counter.value)
            worker_counter.value = worker_rank + 1
    if pin_cpu and hasattr(os, "sched_setaffinity"):
        try:
            available = sorted(os.sched_getaffinity(0))
            if available:
                target = available[worker_rank % len(available)]
                os.sched_setaffinity(0, {target})
        except OSError as exc:
            print(f"[worker pid={os.getpid()}] pin_cpu failed: {exc}", flush=True)

    _WORKER_FACTOR = float(factor)
    _WORKER_EXPOSURE_SECONDS = float(exposure_seconds)
    _WORKER_WAVE = np.asarray(wave, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        _WORKER_LOG_WAVE = np.log(_WORKER_WAVE)
    _WORKER_COMPACT_CACHE_DIR = compact_cache_dir
    _WORKER_RUN_FINGERPRINT = run_fingerprint
    _WORKER_BLUE_REFERENCE_FILE = lsf_reference_file
    _WORKER_BLUE_REFERENCE = {}
    _WORKER_BLUE_REFERENCE_SET = None
    _WORKER_FIBER_ROLE = None
    if lsf_reference_file is not None and Path(lsf_reference_file).name != "manifest.json":
        from lvmskyml.decomposition.lsf_reference import SurveyReferenceSet

        _WORKER_BLUE_REFERENCE_SET = SurveyReferenceSet(
            lsf_reference_file, allow_epoch_pooling=True)
        # Fiber-stacked rows: the mean over the fibers FIBER_ROLE says entered
        # each median, else over the telescope's fibers; per-fiber on demand.
        _WORKER_BLUE_REFERENCE = {
            telescope: _WORKER_BLUE_REFERENCE_SET.telescope_mean(telescope)
            for telescope in ("Sci", "SkyE", "SkyW")
        }
    _PWV_FALLBACK_REPORTED = False
    # Keep worker-local memmapped access to flux tables to avoid large IPC payloads.
    # An already-open HDUList (an in-memory stack, see `decompose_in_process`)
    # is used as is.
    _WORKER_HDU = (data_file if isinstance(data_file, fits.HDUList)
                   else fits.open(data_file, memmap=True))
    if _WORKER_BLUE_REFERENCE_SET is not None:
        if "FIBER_ROLE" in _WORKER_HDU:
            _WORKER_FIBER_ROLE = np.asarray(_WORKER_HDU["FIBER_ROLE"].data)
        if worker_rank == 0:
            print("[blue lsf] survey reference, "
                  + ("per-row mean over the FIBER_ROLE fibers" if _WORKER_FIBER_ROLE is not None
                     else "telescope means (no FIBER_ROLE in the input)"), flush=True)
    _WORKER_PROGRESS_QUEUE = progress_queue
    extension = {"sci": "SCI", "sky1": "SKY_NEAR", "sky2": "SKY_FAR"}
    _WORKER_FLUX = {
        kind: np.asarray(_WORKER_HDU[f"FLUX_{extension[kind]}"].data)
        for kind in kinds
    }
    _WORKER_INPUT_IVAR = {
        kind: np.asarray(_WORKER_HDU[f"IVAR_{extension[kind]}"].data)
        for kind in kinds if f"IVAR_{extension[kind]}" in _WORKER_HDU
    }
    _WORKER_INPUT_MASK = {
        kind: np.asarray(_WORKER_HDU[f"MASK_{extension[kind]}"].data)
        for kind in kinds if f"MASK_{extension[kind]}" in _WORKER_HDU
    }
    # The telluric transmission and the amplitude priors are per spectrum:
    # they need each row's LSF and META.
    _WORKER_LSF = {
        kind: np.asarray(_WORKER_HDU[f"LSF_{extension[kind]}"].data)
        for kind in kinds
    }
    _WORKER_META = _WORKER_HDU["META"].data
    if lsf_reference_file is not None and Path(lsf_reference_file).name == "manifest.json":
        _validate_csv_membership(_WORKER_HDU)
        names = set(_WORKER_META.dtype.names or ())
        if not {"fiberid", "telescope"} <= names:
            _WORKER_FIBER_ROLE = np.asarray(_WORKER_HDU["FIBER_ROLE"].data)
        # Unsupported selected IDs fail their own row, not pool initialization or --limit.
        _WORKER_BLUE_REFERENCE = load_fiber_references(
            None, wave, Path(lsf_reference_file).parent)
        if worker_rank == 0:
            print("[blue lsf] bundled CSV reference; selected-fiber mean; B fixed, R/Z seeded", flush=True)

    from lvmskyml.telluric import TelluricCalculator
    from lvmskyml.decomposition.lsf_surface_iterative import LSFSurfaceIterativeConfig
    from lvmskyml.decomposition.solar_lsf import SkyDecompPalaceCorrSolarBlueLSF

    # The decomposer is built per row (`_telluric_decomposer`): its basis is
    # divided by that row's DRP transmission.
    _WORKER_DECOMPOSER = SkyDecompPalaceCorrSolarBlueLSF
    _WORKER_TELLURIC_CALCULATOR = TelluricCalculator()
    _WORKER_DECOMPOSER_KWARGS = {
        "lsf_sigma": lsf_sigma,
        "base_dir": base_dir,
        "palace_oh_suffix": PALACE_OH_SUFFIX,
        "moon_smooth_lambda": MOON_SMOOTH_LAMBDA_DEFAULT,
        "moon_interline_boost": 0.0,
        "n_spline_knots": MOON_N_KNOTS_DEFAULT,
        "n_zodi_spline_knots": SPLIT_ZODI_N_KNOTS_DEFAULT,
        "zodi_smooth_lambda": SPLIT_ZODI_SMOOTH_LAMBDA_DEFAULT,
        "diffuse_ratio_bound_dex": SPLIT_ZODI_DIFFUSE_RATIO_BOUND_DEX,
        "diffuse_ratio_nominal": SPLIT_ZODI_DIFFUSE_RATIO_NOMINAL,
        "diffuse_oh_centre_log10": SPLIT_ZODI_DIFFUSE_OH_CENTRE_LOG10,
        "diffuse_oh_bound_dex": SPLIT_ZODI_DIFFUSE_OH_BOUND_DEX,
        "config": LSFSurfaceIterativeConfig(
            n_refinement_cycles=int(n_refinement_cycles),
            n_basis=4,
            roughness_fraction=0.0,
            fallback_prior_fraction=0.0,
        ),
    }

    # Per-pixel fit weights: the input IVAR/MASK when the stack carries them,
    # else the absolute photon model.
    _WORKER_SENS_ABS = None
    if _WORKER_INPUT_IVAR and all(kind in _WORKER_INPUT_IVAR for kind in kinds):
        if worker_rank == 0:
            print('[fit weights] using input IVAR and MASK', flush=True)
    else:
        from lvmskyml.decomposition.pixel_weights import absolute_sensitivity

        _WORKER_SENS_ABS = absolute_sensitivity(wave, verbose=(worker_rank == 0))
        if worker_rank == 0:
            print('[fit weights] per-pixel inverse-variance photon weights '
                  '(row-normalised to mean 1; reduced_chi2 is a weighted chi2)')

    # Science emission-line mask, built once per worker from the detector LSF
    # FWHM, median-combined over rows and arms.  A row-dependent width would make
    # the number of fitted pixels vary.  `_science_line_mask_for_row` shifts the
    # windows to the measured Halpha velocity of each row.
    _WORKER_SCIENCE_LINE_FWHM = _science_mask_lsf_reference(wave, _WORKER_LSF)
    _WORKER_SCIENCE_LINE_MASK, _widths = science_line_mask(wave, _WORKER_SCIENCE_LINE_FWHM)
    if worker_rank == 0:
        _mask = _WORKER_SCIENCE_LINE_MASK
        print(f"[science-line mask] {int(_mask.sum())}/{_mask.size} pixels "
              f"({100.0 * _mask.mean():.2f}%) excluded via IVAR=0 in "
              f"{len(SCIENCE_EMISSION_LINES)} windows: "
              + ", ".join(f"{n} +/-{w:.1f}A" for n, w in _widths.items())
              + "; centred per row on the measured Halpha velocity",
              flush=True)

    # After all heavy imports, clamp once more and (optionally) report per-worker state.
    _clamp_native_threads(1)
    if diagnose_threads and worker_rank == 0:
        _report_thread_diagnostics()


def _report_thread_diagnostics():
    lines = [f"[worker pid={os.getpid()}] thread diagnostics:"]
    lines.append(
        f"  affinity_cores={sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else 'n/a'}"
    )
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "TBB_NUM_THREADS",
    ):
        lines.append(f"  {var}={os.environ.get(var, 'unset')}")
    if threadpool_limits is not None:
        try:
            from threadpoolctl import threadpool_info

            for entry in threadpool_info():
                lines.append(
                    f"  loaded_pool: {entry.get('user_api', '?'):8s} "
                    f"{entry.get('prefix', '?'):18s} threads={entry.get('num_threads', '?')}"
                )
        except Exception as exc:
            lines.append(f"  threadpool_info failed: {exc}")
    else:
        lines.append("  (threadpoolctl not installed; cannot enumerate loaded pools)")
    print("\n".join(lines), flush=True)


def _text_value(value):
    return value.decode().strip() if isinstance(value, bytes) else str(value).strip()


def _row_role(kind, row_index):
    """Return the physical pointing represented by one input spectrum."""
    row = _WORKER_META[row_index]
    names = set(_WORKER_META.dtype.names or ())
    if kind != "sci":
        role = {"sky1": "sky_near", "sky2": "sky_far"}[kind]
        # The pointing prefix names the telescope (skye/skyw) the arm was
        # stacked from: META carries skye_airmass/skyw_airmass, not per-arm
        # ones.  Only the telluric fit needs it (and requires the label column).
        if f"{role}_label" not in names:
            return role, f"{role}_ra", f"{role}_dec", None
        label = _text_value(row[f"{role}_label"]).lower()
        if label not in ("skye", "skyw"):
            raise ValueError(f"Unknown {role}_label value: {label!r}")
        return role, f"{role}_ra", f"{role}_dec", label
    telescope = _text_value(row["telescope"]) if "telescope" in names else "Sci"
    if telescope == "Sci":
        return "sci", "sci_ra", "sci_dec", "sci"
    if telescope not in ("SkyE", "SkyW"):
        raise ValueError(f"Unsupported fiber telescope: {telescope!r}")
    label = telescope.lower()
    near = _text_value(row["sky_near_label"]).lower()
    role = "sky_near" if label == near else "sky_far"
    prefix = "skye" if telescope == "SkyE" else "skyw"
    return role, f"{prefix}_ra", f"{prefix}_dec", prefix


def _moon_zodi_observation(kind, row_index):
    from lvmskyml.decomposition.moon_zodi_model import MoonZodiObservation

    role, ra_column, dec_column, _ = _row_role(kind, row_index)
    row = _WORKER_META[row_index]
    names = set(_WORKER_META.dtype.names or ())
    exposure = None
    for column in ("exposure_seconds", "exptime"):
        if column in names:
            candidate = float(row[column])
            if np.isfinite(candidate) and candidate > 0.0:
                exposure = candidate
                break
    if exposure is None:
        exposure = _WORKER_EXPOSURE_SECONDS
        exposure_source = "assumed_900s"
    else:
        exposure_source = "metadata"
    return MoonZodiObservation(
        expnum=int(row["expnum"]),
        date_obs=_text_value(row["date_obs"]),
        role=role,
        target_ra_deg=float(row[ra_column]),
        target_dec_deg=float(row[dec_column]),
        exposure_seconds=float(exposure),
        exposure_seconds_source=exposure_source,
    )


def _telluric_decomposer(kind, row_index, *, schema_only=False):
    global _PWV_FALLBACK_REPORTED

    from lvmskyml.decomposition.telluric_corrected_lines import calculate_drp_transmission

    row = _WORKER_META[row_index]
    names = set(_WORKER_META.dtype.names or ())
    required = {
        "sci_airmass",
        "skye_airmass",
        "skyw_airmass",
        "sky_near_label",
        "sky_far_label",
    }
    missing = sorted(required - names)
    if missing:
        raise KeyError(f"Telluric fit requires META columns: {', '.join(missing)}")

    raw_pwv = float(row["pwv_med"]) if "pwv_med" in names else np.nan
    pwv_mm = raw_pwv
    if not np.isfinite(pwv_mm) or pwv_mm <= 0.0:
        pwv_mm = DRP_DEFAULT_PWV_MM
        if not _PWV_FALLBACK_REPORTED:
            warnings.warn(
                f"Invalid or missing META.pwv_med ({raw_pwv!r}) at row {row_index}; "
                f"using the LVM DRP default PWV={DRP_DEFAULT_PWV_MM} mm",
                RuntimeWarning,
                stacklevel=2,
            )
            _PWV_FALLBACK_REPORTED = True
    sci_airmass = float(row["sci_airmass"])
    _, _, _, pointing = _row_role(kind, row_index)
    source_airmass = float(row[f"{pointing}_airmass"])
    invalid_airmass = not all(
        np.isfinite(value) and value > 0.0
        for value in (sci_airmass, source_airmass)
    )
    if invalid_airmass and not schema_only:
        raise _InvalidAirmassError(
            "invalid_airmass: "
            f"row={row_index}, role={kind}, sci_airmass={sci_airmass!r}, "
            f"source_airmass={source_airmass!r}"
        )
    if invalid_airmass:
        # Construct only the result schema; every fitted value returned below
        # is replaced by NaN, so this neutral airmass is never scientific data.
        sci_airmass = source_airmass = 1.0

    lsf_row = _sanitised_lsf_row(kind, row_index)
    if lsf_row is None and not schema_only:
        reason = _unusable_lsf_reason(kind, row_index)
        _report_unusable_lsf(kind, row_index, reason)
        raise _UnusableLSFError(reason)
    if lsf_row is None:
        # Construct only the result schema; every fitted value returned below
        # is replaced by NaN, so this placeholder LSF -- a flat 1 A FWHM, the
        # right order for LVM -- is never scientific data.
        lsf_row = np.ones_like(_WORKER_WAVE, dtype=np.float64)
    drp_transmission = calculate_drp_transmission(
        _WORKER_WAVE,
        lsf_row[None, :],
        pwv_mm,
        sci_airmass,
        _WORKER_TELLURIC_CALCULATOR,
    )
    return _WORKER_DECOMPOSER(
        _WORKER_WAVE,
        telluric_calculator=_WORKER_TELLURIC_CALCULATOR,
        pwv_mm=pwv_mm,
        source_airmass=source_airmass,
        drp_transmission=drp_transmission,
        **_WORKER_DECOMPOSER_KWARGS,
    )


_LSF_REPAIR_COUNT = {"rows": 0, "pixels": 0, "reported": False}
_LSF_UNUSABLE_REPORTED = False


def _lsf_row_defect(lsf):
    """Classify one detector LSF row.

    Returns the finite-positive mask and, when the row cannot be repaired, a
    short reason.  `_sanitised_lsf_row` and `_unusable_lsf_reason` both go
    through this so the rule that refuses a row and the reason recorded on
    that row's failed result can never disagree.
    """
    good = np.isfinite(lsf) & (lsf > 0.0)
    if good.all():
        return good, None
    if not good.any():
        return good, "no finite positive pixel"
    bad = np.flatnonzero(~good)
    if np.any(bad == 0) or np.any(bad == lsf.size - 1):
        return good, "a bad pixel at the array edge"
    if np.any(~good[bad - 1]) or np.any(~good[bad + 1]):
        return good, "adjacent bad pixels"
    return good, None


def _unusable_lsf_reason(kind, row_index):
    """Reason string recorded on a row whose detector LSF cannot be used."""
    lsf = np.asarray(_WORKER_LSF[kind][row_index], dtype=np.float64)
    good, reason = _lsf_row_defect(lsf)
    return (
        f"unusable_lsf: row={row_index}, role={kind}, "
        f"finite_positive_pixels={int(good.sum())}/{good.size}, "
        f"{reason or 'usable'}"
    )


def _report_unusable_lsf(kind, row_index, reason):
    """Warn once per worker; every such row carries its reason in the output."""
    global _LSF_UNUSABLE_REPORTED
    if _LSF_UNUSABLE_REPORTED:
        return
    _LSF_UNUSABLE_REPORTED = True
    warnings.warn(
        f"{reason}; this row is written as a failed_input NaN row.  Further "
        f"unusable-LSF rows in this worker are silent -- each one carries "
        f"fit_status=failed_input and its own reason in the output.",
        RuntimeWarning,
        stacklevel=2,
    )


def _sanitised_lsf_row(kind, row_index):
    """Return this row's detector LSF FWHM after isolated-pixel repair.

    An isolated LSF pixel can be exactly 0, typically where two spectrograph
    arms join, and ``MoonZodiPhysicalModel.predict`` rejects a non-positive
    FWHM.  Such a pixel is interpolated from its neighbours.

    The repaired row is used only for the DRP transmission and the geometry
    prior; the decomposition recovers its continuous LSF surface from the
    spectrum.  A bad edge pixel or adjacent bad pixels are not repaired:
    ``None`` makes the caller fail the row or skip the prior rather than use a
    fabricated LSF curve.
    """
    lsf = np.asarray(_WORKER_LSF[kind][row_index], dtype=np.float64)
    good, reason = _lsf_row_defect(lsf)
    if reason is not None:
        return None
    if good.all():
        return lsf
    idx = np.arange(lsf.size)
    repaired = lsf.copy()
    repaired[~good] = np.interp(idx[~good], idx[good], lsf[good])
    _LSF_REPAIR_COUNT["rows"] += 1
    _LSF_REPAIR_COUNT["pixels"] += int((~good).sum())
    if not _LSF_REPAIR_COUNT["reported"]:
        _LSF_REPAIR_COUNT["reported"] = True
        _bad_w = _WORKER_WAVE[~good]
        print(
            f"  [lsf-repair] {kind} row {row_index}: interpolated "
            f"{int((~good).sum())} non-positive/non-finite LSF pixel(s) at "
            f"{', '.join(f'{x:.1f}' for x in _bad_w[:4])} A"
            f"{' ...' if _bad_w.size > 4 else ''}.  Further repairs in this "
            f"worker are silent; the total is reported at the end.",
            flush=True,
        )
    return repaired


_COMPACT_META_FIELDS = (
    "t_o2",
    "t_o2_err",
    "o2_prefit_amp",
    "reduced_chi2",
    "r2",
    "rms_resid",
    "resid_level",
    "fit_status",
    "fit_summary",
    "fit_elapsed_sec",
    "peak_memory_mb",
    "o2_fit_status",
    "o2_fit_summary",
    "o2_fit_elapsed_sec",
    "o2_valid_frac",
)


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot JSON-encode {type(value).__name__}")


def _compact_cache_path(kind, row_index):
    return Path(_WORKER_COMPACT_CACHE_DIR) / kind / f"row-{row_index:05d}.npz"


def _compact_row_fingerprint(kind, row_index):
    return hashlib.sha256(
        f"{_WORKER_RUN_FINGERPRINT}:{kind}:{row_index}".encode()
    ).hexdigest()


def _compact_cache_is_current(kind, row_index):
    path = _compact_cache_path(kind, row_index)
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            return str(data["fingerprint"].item()) == _compact_row_fingerprint(
                kind, row_index
            )
    except (OSError, ValueError, KeyError):
        return False


def _compact_result_payload(kind, row_index, result):
    state = result.lsf_state
    state_meta = {
        "degrees": state.degrees,
        "channel_bounds": state.channel_bounds,
        "config": state.config,
        "metrics": state.metrics,
        "requested_cycles": state.requested_cycles,
        "completed_cycles": state.completed_cycles,
        "wave_n": state.wave_n,
        "wave_min": state.wave_min,
        "wave_max": state.wave_max,
        "wave_sha256": state.wave_sha256,
        "fit_status": state.fit_status,
        "failure_reason": state.failure_reason,
        "final_continuum_status": state.final_continuum_status,
        "final_line_status": state.final_line_status,
        "knot_strategy": state.knot_strategy,
        "legacy_kernel_representation": state.legacy_kernel_representation,
        "schema_version": state.schema_version,
    }
    payload = {
        "fingerprint": np.asarray(_compact_row_fingerprint(kind, row_index)),
        "success": np.asarray(True),
        "kind": np.asarray(kind),
        "source_row": np.asarray(row_index, dtype=np.int64),
        "meta_json": np.asarray(
            json.dumps(
                {name: getattr(result, name) for name in _COMPACT_META_FIELDS},
                sort_keys=True,
                default=_json_default,
            )
        ),
        "design_names": np.asarray(result.design_names),
        "coef": np.asarray(result.coef, dtype=np.float64),
        "coef_err": np.asarray(result.coef_err, dtype=np.float64),
        "lsf_state_json": np.asarray(
            json.dumps(state_meta, sort_keys=True, default=_json_default)
        ),
        "lsf_tap_offsets": np.asarray(state.tap_offsets, dtype=np.int64),
    }
    for channel in ("B", "R", "Z"):
        payload[f"lsf_coeff_{channel}"] = np.asarray(
            state.coefficients[channel], dtype=np.float64
        )
        payload[f"lsf_knots_{channel}"] = np.asarray(
            state.knot_vectors[channel], dtype=np.float64
        )
    for name in ("coef_cov_moon", "coef_cov_zodi"):
        value = getattr(result, name, None)
        payload[name] = (
            np.empty((0, 0), dtype=np.float64)
            if value is None
            else np.asarray(value, dtype=np.float64)
        )
    return payload


def _save_compact_cache(kind, row_index, result=None, error=None, flags=None):
    path = _compact_cache_path(kind, row_index)
    path.parent.mkdir(parents=True, exist_ok=True)
    if error is None:
        payload = _compact_result_payload(kind, row_index, result)
        if flags is not None:
            payload["reliability_json"] = np.asarray(
                json.dumps({k: (int(v) if k == "reliability" else float(v))
                            for k, v in flags.items()}, sort_keys=True))
    else:
        payload = {
            "fingerprint": np.asarray(_compact_row_fingerprint(kind, row_index)),
            "success": np.asarray(False),
            "kind": np.asarray(kind),
            "source_row": np.asarray(row_index, dtype=np.int64),
            "meta_json": np.asarray(
                json.dumps(
                    {
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        "traceback": traceback.format_exc(),
                    },
                    sort_keys=True,
                )
            ),
        }
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **payload)
    os.replace(temporary, path)


def _load_cached_lsf_state(data):
    from lvmskyml.decomposition.lsf_surface_iterative import LSFSurfaceState

    meta = json.loads(str(data["lsf_state_json"].item()))
    return LSFSurfaceState(
        coefficients={
            channel: np.asarray(data[f"lsf_coeff_{channel}"], dtype=np.float64)
            for channel in ("B", "R", "Z")
        },
        knot_vectors={
            channel: np.asarray(data[f"lsf_knots_{channel}"], dtype=np.float64)
            for channel in ("B", "R", "Z")
        },
        degrees={key: int(value) for key, value in meta["degrees"].items()},
        channel_bounds={
            key: tuple(value) for key, value in meta["channel_bounds"].items()
        },
        tap_offsets=np.asarray(data["lsf_tap_offsets"], dtype=np.int64),
        config=meta["config"],
        metrics=meta["metrics"],
        requested_cycles=int(meta["requested_cycles"]),
        completed_cycles=int(meta["completed_cycles"]),
        wave_n=int(meta["wave_n"]),
        wave_min=float(meta["wave_min"]),
        wave_max=float(meta["wave_max"]),
        wave_sha256=str(meta["wave_sha256"]),
        fit_status=str(meta["fit_status"]),
        failure_reason=str(meta["failure_reason"]),
        final_continuum_status=str(meta["final_continuum_status"]),
        final_line_status=str(meta["final_line_status"]),
        knot_strategy=str(meta["knot_strategy"]),
        legacy_kernel_representation=str(meta["legacy_kernel_representation"]),
        schema_version=int(meta["schema_version"]),
    )


def _write_compact_fits(
    cache_root, kind, n_rows, run_fingerprint, fit_model, output, primary_meta=None
):
    """Assemble one coefficient-only FITS from resumable per-row caches."""
    from astropy.table import Table
    from lvmskyml.decomposition.result_io import _lsf_meta_row

    paths = [Path(cache_root) / kind / f"row-{index:05d}.npz" for index in range(n_rows)]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} compact cache rows; first missing: {missing[0]}"
        )

    reference_names = reference_state = None
    moon_cov_shape = zodi_cov_shape = None
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            if bool(data["success"].item()):
                reference_names = np.asarray(data["design_names"]).astype(str)
                reference_state = _load_cached_lsf_state(data)
                moon = np.asarray(data["coef_cov_moon"])
                zodi = np.asarray(data["coef_cov_zodi"])
                moon_cov_shape = moon.shape if moon.size else None
                zodi_cov_shape = zodi.shape if zodi.size else None
                break
    if reference_names is None or reference_state is None:
        raise RuntimeError(f"No successful {kind} fit is available for FITS assembly")

    n_coef = int(reference_names.size)
    coefficients = np.full((n_rows, n_coef), np.nan, dtype=np.float64)
    coefficient_errors = np.full_like(coefficients, np.nan)
    max_basis = max(
        reference_state.coefficients[channel].shape[1]
        for channel in ("B", "R", "Z")
    )
    max_knots = max(
        reference_state.knot_vectors[channel].size for channel in ("B", "R", "Z")
    )
    lsf_coefficients = np.full(
        (n_rows, 3, reference_state.tap_offsets.size, max_basis),
        np.nan,
        dtype=np.float64,
    )
    lsf_knots = np.full((n_rows, 3, max_knots), np.nan, dtype=np.float64)
    moon_cov = (
        None
        if moon_cov_shape is None
        else np.full((n_rows, *moon_cov_shape), np.nan, dtype=np.float64)
    )
    zodi_cov = (
        None
        if zodi_cov_shape is None
        else np.full((n_rows, *zodi_cov_shape), np.nan, dtype=np.float64)
    )
    meta_rows = []
    lsf_meta_rows = []
    success_count = 0
    for row_index, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as data:
            expected = hashlib.sha256(
                f"{run_fingerprint}:{kind}:{row_index}".encode()
            ).hexdigest()
            if str(data["fingerprint"].item()) != expected:
                raise ValueError(f"Stale compact cache: {path}")
            success = bool(data["success"].item())
            stored_meta = json.loads(str(data["meta_json"].item()))
            if success:
                names = np.asarray(data["design_names"]).astype(str)
                if not np.array_equal(names, reference_names):
                    raise ValueError(f"Coefficient schema changed at {path}")
                coefficients[row_index] = np.asarray(data["coef"], dtype=np.float64)
                coefficient_errors[row_index] = np.asarray(
                    data["coef_err"], dtype=np.float64
                )
                state = _load_cached_lsf_state(data)
                for channel_index, channel in enumerate(("B", "R", "Z")):
                    value = state.coefficients[channel]
                    knots = state.knot_vectors[channel]
                    lsf_coefficients[
                        row_index, channel_index, :, : value.shape[1]
                    ] = value
                    lsf_knots[row_index, channel_index, : knots.size] = knots
                    lsf_meta_rows.append(_lsf_meta_row(row_index, state, channel))
                if moon_cov is not None and np.asarray(data["coef_cov_moon"]).size:
                    moon_cov[row_index] = np.asarray(data["coef_cov_moon"])
                if zodi_cov is not None and np.asarray(data["coef_cov_zodi"]).size:
                    zodi_cov[row_index] = np.asarray(data["coef_cov_zodi"])
                success_count += 1
                error_type = error_message = ""
            else:
                for channel in ("B", "R", "Z"):
                    lsf_meta_rows.append(
                        _lsf_meta_row(
                            row_index,
                            reference_state,
                            channel,
                            available=False,
                            reason=stored_meta["error_message"],
                        )
                    )
                error_type = stored_meta["error_type"]
                error_message = stored_meta["error_message"]
                stored_meta = {name: np.nan for name in _COMPACT_META_FIELDS}
                for name in ("fit_status", "o2_fit_status"):
                    stored_meta[name] = "failed_input"
                for name in ("fit_summary", "o2_fit_summary"):
                    stored_meta[name] = ""
                stored_meta["fit_summary"] = error_message
            meta_rows.append(
                {
                    "source_row": row_index,
                    "role": kind,
                    "input_valid": success,
                    "error_type": error_type,
                    "error_message": error_message,
                    **stored_meta,
                }
            )

    primary = fits.PrimaryHDU()
    primary.header["DECOMPM"] = fit_model
    primary.header["COMPACT"] = True
    primary.header["RUNFP"] = run_fingerprint
    primary.header["NINPUT"] = n_rows
    primary.header["NSUCC"] = success_count
    for key, value in (primary_meta or {}).items():
        primary.header[key] = value
    coefficient_table = Table(
        {name: coefficients[:, index] for index, name in enumerate(reference_names)}
    )
    coefficient_error_table = Table(
        {
            name: coefficient_errors[:, index]
            for index, name in enumerate(reference_names)
        }
    )
    coefficient_hdu = fits.ImageHDU(lsf_coefficients, name="LSF_COEF")
    coefficient_hdu.header["TAPMIN"] = int(reference_state.tap_offsets[0])
    coefficient_hdu.header["TAPMAX"] = int(reference_state.tap_offsets[-1])
    coefficient_hdu.header["BASIS"] = "M-spline"
    hdus = [
        primary,
        fits.BinTableHDU(Table(rows=meta_rows), name="META"),
        fits.BinTableHDU(coefficient_table, name="COEF"),
        fits.BinTableHDU(coefficient_error_table, name="COEF_ERR"),
        coefficient_hdu,
        fits.ImageHDU(lsf_knots, name="LSF_KNOTS"),
        fits.BinTableHDU(Table(rows=lsf_meta_rows), name="LSF_META"),
    ]
    if moon_cov is not None and moon_cov_shape[0] > 1:
        hdus.append(fits.ImageHDU(moon_cov, name="COEF_COV_MOON"))
    if zodi_cov is not None and zodi_cov_shape[0] > 1:
        hdus.append(fits.ImageHDU(zodi_cov, name="COEF_COV_ZODI"))
    output = Path(output)
    temporary = output.with_suffix(".tmp.fits")
    fits.HDUList(hdus).writeto(temporary, overwrite=True)
    os.replace(temporary, output)
    print(
        f"Wrote compact {kind}: {success_count}/{n_rows} successful, "
        f"{n_coef} coefficients -> {output}"
    )


def _install_split_zodi_amplitude_prior(decomposer, kind, row_index):
    """Install this spectrum's geometry amplitude prior before fitting.

    The split-zodi priors are per spectrum: the moon-share bracket and the
    absolute Leinert zodi bracket both come from a geometry prediction for this
    exposure and this telescope.  Only scalars are installed, so the design
    matrix does not change.

    Geometry that cannot be modelled (target below the horizon) clears the
    prior for that row instead of failing it: the shape bounds alone then
    constrain the fit.

    The zodi total is multiplied by SPLIT_ZODI_ZODI_PRIOR_CALIBRATION before it
    is installed.  The moon fraction is not: a common factor cancels in it.
    """
    from lvmskyml.decomposition.moon_zodi_model import (
        MoonZodiInvalidObservationError,
        geometry_amplitude_prior,
    )

    _lsf = _sanitised_lsf_row(kind, row_index)
    if _lsf is None:
        # No usable LSF in this row: the shape bounds alone, as for geometry
        # that cannot be modelled.
        decomposer.set_amplitude_prior(None, None)
        return
    try:
        fraction, zodi_total, _target_airmass = geometry_amplitude_prior(
            _WORKER_WAVE,
            _lsf,
            _moon_zodi_observation(kind, row_index),
            physical_to_fit_flux_scale=float(_WORKER_FACTOR),
            zodi_correction=SPLIT_ZODI_ZODI_CORRECTION,
        )
    except MoonZodiInvalidObservationError:
        decomposer.set_amplitude_prior(None, None)
        return
    decomposer.set_amplitude_prior(
        fraction, zodi_total * SPLIT_ZODI_ZODI_PRIOR_CALIBRATION
    )


def _science_line_mask_for_row(row_index):
    """Science-line mask for one row, centred on its measured Halpha velocity.

    Falls back to the worker's rest-frame mask when the science flux is
    unavailable or the velocity cannot be measured (``measure_halpha_velocity``
    returns 0.0).  The window width never changes, so the number of masked
    pixels is constant to within a few pixels and the dof count stays
    comparable from row to row.
    """
    names = set(_WORKER_META.dtype.names or ())
    if "telescope" in names and _text_value(_WORKER_META[row_index]["telescope"]) != "Sci":
        return np.zeros_like(_WORKER_SCIENCE_LINE_MASK, dtype=bool)
    sci = _WORKER_FLUX.get("sci")
    if sci is None:
        return _WORKER_SCIENCE_LINE_MASK
    sky = _WORKER_FLUX.get("sky1")
    if sky is None:
        sky = _WORKER_FLUX.get("sky2")
    velocity = measure_halpha_velocity(
        _WORKER_WAVE,
        np.asarray(sci[row_index], dtype=np.float64),
        None if sky is None else np.asarray(sky[row_index], dtype=np.float64),
    )
    if velocity == 0.0:
        return _WORKER_SCIENCE_LINE_MASK
    mask, _ = science_line_mask(
        _WORKER_WAVE,
        _WORKER_SCIENCE_LINE_FWHM,
        centre_velocity_km_s=velocity,
    )
    return mask


def _fit_ivar_row(kind, idx, flux_row):
    """Per-pixel ivar for one row: the input IVAR/MASK, else photon weights."""
    if kind in _WORKER_INPUT_IVAR:
        ivar = np.asarray(_WORKER_INPUT_IVAR[kind][idx], dtype=np.float64)
        ivar = ivar / _WORKER_FACTOR**2
        good = np.isfinite(flux_row) & np.isfinite(ivar) & (ivar > 0.0)
        if kind in _WORKER_INPUT_MASK:
            good &= np.asarray(_WORKER_INPUT_MASK[kind][idx]) == 0
        return np.where(good, ivar, 0.0)
    from lvmskyml.decomposition.pixel_weights import pixel_ivar

    n_fibres = None
    if _WORKER_META is not None:
        _col = FIT_PIXEL_WEIGHT_FIBRE_COLUMN.get(kind)
        # The worker META is a numpy recarray, with the column names in its
        # dtype; an astropy Table is accepted too.
        _names = getattr(_WORKER_META, "colnames", None)
        if _names is None:
            _dt = getattr(_WORKER_META, "dtype", None)
            _names = getattr(_dt, "names", None) or ()
        if _col and _col in _names:
            _v = float(np.asarray(_WORKER_META[_col])[int(idx)])
            n_fibres = _v if np.isfinite(_v) and _v > 0.0 else None
    # With `normalise=True` n_fibres, exptime and the flux factor cancel; they
    # are passed so that the call is also correct without the normalisation.
    return pixel_ivar(
        flux_row,
        _WORKER_WAVE,
        exptime=FIT_PIXEL_WEIGHT_EXPTIME_S,
        n_fibres=n_fibres,
        flux_scale=_WORKER_FACTOR,
        floor_frac=FIT_PIXEL_WEIGHT_FLOOR_FRAC,
        clip=None,
        sens=_WORKER_SENS_ABS,
        normalise=True,
    )


def _reliability_extra_meta(rows, n_rows):
    """Per-row reliability columns for the writer, or None if none were built.

    A row served from the compact cache carries no freshly computed flags, and a
    missing flag must not read as a clean row: such rows get `reliability = -1`
    ("not evaluated") and NaN diagnostics, because the writer requires every row
    to carry the same columns.
    """
    present = [entry for entry in rows if entry is not None]
    if not present:
        return None
    filler = {
        key: (np.int32(-1) if key == "reliability" else float("nan"))
        for key in present[0]
    }
    return [dict(filler) if entry is None else entry for entry in rows[:n_rows]]


# Scalars installed on the decomposer for a row, read back so that the binding tests
# compare against the bounds that the solve used rather than module defaults.
_CONSTRAINT_PRIOR_ATTRS = {
    "moon_fraction": "_amp_prior_moon_fraction",
    "zodi_total": "_amp_prior_zodi_total",
    "diffuse_oh_amp": "_diffuse_oh_amp",
    "amp_prior_tol": "amp_prior_tol",
    "amp_prior_floor": "amp_prior_floor",
    "zodi_amp_bound": "zodi_amp_bound",
    "diffuse_oh_centre_log10": "diffuse_oh_centre_log10",
    "diffuse_oh_bound_dex": "diffuse_oh_bound_dex",
    "diffuse_oh_relax_dex": "diffuse_oh_relax_dex",
    "diffuse_oh_gate_frac": "diffuse_oh_gate_frac",
    "diffuse_ratio_nominal": "diffuse_ratio_nominal",
    "diffuse_ratio_bound_dex": "diffuse_ratio_bound_dex",
    "moon_ratio_bound": "moon_ratio_bound",
    "zodi_ratio_bound": "zodi_ratio_bound",
}


def _constraint_prior(decomposer):
    if decomposer is None:
        return {}
    return {
        key: getattr(decomposer, attribute, None)
        for key, attribute in _CONSTRAINT_PRIOR_ATTRS.items()
    }


def _coef_blocks(result):
    """Moon and Zodi spline coefficients, for the adjacent-knot bound test."""
    names = [str(n) for n in (getattr(result, "design_names", None) or ())]
    coef = np.asarray(getattr(result, "coef", ()), dtype=np.float64).ravel()
    if not names or coef.size != len(names):
        return {}
    blocks = {}
    for family, prefix in (("moon", "Moon_bs"), ("zodi", "Zodi_bs")):
        index = [i for i, n in enumerate(names) if n.startswith(prefix)]
        if index:
            blocks[family] = coef[np.asarray(index, dtype=int)]
    return blocks


def _row_colour_excess(row_index):
    """dC for this exposure, from all three arms of the input stack.

    A property of the row, not of the arm being fitted: the science fibre either
    carries continuum the sky model cannot represent or it does not.  The flag
    is set on every arm's row, so it is visible in each product.
    """
    from lvmskyml.decomposition import reliability as rel

    try:
        sci = _WORKER_FLUX["sci"][int(row_index)]
        near = _WORKER_FLUX["sky1"][int(row_index)]
        far = _WORKER_FLUX["sky2"][int(row_index)]
    except (KeyError, IndexError, TypeError):
        return float("nan")
    if _WORKER_WAVE is None:
        return float("nan")
    return rel.sci_colour_excess(sci, near, far, _WORKER_WAVE)


def _row_moon_glare(row_index, kind):
    """(flag, colour excess) of this sky arm against the other arm of the row."""
    from lvmskyml.decomposition import reliability as rel

    try:
        arm = _WORKER_FLUX[kind][int(row_index)]
        other = _WORKER_FLUX["sky2" if kind == "sky1" else "sky1"][int(row_index)]
        row = _WORKER_META[int(row_index)]
        label = _text_value(row["sky_near_label" if kind == "sky1" else "sky_far_label"]).lower()
        sep = float(row[{"skye": "skye_moon_sep", "skyw": "skyw_moon_sep"}[label]])
        moon_alt, moon_fli = float(row["moon_alt"]), float(row["moon_fli"])
    except (KeyError, IndexError, TypeError, ValueError):
        return False, float("nan")
    if _WORKER_WAVE is None:
        return False, float("nan")
    excess = rel.arm_colour_excess(arm, other, _WORKER_WAVE)
    return rel.moon_glare(excess, sep, moon_alt, moon_fli), excess


def _reliability_flags(result, retried=False, retry_bound=float("nan"),
                       was_reversed=False, decomposer=None, ivar=None,
                       row_index=None, kind=None):
    """Per-row reliability columns for one finished fit.

    Computed here rather than in the writer because only the fitter knows
    whether a retry was run and which bounds were installed, and the result
    dataclasses use `slots=True` so nothing can be attached to them -- the
    columns travel as `extra_meta`.

    Error bits say the coefficients do not describe what their names say;
    warning bits say a constraint shaped the fit.  See `lvmskyml.decomposition.reliability`.
    """
    from lvmskyml.decomposition import reliability as rel

    bits = 0
    info = {"moon_slope": float("nan"), "zodi_slope": float("nan"),
            "separation": float("nan"), "moon_frac": float("nan")}
    constraint_info = {}
    excess = float("nan") if row_index is None else _row_colour_excess(row_index)
    if np.isfinite(excess) and excess > rel.SCI_COLOUR_EXCESS_MAX:
        bits |= rel.RELIABILITY_SCI_COLOUR_EXCESS
    if str(getattr(result, "fit_status", "")) != "Solved":
        bits |= rel.RELIABILITY_FIT_FAILED
    else:
        components = getattr(result, "components", None) or {}
        is_reversed, testable, info = rel.reversal_state(
            components, _WORKER_LOG_WAVE,
            min_component_frac=SPLIT_ZODI_REVERSAL_MIN_COMPONENT_FRAC,
            min_separation=SPLIT_ZODI_REVERSAL_MIN_SEPARATION)
        if is_reversed:
            bits |= rel.RELIABILITY_REVERSED
        if not testable:
            bits |= rel.RELIABILITY_REVERSAL_UNTESTABLE
        if rel.diffuse_collapsed(components,
                                 getattr(result, "bestfit_lsf", None)):
            bits |= rel.RELIABILITY_DIFFUSE_COLLAPSED
        if rel.misfit(getattr(result, "r2", float("nan"))):
            bits |= rel.RELIABILITY_MISFIT
        if kind in ("sky1", "sky2") and row_index is not None and _row_moon_glare(row_index, kind)[0]:
            bits |= rel.RELIABILITY_MOON_GLARE
        if retried:
            bits |= rel.RELIABILITY_REVERSAL_RETRIED
            if was_reversed and not is_reversed:
                bits |= rel.RELIABILITY_REVERSAL_RECOVERED
        if decomposer is not None:
            good = None if ivar is None else (np.asarray(ivar) > 0.0)
            constraint_bits, constraint_info = rel.constraint_bits(
                components, _constraint_prior(decomposer), good=good,
                coef_blocks=_coef_blocks(result))
            bits |= constraint_bits
    return {
        "reliability": np.int32(bits),
        "reversal_separation": float(info["separation"]),
        "reversal_moon_frac": float(info["moon_frac"]),
        "reversal_retry_bound": float(retry_bound),
        "sci_colour_excess": float(excess),
        "moon_share": float(constraint_info.get("moon_share", float("nan"))),
        "zodi_int": float(constraint_info.get("zodi_int", float("nan"))),
        # Nearly every row sets the shape-bound bit; the number of adjacent knot
        # pairs on the bound shows how strongly the bound shaped the fit.
        "shape_bound_pairs": np.int32(
            constraint_info.get("shape_bound_pairs", -1)),
        # RMS of the weighted target in the seed and final-continuum solves.  The
        # solver divides the target by it and the curvature penalties by its square, so
        # that the smoothing strength does not depend on the brightness of the row.
        "data_scale_seed": float(getattr(decomposer, "_data_scale_seed", np.nan)),
        "data_scale_cont": float(getattr(decomposer, "_data_scale_cont", np.nan)),
    }


def _fit_split_zodi_with_reversal_retry(decomposer, flux_row, ivar_row, fixed_lsf_state=None):
    """Fit; if the moon/zodi roles came out swapped, refit once with tighter bounds.

    Returns ``(result, retried, retry_bound, was_reversed)``.  The solver reads
    the bounds from the decomposer at fit time (the ``ratio_rows`` block in
    `fit.py`), so tightening them needs no rebuild; they are restored in a
    `finally`.
    """
    from lvmskyml.decomposition import reliability as rel

    fit_options = {} if fixed_lsf_state is None else {'fixed_lsf_state': fixed_lsf_state}
    result = decomposer.fit(flux_row, ivar_row, verbose=False, **fit_options)
    if str(getattr(result, "fit_status", "")) != "Solved":
        return result, False, float("nan"), False
    is_reversed, _testable, _info = rel.reversal_state(
        getattr(result, "components", None) or {}, _WORKER_LOG_WAVE,
        min_component_frac=SPLIT_ZODI_REVERSAL_MIN_COMPONENT_FRAC,
        min_separation=SPLIT_ZODI_REVERSAL_MIN_SEPARATION)
    if not is_reversed:
        return result, False, float("nan"), False
    bound = float(SPLIT_ZODI_REVERSAL_RETRY_BOUND)
    saved = (getattr(decomposer, "moon_ratio_bound", None),
             getattr(decomposer, "zodi_ratio_bound", None))
    try:
        decomposer.moon_ratio_bound = bound
        decomposer.zodi_ratio_bound = bound
        retry = decomposer.fit(flux_row, ivar_row, verbose=False, **fit_options)
    finally:
        if saved[0] is not None:
            decomposer.moon_ratio_bound = saved[0]
        if saved[1] is not None:
            decomposer.zodi_ratio_bound = saved[1]
    # A retry that fails to solve is worse than a reversed-but-solved row, so
    # keep the original and report it as reversed and not retried.
    if str(getattr(retry, "fit_status", "")) != "Solved":
        return result, False, float("nan"), True
    return retry, True, bound, True


def _blue_reference_lsf(kind, row_index):
    """The survey reference whose B channel a `--blue-lsf reference` fit holds.

    An individual-fiber row (META has `fiberid` and `telescope`) uses its own
    fiber's reference.  A fiber-stacked row uses the mean over the fibers that
    entered its median when the stack has a FIBER_ROLE extension (fibers
    without a reference are left out), else -- or when none of them has a
    reference -- the mean over the fibers of the telescope it was stacked from.
    """
    row = _WORKER_META[row_index]
    names = set(_WORKER_META.dtype.names or ())
    if _WORKER_BLUE_REFERENCE_FILE is not None and Path(_WORKER_BLUE_REFERENCE_FILE).name == "manifest.json":
        if {"fiberid", "telescope"} <= names:
            return _WORKER_BLUE_REFERENCE[int(row["fiberid"])]
        fiberids = np.flatnonzero(_WORKER_FIBER_ROLE[row_index] == FIBER_ROLE_OF_KIND[kind]) + 1
        if not fiberids.size:
            raise ValueError(f"No FIBER_ROLE fibers for {kind} row {row_index}")
        return mean_reference([_WORKER_BLUE_REFERENCE[int(f)] for f in fiberids])
    if {"fiberid", "telescope"} <= names:
        fiberid = int(row["fiberid"])
        if fiberid not in _WORKER_BLUE_REFERENCE:
            from lvmskyml.decomposition.lsf_reference import load_reference_lsf

            _WORKER_BLUE_REFERENCE[fiberid] = load_reference_lsf(
                _WORKER_BLUE_REFERENCE_FILE, fiberid, allow_epoch_pooling=True)
        return _WORKER_BLUE_REFERENCE[fiberid]
    if _WORKER_FIBER_ROLE is not None:
        fiberids = np.flatnonzero(_WORKER_FIBER_ROLE[row_index] == FIBER_ROLE_OF_KIND[kind]) + 1
        if np.isin(fiberids, _WORKER_BLUE_REFERENCE_SET.fiberids).any():
            return _WORKER_BLUE_REFERENCE_SET.mean(fiberids, label=f"{kind} row {row_index}")
        warnings.warn(f"row {row_index} {kind}: none of its {fiberids.size} FIBER_ROLE fibers has "
                      "a survey LSF reference; using the telescope mean", RuntimeWarning,
                      stacklevel=2)
    if kind == "sci":
        return _WORKER_BLUE_REFERENCE["Sci"]
    label = _text_value(row["sky_near_label" if kind == "sky1" else "sky_far_label"])
    telescope = {"skye": "SkyE", "skyw": "SkyW"}.get(label.lower())
    if telescope is None:
        raise ValueError(f"Unknown sky telescope label at row {row_index}: {label!r}")
    return _WORKER_BLUE_REFERENCE[telescope]


def _fit_worker_row(kind, idx, flux_row, ivar_row, fixed_lsf_state=None, initial_lsf_state=None):
    """Fit one row.  Returns ``(result, reliability_columns)``."""
    ivar_row[_science_line_mask_for_row(idx)] = 0.0
    try:
        decomposer = _telluric_decomposer(kind, idx)
    except _FailedInputError as error:
        schema = _telluric_decomposer(kind, idx, schema_only=True)
        result = schema.failed_input_result(str(error))
        return result, _reliability_flags(result, row_index=idx, kind=kind)
    # Tracing allocations costs ~2.8x the fit; only on request (LVMSKY_MEASURE_PEAK_MEMORY=1).
    decomposer._measure_peak_memory = _WORKER_COMPACT_CACHE_DIR is None and peak_memory_requested()
    reference = initial_lsf_state
    if reference is None and _WORKER_BLUE_REFERENCE_FILE is not None:
        try:
            reference = _blue_reference_lsf(kind, idx)
        except (ValueError, KeyError) as error:
            result = decomposer.failed_input_result(f"LSF reference: {error}")
            return result, _reliability_flags(result, row_index=idx, kind=kind)
    if reference is not None:
        decomposer.blue_reference_lsf = reference
    _install_split_zodi_amplitude_prior(decomposer, kind, idx)
    result, retried, bound, was_reversed = _fit_split_zodi_with_reversal_retry(
        decomposer, flux_row, ivar_row, fixed_lsf_state=fixed_lsf_state)
    if reference is not None and result.fit_status in ("Solved", "AlmostSolved"):
        if fixed_lsf_state is None and not np.array_equal(
                result.lsf_state.coefficients["B"], reference.coefficients["B"]):
            raise RuntimeError("Blue LSF changed during median fit")
        for ch in "BRZ":
            result.lsf_state.metrics[ch]["reference_n_fibers"] = int(reference.metrics[ch].get("n_fibers", 1))
    return result, _reliability_flags(
        result, retried, bound, was_reversed,
        decomposer=decomposer, ivar=ivar_row, row_index=idx, kind=kind)


def fit_chunk_worker(args):
    """Fit one chunk; compact mode caches rows and isolates row failures."""
    if _WORKER_DECOMPOSER is None:
        raise RuntimeError("Worker SkyDecomp has not been initialised.")
    kind, idx0, idx1 = args
    flux_chunk = np.asarray(_WORKER_FLUX[kind][idx0:idx1], dtype=np.float64)
    out = []
    for j in range(flux_chunk.shape[0]):
        idx = idx0 + j
        if _WORKER_COMPACT_CACHE_DIR is not None and _compact_cache_is_current(
            kind, idx
        ):
            out.append((idx, {"cached": True}, None))
        else:
            flux_row = flux_chunk[j] * _WORKER_FACTOR
            try:
                result, flags = _fit_worker_row(
                    kind, idx, flux_row, _fit_ivar_row(kind, idx, flux_row)
                )
            except Exception as error:
                if _WORKER_COMPACT_CACHE_DIR is None:
                    raise
                _save_compact_cache(kind, idx, error=error)
                out.append(
                    (idx,
                     {"cached": False, "error": f"{type(error).__name__}: {error}"},
                     None)
                )
            else:
                if _WORKER_COMPACT_CACHE_DIR is None:
                    out.append((idx, result, flags))
                else:
                    _save_compact_cache(kind, idx, result=result, flags=flags)
                    out.append((idx, {"cached": False}, flags))
        if _WORKER_PROGRESS_QUEUE is not None:
            _WORKER_PROGRESS_QUEUE.put(1)
    return kind, out


def resolve_data_root(data_root=None):
    """The bundled decomposition data root (PALACE, Moon/Zodi, solar assets)."""
    root = Path(DEFAULT_MOON_ZODI_DATA_ROOT if data_root is None else data_root)
    root = root.expanduser().resolve()
    validate_decomposition_data_root(str(root))
    return root


def _iter_chunk_tasks(n_rows, chunk_size, kinds=("sci", "sky1", "sky2")):
    for kind in kinds:
        for i0 in range(0, n_rows, chunk_size):
            i1 = min(i0 + chunk_size, n_rows)
            # Sending only index ranges keeps per-task IPC tiny.
            yield (kind, i0, i1)


def _compact_run_provenance(data_file, wave, base_dir, parameters):
    source_dir = Path(__file__).resolve().parent
    payload = {
        "schema_version": 1,
        "storage": "coefficient-and-continuous-lsf-per-row-npz-v1",
        "input_path": str(Path(data_file).resolve()),
        "input_sha256": file_sha256(data_file),
        "native_wave_pixels": int(np.asarray(wave).size),
        "wave_sha256": wave_sha256(wave),
        "fit_model": FIT_MODEL,
        "parameters": parameters,
        "bundle_manifest_sha256": file_sha256(Path(base_dir) / "bundle_manifest.json"),
        "source_sha256": {"run.py": file_sha256(Path(__file__))}
        | {
            name: file_sha256(source_dir / name)
            for name in (
                "fit.py",
                "lsf_spline2d.py",
                "lsf_surface_iterative.py",
                "telluric_corrected_lines.py",
                "solar_lsf.py",
                "lsf_reference.py",
            )
        },
    }
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=_json_default).encode()
    ).hexdigest()
    return payload | {"run_fingerprint": fingerprint}


def _worker_initargs(
    *, wave, lsf_sigma, base_dir, factor, data_file, progress_queue,
    n_refinement_cycles, worker_counter, pin_workers, diagnose_threads,
    exposure_seconds, compact_cache_root, run_fingerprint,
    kinds=("sci", "sky1", "sky2"), lsf_reference_file=None,
):
    """The positional `init_worker` arguments of a run.

    Shared by `run` (the process pool) and `decompose_in_process` (a single
    exposure in the caller's process), so that both set a worker up in the same
    way.
    """
    return (
        wave,
        lsf_sigma,
        str(base_dir),
        float(factor),
        data_file if isinstance(data_file, fits.HDUList) else str(data_file),
        progress_queue,
        int(n_refinement_cycles),
        worker_counter,
        bool(pin_workers),
        bool(diagnose_threads),
        exposure_seconds,
        None if compact_cache_root is None else str(compact_cache_root),
        run_fingerprint,
        tuple(kinds),
        None if lsf_reference_file is None else str(lsf_reference_file),
    )


def run(
    data_file,
    palace_dir=None,
    n_workers=4,
    lsf_sigma=0.5,
    factor=1e14,
    output_dir=".",
    chunk_size=64,
    max_in_flight=None,
    fit_model=FIT_MODEL,
    n_refinement_cycles=N_REFINEMENT_CYCLES,
    limit=None,
    pin_workers=False,
    diagnose_threads=False,
    exposure_seconds=900.0,
    compact_only=False,
    kinds=("sci", "sky1", "sky2"),
    start_method="spawn",
    blue_lsf="reference",
    lsf_calibration=None,
):
    """Decompose every row of `data_file` and write the products to `output_dir`.

    ``palace_dir`` is the bundled data root (None = the packaged
    ``data/`` of the sky-model version).  ``fit_model`` is accepted for the callers that name
    it; it must be `FIT_MODEL`.
    """
    if fit_model != FIT_MODEL:
        raise ValueError(f"Unsupported fit model {fit_model!r}; only {FIT_MODEL!r} is available")
    kinds = tuple(kinds)
    if not kinds or not set(kinds) <= {"sci", "sky1", "sky2"}:
        raise ValueError(f"Unsupported decomposition kinds: {kinds}")
    max_in_flight = n_workers if max_in_flight is None else max_in_flight
    lsf_reference_file = _survey_lsf_reference_file(blue_lsf, lsf_calibration)
    base_dir = resolve_data_root(palace_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from {data_file} ...")
    wave = fits.getdata(data_file, "WAVE").astype(np.float64)
    with fits.open(data_file, memmap=True) as hdul:
        n_rows_total = int(hdul["FLUX_SCI"].data.shape[0])
        fiber_role = "FIBER_ROLE" in hdul
        if lsf_reference_file is not None and Path(lsf_reference_file).name == "manifest.json":
            _validate_csv_membership(hdul)

    n_rows = n_rows_total if limit is None else min(n_rows_total, int(limit))

    compact_provenance = compact_cache_root = run_fingerprint = None
    if compact_only:
        parameters = {
            "factor": factor,
            "lsf_sigma": lsf_sigma,
            "n_refinement_cycles": n_refinement_cycles,
            "n_spline_knots": MOON_N_KNOTS_DEFAULT,
            "n_zodi_spline_knots": SPLIT_ZODI_N_KNOTS_DEFAULT,
            "zodi_smooth_lambda": SPLIT_ZODI_SMOOTH_LAMBDA_DEFAULT,
            "moon_smooth_lambda": MOON_SMOOTH_LAMBDA_DEFAULT,
            "diffuse_ratio_bound_dex": SPLIT_ZODI_DIFFUSE_RATIO_BOUND_DEX,
            "diffuse_ratio_nominal": SPLIT_ZODI_DIFFUSE_RATIO_NOMINAL,
            "diffuse_oh_centre_log10": SPLIT_ZODI_DIFFUSE_OH_CENTRE_LOG10,
            "diffuse_oh_bound_dex": SPLIT_ZODI_DIFFUSE_OH_BOUND_DEX,
            "reversal_retry_bound": SPLIT_ZODI_REVERSAL_RETRY_BOUND,
            "palace_oh_suffix": PALACE_OH_SUFFIX,
            "kinds": kinds,
            "blue_lsf": blue_lsf,
            "blue_lsf_reference_sha256": (
                None if lsf_reference_file is None else file_sha256(lsf_reference_file)),
            "blue_lsf_fiber_role": bool(lsf_reference_file is not None and fiber_role),
            # A resumed run must not mix rows anchored to different zodi models.
            "zodi_correction": SPLIT_ZODI_ZODI_CORRECTION,
        }
        compact_provenance = _compact_run_provenance(data_file, wave, base_dir, parameters)
        run_fingerprint = compact_provenance["run_fingerprint"]
        stem = Path(data_file).stem
        compact_cache_root = output_dir / f".{stem}{FIT_MODEL_SUFFIX}_compact_cache"
        compact_cache_root.mkdir(parents=True, exist_ok=True)
        (compact_cache_root / "run_provenance.json").write_text(
            json.dumps(compact_provenance, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    if limit is not None and n_rows < n_rows_total:
        print(f"  {n_rows} spectra (limited from {n_rows_total}), {len(wave)} wavelength pixels")
    else:
        print(f"  {n_rows} spectra, {len(wave)} wavelength pixels")
    print(f"  n_workers={n_workers}, lsf_sigma={lsf_sigma}, factor={factor}")
    print(f"  chunk_size={chunk_size}, max_in_flight={max_in_flight}")
    print(f"  start_method={start_method}")
    print(f"  fit_model={FIT_MODEL}, n_refinement_cycles={n_refinement_cycles}")
    print(f"  blue_lsf={blue_lsf}"
          + ("" if lsf_reference_file is None else
             f" ({lsf_reference_file}; {'FIBER_ROLE' if fiber_role else 'telescope'} means)"))
    print(f"  exposure_seconds_fallback={exposure_seconds}")
    print(f"  pin_workers={pin_workers}, diagnose_threads={diagnose_threads}")
    print(f"  data_root={base_dir}")

    if start_method == "fork":
        # Build the solar operator once in the parent so forked workers share it.
        from lvmskyml.decomposition.fit import LSF_CHANNELS
        from lvmskyml.decomposition.lsf_surface_iterative import (
            LSFChannelSplineConfig,
            _channel_mask,
            _configured_knot_vector,
        )
        from lvmskyml.decomposition.solar_lsf import solar_lsf_tensor

        blue = _channel_mask(wave, *LSF_CHANNELS[0][1:])
        spline = LSFChannelSplineConfig(
            n_basis=4, degree=3, knot_strategy="uniform")
        knots = _configured_knot_vector(np.asarray(wave)[blue], spline)
        started = time.perf_counter()
        solar_lsf_tensor(
            wave,
            knots,
            spline.degree,
            Path(base_dir) / "Spectre_HR_LATMOS_Meftah_V1_350_1000nm.txt",
            offset_basis_count=11,
            offset_half_width_angstrom=2.5,
        )
        print(f"  prewarmed shared SolarBlue tensor in {time.perf_counter() - started:.1f}s")

    primary_meta = _fit_model_primary_meta(blue_lsf, lsf_reference_file)
    if lsf_reference_file is not None:
        primary_meta["LSFROLE"] = (fiber_role, "blue reference averaged over FIBER_ROLE fibers")
    n_tasks = int(np.ceil(n_rows / chunk_size)) * len(kinds)
    results = {kind: [None] * n_rows for kind in kinds}
    reliability = {kind: [None] * n_rows for kind in kinds}
    completed = 0

    t0 = time.perf_counter()

    # The parent is single-threaded here; workers immediately re-apply native
    # thread limits in init_worker. Fork avoids re-importing the heavy stack.
    mp_context = mp.get_context(start_method)
    progress_queue = mp_context.Queue()
    worker_counter = mp_context.Value("i", 0)

    def _drain_progress_queue():
        increment = 0
        while True:
            try:
                increment += progress_queue.get_nowait()
            except queue_mod.Empty:
                break
        if increment:
            pbar.update(increment)

    with ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=mp_context,
        initializer=init_worker,
        initargs=_worker_initargs(
            wave=wave, lsf_sigma=lsf_sigma, base_dir=base_dir, factor=factor,
            data_file=data_file, progress_queue=progress_queue,
            n_refinement_cycles=n_refinement_cycles,
            worker_counter=worker_counter, pin_workers=pin_workers,
            diagnose_threads=diagnose_threads,
            exposure_seconds=exposure_seconds,
            compact_cache_root=compact_cache_root,
            run_fingerprint=run_fingerprint,
            kinds=kinds,
            lsf_reference_file=lsf_reference_file,
        ),
    ) as executor:
        pbar = tqdm(
            total=len(kinds) * n_rows,
            desc="decomp",
            unit=" decomp",
            mininterval=0.2,
            position=0,
            leave=True,
        )
        pbar.set_postfix(chunks=f"0/{n_tasks}")
        pbar.refresh()

        task_iter = iter(_iter_chunk_tasks(n_rows, chunk_size, kinds))
        pending = set()

        def _submit_until_full():
            while len(pending) < max_in_flight:
                try:
                    task = next(task_iter)
                except StopIteration:
                    return
                pending.add(executor.submit(fit_chunk_worker, task))

        _submit_until_full()
        while pending:
            done, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
            _drain_progress_queue()
            for future in done:
                kind, chunk_results = future.result()
                for idx, result, flags in chunk_results:
                    results[kind][idx] = result
                    if flags is not None:
                        reliability[kind][idx] = flags
                completed += 1
                pbar.set_postfix(chunks=f"{completed}/{n_tasks}")
            _submit_until_full()
        _drain_progress_queue()
        pbar.close()

    progress_queue.close()
    progress_queue.join_thread()

    elapsed = time.perf_counter() - t0
    print(f"Fitting done in {elapsed:.1f}s ({elapsed / n_rows:.2f}s per spectrum)")

    stem = Path(data_file).stem
    for kind in kinds:
        if compact_only:
            _write_compact_fits(
                compact_cache_root,
                kind,
                n_rows,
                run_fingerprint,
                FIT_MODEL,
                output_dir / f"{stem}_{kind}_meta_coef{FIT_MODEL_SUFFIX}.fits",
                primary_meta=primary_meta,
            )
        else:
            results_to_fits(
                results[kind],
                output_dir / f"{stem}_decomp_{kind}{FIT_MODEL_SUFFIX}.fits",
                extra_meta=_reliability_extra_meta(reliability[kind], n_rows),
                primary_meta=primary_meta,
            )
    return compact_provenance


def _copy_hdu_with_name(hdu, extname):
    """Return a copy of an HDU with a new extension name."""
    header = hdu.header.copy()
    header["EXTNAME"] = extname
    return type(hdu)(data=hdu.data, header=header, name=extname)


def _infer_decomp_label(path, index):
    """Infer a stable label for a decomposition file from its filename."""
    name = Path(path).name.lower()
    for label in ("sky1", "sky2", "sci"):
        if label in name:
            return label.upper()
    return f"DEC{index}"


def extract_meta_and_coef_products(
    input_fits_path,
    decomp_fits_path_1,
    decomp_fits_path_2,
    decomp_fits_path_3,
    meta_output_path=None,
    sky1_output_path=None,
    sky2_output_path=None,
    sci_output_path=None,
):
    """Write compact FITS products containing only selected extensions.

    The first output contains only the META extension from `input_fits_path`.
    Each decomposition input gets its own output FITS containing META and COEF.
    Extended LSF-surface products are copied when present. Default output
    paths are written in the current working directory.
    """
    input_path = Path(input_fits_path)
    cwd = Path.cwd()
    if meta_output_path is None:
        meta_output_path = str(cwd / f"{input_path.stem}_meta_only{input_path.suffix}")

    decomp_files = [decomp_fits_path_1, decomp_fits_path_2, decomp_fits_path_3]
    decomp_outputs = [sky1_output_path, sky2_output_path, sci_output_path]

    with fits.open(input_fits_path) as hdul_in:
        if "META" not in hdul_in:
            raise KeyError(f"Missing META extension in {input_fits_path}")
        fits.HDUList(
            [
                fits.PrimaryHDU(),
                _copy_hdu_with_name(hdul_in["META"], "META"),
            ]
        ).writeto(meta_output_path, overwrite=True)

    resolved_outputs = []
    for index, decomp_path in enumerate(decomp_files, start=1):
        label = _infer_decomp_label(decomp_path, index)
        out_path = decomp_outputs[index - 1]
        if out_path is None:
            out_path = str(cwd / (f"{input_path.stem}_{label.lower()}_meta_coef"
                                  f"{FIT_MODEL_SUFFIX}{input_path.suffix}"))
        with fits.open(decomp_path) as hdul_dec:
            for extname in ("META", "COEF"):
                if extname not in hdul_dec:
                    raise KeyError(f"Missing {extname} extension in {decomp_path}")
            compact_hdus = [
                fits.PrimaryHDU(header=hdul_dec[0].header.copy()),
                _copy_hdu_with_name(hdul_dec["META"], "META"),
                _copy_hdu_with_name(hdul_dec["COEF"], "COEF"),
            ]
            if "COEF_ERR" in hdul_dec:
                compact_hdus.append(_copy_hdu_with_name(hdul_dec["COEF_ERR"], "COEF_ERR"))
            for cov_name in ("COEF_COV_MOON", "COEF_COV_ZODI"):
                if cov_name in hdul_dec:
                    compact_hdus.append(_copy_hdu_with_name(hdul_dec[cov_name], cov_name))
            lsf_extensions = ("LSF_COEF", "LSF_KNOTS", "LSF_META")
            present = [name in hdul_dec for name in lsf_extensions]
            if any(present) and not all(present):
                raise KeyError(f"Incomplete LSF-surface extensions in {decomp_path}")
            if all(present):
                compact_hdus.extend(
                    _copy_hdu_with_name(hdul_dec[name], name) for name in lsf_extensions
                )
            fits.HDUList(compact_hdus).writeto(out_path, overwrite=True)
        print(f"Wrote {label} META/COEF file -> {out_path}")
        resolved_outputs.append(out_path)

    print(f"Wrote META-only file -> {meta_output_path}")
    return (meta_output_path, *resolved_outputs)

def thin_fits_every_n(input_path, output_path, n, row_hdu_name="META"):
    """Write a new FITS with every n-th row-like element kept.

    The function preserves HDU structure and headers. It identifies the row
    count from `row_hdu_name` (default: META), then slices any table HDU with
    that row count and any image HDU whose first axis matches that row count.

    Tables that reference the row axis indirectly through a `spectrum_index`
    column (such as `LSF_META`, which has one row per channel per spectrum)
    are filtered to rows whose `spectrum_index` is in the kept set, and the
    `spectrum_index` values are remapped to the new 0-based row positions so
    downstream loaders can still index a thinned coefficient cube directly.
    """
    if n < 1:
        raise ValueError("n must be >= 1")

    with fits.open(input_path) as hdul:
        if row_hdu_name not in hdul:
            raise KeyError(f"HDU '{row_hdu_name}' not found in {input_path}")

        n_rows = len(hdul[row_hdu_name].data)
        indices = np.arange(n_rows, dtype=int)[::n]
        remap = {int(old): int(new) for new, old in enumerate(indices)}
        keep = slice(None, None, n)
        global_hdus = {"MZ_MODEL", "MZ_ASSETS", "MZ_KNOTS"}

        out_hdus = []
        for hdu in hdul:
            header = hdu.header.copy()

            if isinstance(hdu, fits.PrimaryHDU):
                data = hdu.data
                if data is not None and getattr(data, "ndim", 0) >= 1 and data.shape[0] == n_rows:
                    data = data[keep, ...]
                out_hdus.append(fits.PrimaryHDU(data=data, header=header))

            elif isinstance(hdu, (fits.BinTableHDU, fits.TableHDU)):
                data = hdu.data
                if hdu.name == "LSF_META" and data is not None:
                    selected = np.isin(np.asarray(data["spectrum_index"], dtype=int), indices)
                    data = data[selected].copy()
                    for row in data:
                        row["spectrum_index"] = remap[int(row["spectrum_index"])]
                elif hdu.name == "MZ_META" and data is not None:
                    data = data[keep].copy()
                    data["spectrum_index"] = np.arange(len(data), dtype=int)
                elif hdu.name not in global_hdus and data is not None and len(data) == n_rows:
                    data = data[keep]
                elif (
                    data is not None
                    and "spectrum_index" in data.dtype.names
                    and len(data) % n_rows == 0
                ):
                    # Multi-row-per-spectrum table (e.g. LSF_META has one row
                    # per channel per spectrum). Filter by spectrum_index and
                    # remap to the thinned cube's 0-based positions.
                    si = np.asarray(data["spectrum_index"], dtype=np.int64)
                    mask = np.isin(si, indices)
                    data = data[mask].copy()
                    remapped = np.fromiter(
                        (remap[int(v)] for v in data["spectrum_index"]),
                        dtype=np.int64,
                        count=len(data),
                    )
                    data["spectrum_index"] = remapped
                out_hdus.append(type(hdu)(data=data, header=header, name=hdu.name))

            elif isinstance(hdu, (fits.ImageHDU, fits.CompImageHDU)):
                data = hdu.data
                if (
                    hdu.name not in global_hdus
                    and data is not None
                    and getattr(data, "ndim", 0) >= 1
                    and data.shape[0] == n_rows
                ):
                    data = data[keep, ...]
                out_hdus.append(type(hdu)(data=data, header=header, name=hdu.name))

            else:
                out_hdus.append(hdu.copy())

        fits.HDUList(out_hdus).writeto(output_path, overwrite=True)


def build_arg_parser():
    """The command-line parser; its defaults are the standard settings of a run."""
    parser = argparse.ArgumentParser(description="LVM sky spectral decomposition")
    parser.add_argument("data_file", help="Input FITS file (median stacked LVM frame)")
    parser.add_argument(
        "palace_dir",
        nargs="?",
        default=None,
        metavar="data_root",
        help=(
            "Bundled data root containing bundle_manifest.json, palace/PMD and "
            "moon_zodi/ (default: data/ of the sky-model version)."
        ),
    )
    parser.add_argument(
        "--n-workers", type=int, default=4, help="Number of parallel worker processes (default: 4)"
    )
    parser.add_argument(
        "--lsf-sigma", type=float, default=0.5,
        help="Seed LSF Gaussian sigma in Å before the LSF is fitted (default: 0.5)"
    )
    parser.add_argument(
        "--factor", type=float, default=1e14, help="Flux scaling factor (default: 1e14)"
    )
    parser.add_argument(
        "--chunk-size", type=int, default=64, help="Rows per worker task chunk (default: 64)"
    )
    parser.add_argument(
        "--max-in-flight",
        type=int,
        default=None,
        help="Max submitted chunks waiting/running at once (default: n-workers)",
    )
    parser.add_argument(
        "--output-dir", default=".", help="Output directory for result FITS files (default: .)"
    )
    parser.add_argument(
        "--fit-model",
        choices=(FIT_MODEL,),
        default=FIT_MODEL,
        help="Fit implementation; the only one available (default: %(default)s)",
    )
    parser.add_argument(
        "--blue-lsf",
        choices=BLUE_LSF_CHOICES,
        default="reference",
        help=(
            "Blue-channel LSF: 'solar' fits it from the solar lines in the "
            "Moon/Zodi continuum; 'reference' holds it at the survey-wide "
            "empirical reference (per fiber, or the mean over FIBER_ROLE fibers "
            "for median rows). R/Z start from those references and refine in situ "
            "(default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--lsf-calibration",
        type=Path,
        default=DEFAULT_LSF_CALIBRATION_DIR,
        help=(
            "CSV calibration directory holding manifest.json, or a directory with survey/lsf_survey.fits, used by "
            "--blue-lsf reference (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--n-refinement-cycles",
        type=int,
        default=N_REFINEMENT_CYCLES,
        help="Refinement-cycle limit; the cycles stop earlier on convergence (default: %(default)s)",
    )
    parser.add_argument(
        "--exposure-seconds",
        type=float,
        default=900.0,
        help="Exposure duration used only when META has no exposure duration (default: 900).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N input rows (default: process all rows)",
    )
    parser.add_argument(
        "--pin-workers",
        action="store_true",
        help=(
            "Pin each worker to a single CPU core via sched_setaffinity (Linux). "
            "Hard-caps observed CPU usage per worker to 100%% even if a library "
            "ignores thread-limit env vars."
        ),
    )
    parser.add_argument(
        "--diagnose-threads",
        action="store_true",
        help="Print per-library thread pool counts from worker 0 after all imports finish.",
    )
    parser.add_argument(
        "--only-thin",
        action="store_true",
        help=(
            "Skip decomposition and extract-compact steps; regenerate only the "
            "FITS files thinned to every 10th row from already-existing decomp files."
        ),
    )
    parser.add_argument(
        "--compact-only",
        action="store_true",
        help=(
            "Write resumable META/COEF/COEF_ERR plus continuous-LSF products "
            "without full wavelength cubes. Invalid rows are retained with "
            "NaN coefficients and an explicit error status."
        ),
    )
    parser.add_argument(
        "--kinds",
        nargs="+",
        choices=("sci", "sky1", "sky2"),
        default=("sci", "sky1", "sky2"),
        help="Spectrum roles to fit (default: all three; individual-fiber corpora use sci).",
    )
    parser.add_argument(
        "--start-method",
        choices=("fork", "forkserver", "spawn"),
        default="spawn",
        help="Worker start method (default: spawn).",
    )
    return parser


def _run_kwargs_from_args(args):
    """Keyword arguments `run` receives for parsed command-line `args`."""
    return dict(
        data_file=args.data_file,
        palace_dir=args.palace_dir,
        n_workers=args.n_workers,
        lsf_sigma=args.lsf_sigma,
        factor=args.factor,
        output_dir=args.output_dir,
        chunk_size=args.chunk_size,
        max_in_flight=args.max_in_flight,
        fit_model=args.fit_model,
        n_refinement_cycles=args.n_refinement_cycles,
        limit=args.limit,
        pin_workers=args.pin_workers,
        diagnose_threads=args.diagnose_threads,
        exposure_seconds=args.exposure_seconds,
        compact_only=args.compact_only,
        kinds=tuple(args.kinds),
        start_method=args.start_method,
        blue_lsf=args.blue_lsf,
        lsf_calibration=args.lsf_calibration,
    )


def decompose_in_process(data_file, rows=(0,), kinds=("sci", "sky1", "sky2"),
                         argv=(), fixed_lsf_state=None, initial_lsf_states=None):
    """Decompose rows of a stack in this process, exactly as a CLI run would.

    ``argv`` are extra command-line options (e.g. ``("--blue-lsf",
    "reference")``); with none, every setting is the parser default: the zodi
    correction (``LVMSKY_ZODI_CORRECTION``, read at import as for a run),
    photon pixel weights, the science-line mask centred on the measured Halpha
    velocity, the per-row telluric transmission, the geometry amplitude priors
    and the reversal retry.  The worker is initialised through the same
    `_worker_initargs` as `run`, and each row goes through the same
    `_fit_ivar_row` -> `_fit_worker_row` path as `fit_chunk_worker`.

    ``data_file`` is a stack in the median-stack format (WAVE, FLUX_SCI,
    FLUX_SKY_NEAR, FLUX_SKY_FAR, LSF_SCI, LSF_SKY_NEAR, LSF_SKY_FAR and a META
    row per spectrum with the columns of ``lvmskyml.medians.metadata``): a path, or an in-memory
    ``astropy.io.fits.HDUList`` with those HDUs, so a single exposure needs no
    file on disk.  Returns ``{(kind, row): (result, reliability_columns)}``.
    """
    in_memory = isinstance(data_file, fits.HDUList)
    args = build_arg_parser().parse_args(
        ["<in-memory stack>" if in_memory else str(data_file), *map(str, argv)])
    kw = _run_kwargs_from_args(args)
    lsf_reference_file = (None if initial_lsf_states is not None or fixed_lsf_state is not None else
                          _survey_lsf_reference_file(kw["blue_lsf"], kw["lsf_calibration"]))
    base_dir = resolve_data_root(kw["palace_dir"])
    wave = (np.asarray(data_file["WAVE"].data) if in_memory
            else fits.getdata(str(data_file), "WAVE")).astype(np.float64)
    init_worker(*_worker_initargs(
        wave=wave, lsf_sigma=kw["lsf_sigma"], base_dir=base_dir,
        factor=kw["factor"], data_file=data_file, progress_queue=None,
        n_refinement_cycles=kw["n_refinement_cycles"],
        worker_counter=None, pin_workers=False, diagnose_threads=False,
        exposure_seconds=kw["exposure_seconds"],
        compact_cache_root=None, run_fingerprint=None, kinds=kinds,
        lsf_reference_file=lsf_reference_file))
    # init_worker clamps native threads for pool workers; that is harmless here.
    out = {}
    for kind in kinds:
        for idx in rows:
            flux_row = np.asarray(_WORKER_FLUX[kind][int(idx)], dtype=np.float64) * _WORKER_FACTOR
            out[(kind, int(idx))] = _fit_worker_row(
                kind, int(idx), flux_row, _fit_ivar_row(kind, int(idx), flux_row),
                fixed_lsf_state=fixed_lsf_state,
                initial_lsf_state=None if initial_lsf_states is None else initial_lsf_states[kind])
    return out


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.chunk_size < 1:
        raise ValueError("--chunk-size must be >= 1")
    if args.max_in_flight is None:
        args.max_in_flight = args.n_workers
    if args.max_in_flight < 1:
        raise ValueError("--max-in-flight must be >= 1")
    if args.n_refinement_cycles < 1:
        raise ValueError("--n-refinement-cycles must be >= 1")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be >= 1")
    if args.only_thin and args.compact_only:
        raise ValueError("--only-thin and --compact-only are mutually exclusive")
    if tuple(args.kinds) != ("sci", "sky1", "sky2") and not args.compact_only:
        raise ValueError("--kinds requires --compact-only")
    if not np.isfinite(args.exposure_seconds) or args.exposure_seconds <= 0.0:
        raise ValueError("--exposure-seconds must be positive and finite")

    suffix = FIT_MODEL_SUFFIX
    stem = Path(args.data_file).stem
    output_dir = Path(args.output_dir)

    if not args.only_thin:
        run(**_run_kwargs_from_args(args))

        if args.compact_only:
            with fits.open(args.data_file, memmap=True, lazy_load_hdus=True) as hdul:
                fits.HDUList(
                    [fits.PrimaryHDU(), _copy_hdu_with_name(hdul["META"], "META")]
                ).writeto(output_dir / f"{stem}_meta_only.fits", overwrite=True)
        else:
            extract_meta_and_coef_products(
                input_fits_path=args.data_file,
                decomp_fits_path_1=output_dir / f"{stem}_decomp_sky1{suffix}.fits",
                decomp_fits_path_2=output_dir / f"{stem}_decomp_sky2{suffix}.fits",
                decomp_fits_path_3=output_dir / f"{stem}_decomp_sci{suffix}.fits",
                meta_output_path=output_dir / f"{stem}_meta_only.fits",
                sky1_output_path=output_dir / f"{stem}_sky1_meta_coef{suffix}.fits",
                sky2_output_path=output_dir / f"{stem}_sky2_meta_coef{suffix}.fits",
                sci_output_path=output_dir / f"{stem}_sci_meta_coef{suffix}.fits",
            )
    else:
        required = [
            Path(args.data_file),
            output_dir / f"{stem}_decomp_sci{suffix}.fits",
            output_dir / f"{stem}_decomp_sky1{suffix}.fits",
            output_dir / f"{stem}_decomp_sky2{suffix}.fits",
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "--only-thin requires these files to already exist: " + ", ".join(missing)
            )
        print(
            "--only-thin: skipping decomposition and extract-compact; "
            "regenerating thinned files only"
        )

    if not args.compact_only:
        for kind in ("sci", "sky1", "sky2"):
            thin_fits_every_n(
                output_dir / f"{stem}_decomp_{kind}{suffix}.fits",
                output_dir / f"{stem}_every10_decomp_{kind}{suffix}.fits",
                10,
            )
        thin_fits_every_n(
            args.data_file,
            output_dir / f"{stem}_every10.fits",
            10,
        )

if __name__ == "__main__":
    main()
