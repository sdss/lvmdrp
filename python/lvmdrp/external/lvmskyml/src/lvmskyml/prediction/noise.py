"""Photon-noise model for the per-pixel flux-space loss.

The spectra carry no per-pixel error array, and the instrument throughput
varies by a factor of about 4 across the b channel alone, so the flux-space
term of the training loss (``lvmskyml.prediction.trainer``) takes its pixel
weights from this model.

``sens_percentiles-{b,r,z}.csv`` in ``$LVMCORE_DIR/sensitivity`` give the
standard-star sensitivity of each channel: flux per electron rate, i.e. the
inverse of the total throughput (atmosphere x telescope x instrument).  With
exposure time ``t``, pixel width ``dlambda`` and ``N_eff`` effective fibre
samples

    counts(lambda)  = flux(lambda) / sens(lambda) * t * dlambda     (one fibre)
    var_counts      = counts                                        (Poisson)
    var_flux        = flux(lambda) * sens(lambda) / (t * dlambda * N_eff)

and the pixel weight is ``1 / var_flux``.  ``flux`` is the total observed flux
in the fibre, not the component being fitted: the whole photon budget sets the
noise.  Factors common to all pixels of a row drop out once the weights are
normalised; the relative scale of the three channels does not.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

# (name, blue edge, red edge) of each published curve, in Angstrom.
SENS_ARMS = (("b", 3600.0, 5800.0), ("r", 5775.0, 7570.0), ("z", 7520.0, 9800.0))

# --- Absolute sensitivity ---------------------------------------------------
# `mean-sens-{arm}-v1.1.csv` has no absolute or cross-channel scale: each curve is normalised to unit
# mean in a Gaussian band about the channel centre (4500 / 6500 / 8500 A, sigma 250 A).
# `sens_percentiles-{arm}.csv` is the same quantity without that step, in [erg/s/cm^2/A] per [e-/s/A].
# Column 4 (counted from 0; column 0 is the wavelength) is the median over exposures.
SENS_PERCENTILE_FILENAME = "sens_percentiles-{arm}.csv"
SENS_ABS_COLUMN = 4

# A median of N samples has variance (pi/2) sigma^2 / N asymptotically, so an
# N-fibre median stack behaves like (2/pi) N independent samples.
MEDIAN_STACK_EFFICIENCY = 2.0 / np.pi


def sensitivity_dir(sens_dir=None):
    """Directory holding the sensitivity CSVs."""
    if sens_dir is not None:
        return Path(sens_dir).expanduser()
    root = os.environ.get("LVMCORE_DIR")
    if not root:
        raise RuntimeError(
            "LVMCORE_DIR is not set and sens_dir was not given; cannot locate "
            "sens_percentiles-{b,r,z}.csv")
    return Path(root).expanduser() / "sensitivity"


def load_absolute_sensitivity(wave, sens_dir=None, verbose=False):
    """Joined absolute sensitivity, [erg/s/cm^2/A] per [e-/s/A].

    The channels are cross-faded linearly over their overlaps, because two
    channels cross an overlap with opposite slopes and a hard join would show
    a step.  No per-channel scale factor is needed.

    Raises if any pixel is uncovered: a NaN here would become a NaN weight and
    a NaN loss.
    """
    wave = np.asarray(wave, dtype=np.float64)
    directory = sensitivity_dir(sens_dir)
    num = np.zeros_like(wave)
    den = np.zeros_like(wave)
    for arm, _lo, _hi in SENS_ARMS:
        path = directory / SENS_PERCENTILE_FILENAME.format(arm=arm)
        table = np.loadtxt(path, delimiter=",")
        w_a, s_a = table[:, 0], table[:, SENS_ABS_COLUMN]
        inside = (wave >= w_a[0]) & (wave <= w_a[-1])
        if not np.any(inside):
            continue
        lam = wave[inside]
        vals = np.interp(lam, w_a, s_a)
        weight = np.ones(lam.size, dtype=np.float64)
        for other, olo, ohi in SENS_ARMS:
            if other == arm:
                continue
            a, b = max(w_a[0], olo), min(w_a[-1], ohi)
            if b <= a:
                continue
            frac = np.clip((lam - a) / (b - a), 0.0, 1.0)
            ramp = frac if a <= w_a[0] + 1e-9 else 1.0 - frac
            weight = np.where((lam >= a) & (lam <= b), ramp * weight, weight)
        num[inside] += vals * weight
        den[inside] += weight
    bad = ~(den > 0) | ~np.isfinite(num)
    if np.any(bad):
        raise RuntimeError(
            f"absolute sensitivity is undefined on {int(bad.sum())} of "
            f"{wave.size} pixels (first at {wave[np.flatnonzero(bad)[0]]:.1f} A)")
    sens = num / den
    if verbose:
        print(f"  [noise] absolute sensitivity {sens.min():.4g}-{sens.max():.4g} "
              f"erg/s/cm2/A per e-/s/A over {wave[0]:.0f}-{wave[-1]:.0f} A")
    return sens


def photon_variance_absolute(flux, sens_abs, exptime, dwave, n_fibres=None,
                             median_stack=True):
    """Poisson variance of the observed flux, in (flux unit)^2.

    With ``sens`` in [erg/s/cm^2/A] per [e-/s/A] the electron count in one
    pixel is ``N = flux / sens * exptime * dwave``; Poisson gives ``var(N) = N``
    and converting back divides by ``(exptime * dwave / sens)^2``, so

        var(flux) = flux * sens / (exptime * dwave * N_eff)

    with ``N_eff`` the effective number of independent fibre samples behind the
    stack.

    ``n_fibres`` is the per-row fibre count (``fibers_*_used`` in META).  It
    differs by about a factor of ten between the Science and the sky medians
    and varies strongly between rows.  With ``median_stack`` the count is
    reduced by ``MEDIAN_STACK_EFFICIENCY``.

    Read noise, dark current and calibration error are not included; the
    variance floor in :func:`floor_variance` stands in for them.
    """
    flux = np.asarray(flux, dtype=np.float64)
    sens_abs = np.asarray(sens_abs, dtype=np.float64)
    if flux.ndim != 2 or sens_abs.shape != (flux.shape[1],):
        raise ValueError(
            f"shape mismatch: flux {flux.shape} against sens {sens_abs.shape}")
    n_eff = 1.0
    if n_fibres is not None:
        n_eff = np.asarray(n_fibres, dtype=np.float64).reshape(-1, 1)
        if median_stack:
            n_eff = n_eff * MEDIAN_STACK_EFFICIENCY
        n_eff = np.where(np.isfinite(n_eff) & (n_eff > 0.0), n_eff, 1.0)
    denom = float(exptime) * float(dwave)
    if not np.isfinite(denom) or denom <= 0:
        raise ValueError(f"exptime*dwave must be positive, got {denom!r}")
    return flux * sens_abs[None, :] / (denom * n_eff)


def floor_variance(var, floor_frac=0.05):
    """Apply the variance floor.

    Non-finite and non-positive entries take the row's median variance, and
    everything is clipped up to ``floor_frac`` of that median.  A pixel whose
    observed flux is non-positive because of noise then cannot take a near-zero
    sigma, and the floor stands in for the read noise and dark current that
    the Poisson model omits.
    """
    var = np.asarray(var, dtype=np.float64)
    var = np.where(np.isfinite(var) & (var > 0.0), var, np.nan)
    med = np.nanmedian(var, axis=1, keepdims=True)
    med = np.where(np.isfinite(med) & (med > 0.0), med, 1.0)
    var = np.where(np.isfinite(var), var, med)
    return np.maximum(var, float(floor_frac) * med)


def weights_from_variance(var, floor_frac=0.05):
    """Row-normalised inverse-variance weights from a variance array.

    :func:`floor_variance` is applied first with ``floor_frac``; pass
    ``floor_frac=None`` when the variance is already floored.

    The mean weight of every row is 1: the weights act across wavelength and
    leave the relative weight of the rows unchanged.
    """
    var = np.asarray(var, dtype=np.float64)
    if floor_frac is not None:
        var = floor_variance(var, floor_frac=floor_frac)
    w = 1.0 / var
    w /= np.mean(w, axis=1, keepdims=True)
    return w.astype(np.float32)


__all__ = [
    "SENS_ARMS",
    "load_absolute_sensitivity",
    "photon_variance_absolute",
    "weights_from_variance",
    "MEDIAN_STACK_EFFICIENCY",
    "sensitivity_dir",
]
