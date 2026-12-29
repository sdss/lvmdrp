"""Per-pixel inverse-variance weights for the decomposition fit.

The noise model is photon noise with a floor, the same as in the training loss
(``lvmskyml.prediction.noise``):

    N          = flux / sens * exptime * dwave        (electrons in a pixel)
    var(N)     = N                                    (Poisson)
    var(flux)  = flux * sens / (exptime * dwave * N_eff)

``sens`` is the absolute sensitivity in [erg/s/cm^2/A] per [e-/s/A], and
``N_eff`` is the effective number of independent fibre samples behind a stacked
row: ``MEDIAN_STACK_EFFICIENCY * n_fibres`` for a median stack.

The curves ``sensitivity/sens_abs-{b,r,z}.csv`` of the sky-model data root are
column 4 of ``lvmcore/sensitivity/sens_percentiles-{arm}.csv``, so a
decomposition does not need ``$LVMCORE_DIR``.  That table carries an absolute
scale; ``mean-sens-{arm}-v1.1.csv`` is normalised separately in each arm and
does not fix the ratios between the arms.

``pixel_ivar`` normalises the weights to mean 1 over the good pixels.  This
keeps the relative weighting across wavelength and leaves the overall scale at
that of unit weights, for which the regularisation constants of the fit
(``moon_smooth_lambda``, ``zodi_smooth_lambda``, ``line_weight``,
``huber_transition_sigma``) are set.  Raw inverse variances, of order 1e26 in
fit units, would rescale all of them.  ``reduced_chi2`` in the products is
therefore a weighted chi2 with an arbitrary overall scale.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from lvmskyml import paths

# Arm coverage and crossfade windows, identical to lvmskyml.prediction.noise.SENS_ARMS.
# The two arms cross an overlap with opposite slopes, so a hard join would leave a
# step; `absolute_sensitivity` applies a linear crossfade instead.
SENS_ARMS = (("b", 3600.0, 5800.0), ("r", 5775.0, 7570.0), ("z", 7520.0, 9800.0))
SENS_FILENAME = "sens_abs-{arm}.csv"
# Var(median of n) / Var(mean of n) -> pi/2 asymptotically, so a median stack of
# n fibres is worth (2/pi)*n independent samples.
MEDIAN_STACK_EFFICIENCY = 2.0 / np.pi
DEFAULT_FLOOR_FRAC = 0.05
DEFAULT_EXPTIME_S = 900.0

_CACHE: dict[tuple, np.ndarray] = {}


def sensitivity_dir(data_dir=None) -> Path:
    """Directory holding the absolute-sensitivity CSV files."""
    if data_dir is not None:
        return Path(data_dir).expanduser()
    return paths.data_root() / "sensitivity"


def absolute_sensitivity(wave, data_dir=None, verbose=False) -> np.ndarray:
    """Joined absolute sensitivity on ``wave``, [erg/s/cm^2/A] per [e-/s/A].

    Linear crossfade over each arm overlap, as in
    ``lvmskyml.prediction.noise.load_absolute_sensitivity``: the fit and the
    training loss must use the same noise.

    Raises if any pixel is uncovered, because a NaN here would become a NaN
    weight.
    """
    wave = np.asarray(wave, dtype=np.float64)
    key = (wave.shape, float(wave[0]), float(wave[-1]),
           str(sensitivity_dir(data_dir)))
    hit = _CACHE.get(key)
    if hit is not None and hit.shape == wave.shape:
        return hit
    directory = sensitivity_dir(data_dir)
    num = np.zeros_like(wave)
    den = np.zeros_like(wave)
    for arm, _lo, _hi in SENS_ARMS:
        path = directory / SENS_FILENAME.format(arm=arm)
        table = np.loadtxt(path, delimiter=",", comments="#")
        w_a, s_a = table[:, 0], table[:, 1]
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
            f"{wave.size} pixels (first at {wave[np.flatnonzero(bad)[0]]:.1f} A); "
            f"checked {directory}")
    sens = num / den
    if verbose:
        print(f"  [pixel-weights] absolute sensitivity "
              f"{sens.min():.4g}-{sens.max():.4g} over "
              f"{wave[0]:.0f}-{wave[-1]:.0f} A from {directory}")
    _CACHE[key] = sens
    return sens


def floor_variance(var, floor_frac=DEFAULT_FLOOR_FRAC) -> np.ndarray:
    """Floor a 1-D variance at ``floor_frac`` of its own median.

    Same definition as ``lvmskyml.prediction.noise.floor_variance`` for one row.
    The floor keeps a pixel with non-positive observed flux from getting a
    near-zero sigma, and it stands in for the read noise and dark current that
    this Poisson model omits, which matter between the OH bands in the NIR.
    """
    var = np.asarray(var, dtype=np.float64)
    good = np.isfinite(var) & (var > 0.0)
    if not np.any(good):
        return np.ones_like(var)
    med = float(np.median(var[good]))
    if not np.isfinite(med) or med <= 0.0:
        med = 1.0
    var = np.where(good, var, med)
    return np.maximum(var, float(floor_frac) * med)


def photon_variance(flux, sens, exptime=DEFAULT_EXPTIME_S, dwave=None,
                    n_fibres=None, median_stack=True) -> np.ndarray:
    """``var(flux) = flux * sens / (exptime * dwave * N_eff)`` for one row."""
    flux = np.asarray(flux, dtype=np.float64)
    sens = np.asarray(sens, dtype=np.float64)
    if flux.shape != sens.shape:
        raise ValueError(f"flux {flux.shape} and sens {sens.shape} must match")
    if dwave is None or not np.isfinite(dwave) or float(dwave) <= 0.0:
        raise ValueError(f"dwave must be positive, got {dwave!r}")
    n_eff = 1.0
    if n_fibres is not None and np.isfinite(n_fibres) and float(n_fibres) > 0.0:
        n_eff = float(n_fibres) * (MEDIAN_STACK_EFFICIENCY if median_stack else 1.0)
    denom = float(exptime) * float(dwave) * n_eff
    if not np.isfinite(denom) or denom <= 0.0:
        raise ValueError(f"exptime*dwave*N_eff must be positive, got {denom!r}")
    return flux * sens / denom


def pixel_ivar(flux, wave, *, exptime=DEFAULT_EXPTIME_S, dwave=None,
               n_fibres=None, median_stack=True, mask=None,
               floor_frac=DEFAULT_FLOOR_FRAC, normalise=True, clip=None,
               flux_scale=1.0, data_dir=None, sens=None) -> np.ndarray:
    """Per-pixel ivar for one spectrum, 0 on masked or unusable pixels.

    ``flux`` is the observed flux the fit is given, already multiplied by the
    flux scaling factor of the decomposition; pass that factor as
    ``flux_scale`` so the variance is computed from physical flux and returned
    on the fit's scale.  The row normalisation removes this factor, so it only
    matters with ``normalise=False``.

    ``mask`` is True where the pixel must be excluded (the science-line
    windows, for instance); those pixels get ivar 0.

    With ``normalise`` the good pixels have mean weight 1, so the regularisation
    constants of the fit keep their meaning (see the module docstring).

    ``clip`` bounds the weights to ``[mean/clip, mean*clip]`` (so ``clip=3``
    spans a factor 9) and renormalises.  The raw weights can span a factor of
    ~600 within a row, which can leave faint blue components poorly
    constrained.  ``None`` leaves them raw.
    """
    flux = np.asarray(flux, dtype=np.float64)
    wave = np.asarray(wave, dtype=np.float64)
    if flux.shape != wave.shape:
        raise ValueError(f"flux {flux.shape} and wave {wave.shape} must match")
    if dwave is None:
        dwave = float(np.median(np.diff(wave)))
    if sens is None:
        sens = absolute_sensitivity(wave, data_dir=data_dir)
    usable = np.isfinite(flux)
    if mask is not None:
        usable &= ~np.asarray(mask, dtype=bool)
    if not np.any(usable):
        return np.zeros_like(flux)
    # A non-positive pixel does not have a negative variance: take |flux| for
    # the Poisson term and let `floor_variance` set the lower limit.
    phys = np.abs(flux) / float(flux_scale)
    var = photon_variance(phys, sens, exptime=exptime, dwave=dwave,
                          n_fibres=n_fibres, median_stack=median_stack)
    var = floor_variance(np.where(usable, var, np.nan), floor_frac=floor_frac)
    var = var * float(flux_scale) ** 2          # back onto the fit's flux scale
    ivar = np.where(usable, 1.0 / var, 0.0)

    def _renorm(w):
        m = float(np.mean(w[usable]))
        if np.isfinite(m) and m > 0.0:
            w = w / m
        return np.where(usable, w, 0.0)

    if clip is not None:
        c = float(clip)
        if not (c > 1.0):
            raise ValueError(f"clip must be > 1, got {clip!r}")
        # Clip about the row mean, which is what the bound is expressed against,
        # then renormalise so the mean is 1 again (clipping moves it).
        ivar = _renorm(ivar)
        ivar = np.where(usable, np.clip(ivar, 1.0 / c, c), 0.0)
    if normalise:
        ivar = _renorm(ivar)
    return ivar


__all__ = [
    "SENS_ARMS", "MEDIAN_STACK_EFFICIENCY", "DEFAULT_FLOOR_FRAC",
    "DEFAULT_EXPTIME_S", "sensitivity_dir", "absolute_sensitivity",
    "floor_variance", "photon_variance", "pixel_ivar",
]
