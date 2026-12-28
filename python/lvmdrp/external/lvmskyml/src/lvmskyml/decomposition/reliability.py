"""Per-row reliability flags for a sky decomposition, and the reversal test.

``fit_status`` only says that the QP converged.  The flags defined here say
whether the fitted coefficients can be used: whether the moon and zodi
families swapped roles, whether the diffuse continuum is missing, whether the
model describes the data, and which constraints shaped the fit.  The fitter
that writes the flags and the code that reads them share these definitions.
The module depends on numpy only.

Reversal
--------
A row is reversed when the fitted moon continuum is redder than the fitted
zodi continuum, ``moon_slope > zodi_slope`` in log-log flux against
wavelength: the moon coefficients then describe zodiacal light and vice versa.
The expected slopes are near -3.7 for the moon (scattered sunlight,
Rayleigh-dominated) and near -0.3 for the zodi (Leinert reddening), so the
ordering is unambiguous where both families carry flux.  Rows with one family
essentially switched off carry no ordering information and are reported
untestable, not reversed.

The slope is fitted on the ``components`` arrays that become the
``COMP_MOON`` / ``COMP_ZODI`` HDUs.  `loglog_slope` is the single-row form of
`lvmskyml.prediction.row_filters._loglog_slopes`; keep the two in step.
"""

from __future__ import annotations

import numpy as np

# Bit values for the `reliability` column, split into two severities.
#
# Errors (low 16 bits): the fitted coefficients do not describe what their names
# say.  The fit failed, the moon/zodi labels are swapped, a whole family is
# missing, or the science continuum is not sky.  Do not score or train on them.
#
# Warnings (bit 16 up): the fit is usable, but a constraint shaped it, so the
# value is partly the prior rather than the data.
#
# The bit values are stored in the products: only append new ones, never reuse
# or renumber a bit.
RELIABILITY_FIT_FAILED = 1 << 0           # fit_status is not 'Solved'
RELIABILITY_REVERSED = 1 << 1             # moon/zodi roles swapped in the stored fit
RELIABILITY_DIFFUSE_COLLAPSED = 1 << 2    # diffuse block zero, not merely faint
RELIABILITY_SCI_COLOUR_EXCESS = 1 << 3    # sci continuum is redder than the sky
RELIABILITY_MISFIT = 1 << 4               # solved, but the model does not describe the data
RELIABILITY_ARM_MISFIT = 1 << 5           # prediction: rests on a misfit sky arm (see below)
RELIABILITY_MOON_GLARE = 1 << 6           # sky arm near a bright Moon and redder than the other arm

RELIABILITY_REVERSAL_UNTESTABLE = 1 << 16  # one family off: no colour ordering
RELIABILITY_REVERSAL_RETRIED = 1 << 17     # a tighter-bound refit was run
RELIABILITY_REVERSAL_RECOVERED = 1 << 18   # ... and it un-reversed the row
RELIABILITY_ZODI_ANCHOR_PINNED = 1 << 19   # int(zodi) on the Leinert bracket
RELIABILITY_MOON_SHARE_PINNED = 1 << 20    # moon share on its geometry bracket
RELIABILITY_DIFFUSE_OH_CAP_BINDING = 1 << 21   # diffuse/OH block cap active
RELIABILITY_DIFFUSE_RATIO_PINNED = 1 << 22     # a species ratio on its bracket
RELIABILITY_SHAPE_BOUND_ACTIVE = 1 << 23   # moon/zodi adjacent-knot bound active
RELIABILITY_ONE_ARM_FALLBACK = 1 << 24     # prediction: one sky arm stood in for a misfit one
RELIABILITY_GAIA_FALLBACK = 1 << 25        # a median used the least contaminated eligible fibers
RELIABILITY_PLASMA_BUBBLE = 1 << 26        # GNSS ROTI >= threshold near a pierce point (lvmskyml.context.roti)
RELIABILITY_CONTEXT_SUBSTITUTE = 1 << 27   # outside data were missing (lvmskyml.context.substitutes)

# Several warnings are common and do not indicate a defect: the zodi anchor often
# binds with the Moon up, the moon share is pinned at its floor in dark time, the
# diffuse species are individually unidentifiable and usually sit on their ratio
# bracket, and nearly every row has some adjacent-knot pair on the shape bound
# (read `shape_bound_pairs`, the number of such pairs, instead of the bit).

# Misfit test: the fit's own inverse-variance-weighted
# R2 = 1 - chi2 / sum(ivar (y - <y>)^2), which unlike chi2 does not grow with the
# brightness of the sky.  In sky-arm fits the median fractional residual is above
# 0.5 for R2 < 0.9 and below about 0.15 for R2 > 0.9.  Science fits also fall below
# 0.9 because of the target's own light, so read this bit for the sky arms.
MISFIT_R2_MIN = 0.9

# Moon glare: a sky field a few degrees from a bright Moon can be flooded by
# smooth red light that is not sky.  The decomposition may fit it well, so R2 does
# not always flag it.  The test: the arm is within MOON_GLARE_SEP_MAX (deg) of a
# Moon above the horizon with illumination > MOON_GLARE_FLI_MIN, and it is redder
# than the other arm of the same exposure,
#   c = log10[(arm/other) in ARM_COLOUR_RED_BAND / (arm/other) in ARM_COLOUR_BLUE_BAND]
#     > MOON_GLARE_COLOUR_MIN.
# Arms within 6 deg of a bright Moon have c > 0.3; arms beyond 30 deg almost never do.
MOON_GLARE_SEP_MAX = 15.0
MOON_GLARE_FLI_MIN = 0.5
MOON_GLARE_COLOUR_MIN = 0.3
ARM_COLOUR_BLUE_BAND = (4000.0, 5000.0)
ARM_COLOUR_RED_BAND = (8000.0, 9000.0)

# Prediction bits for an unusable sky arm.  The subtraction puts the other arm in
# both input slots of the transfer.  ONE_ARM_FALLBACK (warning) is set for either
# arm.  ARM_MISFIT (error) is added when the near arm failed, because the far arm
# alone gives a much worse prediction than the near arm alone, and when the
# prediction used the misfit arm itself.

RELIABILITY_ERROR_MASK = 0x0000FFFF
# Either makes a sky arm unusable as an input to the transfer.
ARM_FAILURE_MASK = RELIABILITY_MISFIT | RELIABILITY_MOON_GLARE
RELIABILITY_WARNING_MASK = 0x7FFF0000

RELIABILITY_BITS = (
    (RELIABILITY_FIT_FAILED, "fit_failed"),
    (RELIABILITY_REVERSED, "reversed"),
    (RELIABILITY_DIFFUSE_COLLAPSED, "diffuse_collapsed"),
    (RELIABILITY_SCI_COLOUR_EXCESS, "sci_colour_excess"),
    (RELIABILITY_MISFIT, "misfit"),
    (RELIABILITY_ARM_MISFIT, "arm_misfit"),
    (RELIABILITY_MOON_GLARE, "moon_glare"),
    (RELIABILITY_REVERSAL_UNTESTABLE, "reversal_untestable"),
    (RELIABILITY_REVERSAL_RETRIED, "reversal_retried"),
    (RELIABILITY_REVERSAL_RECOVERED, "reversal_recovered"),
    (RELIABILITY_ZODI_ANCHOR_PINNED, "zodi_anchor_pinned"),
    (RELIABILITY_MOON_SHARE_PINNED, "moon_share_pinned"),
    (RELIABILITY_DIFFUSE_OH_CAP_BINDING, "diffuse_oh_cap_binding"),
    (RELIABILITY_DIFFUSE_RATIO_PINNED, "diffuse_ratio_pinned"),
    (RELIABILITY_SHAPE_BOUND_ACTIVE, "shape_bound_active"),
    (RELIABILITY_ONE_ARM_FALLBACK, "one_arm_fallback"),
    (RELIABILITY_GAIA_FALLBACK, "gaia_selection_fallback"),
    (RELIABILITY_PLASMA_BUBBLE, "plasma_bubble"),
    (RELIABILITY_CONTEXT_SUBSTITUTE, "context_substitute"),
)


def misfit(r2):
    """True when a solved fit's weighted R2 is below MISFIT_R2_MIN (NaN is not a misfit)."""
    return bool(np.isfinite(r2) and float(r2) < MISFIT_R2_MIN)


def fallback_bits(failed, near):
    """Prediction bits for the sky arms in ``failed`` (labels) when ``near`` is the near arm's label."""
    if not failed:
        return 0
    bits = RELIABILITY_ONE_ARM_FALLBACK
    if near in failed:
        bits |= RELIABILITY_ARM_MISFIT
    return bits


def has_error(bits):
    """True when any error bit is set (the coefficients are not what their names say)."""
    return bool(int(bits) > 0 and int(bits) & RELIABILITY_ERROR_MASK)


def has_warning(bits):
    """True when any warning bit is set (usable, but a constraint shaped the fit)."""
    return bool(int(bits) > 0 and int(bits) & RELIABILITY_WARNING_MASK)

# Matches lvmskyml.prediction.row_filters.split_zodi_reversal_diagnostics.
REVERSAL_MIN_COMPONENT_FRAC = 0.05
REVERSAL_MIN_SEPARATION = 0.0
REVERSAL_MIN_PIXELS = 200

# Row-local diffuse-collapse threshold: the block's share of the row's own fitted
# flux.  `lvmskyml.prediction.row_filters.diffuse_zeroed_mask` uses the corpus median
# instead, which a single row cannot know.  The population is bimodal (the QP either
# fits a diffuse continuum or switches the whole block off), so the exact threshold
# is not critical.
DIFFUSE_COLLAPSED_SHARE = 1.0e-6

DIFFUSE_COMPONENT_KEYS = ("ho2", "feo", "o2ac")


def loglog_slope(component, log_wave, min_pixels=REVERSAL_MIN_PIXELS):
    """Log-log slope ``b`` in ``log f = a + b log(lambda)`` for one row.

    Fitted over finite, strictly positive samples only: the QP leaves exact
    zeros where a family is switched off, and those carry no colour
    information.  Returns NaN below ``min_pixels`` usable samples or when the
    samples span no wavelength range.
    """
    flux = np.asarray(component, dtype=np.float64).ravel()
    x = np.asarray(log_wave, dtype=np.float64).ravel()
    if flux.size != x.size:
        raise ValueError(f"component {flux.size} and log_wave {x.size} must match")
    good = np.isfinite(flux) & (flux > 0.0)
    n = float(good.sum())
    if n < float(min_pixels):
        return float("nan")
    y = np.log(flux[good])
    xg = x[good]
    sx = float(xg.sum())
    sxx = float((xg * xg).sum())
    den = n * sxx - sx * sx
    if not (den > 0.0):
        return float("nan")
    sy = float(y.sum())
    sxy = float((xg * y).sum())
    return (n * sxy - sx * sy) / den


def _positive_total(component):
    a = np.asarray(component, dtype=np.float64)
    return float(np.nansum(np.where(a > 0.0, a, 0.0)))


def reversal_state(components, log_wave,
                   min_component_frac=REVERSAL_MIN_COMPONENT_FRAC,
                   min_separation=REVERSAL_MIN_SEPARATION,
                   min_pixels=REVERSAL_MIN_PIXELS):
    """Moon/zodi colour ordering for one fitted row.

    ``components`` is the result's component mapping; ``log_wave`` is
    ``np.log(wave)``, passed in because the caller fits many rows on one grid.

    Returns ``(is_reversed, testable, info)`` where ``info`` carries
    ``moon_slope``, ``zodi_slope``, ``separation`` (``zodi_slope -
    moon_slope``, negative when reversed) and ``moon_frac``.  A row that is
    not testable is never reported reversed.
    """
    info = {"moon_slope": float("nan"), "zodi_slope": float("nan"),
            "separation": float("nan"), "moon_frac": float("nan")}
    if not components or "moon" not in components or "zodi" not in components:
        return False, False, info
    moon = components["moon"]
    zodi = components["zodi"]
    moon_slope = loglog_slope(moon, log_wave, min_pixels=min_pixels)
    zodi_slope = loglog_slope(zodi, log_wave, min_pixels=min_pixels)
    m_tot = _positive_total(moon)
    z_tot = _positive_total(zodi)
    total = m_tot + z_tot
    moon_frac = (m_tot / total) if total > 0.0 else float("nan")
    separation = zodi_slope - moon_slope
    info.update(moon_slope=moon_slope, zodi_slope=zodi_slope,
                separation=separation, moon_frac=moon_frac)
    frac_lo = float(min_component_frac)
    testable = bool(
        np.isfinite(moon_slope) and np.isfinite(zodi_slope)
        and np.isfinite(moon_frac)
        and moon_frac >= frac_lo and moon_frac <= 1.0 - frac_lo
    )
    is_reversed = bool(testable and separation < float(min_separation))
    return is_reversed, testable, info


def diffuse_collapsed(components, bestfit,
                      share_threshold=DIFFUSE_COLLAPSED_SHARE):
    """True when the whole diffuse block is switched off, not merely faint.

    Judged on the block's share of the row's own fitted flux, so it needs no
    corpus context.  The summed ``diffuse`` plane is used when present, so the
    test does not depend on the species names.
    """
    if not components:
        return False
    if "diffuse" in components:
        block = _positive_total(components["diffuse"])
    else:
        keys = [k for k in DIFFUSE_COMPONENT_KEYS if k in components]
        if not keys:
            return False
        block = sum(_positive_total(components[k]) for k in keys)
    total = _positive_total(bestfit)
    if not (total > 0.0):
        return False
    return bool(block / total < float(share_threshold))


# Science-continuum colour test, as in
# lvmskyml.prediction.row_filters.sci_continuum_colour_excess: two line-free continuum
# windows, and dC = colour(sci) - mean(colour(near), colour(far)).  Throughput and
# exposure time cancel in the ratio, so only the spectral shape matters.
SCI_COLOUR_BLUE_BAND = (4150.0, 4400.0)
SCI_COLOUR_RED_BAND = (6050.0, 6250.0)
SCI_COLOUR_EXCESS_MAX = 0.05

# Relative distance from a bound that counts as being on it.  The constraints are
# linear in the band-integrated component fluxes, which this module integrates over
# the same good pixels as the solve, so the agreement is limited only by the
# feasibility tolerance of the QP; 1e-3 is ~100x that tolerance.
BINDING_RTOL = 1.0e-3


def _band_median(flux, wave, band):
    flux = np.asarray(flux, dtype=np.float64)
    wave = np.asarray(wave, dtype=np.float64)
    use = (wave >= float(band[0])) & (wave <= float(band[1])) & np.isfinite(flux)
    if not np.any(use):
        return float("nan")
    return float(np.median(flux[use]))


def _colour(flux, wave, blue_band=SCI_COLOUR_BLUE_BAND, red_band=SCI_COLOUR_RED_BAND):
    # A colour that cannot be measured returns NaN rather than raising: an
    # exception in this diagnostic would fail the whole row.  A length mismatch
    # means that the grid does not belong to this spectrum.
    if np.asarray(flux).shape != np.asarray(wave).shape:
        return float("nan")
    blue = _band_median(flux, wave, blue_band)
    red = _band_median(flux, wave, red_band)
    if not (np.isfinite(blue) and np.isfinite(red) and blue > 0.0 and red > 0.0):
        return float("nan")
    return float(np.log10(red / blue))


def arm_colour_excess(flux_arm, flux_other, wave):
    """``c``: how much redder one sky arm is than the other arm of the same exposure."""
    c_arm = _colour(flux_arm, wave, ARM_COLOUR_BLUE_BAND, ARM_COLOUR_RED_BAND)
    c_other = _colour(flux_other, wave, ARM_COLOUR_BLUE_BAND, ARM_COLOUR_RED_BAND)
    return float(c_arm - c_other) if np.isfinite(c_arm) and np.isfinite(c_other) else float("nan")


def moon_glare(colour_excess, moon_sep_deg, moon_alt_deg, moon_fli):
    """True for a sky arm near a bright Moon that is redder than the other arm (see MOON_GLARE_SEP_MAX)."""
    values = (colour_excess, moon_sep_deg, moon_alt_deg, moon_fli)
    if not all(np.isfinite(float(v)) for v in values):
        return False
    return bool(float(moon_alt_deg) > 0.0 and float(moon_fli) > MOON_GLARE_FLI_MIN
                and float(moon_sep_deg) < MOON_GLARE_SEP_MAX
                and float(colour_excess) > MOON_GLARE_COLOUR_MIN)


def sci_colour_excess(flux_sci, flux_near, flux_far, wave):
    """``dC``: how much redder the science fibre's continuum is than the sky's.

    A positive excess means the science fibre carries continuum the sky model
    cannot represent (a field star, nebular continuum).  The moon spline, the
    most flexible continuum in the basis, absorbs it, and the row's moon
    coefficients stop describing scattered moonlight.

    Returns NaN when any band median is non-positive or missing in the science
    spectrum or in both sky arms.  This needs all three arms of the same
    exposure, so it is a property of the row, not of the arm being fitted.
    """
    c_sci = _colour(flux_sci, wave)
    c_near = _colour(flux_near, wave)
    c_far = _colour(flux_far, wave)
    if not np.isfinite(c_sci):
        return float("nan")
    sky = [c for c in (c_near, c_far) if np.isfinite(c)]
    if not sky:
        return float("nan")
    return float(c_sci - float(np.mean(sky)))


def _integral(component, good):
    a = np.asarray(component, dtype=np.float64)
    if good is None:
        return float(np.nansum(a))
    return float(np.nansum(a[np.asarray(good, dtype=bool)]))


def _on_bound(value, bound, rtol=BINDING_RTOL):
    if not (np.isfinite(value) and np.isfinite(bound)) or bound == 0.0:
        return False
    return bool(abs(value / bound - 1.0) <= float(rtol))


def constraint_bits(components, prior, good=None, coef_blocks=None,
                    rtol=BINDING_RTOL):
    """Which identifiability constraints shaped this row's fit.

    Each constraint is a hard linear inequality on band-integrated component
    fluxes (the ``ratio_rows`` block in ``fit.py``), so the test is whether the
    fitted quantity sits on its bound.  The integrals are taken over ``good``,
    the pixels the solve used, because the constraint rows are built from
    ``a_mat.sum(axis=0)``, which excludes masked pixels.

    ``prior`` carries the scalars installed for this row (the
    geometry-predicted moon fraction and zodi total, the bracket widths, the
    diffuse/OH cap parameters).  ``coef_blocks`` maps 'moon'/'zodi' to that
    family's spline coefficients, for the adjacent-knot shape bound.

    Returns ``(bits, info)``; ``info`` carries the measured quantities,
    including ``shape_bound_pairs``, which is more informative than the
    ``shape_bound_active`` bit.
    """
    bits = 0
    info = {}
    components = components or {}
    prior = prior or {}
    u = _integral(components.get("moon", 0.0), good)
    v = _integral(components.get("zodi", 0.0), good)
    info["moon_int"] = u
    info["zodi_int"] = v
    # The two absolute tests below (zodi anchor, diffuse/OH cap) integrate over
    # `good`, as the solve does, although their right-hand sides are full-grid
    # quantities.  Both sides must change together: a full-grid integral in only
    # one of them makes these bits meaningless.  The ratio tests are not affected.

    # --- moon share against the geometry bracket -------------------------
    frac = prior.get("moon_fraction")
    kappa_f = float(prior.get("amp_prior_tol", 0.0) or 0.0)
    eps = float(prior.get("amp_prior_floor", 0.02) or 0.02)
    total = u + v
    share = (u / total) if total > 0.0 else float("nan")
    info["moon_share"] = share
    if (frac is not None and np.isfinite(frac) and kappa_f > 1.0
            and np.isfinite(share)):
        f = float(np.clip(frac, 0.0, 1.0))
        f_hi = min(max(kappa_f * f, eps), 1.0 - eps)
        f_lo = min(max(f / kappa_f, 0.0), f_hi)
        if _on_bound(share, f_hi, rtol) or _on_bound(share, f_lo, rtol):
            bits |= RELIABILITY_MOON_SHARE_PINNED

    # --- absolute zodi against the Leinert bracket ------------------------
    zodi_total = prior.get("zodi_total")
    kappa_z = float(prior.get("zodi_amp_bound", 0.0) or 0.0)
    if (zodi_total is not None and np.isfinite(zodi_total) and zodi_total > 0.0
            and kappa_z > 1.0 and np.isfinite(v)):
        if (_on_bound(v, kappa_z * float(zodi_total), rtol)
                or _on_bound(v, float(zodi_total) / kappa_z, rtol)):
            bits |= RELIABILITY_ZODI_ANCHOR_PINNED

    # --- moon-gated diffuse/OH block cap ----------------------------------
    species = [_integral(components.get(k, 0.0), good)
               for k in DIFFUSE_COMPONENT_KEYS]
    block = (_integral(components["diffuse"], good)
             if "diffuse" in components else float(np.sum(species)))
    info["diffuse_int"] = block
    oh_amp = prior.get("diffuse_oh_amp")
    centre = prior.get("diffuse_oh_centre_log10")
    width = float(prior.get("diffuse_oh_bound_dex", 0.0) or 0.0)
    gate = float(prior.get("diffuse_oh_gate_frac", 0.6) or 0.6)
    relax = float(prior.get("diffuse_oh_relax_dex", 0.0) or 0.0)
    if (oh_amp is not None and centre is not None and width > 0.0
            and frac is not None and np.isfinite(frac)):
        f = float(np.clip(frac, 0.0, 1.0))
        if f > gate:
            s = float(np.clip((f - gate) / max(1.0 - gate, 1e-6), 0.0, 1.0))
            cap = 10.0 ** (float(centre) + width + relax * (1.0 - s)) * float(oh_amp)
            info["diffuse_oh_cap"] = cap
            if np.isfinite(block) and cap > 0.0 and block >= cap * (1.0 - rtol):
                bits |= RELIABILITY_DIFFUSE_OH_CAP_BINDING

    # --- diffuse species ratio bracket ------------------------------------
    nominal = prior.get("diffuse_ratio_nominal")
    ratio_w = float(prior.get("diffuse_ratio_bound_dex", 0.0) or 0.0)
    if nominal is not None and ratio_w > 0.0:
        nom = np.asarray(nominal, dtype=np.float64).ravel()
        if nom.size == len(species) and np.all(nom > 0.0) and species[0] > 0.0:
            w = 10.0 ** ratio_w
            for k in range(1, nom.size):
                if not species[k] > 0.0:
                    continue
                measured = species[k] / species[0]
                nominal_ratio = float(nom[k] / nom[0])
                if (_on_bound(measured, nominal_ratio * w, rtol)
                        or _on_bound(measured, nominal_ratio / w, rtol)):
                    bits |= RELIABILITY_DIFFUSE_RATIO_PINNED
                    break

    # --- moon/zodi adjacent-knot shape bound ------------------------------
    pairs_on_bound = 0
    for family, key in (("moon", "moon_ratio_bound"), ("zodi", "zodi_ratio_bound")):
        beta = float(prior.get(key, 0.0) or 0.0)
        block_coef = (coef_blocks or {}).get(family)
        if block_coef is None or not (0.0 < beta < 1.0):
            continue
        c = np.asarray(block_coef, dtype=np.float64).ravel()
        for k in range(c.size - 1):
            # A zero coefficient forces its neighbour to zero through the same
            # bound: the family is switched off, not shaped.
            if not (c[k] > 0.0 and c[k + 1] > 0.0):
                continue
            ratio = c[k + 1] / c[k]
            if _on_bound(ratio, beta, rtol) or _on_bound(ratio, 1.0 / beta, rtol):
                pairs_on_bound += 1
    info["shape_bound_pairs"] = pairs_on_bound
    if pairs_on_bound:
        bits |= RELIABILITY_SHAPE_BOUND_ACTIVE
    return bits, info


def describe(bits):
    """Human-readable flag list, for logs and error messages."""
    bits = int(bits)
    if bits == 0:
        return "ok"
    names = [name for value, name in RELIABILITY_BITS if bits & value]
    unknown = bits & ~sum(value for value, _ in RELIABILITY_BITS)
    if unknown:
        names.append(f"unknown(0x{unknown:x})")
    return "|".join(names)


__all__ = [
    "RELIABILITY_FIT_FAILED", "RELIABILITY_REVERSED",
    "RELIABILITY_DIFFUSE_COLLAPSED", "RELIABILITY_SCI_COLOUR_EXCESS",
    "RELIABILITY_MISFIT", "MISFIT_R2_MIN", "misfit",
    "RELIABILITY_ARM_MISFIT", "RELIABILITY_ONE_ARM_FALLBACK", "fallback_bits",
    "RELIABILITY_GAIA_FALLBACK", "RELIABILITY_PLASMA_BUBBLE",
    "RELIABILITY_CONTEXT_SUBSTITUTE",
    "RELIABILITY_MOON_GLARE", "MOON_GLARE_SEP_MAX", "MOON_GLARE_FLI_MIN", "MOON_GLARE_COLOUR_MIN",
    "ARM_COLOUR_BLUE_BAND", "ARM_COLOUR_RED_BAND", "arm_colour_excess", "moon_glare", "ARM_FAILURE_MASK",
    "RELIABILITY_REVERSAL_UNTESTABLE", "RELIABILITY_REVERSAL_RETRIED",
    "RELIABILITY_REVERSAL_RECOVERED", "RELIABILITY_ZODI_ANCHOR_PINNED",
    "RELIABILITY_MOON_SHARE_PINNED", "RELIABILITY_DIFFUSE_OH_CAP_BINDING",
    "RELIABILITY_DIFFUSE_RATIO_PINNED", "RELIABILITY_SHAPE_BOUND_ACTIVE",
    "RELIABILITY_ERROR_MASK", "RELIABILITY_WARNING_MASK",
    "has_error", "has_warning", "constraint_bits", "sci_colour_excess",
    "SCI_COLOUR_BLUE_BAND", "SCI_COLOUR_RED_BAND", "SCI_COLOUR_EXCESS_MAX",
    "BINDING_RTOL",
    "RELIABILITY_BITS", "REVERSAL_MIN_COMPONENT_FRAC",
    "REVERSAL_MIN_SEPARATION", "REVERSAL_MIN_PIXELS",
    "DIFFUSE_COLLAPSED_SHARE", "DIFFUSE_COMPONENT_KEYS",
    "loglog_slope", "reversal_state", "diffuse_collapsed", "describe",
]
