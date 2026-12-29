"""Row filters of the training corpus."""

from __future__ import annotations


import numpy as np
from astropy.io import fits

from lvmskyml.prediction.coef_groups import _build_group_indices

def _angular_separation_deg_vec(ra_deg, dec_deg, ra_c_deg, dec_c_deg):
    """Great-circle angular separation (degrees), vectorised over (ra, dec)."""
    ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
    ra_c = np.deg2rad(float(ra_c_deg))
    dec_c = np.deg2rad(float(dec_c_deg))
    cos_sep = (np.sin(dec) * np.sin(dec_c)
               + np.cos(dec) * np.cos(dec_c) * np.cos(ra - ra_c))
    return np.rad2deg(np.arccos(np.clip(cos_sep, -1.0, 1.0)))

# Science-field exclusions, consumed by `apply_triplet_filters`.
LMC_EXCLUSION = {'name': 'LMC', 'ra_deg': 81, 'dec_deg': -69.7, 'radius_deg': 8.0}
SMC_EXCLUSION = {'name': 'SMC', 'ra_deg': 14, 'dec_deg': -73, 'radius_deg': 4.0}

def _kappa_sigma_row_mask(x, kappa=5.0, n_iter=3):
    x = np.asarray(x, dtype=np.float64)
    keep = np.isfinite(x).all(axis=1)
    if not np.any(keep):
        return keep

    for _ in range(n_iter):
        mu = np.nanmean(x[keep], axis=0)
        sig = np.nanstd(x[keep], axis=0)
        sig = np.where(np.isfinite(sig) & (sig > 0), sig, 1.0)
        within = np.all(np.abs(x - mu) <= (kappa * sig), axis=1)
        within &= np.isfinite(x).all(axis=1)
        new_keep = keep & within
        if new_keep.sum() == keep.sum() or new_keep.sum() == 0:
            break
        keep = new_keep

    return keep






def _loglog_slopes(component, log_wave, min_pixels=200):
    """Row-wise log-log slope of ``component`` against wavelength.

    Fits ``log f = a + b log(lambda)`` per row over finite, strictly positive
    samples only (the QP leaves exact zeros wherever a family is switched off,
    and those carry no colour information).  Returns NaN for rows with fewer
    than ``min_pixels`` usable samples or a degenerate lever arm.
    """
    flux = np.asarray(component, dtype=np.float64)
    x = np.asarray(log_wave, dtype=np.float64)[None, :]
    good = np.isfinite(flux) & (flux > 0.0)
    y = np.log(np.where(good, flux, 1.0))
    n = good.sum(axis=1).astype(np.float64)
    sx = np.where(good, x, 0.0).sum(axis=1)
    sy = np.where(good, y, 0.0).sum(axis=1)
    sxx = np.where(good, x * x, 0.0).sum(axis=1)
    sxy = np.where(good, x * y, 0.0).sum(axis=1)
    den = n * sxx - sx * sx
    ok = (n >= float(min_pixels)) & (den > 0.0)
    slope = np.full(flux.shape[0], np.nan, dtype=np.float64)
    np.divide(n * sxy - sx * sy, den, out=slope, where=ok)
    slope[~ok] = np.nan
    return slope


def split_zodi_reversal_diagnostics(
    decomp_fits_paths,
    row_index,
    wave,
    chunk_rows=256,
    min_component_frac=0.05,
):
    """Per-arm moon/zodi colours and their separation for the given rows.

    A *reversal* is a row where the fitted moon continuum is redder than the
    fitted zodi continuum (``moon_slope > zodi_slope``), i.e. the two
    families have swapped roles.  Physics puts the moon near -3.7 (scattered
    sunlight, Rayleigh-dominated) and the zodi near -0.3 (Leinert reddening),
    so the ordering is unambiguous when both families carry flux.

    The moon coefficients of a reversed row describe zodiacal light and vice
    versa, so in training they would teach a moon-geometry mapping from
    zodi-shaped targets.

    Rows where one family is essentially switched off carry no ordering
    information.  They are not testable: the test only applies where the moon's
    share of the moon+zodi continuum lies inside
    ``[min_component_frac, 1 - min_component_frac]``.  Dark-time rows have a
    moon share of ~0.02 and are exempt.

    Reads the refined ``COMP_MOON`` / ``COMP_ZODI`` component spectra written
    by ``lvmskyml.decomposition.run``.

    Returns ``{arm: {'moon_slope', 'zodi_slope', 'moon_frac', 'separation',
    'testable'}}`` with one entry per requested row; ``separation`` is
    ``zodi_slope - moon_slope``, negative for a reversal.
    """
    idx = np.asarray(row_index, dtype=np.int64)
    log_wave = np.log(np.asarray(wave, dtype=np.float64))
    out = {}
    for arm, path in dict(decomp_fits_paths).items():
        moon_slope = np.full(idx.size, np.nan)
        zodi_slope = np.full(idx.size, np.nan)
        moon_frac = np.full(idx.size, np.nan)
        try:
            with fits.open(path, memmap=True) as hdul:
                if 'COMP_MOON' not in hdul or 'COMP_ZODI' not in hdul:
                    print(f"  reversal check: {arm} has no COMP_MOON/COMP_ZODI HDU; skipping arm.")
                    continue
                for start in range(0, idx.size, int(chunk_rows)):
                    sel = idx[start:start + int(chunk_rows)]
                    moon = np.asarray(hdul['COMP_MOON'].data[sel], dtype=np.float64)
                    zodi = np.asarray(hdul['COMP_ZODI'].data[sel], dtype=np.float64)
                    sl = slice(start, start + sel.size)
                    moon_slope[sl] = _loglog_slopes(moon, log_wave)
                    zodi_slope[sl] = _loglog_slopes(zodi, log_wave)
                    m_tot = np.nansum(np.where(moon > 0, moon, 0.0), axis=1)
                    z_tot = np.nansum(np.where(zodi > 0, zodi, 0.0), axis=1)
                    total = m_tot + z_tot
                    moon_frac[sl] = np.where(total > 0, m_tot / np.maximum(total, 1e-300), np.nan)
        except FileNotFoundError:
            print(f"  reversal check: {arm} decomposition not found at {path}; skipping arm.")
            continue
        frac_lo = float(min_component_frac)
        testable = (
            np.isfinite(moon_slope) & np.isfinite(zodi_slope) & np.isfinite(moon_frac)
            & (moon_frac >= frac_lo) & (moon_frac <= 1.0 - frac_lo)
        )
        out[arm] = {
            'moon_slope': moon_slope,
            'zodi_slope': zodi_slope,
            'moon_frac': moon_frac,
            'separation': zodi_slope - moon_slope,
            'testable': testable,
        }
    return out






SCI_COLOUR_BLUE_BAND = (4150.0, 4400.0)
SCI_COLOUR_RED_BAND = (6050.0, 6250.0)
SCI_COLOUR_EXCESS_MAX = 0.05


def sci_continuum_colour_excess(
    input_fits_path,
    row_index,
    blue_band=SCI_COLOUR_BLUE_BAND,
    red_band=SCI_COLOUR_RED_BAND,
):
    """Per-row red/blue continuum colour of the science fibre minus the sky arms'.

    ``dC = log10(R/B)_sci - mean(log10(R/B)_near, log10(R/B)_far)`` on median
    fluxes in two line-free continuum windows.  It is a pure colour ratio, so a
    throughput or exposure-time difference between the three telescopes cancels
    and only a difference in continuum shape survives.

    When the science fibre carries continuum the sky model cannot represent, the
    fit puts it into the Moon_bs spline, the only flexible continuum in the
    basis (the zodi total is pinned by the Leinert anchor and the three diffuse
    species have fixed shapes).  The row's moon coefficients then no longer
    describe scattered moonlight.  A redder science continuum inflates the
    fitted moon: dC correlates with the science-minus-near distortion of the
    moon spline colour (rho = 0.41; 0.03 for the far-minus-near control pair).

    The shape of the fitted moon spline is not a substitute for dC: a
    mid-optical bump is equally common in all three arms.

    Returns a dict with ``excess`` (dC), the three per-arm colours, and
    ``usable`` (False where any band median is non-positive or non-finite).
    """
    idx = np.asarray(row_index, dtype=np.int64)
    with fits.open(input_fits_path, memmap=True) as hdul:
        wave = np.asarray(hdul['WAVE'].data, dtype=np.float64)
        wave = wave if wave.ndim == 1 else wave[0]

        def _band(lo, hi):
            i0, i1 = np.searchsorted(wave, [float(lo), float(hi)])
            if int(i1) <= int(i0):
                raise ValueError(
                    f'Continuum band {lo}-{hi} A is empty on this wavelength grid')
            return slice(int(i0), int(i1))

        blue = _band(*blue_band)
        red = _band(*red_band)
        out = {}
        for arm, ext in (('sci', 'FLUX_SCI'),
                         ('near', 'FLUX_SKY_NEAR'),
                         ('far', 'FLUX_SKY_FAR')):
            section = hdul[ext].section
            b = np.nanmedian(section[:, blue], axis=1)[idx]
            r = np.nanmedian(section[:, red], axis=1)[idx]
            good = np.isfinite(b) & np.isfinite(r) & (b > 0) & (r > 0)
            colour = np.full(idx.size, np.nan, dtype=np.float64)
            np.divide(r, b, out=colour, where=good)
            with np.errstate(invalid='ignore', divide='ignore'):
                colour = np.where(good, np.log10(colour), np.nan)
            out[f'colour_{arm}'] = colour
    excess = out['colour_sci'] - 0.5 * (out['colour_near'] + out['colour_far'])
    out['excess'] = excess
    out['usable'] = np.isfinite(excess)
    return out


def sci_continuum_colour_keep_mask(
    input_fits_path,
    row_index,
    max_excess=SCI_COLOUR_EXCESS_MAX,
    blue_band=SCI_COLOUR_BLUE_BAND,
    red_band=SCI_COLOUR_RED_BAND,
    label='sample',
    verbose=True,
):
    """Keep-mask (True = usable) dropping rows whose science continuum colour
    disagrees with both sky arms by more than ``max_excess`` dex.

    Like a moon/zodi reversal, such a row is mislabelled, not hard: its moon
    coefficients partly describe something in the science field, so a prediction
    cannot be scored against them.  Use the gate for diagnostic samples as well
    as for the training corpus.

    The default threshold, 0.05 dex, lies just outside the spread between the
    two sky arms, whose signed far-minus-near difference has a 90th percentile
    of +0.037 dex.

    Rows whose colour cannot be measured (a non-positive band median) are kept,
    as untestable rows are in the reversal gate.
    """
    idx = np.asarray(row_index, dtype=np.int64)
    try:
        stats = sci_continuum_colour_excess(
            input_fits_path, idx, blue_band=blue_band, red_band=red_band)
    except Exception as exc:  # absent file, missing FLUX_* HDU, empty band, ...
        if verbose:
            print(f'  {label} science-continuum colour gate SKIPPED '
                  f'({type(exc).__name__}: {exc})')
        return np.ones(idx.size, dtype=bool)
    excess = stats['excess']
    usable = stats['usable']
    drop = usable & (excess > float(max_excess))
    keep = ~drop
    if verbose:
        _u = excess[usable]
        print(f'  {label} science-continuum colour gate '
              f'(dC > {float(max_excess):.3f} dex, red {red_band[0]:.0f}-'
              f'{red_band[1]:.0f} A over blue {blue_band[0]:.0f}-'
              f'{blue_band[1]:.0f} A): dropped {int(drop.sum())}/{idx.size} '
              f'row(s); dC median {np.median(_u):+.4f}, p90 '
              f'{np.percentile(_u, 90):+.4f} over {int(usable.sum())} '
              f'measurable, {int((~usable).sum())} unmeasurable kept')
    return keep


DIFFUSE_COMPONENT_NAMES = ('HO2', 'FeO', 'O2Ac')
DIFFUSE_ZEROED_FRAC = 1.0e-3


def diffuse_zeroed_mask(coef_by_arm, coef_names, frac=DIFFUSE_ZEROED_FRAC,
                        reference='sci'):
    """Per-arm mask of rows where the whole diffuse block collapsed to zero.

    A row is ``zeroed`` in an arm when all three of HO2, FeO and O2Ac fall
    below ``frac`` times their own corpus median (taken from ``reference``, so
    every arm is judged on the same scale).

    This is a decomposition artefact, not sky: the fit assigns no diffuse
    continuum at all and lets the Zodi_bs spline carry it, the limit of the
    zodi/diffuse degeneracy.  It happens mostly in dark time, where the two
    smooth continua are least separable.  The amplitudes are bimodal, with
    nothing between zero and the bulk, so the result is insensitive to ``frac``
    between 1e-4 and 0.05.

    Raises when the reference arm has no positive finite median.

    Returns ``{arm: bool array}``, True where that arm's diffuse block is
    zeroed.
    """
    names = [str(n) for n in coef_names]
    try:
        idx = [names.index(n) for n in DIFFUSE_COMPONENT_NAMES]
    except ValueError as exc:
        raise RuntimeError(
            f"diffuse components {DIFFUSE_COMPONENT_NAMES} not all present in "
            f"coef_names; cannot apply the diffuse-zeroed gate") from exc
    ref = np.asarray(coef_by_arm[reference], dtype=np.float64)[:, idx]
    # nanmedian: a single failed fit carries NaN coefficients and would make the
    # plain median NaN.
    med = np.nanmedian(ref, axis=0)
    unusable = ~(np.isfinite(med) & (med > 0.0))
    if np.any(unusable):
        raise RuntimeError(
            f"diffuse-zeroed gate: reference arm {reference!r} has no usable "
            f"median for "
            f"{[DIFFUSE_COMPONENT_NAMES[i] for i in np.flatnonzero(unusable)]} "
            f"(medians {np.asarray(med).tolist()}). Every row would be flagged "
            f"as collapsed, so this is raised rather than silently dropping the "
            f"whole sample -- the reference arm's diffuse block is all-zero or "
            f"all-NaN")
    out = {}
    for arm, coef in coef_by_arm.items():
        c = np.asarray(coef, dtype=np.float64)[:, idx]
        # A NaN coefficient compares False, so a failed fit is reported as not
        # zeroed; the finite-coefficient selection drops such rows.
        out[arm] = np.all(c < float(frac) * med[None, :], axis=1)
    return out


def diffuse_zeroed_keep_mask(coef_by_arm, coef_names, frac=DIFFUSE_ZEROED_FRAC,
                             arms=('near', 'far', 'sci'), label='sample',
                             verbose=True):
    """Keep-mask (True = usable) dropping rows whose diffuse block collapsed.

    Like a moon/zodi reversal, such a row is mislabelled, not hard: a relative
    error against a diffuse amplitude of zero measures nothing.

    By default a row is dropped when any arm is zeroed: a zeroed science arm is
    an unusable target, a zeroed sky arm a corrupted input.  Pass ``arms=('sci',)`` for targets only.
    """
    z = diffuse_zeroed_mask(coef_by_arm, coef_names, frac=frac)
    drop = np.zeros(len(next(iter(z.values()))), dtype=bool)
    for arm in arms:
        if arm in z:
            drop |= z[arm]
    keep = ~drop
    if verbose:
        per = '  '.join(f'{a}={int(z[a].sum())}' for a in z)
        print(f'  {label} diffuse-zeroed gate (all of '
              f'{"/".join(DIFFUSE_COMPONENT_NAMES)} below {frac:g} x their '
              f'corpus median): dropped {int(drop.sum())}/{keep.size} '
              f'row(s) [{per}]')
    return keep


def apply_triplet_filters(
    triplet_data,
    thin_every_n=1,
    chi2_qmax=90.0,
    chi2_min=0.0,
    chi2_max=10.0,
    hard_coef_bounds=None,
    # Both thresholds are wide on purpose: at kappa = 6 the gate removes rows whose
    # fits are as good as the rest, at oh_kappa = 4 high-airmass pointings.  The kappa gate
    # uses a non-robust mean/std; the bimodal moon knots (near zero with the Moon
    # down) inflate their own sigma, so it acts mainly on the atomic lines.
    kappa=8.0,
    kappa_iter=3,
    oh_kappa=6.0,
    oh_kappa_iter=3,
    exclude_field_regions=None,
    airmass_max=3.0,
    reversal_decomp_fits=None,
    reversal_wave=None,
    reversal_min_component_frac=0.05,
    reversal_min_separation=0.0,
    colour_excess_input_fits=None,
    colour_excess_max=SCI_COLOUR_EXCESS_MAX,
    diffuse_zeroed_frac=DIFFUSE_ZEROED_FRAC,
    diffuse_zeroed_arms=('near', 'far', 'sci'),
):
    if hard_coef_bounds is None:
        hard_coef_bounds = {'feo': (0.0, 1.0), 'atom_k': (0.0, 1.0)}

    coef_names_local = [str(n) for n in triplet_data['coef_names']]
    coef_name_l = [n.lower() for n in coef_names_local]

    coef_near = np.asarray(triplet_data['coef_near'], dtype=np.float32)
    coef_far = np.asarray(triplet_data['coef_far'], dtype=np.float32)
    coef_sci = np.asarray(triplet_data['coef_sci'], dtype=np.float32)
    ctx_near = np.asarray(triplet_data['ctx_near'], dtype=np.float32)
    ctx_far = np.asarray(triplet_data['ctx_far'], dtype=np.float32)
    ctx_sci = np.asarray(triplet_data['ctx_sci'], dtype=np.float32)

    n0 = coef_near.shape[0]
    keep = np.ones(n0, dtype=bool)

    # Exclude tiles whose science pointing falls within a specified angular
    # radius of a listed sky region.  Defaults to LMC_EXCLUSION and
    # SMC_EXCLUSION: both Clouds combine bright stellar populations, dense H II
    # regions and diffuse ionised gas at velocities close enough to airglow to
    # blend with the sky-component fit of coef_sci.  An empty list disables it.
    if exclude_field_regions is None:
        exclude_field_regions = [LMC_EXCLUSION, SMC_EXCLUSION]
    if exclude_field_regions:
        if 'sci_ra' not in triplet_data or 'sci_dec' not in triplet_data:
            print("Science-field exclusion requested but triplet has no "
                  "sci_ra/sci_dec; skipping.  Re-run build_triplet_coef_dataset "
                  "so it attaches the science pointing coordinates.")
        else:
            sci_ra = np.asarray(triplet_data['sci_ra'], dtype=np.float64)
            sci_dec = np.asarray(triplet_data['sci_dec'], dtype=np.float64)
            field_mask = np.ones(n0, dtype=bool)
            for region in exclude_field_regions:
                reg_name = str(region.get('name', 'unnamed'))
                ra_c = float(region['ra_deg'])
                dec_c = float(region['dec_deg'])
                r_deg = float(region['radius_deg'])
                sep = _angular_separation_deg_vec(sci_ra, sci_dec, ra_c, dec_c)
                inside = np.isfinite(sep) & (sep <= r_deg)
                print(
                    f"Science-field exclusion around {reg_name} "
                    f"(ra={ra_c:.3f} deg, dec={dec_c:.3f} deg, radius={r_deg:.1f} deg): "
                    f"excluded {int(inside.sum())}/{inside.size} "
                    f"({100.0 * inside.mean():.1f}%)"
                )
                field_mask &= ~inside
            keep &= field_mask
            print(
                f"Combined science-field exclusion: kept {int(field_mask.sum())}/"
                f"{len(field_mask)} ({100.0 * field_mask.mean():.1f}%)"
            )

    ctx_names_l = [str(n).strip().lower() for n in triplet_data['ctx_names']]
    alt_idx = ctx_names_l.index('alt') if 'alt' in ctx_names_l else None
    airmass_idx = ctx_names_l.index('airmass') if 'airmass' in ctx_names_l else None
    vr87_idx = ctx_names_l.index('vanrhijn_87km') if 'vanrhijn_87km' in ctx_names_l else None
    vr95_idx = ctx_names_l.index('vanrhijn_95km') if 'vanrhijn_95km' in ctx_names_l else None
    vr285_idx = ctx_names_l.index('vanrhijn_285km') if 'vanrhijn_285km' in ctx_names_l else None

    if alt_idx is None:
        print("Altitude sanity filter: context column 'alt' not found; skipping altitude >= 0 check.")

    physical_mask = np.ones(n0, dtype=bool)
    if alt_idx is not None:
        alt_ok = (
            np.isfinite(ctx_near[:, alt_idx]) & (ctx_near[:, alt_idx] >= 0.0)
            & np.isfinite(ctx_far[:, alt_idx]) & (ctx_far[:, alt_idx] >= 0.0)
            & np.isfinite(ctx_sci[:, alt_idx]) & (ctx_sci[:, alt_idx] >= 0.0)
        )
        physical_mask &= alt_ok
        print(
            f"Altitude sanity filter (alt >= 0 in near/far/sci): kept {alt_ok.sum()}/{alt_ok.size} "
            f"({100.0 * alt_ok.mean():.1f}%)"
        )

    # airmass = sec(z) diverges near the horizon; anything above ~3 is not
    # science-usable and dominates the loss through the (X-1) extinction term.
    if airmass_idx is not None and airmass_max is not None:
        am_max = float(airmass_max)
        am_ok = (
            np.isfinite(ctx_near[:, airmass_idx]) & (ctx_near[:, airmass_idx] <= am_max)
            & np.isfinite(ctx_far[:, airmass_idx]) & (ctx_far[:, airmass_idx] <= am_max)
            & np.isfinite(ctx_sci[:, airmass_idx]) & (ctx_sci[:, airmass_idx] <= am_max)
        )
        physical_mask &= am_ok
        print(
            f"Airmass sanity filter (airmass <= {am_max:g} in near/far/sci): "
            f"kept {am_ok.sum()}/{am_ok.size} ({100.0 * am_ok.mean():.1f}%)"
        )
    elif airmass_idx is None and airmass_max is not None:
        print("Airmass sanity filter: context column 'airmass' not found; skipping.")

    for label, idx in (('vanrhijn_87km', vr87_idx), ('vanrhijn_95km', vr95_idx), ('vanrhijn_285km', vr285_idx)):
        if idx is None:
            continue
        vr_ok = (
            np.isfinite(ctx_near[:, idx]) & (ctx_near[:, idx] >= 1.0)
            & np.isfinite(ctx_far[:, idx]) & (ctx_far[:, idx] >= 1.0)
            & np.isfinite(ctx_sci[:, idx]) & (ctx_sci[:, idx] >= 1.0)
        )
        physical_mask &= vr_ok
        print(
            f"{label} sanity filter (finite and >= 1): kept {vr_ok.sum()}/{vr_ok.size} "
            f"({100.0 * vr_ok.mean():.1f}%)"
        )

    keep &= physical_mask
    print(
        f"Combined physical context filter: kept {physical_mask.sum()}/{len(physical_mask)} "
        f"({100.0 * physical_mask.mean():.1f}%)"
    )

    if all(k in triplet_data for k in ('chi2_near', 'chi2_far', 'chi2_sci')):
        chi2_stack = np.column_stack(
            [
                np.asarray(triplet_data['chi2_near'], dtype=np.float64),
                np.asarray(triplet_data['chi2_far'], dtype=np.float64),
                np.asarray(triplet_data['chi2_sci'], dtype=np.float64),
            ]
        )
        # max, not nanmax: a NaN chi2 in any arm propagates and the row is
        # dropped by the isfinite test below.
        chi2_combined = np.max(chi2_stack, axis=1)
        chi2_finite = chi2_combined[np.isfinite(chi2_combined)]
        chi2_hi = np.nanpercentile(chi2_finite, chi2_qmax)
        chi2_upper = min(float(chi2_max), float(chi2_hi)) if chi2_max is not None else float(chi2_hi)
        chi2_mask = np.isfinite(chi2_combined) & (chi2_combined >= chi2_min) & (chi2_combined <= chi2_upper)
        keep &= chi2_mask
        print(
            f"Triplet chi2 filter: min={chi2_min:.3g}, qmax={chi2_qmax:.1f}%=>{chi2_hi:.3g}, "
            f"upper={chi2_upper:.3g} | keep={chi2_mask.sum()}/{len(chi2_mask)} ({100.0*chi2_mask.mean():.1f}%)"
        )
    else:
        print('Triplet chi2 columns not present; chi2 filtering skipped.')

    for cname, (lo, hi) in hard_coef_bounds.items():
        idxs = np.where(np.array(coef_name_l) == str(cname).lower())[0]
        if idxs.size == 0:
            print(f"Manual hard clip: coefficient {cname} not found; skipping.")
            continue

        j = int(idxs[0])
        within = (
            np.isfinite(coef_near[:, j]) & (coef_near[:, j] >= lo) & (coef_near[:, j] <= hi)
            & np.isfinite(coef_far[:, j]) & (coef_far[:, j] >= lo) & (coef_far[:, j] <= hi)
            & np.isfinite(coef_sci[:, j]) & (coef_sci[:, j] >= lo) & (coef_sci[:, j] <= hi)
        )
        keep &= within
        print(
            f"Manual hard clip {cname}: [{lo:.3g}, {hi:.3g}] | kept {within.sum()}/{within.size} ({100.0 * within.mean():.1f}%)"
        )

    # OH per-row-mean MAD filter.  Per-column filtering does not work for OH:
    # many OH columns have near-zero medians, so their column MAD is tiny and
    # legitimate rows look like outliers.  The filter acts on the per-row
    # mean(|OH|), taken as the max across the three arms so that one runaway
    # decomposition marks the row.  Runaway fits (mean |OH| ~ 1e6 to 1e15) lie
    # far above the threshold, and real airglow variability passes.
    if oh_kappa is not None and float(oh_kappa) > 0:
        oh_idx_local = np.array(
            [j for j, n in enumerate(coef_name_l) if n.startswith('oh_')],
            dtype=int)
        if oh_idx_local.size > 0:
            _oh_row_scalar = np.maximum.reduce([
                np.nanmean(np.abs(coef_near[:, oh_idx_local]), axis=1),
                np.nanmean(np.abs(coef_far[:, oh_idx_local]), axis=1),
                np.nanmean(np.abs(coef_sci[:, oh_idx_local]), axis=1),
            ]).astype(np.float64)
            _finite = np.isfinite(_oh_row_scalar)
            _med = float(np.nanmedian(_oh_row_scalar[_finite]))
            _mad = float(np.nanmedian(np.abs(_oh_row_scalar[_finite] - _med))) * 1.4826
            _mad = max(_mad, 1e-30)
            _threshold = _med + float(oh_kappa) * _mad
            oh_mask = _finite & (_oh_row_scalar <= _threshold)
            keep &= oh_mask
            print(
                f"OH per-row-mean MAD filter (kappa={oh_kappa:.1f}, "
                f"n_oh_coefs={oh_idx_local.size} per arm; "
                f"median={_med:.3g}, MAD={_mad:.3g}, threshold={_threshold:.3g}): "
                f"kept {int(oh_mask.sum())}/{len(oh_mask)} "
                f"({100.0 * oh_mask.mean():.1f}%)"
            )

    # Moon/zodi role-reversal filter: one reversed arm disqualifies the
    # observation, as in the chi2 filter.
    reversal_stats = None
    if reversal_decomp_fits:
        if reversal_wave is None:
            print("Moon/zodi reversal filter: reversal_wave not given; skipping. "
                  "Pass the native wavelength grid (e.g. from "
                  "cfg.data.input_fits_for_basis).")
        else:
            reversal_stats = split_zodi_reversal_diagnostics(
                reversal_decomp_fits,
                np.asarray(triplet_data['row_index'], dtype=np.int64),
                reversal_wave,
                min_component_frac=float(reversal_min_component_frac),
            )
            rev_any = np.zeros(n0, dtype=bool)
            testable_any = np.zeros(n0, dtype=bool)
            moon_absent_all = np.ones(n0, dtype=bool)
            for arm, st in reversal_stats.items():
                # Which side is missing, for the untestable rows: a moon-absent
                # row (dark time) has no moon to mislabel, whereas a zodi-absent
                # row hides an undetermined zodi colour.
                moon_absent_all &= (
                    np.isfinite(st['moon_frac'])
                    & (st['moon_frac'] < float(reversal_min_component_frac))
                )
                arm_rev = st['testable'] & (st['separation'] < float(reversal_min_separation))
                st['reversed'] = arm_rev
                rev_any |= arm_rev
                testable_any |= st['testable']
                n_test = int(st['testable'].sum())
                if n_test == 0:
                    print(f"  {arm:>4s}: no rows with both families present")
                    continue
                t = st['testable']
                print(
                    f"  {arm:>4s}: reversed {int(arm_rev.sum())}/{n_test} testable "
                    f"({100.0 * arm_rev.sum() / n_test:.2f}%), "
                    f"median moon slope {np.nanmedian(st['moon_slope'][t]):+.2f}, "
                    f"zodi {np.nanmedian(st['zodi_slope'][t]):+.2f}, "
                    f"margin p10 {np.nanpercentile(st['separation'][t], 10):+.2f}"
                )
            rev_mask = ~rev_any
            keep &= rev_mask
            print(
                f"Moon/zodi reversal filter (moon_slope > zodi_slope in ANY arm, "
                f"tested where {reversal_min_component_frac:.2f} <= moon share <= "
                f"{1.0 - reversal_min_component_frac:.2f}): "
                f"kept {int(rev_mask.sum())}/{len(rev_mask)} "
                f"({100.0 * rev_mask.mean():.1f}%); "
                f"{int(rev_any.sum())} rows reversed, "
                f"{int((~testable_any).sum())} rows had no arm with both families present"
                f" (of those, {int((~testable_any & moon_absent_all).sum())} moon-absent"
                f" in every arm and"
                f" {int((~testable_any & ~moon_absent_all).sum())} with a"
                f" negligible zodi somewhere)"
            )
    else:
        print("Moon/zodi reversal filter: reversal_decomp_fits not given; skipping.")

    # Outlier gate on the non-mesospheric coefficients of the three arms.  The
    # mesospheric block (OH + O2) is left out: it has its own robust filter above
    # (`oh_kappa`), and this gate uses a non-robust mean/std, which decomposition
    # failures at 1e13-1e15 would inflate until the gate is disarmed; its result
    # would then depend on the corpus and not on the row.  A per-column MAD
    # threshold ANDed over so many columns would be far too tight.
    _gate_group_map = _build_group_indices(coef_names_local)
    _gate_cols = np.sort(np.concatenate(
        [np.asarray(idx, dtype=int) for g, idx in _gate_group_map.items()
         if g != 'mesospheric']))
    coef_concat = np.hstack([coef_near[:, _gate_cols],
                             coef_far[:, _gate_cols],
                             coef_sci[:, _gate_cols]]).astype(np.float32)
    kappa_mask = _kappa_sigma_row_mask(coef_concat, kappa=float(kappa), n_iter=int(kappa_iter))
    keep &= kappa_mask
    print(
        f"Kappa-sigma filter (kappa={kappa:.1f}, {coef_concat.shape[1]} cols = "
        f"{len(_gate_cols)} non-mesospheric coefs x 3 arms; the OH block is "
        f"covered by the oh_kappa MAD gate above): "
        f"kept {kappa_mask.sum()}/{len(kappa_mask)} ({100.0 * kappa_mask.mean():.1f}%)"
    )

    # The next two gates, like the reversal filter, drop mislabelled rows; see
    # diffuse_zeroed_keep_mask and sci_continuum_colour_keep_mask.  Every gate in
    # this function is an independent per-row mask, so the returned sample does
    # not depend on their order; only the printed marginal cost does.
    #
    # chi2 does not replace the colour gate: it tells whether the model fitted
    # the data, while here a good fit describes the wrong target.
    if diffuse_zeroed_frac:
        _dz_keep = diffuse_zeroed_keep_mask(
            {'near': coef_near, 'far': coef_far, 'sci': coef_sci},
            coef_names_local, frac=float(diffuse_zeroed_frac),
            arms=tuple(diffuse_zeroed_arms), label='corpus', verbose=True)
        _dz_marginal = int((keep & ~_dz_keep).sum())
        keep &= _dz_keep
        print(f"Diffuse-zeroed filter: flagged {int((~_dz_keep).sum())}/"
              f"{len(_dz_keep)} rows ({100.0 * (~_dz_keep).mean():.2f}%), of "
              f"which {_dz_marginal} were not already removed by the filters "
              f"above (marginal cost); {int(keep.sum())} rows remain")
    else:
        print("Diffuse-zeroed filter: diffuse_zeroed_frac is 0/None; skipping.")

    if colour_excess_input_fits:
        colour_mask = sci_continuum_colour_keep_mask(
            colour_excess_input_fits,
            np.asarray(triplet_data['row_index'], dtype=np.int64),
            max_excess=float(colour_excess_max),
            label='corpus',
            verbose=True,
        )
        _colour_marginal = int((keep & ~colour_mask).sum())
        keep &= colour_mask
        print(f"Science-continuum colour filter: flagged "
              f"{int((~colour_mask).sum())}/{len(colour_mask)} rows "
              f"({100.0 * (~colour_mask).mean():.1f}%), of which "
              f"{_colour_marginal} were not already removed by the filters "
              f"above (marginal cost); {int(keep.sum())} rows remain")
    else:
        print("Science-continuum colour filter: colour_excess_input_fits not "
              "given; skipping.")

    # Thinning is applied last so the filter-fraction prints above reflect
    # counts against the full pre-thinning dataset.  It selects every N-th row
    # in the original row indexing; combined with the accumulated filter mask
    # via boolean AND, the result is the intersection.
    if int(thin_every_n) > 1:
        thin_mask = np.zeros(n0, dtype=bool)
        thin_mask[:: int(thin_every_n)] = True
        keep &= thin_mask
        print(f"Final thinning: every {int(thin_every_n)}-th of {n0} original rows; "
              f"combined with earlier filters, kept {int(keep.sum())} rows")
    else:
        print(f"Final thinning disabled: kept {int(keep.sum())}/{n0} rows after filters")

    if keep.sum() == 0:
        raise RuntimeError('Filtering removed all rows; relax thresholds.')

    out = {
        'coef_near': coef_near[keep],
        'coef_far': coef_far[keep],
        'coef_sci': coef_sci[keep],
        'ctx_near': ctx_near[keep],
        'ctx_far': ctx_far[keep],
        'ctx_sci': ctx_sci[keep],
        'coef_names': coef_names_local,
        'ctx_names': list(triplet_data['ctx_names']),
        'mask': keep,
        'row_index': np.asarray(triplet_data['row_index'])[keep],
    }
    if 'obstime_mjd' in triplet_data:
        out['obstime_mjd'] = np.asarray(triplet_data['obstime_mjd'], dtype=np.float64)[keep]
    for k in ('chi2_near', 'chi2_far', 'chi2_sci',
              'coef_err_near', 'coef_err_far', 'coef_err_sci',
              'sci_ra', 'sci_dec'):
        if k in triplet_data:
            out[k] = np.asarray(triplet_data[k])[keep]
    if 'sci_radec_source' in triplet_data:
        out['sci_radec_source'] = triplet_data['sci_radec_source']
    if reversal_stats:
        # Per-arm fitted colours, so the split can be audited without
        # re-reading the decomposition.  ``reversal`` is subset to the
        # surviving rows to line up with coef_*/ctx_*; ``reversal_all`` keeps
        # full-length arrays over the original rows, including the rows that
        # the filter removed.  ``mask`` selects survivors.
        out['reversal'] = {
            arm: {k: np.asarray(v)[keep] for k, v in st.items()}
            for arm, st in reversal_stats.items()
        }
        out['reversal_all'] = {
            arm: {k: np.asarray(v) for k, v in st.items()}
            for arm, st in reversal_stats.items()
        }

    print(
        f"Filtered triplet shapes: near={out['coef_near'].shape}, far={out['coef_far'].shape}, "
        f"sci={out['coef_sci'].shape}"
    )

    return out
