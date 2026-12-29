"""Groups of the decomposition coefficients and their physical normalisation (van Rhijn factor, extinction)."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from lvmskyml.context.observing import VAN_RHIJN_FEATURES, _van_rhijn_factor

COEF_SCHEMA = [
    (re.compile(r'^OH_\d{3}$'),         'mesospheric', None,   'OH Meinel band group (wavelength from basis)'),
    (re.compile(r'^O2_b\d+$'),          'mesospheric', 8645.0, 'O2 (b1Sigma) atmospheric band'),
    (re.compile(r'^Moon_bs\d+$'),       'moon',        None,   'Moon scattered-light spline knot'),
    (re.compile(r'^Zodi_bs\d+$'),       'zodi',        None,   'Zodiacal-light color spline knot'),
    (re.compile(r'^HO2$'),              'continuum',   None,   'HO2 diffuse continuum'),
    (re.compile(r'^FeO$'),              'continuum',   None,   'FeO orange-arc diffuse continuum'),
    (re.compile(r'^O2Ac$'),             'continuum',   None,   'O2 Chamberlain diffuse continuum'),
    (re.compile(r'^ATOM_K$'),           'atomic',      7698.96, 'K I 7699'),
    (re.compile(r'^ATOM_N$'),           'ionospheric', 5199.0,  'N I 5199 [NI] 2D->4S F-region metastable'),
    (re.compile(r'^ATOM_Na$'),          'atomic',      5892.9,  'Na D'),
    (re.compile(r'^ATOM_Og$'),          'atomic',      5577.34, 'OI 5577 green line'),
    (re.compile(r'^ATOM_Or$'),          'ionospheric', 6300.3,  'OI 6300/6364 red doublet'),
    (re.compile(r'^ATOM_Orc_OI0777$'),  'ionospheric', 7774.2,  'OI 7774 F-region recombination'),
    (re.compile(r'^ATOM_Orc_OI0845$'),  'ionospheric', 8446.4,  'OI 8446 F-region recombination'),
]

# Canonical output order for group dicts.
_COEF_GROUP_ORDER = ('moon', 'zodi', 'continuum', 'mesospheric', 'ionospheric', 'atomic')


def _lookup_coef_schema(name):
    """Return (group, wavelength_a, description) for one coefficient, else None."""
    for pat, group, lam, desc in COEF_SCHEMA:
        if pat.match(str(name)):
            return group, lam, desc
    return None


def _build_group_indices(coef_names):
    """Route each coefficient name to exactly one group via COEF_SCHEMA.

    Raises RuntimeError on any unmatched name, so that a coefficient family of
    ``lvmskyml.decomposition.fit`` missing here is an error and not a silent 'other'.
    """
    groups = {g: [] for g in _COEF_GROUP_ORDER}
    unmatched = []
    for j, name in enumerate(coef_names):
        hit = _lookup_coef_schema(name)
        if hit is None:
            unmatched.append((j, str(name)))
        else:
            groups[hit[0]].append(j)
    if unmatched:
        raise RuntimeError(
            'Unrecognised coefficient names (no COEF_SCHEMA match): '
            f'{unmatched[:8]}{"..." if len(unmatched) > 8 else ""}. '
            'Extend COEF_SCHEMA and cross-check '
            'against SkyDecomp._build_static_basis() in '
            'lvmskyml/decomposition/fit.py.'
        )
    return {g: np.asarray(idx, dtype=int) for g, idx in groups.items() if idx}


# Self-test at import: verify the schema on a canonical name list.
_SCHEMA_TEST_NAMES = (
    [f'OH_{i:03d}' for i in (0, 42, 401)]
    + [f'Moon_bs{i:02d}' for i in (0, 15, 28)]
    + ['HO2', 'FeO', 'O2Ac']
    + ['ATOM_K', 'ATOM_N', 'ATOM_Na', 'ATOM_Og', 'ATOM_Or',
       'ATOM_Orc_OI0777', 'ATOM_Orc_OI0845']
    + ['O2_b01']
)
_SCHEMA_TEST_EXPECTED = {
    'moon': 3, 'continuum': 3,
    'mesospheric': 4,  # 3x OH_### + O2_b01
    'atomic': 3,       # K, Na, Og
    'ionospheric': 4,  # N, Or, Orc_OI0777, Orc_OI0845
}
_schema_test = _build_group_indices(_SCHEMA_TEST_NAMES)
_schema_test_sizes = {g: int(idx.size) for g, idx in _schema_test.items()}
if _schema_test_sizes != _SCHEMA_TEST_EXPECTED:
    raise RuntimeError(
        f'COEF_SCHEMA self-test failed: got {_schema_test_sizes}, '
        f'expected {_SCHEMA_TEST_EXPECTED}'
    )
try:
    _build_group_indices(['this_is_not_a_valid_coef'])
except RuntimeError:
    pass
else:
    raise RuntimeError('COEF_SCHEMA self-test: unknown name did not raise')

# ---------------------------------------------------------------------------
# Geometric normalisation of airglow coefficients  (physical units)
#
# Airglow amplitudes scale as
#       A_obs = A_intrinsic * V(z; h) * 10**(-0.4 * k(lambda) * (X - 1))
# where V is the van Rhijn slant-path enhancement through a thin emitting
# shell at height h, and the power of ten is the extinction suffered by that
# emission on the way down.  Dividing an observed amplitude by this factor
# recovers the intrinsic layer emissivity, which is the only quantity
# comparable between two different lines of sight.
#
# The normalisation acts on physical coefficients, before the sqrt transform
# and before any robust scaling.  Applied to scaled or sqrt-transformed values
# it is not equivalent: the scaler subtracts a median, so (sqrt(c) - m) / V is
# not sqrt(c / V) - m, and after the sqrt the divisor would be sqrt(V), not V.
# ---------------------------------------------------------------------------

# HO2 (H+O2+M chemiluminescence, ~87 km), FeO (Fe+O3 orange arc, ~85-90 km)
# and O2Ac (O+O+M -> O2 Chamberlain bands, ~90-95 km) are mesopause
# thin-shell emitters, not aerosol/Rayleigh continuum: their sky-to-sci
# transfer needs the same van Rhijn factor (87 km) as the OH bands.  They form
# a separate coefficient group because they are broadband, and their
# compression is sqrt-identity without PCA.
AIRGLOW_GROUPS = {'mesospheric', 'atomic', 'ionospheric', 'continuum'}

GROUP_HEIGHT_FEATURE = {
    'mesospheric': 'vanrhijn_87km',
    'atomic': 'vanrhijn_95km',
    'ionospheric': 'vanrhijn_285km',
    'continuum': 'vanrhijn_87km',
}

# Fallback when a per-coefficient wavelength cannot be determined; see resolve_coef_wavelengths_a().
GROUP_EFFECTIVE_WAVELENGTH_A = {
    'mesospheric': 8500.0,
    'continuum': 7500.0,   # HO2/FeO/O2Ac mid-band; basis route usually resolves per-coefficient
    'atomic': 5750.0,
    'ionospheric': 6300.0,
}

# Optional split of the 'ionospheric' group into one head per emission
# mechanism.  Each subgroup keeps every group-level setting of 'ionospheric'
# (285 km layer, airglow geometry, sqrt compressor, no PCA), so only the head
# structure changes.  Applied by split_ionospheric_group().
IONOSPHERIC_SPLIT = {
    'iono_red': ('ATOM_Or',),                              # [O I] 6300/6364, O2+ dissociative recombination
    'iono_n': ('ATOM_N',),                                 # [N I] 5199
    'iono_rec': ('ATOM_Orc_OI0777', 'ATOM_Orc_OI0845'),    # O I 7774/8446, radiative recombination
}
for _g in IONOSPHERIC_SPLIT:
    AIRGLOW_GROUPS.add(_g)
    GROUP_HEIGHT_FEATURE[_g] = GROUP_HEIGHT_FEATURE['ionospheric']
    GROUP_EFFECTIVE_WAVELENGTH_A[_g] = GROUP_EFFECTIVE_WAVELENGTH_A['ionospheric']

# Optional split of [O I] 5577 out of 'atomic'.
# 'oi_green' keeps every group-level setting of 'atomic' (95 km layer, sqrt, no PCA).
ATOMIC_SPLIT = {
    'atomic': ('ATOM_K', 'ATOM_Na'),                       # mesopause metals
    'oi_green': ('ATOM_Og',),                              # [O I] 5577, ~97 km
}
AIRGLOW_GROUPS.add('oi_green')
GROUP_HEIGHT_FEATURE['oi_green'] = GROUP_HEIGHT_FEATURE['atomic']
GROUP_EFFECTIVE_WAVELENGTH_A['oi_green'] = GROUP_EFFECTIVE_WAVELENGTH_A['atomic']


def _split_group(group_indices, coef_names, group, split):
    """Replace ``group`` by the ``split`` subgroups, in its place in the group order."""
    names = [str(n) for n in coef_names]
    parts = {g: np.asarray([names.index(n) for n in members], dtype=int) for g, members in split.items()}
    if sorted(int(j) for idx in parts.values() for j in idx) != sorted(int(j) for j in group_indices[group]):
        raise RuntimeError(f'the split does not partition the {group} group')
    out = {}
    for g, idx in group_indices.items():
        out.update(parts if g == group else {g: idx})
    return out


def split_ionospheric_group(group_indices, coef_names):
    """Replace 'ionospheric' by the IONOSPHERIC_SPLIT subgroups, in its place in the group order."""
    return _split_group(group_indices, coef_names, 'ionospheric', IONOSPHERIC_SPLIT)




def _group_height_feature_name(group_name):
    """van Rhijn context feature (hence effective layer height) for a group.

    mesospheric -> 87 km   (OH Meinel bands + O2 atmospheric band)
    continuum   -> 87 km   (HO2 / FeO / O2Ac mesopause chemiluminescence)
    atomic      -> 95 km   (K / Na mesopause metals, OI 5577)
    ionospheric -> 285 km  (OI 6300/6364 red, N I 5199, OI 7774/8446 F-region recomb)
    moon / other -> None (not thin-shell emission)
    """
    return GROUP_HEIGHT_FEATURE.get(group_name)


@lru_cache(maxsize=1)
def _load_lco_extinction_curve():
    lvmcore_dir = os.environ.get('LVMCORE_DIR')
    if not lvmcore_dir:
        raise EnvironmentError('LVMCORE_DIR is not set; cannot load lco_extinction.txt')
    curve_path = Path(lvmcore_dir) / 'etc' / 'lco_extinction.txt'
    curve = np.loadtxt(curve_path, dtype=np.float64)
    if curve.ndim != 2 or curve.shape[1] < 2:
        raise ValueError(f'Unexpected extinction-curve shape: {curve.shape}')
    wave_a = np.asarray(curve[:, 0], dtype=np.float64)
    ext_k = np.asarray(curve[:, 1], dtype=np.float64)
    order = np.argsort(wave_a)
    return wave_a[order], ext_k[order]


def _lco_extinction_k(wavelength_a):
    """Extinction coefficient (mag/airmass) at one or many wavelengths (Angstrom)."""
    lam = np.asarray(wavelength_a, dtype=np.float64)
    wave_a, ext_k = _load_lco_extinction_curve()
    k = np.interp(lam, wave_a, ext_k, left=float(ext_k[0]), right=float(ext_k[-1]))
    return float(k) if np.ndim(wavelength_a) == 0 else np.asarray(k, dtype=np.float64)


# --- per-coefficient effective wavelength -----------------------------------
#
# Extinction varies strongly across the LVM range (k ~ 0.11 at 5577 A vs
# ~0.02 in the z band) and one group can span much of it, so every coefficient
# has its own wavelength.
#
# The primary wavelength source is coef_wavelengths_from_basis (reads the
# basis directly).  The name-based fallback below consults COEF_SCHEMA only, so
# a new coefficient name cannot silently pick up a guessed wavelength.


def _wavelength_from_name(name):
    """Wavelength (Angstrom) from COEF_SCHEMA, else NaN."""
    hit = _lookup_coef_schema(name)
    if hit is None:
        return float('nan')
    _group, lam, _desc = hit
    return float(lam) if lam is not None and np.isfinite(lam) else float('nan')


def coef_wavelengths_from_basis(coef_names, wave, decomposer, verbose=True):
    """Per-coefficient wavelength centroid and B^2-weighted effective extinction.

    Read straight off ``decomposer``'s design matrix (build it with
    `make_corpus_basis_decomposer`): design row j is basis component j, so two
    scalars per coefficient follow directly:

      1. Intensity-weighted centroid (reporting / binning):
             lambda_eff(j) = sum(lambda |f_j|) / sum(|f_j|)

      2. B^2-weighted effective extinction under the LCO stellar curve:
             k_eff(j) = sum(|f_j|^2 k(lambda)) / sum(|f_j|^2)
         For a broadband basis component the least-squares decomposition
         amplitude picks up the B^2-weighted average of any wavelength-dependent
         factor multiplying the true emissivity, so <k>_{B^2} is the correct
         effective extinction, not k(centroid). For narrow-line components
         both weightings agree; it only matters for HO2 / FeO / O2Ac and any
         other broadband basis functions.

    The decomposer must be built with the corpus's per-pixel ``lsf_sigma``
    (the OH centroids are sensitive to the LSF width).  Components that
    reconstruct to zero leave NaN in both arrays and fall back to name parsing
    / group defaults downstream.  Returns ``(wavelengths_a, k_eff_a)``.
    """
    coef_names = [str(n) for n in coef_names]
    n_coef = len(coef_names)
    wave = np.asarray(wave, dtype=np.float64)
    k_wave = np.asarray(_lco_extinction_k(wave), dtype=np.float64)
    lam_eff = np.full(n_coef, np.nan, dtype=np.float64)
    k_eff = np.full(n_coef, np.nan, dtype=np.float64)
    _dn = [str(x) for x in decomposer.design_names]
    _dm = np.asarray(decomposer.design_matrix, dtype=np.float64)
    if _dm.shape[0] != len(_dn):
        raise ValueError(f'decomposer design has {_dm.shape[0]} rows for {len(_dn)} names')
    _by_name = {nm: i for i, nm in enumerate(_dn)}
    _absent = [nm for nm in coef_names if nm not in _by_name]
    if _absent:
        raise KeyError(
            f'{len(_absent)} coefficient(s) are absent from the decomposer design '
            f'({_absent[:6]}); the decomposer does not describe this corpus')
    for j, nm in enumerate(coef_names):
        _g = np.abs(_dm[_by_name[nm]])
        _t = float(np.nansum(_g))
        if not (np.isfinite(_t) and _t > 0.0):
            continue
        lam_eff[j] = float(np.nansum(wave * _g) / _t)
        _g2 = _g * _g
        _s2 = float(np.nansum(_g2))
        if np.isfinite(_s2) and _s2 > 0.0:
            k_eff[j] = float(np.nansum(_g2 * k_wave) / _s2)
    if verbose:
        print(f'Basis wavelengths derived for {int(np.isfinite(lam_eff).sum())}/{n_coef} '
              f'coefficients; basis B^2-weighted extinction k for '
              f'{int(np.isfinite(k_eff).sum())}/{n_coef}.')
    return lam_eff, k_eff


def resolve_coef_wavelengths_a(
    coef_names,
    group_indices=None,
    basis_wavelengths_a=None,
    verbose=True,
):
    """Per-coefficient effective wavelength (Angstrom) plus its provenance.

    Priority, per coefficient:
      1. basis centroid from coef_wavelengths_from_basis(), where finite: it
         carries the level populations, the LSF and the blending of
         overlapping bands.
      2. wavelength listed in COEF_SCHEMA.
      3. group default from GROUP_EFFECTIVE_WAVELENGTH_A.

    Returns (wavelengths_a, sources).  The printed table lists every airglow
    coefficient, because a wrong wavelength gives a wrong extinction correction.
    """
    coef_names = [str(n) for n in coef_names]
    n_coef = len(coef_names)
    lam = np.full(n_coef, np.nan, dtype=np.float64)
    source = ['unset'] * n_coef

    if basis_wavelengths_a is not None:
        basis = np.asarray(basis_wavelengths_a, dtype=np.float64)
        if basis.size != n_coef:
            raise ValueError(
                f'basis_wavelengths_a has {basis.size} entries, expected {n_coef}'
            )
        ok = np.isfinite(basis) & (basis > 0.0)
        lam[ok] = basis[ok]
        for j in np.flatnonzero(ok):
            source[j] = 'basis'

    for j in range(n_coef):
        if np.isfinite(lam[j]):
            continue
        cand = _wavelength_from_name(coef_names[j])
        if np.isfinite(cand):
            lam[j] = cand
            source[j] = 'name'

    group_of = {}
    if group_indices is not None:
        for g, idx in group_indices.items():
            for j in np.asarray(idx, dtype=int):
                group_of[int(j)] = g
        for g, idx in group_indices.items():
            default = GROUP_EFFECTIVE_WAVELENGTH_A.get(g)
            if default is None:
                continue
            for j in np.asarray(idx, dtype=int):
                if not np.isfinite(lam[int(j)]):
                    lam[int(j)] = float(default)
                    source[int(j)] = f'group:{g}'

    if verbose:
        airglow_idx = [j for j in range(n_coef)
                       if group_of.get(j) in AIRGLOW_GROUPS]
        print(f'Per-coefficient wavelengths resolved for {n_coef} coefficients '
              f'({len(airglow_idx)} in airglow groups, which are the ones that '
              f'receive a geometry correction).')
        if airglow_idx:
            print(f"  {'coefficient':<28s} {'group':<13s} {'lambda[A]':>10s} "
                  f"{'k[mag/X]':>9s}  source")
            for j in airglow_idx:
                kj = _lco_extinction_k(lam[j]) if np.isfinite(lam[j]) else np.nan
                print(f'  {coef_names[j]:<28s} {group_of.get(j, "-"):<13s} '
                      f'{lam[j]:>10.1f} {kj:>9.4f}  {source[j]}')
            from collections import Counter
            print('  wavelength provenance:',
                  dict(Counter(source[j] for j in airglow_idx)))

    return lam, source


def assert_context_is_physical(ctx, ctx_names, rtol=1e-4, atol=1e-4):
    """Raise if scaler-normalised context reaches the geometry code.

    Two independent checks:
      1. physical ranges (alt within +/-90 deg, airmass >= 1)
      2. any vanrhijn_* column must agree with recomputing van Rhijn from the
         'alt' column.  Those two are computed independently upstream, so
         disagreement means the context has been transformed on the way in.

    On RobustScaler output a scaled altitude of ~0.5 would become a zenith
    angle of ~89.5 deg, with a near-horizon van Rhijn factor of ~6.
    """
    ctx = np.asarray(ctx, dtype=np.float64)
    names = [str(n).strip().lower() for n in ctx_names]

    if ctx.ndim != 2:
        raise ValueError(f'context must be 2-D, got shape {ctx.shape}')
    if ctx.shape[1] != len(names):
        raise ValueError(
            f'context has {ctx.shape[1]} columns but {len(names)} names given'
        )
    for required in ('alt', 'airmass'):
        if required not in names:
            raise KeyError(
                f"geometry normalisation needs '{required}' among the context columns"
            )

    alt = ctx[:, names.index('alt')]
    airmass = ctx[:, names.index('airmass')]

    if np.nanmin(alt) < -90.0 or np.nanmax(alt) > 90.0:
        raise ValueError(
            f'alt outside [-90, 90] deg (min={np.nanmin(alt):.4g}, '
            f'max={np.nanmax(alt):.4g}); context looks scaled, not physical'
        )
    if np.nanmin(airmass) < 0.99:
        raise ValueError(
            f'airmass below 1 (min={np.nanmin(airmass):.4g}); '
            f'context looks scaled, not physical'
        )

    for feat, height_km in VAN_RHIJN_FEATURES.items():
        if feat not in names:
            continue
        stored = ctx[:, names.index(feat)]
        recomputed = np.asarray(_van_rhijn_factor(alt, float(height_km)), dtype=np.float64)
        if not np.allclose(stored, recomputed, rtol=rtol, atol=atol, equal_nan=True):
            worst = float(np.nanmax(np.abs(stored - recomputed)))
            raise ValueError(
                f"context column '{feat}' disagrees with van Rhijn recomputed "
                f"from 'alt' (max abs diff {worst:.4g}); context is not physical"
            )

    return True


def _airglow_ctx_columns(ctx_phys, ctx_names, check_physical=True):
    """Validate context and return (ctx, names, alt, airmass) in physical units."""
    ctx_phys = np.asarray(ctx_phys, dtype=np.float64)
    if ctx_phys.ndim == 1:
        ctx_phys = ctx_phys[None, :]
    names = [str(n).strip().lower() for n in ctx_names]
    if check_physical:
        assert_context_is_physical(ctx_phys, names)
    return (ctx_phys, names,
            ctx_phys[:, names.index('alt')],
            ctx_phys[:, names.index('airmass')])


def _coef_wavelengths_with_fallback(coef_wavelengths_a, group_indices, n_coef):
    """Per-coefficient wavelength array with group defaults filled in."""
    n_coef = int(n_coef)
    if coef_wavelengths_a is None:
        lam = np.full(n_coef, np.nan, dtype=np.float64)
    else:
        lam = np.asarray(coef_wavelengths_a, dtype=np.float64).astype(np.float64).copy()
        if lam.size != n_coef:
            raise ValueError(
                f'coef_wavelengths_a has {lam.size} entries, expected {n_coef}'
            )
    for group_name, idx in group_indices.items():
        fallback = GROUP_EFFECTIVE_WAVELENGTH_A.get(group_name)
        if fallback is None:
            continue
        idx = np.asarray(idx, dtype=int)
        if idx.size == 0:
            continue
        bad = ~(np.isfinite(lam[idx]) & (lam[idx] > 0.0))
        lam[idx[bad]] = float(fallback)
    return lam


def airglow_coef_extinction_k(coef_wavelengths_a, group_indices, n_coef,
                              coef_extinction_k=None):
    """Per-coefficient extinction coefficient (mag/airmass).

    If `coef_extinction_k` is supplied (e.g. from resolve_coef_extinction_k) it
    is used as given, with non-finite values set to 0.  Otherwise the generic LCO stellar curve is
    interpolated at each coefficient's effective wavelength.
    """
    n_coef = int(n_coef)
    if coef_extinction_k is not None:
        k = np.asarray(coef_extinction_k, dtype=np.float64)
        if k.size != n_coef:
            raise ValueError(
                f'coef_extinction_k has {k.size} entries, expected {n_coef}'
            )
        return np.where(np.isfinite(k), k, 0.0)

    lam = _coef_wavelengths_with_fallback(coef_wavelengths_a, group_indices, n_coef)
    k = np.zeros(n_coef, dtype=np.float64)
    ok = np.isfinite(lam) & (lam > 0.0)
    if ok.any():
        k[ok] = np.atleast_1d(_lco_extinction_k(lam[ok])).astype(np.float64)
    return k


def airglow_van_rhijn_matrix(ctx_phys, ctx_names, group_indices, n_coef,
                             check_physical=True):
    """V(z; h) per row and coefficient; exactly 1.0 for non-airglow coefficients."""
    ctx_phys, _names, alt, _airmass = _airglow_ctx_columns(
        ctx_phys, ctx_names, check_physical)
    n_coef = int(n_coef)
    van_rhijn = np.ones((ctx_phys.shape[0], n_coef), dtype=np.float64)

    for group_name, idx in group_indices.items():
        if group_name not in AIRGLOW_GROUPS:
            continue
        feature_name = _group_height_feature_name(group_name)
        if feature_name is None or feature_name not in VAN_RHIJN_FEATURES:
            continue
        idx = np.asarray(idx, dtype=int)
        if idx.size == 0:
            continue
        height_km = float(VAN_RHIJN_FEATURES[feature_name])
        van_rhijn[:, idx] = np.asarray(
            _van_rhijn_factor(alt, height_km), dtype=np.float64)[:, None]

    return van_rhijn


def airglow_extinction_matrix(ctx_phys, ctx_names, group_indices, n_coef,
                              coef_wavelengths_a=None, coef_extinction_k=None,
                              check_physical=True):
    """10**(-0.4 k (X - 1)) per row and coefficient; 1.0 for non-airglow.

    Normalised to X = 1 rather than X = 0, so what this removes is the
    extinction *relative to zenith*.  The recovered quantity is therefore a
    zenith-equivalent amplitude, not an absolute layer emissivity.  That is
    self-consistent and cancels in the sky-to-science transfer.
    """
    ctx_phys, _names, _alt, airmass = _airglow_ctx_columns(
        ctx_phys, ctx_names, check_physical)
    n_coef = int(n_coef)
    k_all = airglow_coef_extinction_k(
        coef_wavelengths_a, group_indices, n_coef, coef_extinction_k)

    extinction = np.ones((ctx_phys.shape[0], n_coef), dtype=np.float64)
    for group_name, idx in group_indices.items():
        if group_name not in AIRGLOW_GROUPS:
            continue
        idx = np.asarray(idx, dtype=int)
        if idx.size == 0:
            continue
        extinction[:, idx] = 10.0 ** (
            -0.4 * k_all[idx][None, :] * (airmass[:, None] - 1.0))

    return extinction


def airglow_geometry_scale(
    ctx_phys,
    ctx_names,
    group_indices,
    n_coef,
    coef_wavelengths_a=None,
    coef_extinction_k=None,
    check_physical=True,
):
    """Geometry factor V(z; h) * 10**(-0.4 k (X - 1)) per row and coefficient.

    Returns an (n_rows, n_coef) array that is exactly 1.0 for every
    non-airglow coefficient (moon, other), since scattered moonlight needs
    scattering geometry rather than van Rhijn. The continuum group (HO2,
    FeO, O2Ac) is mesopause chemiluminescence and is treated at 87 km, as OH.

    ctx_phys must be in physical units.  Divide physical coefficients by this
    to get zenith-equivalent amplitudes; multiply a prediction by it to get
    back to observed amplitudes at the target line of sight.

    Pass `coef_extinction_k` to use an empirically fitted effective extinction
    instead of the generic stellar curve.
    """
    van_rhijn = airglow_van_rhijn_matrix(
        ctx_phys, ctx_names, group_indices, n_coef, check_physical=check_physical)
    extinction = airglow_extinction_matrix(
        ctx_phys, ctx_names, group_indices, n_coef,
        coef_wavelengths_a=coef_wavelengths_a,
        coef_extinction_k=coef_extinction_k,
        check_physical=False)
    return np.clip(van_rhijn * extinction, 1e-6, None)


# ---------------------------------------------------------------------------
# Empirical effective airglow extinction
#
# The generic LCO curve is a *stellar* extinction curve.  Applying it to
# airglow over-corrects, because airglow is a quasi-uniform extended source:
# photons scattered out of the beam are largely replaced by photons scattered
# in from adjacent lines of sight, and scattering (Rayleigh + aerosol) is
# 70-100% of the total k everywhere airglow matters.  The effective airglow
# extinction is therefore well below the stellar value.
#
# Rather than model multiple scattering, fit the effective coefficient from
# the data.  The two sky pointings are simultaneous, so for coefficient j
#
#   ln(A_near/A_far) - ln(V_near/V_far) = -0.4 ln10 k_eff (X_near - X_far) + eps
#
# with eps the gravity-wave fluctuation between the two lines of sight (zero
# mean in log, uncorrelated with the airmass difference).  This is a Bouguer
# fit that uses airglow as its own source, and the recovered k_eff absorbs the
# multiple-scattering correction, the airglow-versus-stellar difference, the
# site aerosol level and any residual error in the assumed layer height.
#
# Two cautions:
#   * h and k are nearly degenerate over the observed zenith range, so the
#     layer height is held fixed here and only k_eff is fitted.  The product
#     V * 10^(-0.4 k (X-1)) is what the data constrain.
#   * a systematic horizontal gradient in layer brightness that correlates
#     with elevation at a fixed site would bias k_eff.  The returned table
#     includes split-half values so that can be checked.
# ---------------------------------------------------------------------------

def _airglow_height_per_coef(group_indices, n_coef):
    """Effective layer height per coefficient; NaN for non-airglow."""
    heights = np.full(int(n_coef), np.nan, dtype=np.float64)
    for group_name, idx in group_indices.items():
        if group_name not in AIRGLOW_GROUPS:
            continue
        feature_name = _group_height_feature_name(group_name)
        if feature_name is None or feature_name not in VAN_RHIJN_FEATURES:
            continue
        heights[np.asarray(idx, dtype=int)] = float(VAN_RHIJN_FEATURES[feature_name])
    return heights


def _masked_ols_rowconst(y, mask, x_row):
    """OLS of y_ij on [1, x_i] over masked entries, cluster-robust on rows.

    The airmass difference x is constant within a row, which collapses every
    sufficient statistic -- and the entire cluster-robust meat matrix -- to
    per-row counts and per-row sums:

        A_c' u_c = [sum_j u_ij, x_i sum_j u_ij] = g_i * [1, x_i]

    so no flattening and no per-cluster loop is needed.
    """
    y_masked = np.where(mask, y, 0.0)
    n_row = mask.sum(axis=1).astype(np.float64)
    s_row = y_masked.sum(axis=1)

    s1 = float(n_row.sum())
    sx = float((x_row * n_row).sum())
    sxx = float((x_row * x_row * n_row).sum())
    sy = float(s_row.sum())
    sxy = float((x_row * s_row).sum())

    xtx = np.array([[s1, sx], [sx, sxx]], dtype=np.float64)
    xtx_inv = np.linalg.pinv(xtx)
    beta = xtx_inv @ np.array([sy, sxy], dtype=np.float64)

    g = s_row - beta[0] * n_row - beta[1] * x_row * n_row
    g2 = g * g
    m01 = float((x_row * g2).sum())
    meat = np.array([[float(g2.sum()), m01],
                     [m01, float((x_row * x_row * g2).sum())]], dtype=np.float64)
    cov = xtx_inv @ meat @ xtx_inv
    return beta, cov, n_row


def fit_effective_extinction(
    coef_near,
    coef_far,
    ctx_near,
    ctx_far,
    ctx_names,
    group_indices,
    coef_wavelengths_a,
    n_wavelength_bins=8,
    wavelength_bin_edges=None,
    min_positive_fraction=0.80,
    clip_sigma=3.0,
    clip_iters=3,
    min_rows=100,
    min_pairs=500,
    clip_sample_rows=20000,
    seed=0,
    verbose=True,
    sky_rows_own_airmass=False,
):
    """Fit effective airglow extinction per wavelength bin from the sky pairs.

    ``sky_rows_own_airmass`` states the extinction convention of the sky medians
    (stack header ``SKYEXT``).  ``False``: both sky rows carry the DRP factor of the
    Science airmass, which cancels in the pair, so the slope is the airglow
    extinction itself.  ``True`` (``SKYEXT = 'OWN'``): each sky row carries
    ``10**(0.4 k X_own)`` with the stellar curve ``k``, so the slope is the
    airglow extinction minus ``k``; ``k_generic`` is added back.  In both cases
    ``k_eff`` in the table is the airglow extinction, and the bin tests act on it.

    Returns a DataFrame with one row per wavelength bin:
      lam_lo, lam_hi, lam_mid, n_coef, n_rows, n_pairs, retained_frac
      k_generic   -- generic LCO stellar curve at lam_mid, for comparison
      k_eff, k_eff_err  -- fitted effective extinction (cluster-robust error)
      intercept, intercept_err -- should be ~0; a significant value indicates a
                       relative throughput offset between the two sky channels
      k_eff_half1, k_eff_half2 -- split-half stability check
      ok          -- whether the bin is well enough constrained to be used

    van Rhijn is evaluated once per distinct layer height, and the design
    statistics and the cluster-robust covariance come from per-row sums (see
    _masked_ols_rowconst).  The robust scale used for sigma clipping is
    estimated on a row subsample.
    """
    rng = np.random.default_rng(seed)
    coef_near = np.asarray(coef_near, dtype=np.float64)
    coef_far = np.asarray(coef_far, dtype=np.float64)
    n_rows_all, n_coef = coef_near.shape

    ctx_near_arr, names, alt_near, airmass_near = _airglow_ctx_columns(
        ctx_near, ctx_names, check_physical=True)
    ctx_far_arr, _, alt_far, airmass_far = _airglow_ctx_columns(
        ctx_far, ctx_names, check_physical=False)
    delta_airmass = np.ascontiguousarray(airmass_near - airmass_far)

    height_per_coef = _airglow_height_per_coef(group_indices, n_coef)
    distinct_heights = np.unique(height_per_coef[np.isfinite(height_per_coef)])
    log_vr_ratio = {
        float(h): (np.log(_van_rhijn_factor(alt_near, float(h)))
                   - np.log(_van_rhijn_factor(alt_far, float(h))))
        for h in distinct_heights
    }

    lam = _coef_wavelengths_with_fallback(coef_wavelengths_a, group_indices, n_coef)
    airglow_cols = np.flatnonzero(np.isfinite(height_per_coef))
    if airglow_cols.size == 0:
        if verbose:
            print('fit_effective_extinction: no airglow coefficients; skipping.')
        return pd.DataFrame()

    if verbose:
        print(f'Effective-extinction fit: {airglow_cols.size} airglow coefficients, '
              f'{n_rows_all} rows, {len(distinct_heights)} distinct layer heights.')
        print(f'  airmass difference (near - far): '
              f'16-84% = {np.nanpercentile(delta_airmass, 16):+.3f}..'
              f'{np.nanpercentile(delta_airmass, 84):+.3f}, '
              f'|dX| median = {np.nanmedian(np.abs(delta_airmass)):.3f}')

    lam_ag = lam[airglow_cols]
    if wavelength_bin_edges is None:
        finite = np.isfinite(lam_ag)
        if finite.sum() < 2:
            return pd.DataFrame()
        wavelength_bin_edges = np.unique(np.nanpercentile(
            lam_ag[finite], np.linspace(0.0, 100.0, int(n_wavelength_bins) + 1)))
    wavelength_bin_edges = np.asarray(wavelength_bin_edges, dtype=np.float64)
    if wavelength_bin_edges.size < 2:
        return pd.DataFrame()

    half_assignment = rng.integers(0, 2, n_rows_all).astype(bool)
    slope_to_k = -1.0 / (0.4 * np.log(10.0))
    rows_out = []

    for b in range(wavelength_bin_edges.size - 1):
        lo, hi = wavelength_bin_edges[b], wavelength_bin_edges[b + 1]
        last = (b == wavelength_bin_edges.size - 2)
        in_bin = (lam_ag >= lo) & ((lam_ag <= hi) if last else (lam_ag < hi))
        cols = airglow_cols[in_bin]
        if cols.size == 0:
            continue

        near_block = coef_near[:, cols]
        far_block = coef_far[:, cols]

        # column-level selection only -- a per-row amplitude cut would be
        # selection on the outcome and biases the slope, because whichever arm
        # sits at lower airmass has the smaller van Rhijn factor and fails the
        # cut unless it carries a positive gravity-wave fluctuation
        positive = (near_block > 0.0) & (far_block > 0.0)
        keep_col = positive.mean(axis=0) >= float(min_positive_fraction)
        if not keep_col.any():
            continue
        cols = cols[keep_col]
        near_block = near_block[:, keep_col]
        far_block = far_block[:, keep_col]
        mask = positive[:, keep_col]

        # log amplitude ratio with van Rhijn removed, extinction left in.
        # van Rhijn is constant within a layer height, so it is subtracted as a
        # column vector per height rather than as a full matrix.
        with np.errstate(divide='ignore', invalid='ignore'):
            y_mat = np.log(np.where(mask, near_block, 1.0)) - np.log(
                np.where(mask, far_block, 1.0))
        for h in distinct_heights:
            sel = height_per_coef[cols] == h
            if sel.any():
                y_mat[:, sel] -= log_vr_ratio[float(h)][:, None]
        mask &= np.isfinite(y_mat)
        n_possible = int(mask.size)

        finite_x = np.isfinite(delta_airmass)
        if not finite_x.all():
            mask &= finite_x[:, None]

        for _ in range(int(clip_iters)):
            if mask.sum() < 10:
                break
            beta, _cov, _n_row = _masked_ols_rowconst(y_mat, mask, delta_airmass)
            resid = y_mat - (beta[0] + beta[1] * delta_airmass[:, None])
            if n_rows_all > int(clip_sample_rows):
                sample_rows = rng.choice(n_rows_all, int(clip_sample_rows), replace=False)
            else:
                sample_rows = np.arange(n_rows_all)
            vals = resid[sample_rows][mask[sample_rows]]
            if vals.size < 10:
                break
            med = float(np.median(vals))
            mad = 1.4826 * float(np.median(np.abs(vals - med)))
            if not np.isfinite(mad) or mad <= 0.0:
                break
            new_mask = mask & (np.abs(resid - med) < clip_sigma * mad)
            if new_mask.sum() == mask.sum():
                mask = new_mask
                break
            mask = new_mask

        n_pairs = int(mask.sum())
        lam_mid = float(np.nanmedian(lam[cols]))
        k_generic = float(_lco_extinction_k(lam_mid))
        if n_pairs < 10:
            continue

        beta, cov, n_row = _masked_ols_rowconst(y_mat, mask, delta_airmass)
        n_rows = int((n_row > 0).sum())
        retained = n_pairs / max(n_possible, 1)
        # Own-airmass sky rows: the pair slope is (airglow extinction - stellar k).
        k_convention = k_generic if sky_rows_own_airmass else 0.0
        k_eff = float(beta[1] * slope_to_k) + k_convention
        k_err = float(np.sqrt(max(cov[1, 1], 0.0)) * abs(slope_to_k))

        halves = []
        for which in (False, True):
            half_mask = mask & (half_assignment == which)[:, None]
            if half_mask.sum() >= 10:
                bh, _, _ = _masked_ols_rowconst(y_mat, half_mask, delta_airmass)
                halves.append(float(bh[1] * slope_to_k) + k_convention)
            else:
                halves.append(np.nan)

        rel_err = k_err / abs(k_eff) if k_eff != 0 else np.inf
        ok = bool(n_rows >= min_rows and n_pairs >= min_pairs
                  and np.isfinite(k_eff) and np.isfinite(k_err) and rel_err < 0.5)

        rows_out.append({
            'lam_lo': float(lo), 'lam_hi': float(hi), 'lam_mid': lam_mid,
            'n_coef': int(cols.size), 'n_rows': n_rows, 'n_pairs': n_pairs,
            'retained_frac': float(retained),
            'k_generic': k_generic, 'k_eff': k_eff, 'k_eff_err': k_err,
            'k_ratio': k_eff / k_generic if k_generic > 0 else np.nan,
            'intercept': float(beta[0]),
            'intercept_err': float(np.sqrt(max(cov[0, 0], 0.0))),
            'k_eff_half1': halves[0], 'k_eff_half2': halves[1],
            'ok': ok,
        })

    table = pd.DataFrame(rows_out)
    if verbose and not table.empty:
        print('  fitted effective extinction by wavelength bin:')
        cols_show = ['lam_mid', 'n_coef', 'n_rows', 'n_pairs', 'retained_frac',
                     'k_generic', 'k_eff', 'k_eff_err', 'k_ratio', 'intercept',
                     'k_eff_half1', 'k_eff_half2', 'ok']
        print(table[cols_show].to_string(
            index=False, float_format=lambda v: f'{v:.4g}'))
        low_ret = table[table['retained_frac'] < 0.5]
        if len(low_ret):
            print(f'  NOTE: {len(low_ret)} bin(s) retained under 50% of pairs. Heavy '
                  f'row-level loss reintroduces selection on the outcome and biases '
                  f'k_eff upward; consider raising min_positive_fraction so whole '
                  f'columns are dropped instead.')
        bad_int = table[np.abs(table['intercept'])
                        > 3.0 * table['intercept_err'].clip(lower=1e-12)]
        if len(bad_int):
            print(f'  NOTE: {len(bad_int)} bin(s) have an intercept >3 sigma from '
                  f'zero, which points to a relative throughput offset between '
                  f'the two sky channels rather than an extinction effect.')
    elif verbose:
        print('  effective-extinction fit produced no usable bins.')

    return table


def resolve_coef_extinction_k(
    coef_names,
    coef_wavelengths_a,
    group_indices,
    fit_table=None,
    clip_to_generic=True,
    verbose=True,
    coef_basis_k_generic=None,
    sky_rows_own_airmass=False,
):
    """Per-coefficient extinction, preferring the fitted k_eff over the generic curve.

    The returned value is the exponent of ``airglow_extinction_matrix``, applied to
    each telescope with its own airmass.  For medians in the DRP convention it is the
    airglow extinction ``k_eff``.  With ``sky_rows_own_airmass`` (stack header
    ``SKYEXT = 'OWN'``) every row already carries the stellar correction
    ``10**(0.4 k X_own)`` of its own line of sight, so what is left to remove is
    ``k_eff - k``: the generic curve is subtracted from the airglow coefficients at the
    end (a value in ``[-k_generic, 0]``; 0 where the generic curve stands in).  Using
    ``k_eff`` itself there would count the stellar correction twice.

    Well-constrained bins (`ok` in the fit table) are interpolated in
    wavelength; everything else falls back to the generic LCO curve.  With
    `clip_to_generic`, fitted values are restricted to [0, k_generic]: multiple
    scattering makes the effective airglow extinction smaller than the stellar
    one, so a fitted value above the stellar curve indicates noise or an
    unmodelled gradient.

    `coef_basis_k_generic`, when provided, is the per-coefficient B^2-weighted
    effective k from coef_wavelengths_from_basis(); where finite it overrides
    the point-sample `_lco_extinction_k(lambda_centroid)` as both the generic
    reference and the [0, k_generic] clip. For narrow-line coefficients this is
    a no-op (|f_j|^2 is peaked at the centroid); for broadband basis components
    (HO2, FeO, O2Ac) it correctly reflects the integrated behaviour of the LCO
    stellar curve across the basis function's support.
    """
    coef_names = [str(n) for n in coef_names]
    n_coef = len(coef_names)
    lam = _coef_wavelengths_with_fallback(coef_wavelengths_a, group_indices, n_coef)
    k_generic = airglow_coef_extinction_k(lam, group_indices, n_coef)
    if coef_basis_k_generic is not None:
        basis_k = np.asarray(coef_basis_k_generic, dtype=np.float64)
        if basis_k.size != n_coef:
            raise ValueError(
                f'coef_basis_k_generic has {basis_k.size} entries, expected {n_coef}'
            )
        replace = np.isfinite(basis_k) & (basis_k >= 0.0)
        if replace.any():
            k_generic = np.where(replace, basis_k, k_generic)
    k_out = k_generic.copy()
    source = ['generic'] * n_coef

    airglow_cols = np.concatenate(
        [np.asarray(idx, dtype=int) for g, idx in group_indices.items()
         if g in AIRGLOW_GROUPS and len(idx) > 0]
    ) if any(g in AIRGLOW_GROUPS and len(idx) > 0
             for g, idx in group_indices.items()) else np.zeros(0, dtype=int)

    usable = None
    if fit_table is not None and len(fit_table):
        usable = fit_table[fit_table['ok'].astype(bool)].sort_values('lam_mid')

    n_clipped = 0
    if usable is not None and len(usable) >= 1:
        lam_nodes = np.asarray(usable['lam_mid'], dtype=np.float64)
        k_nodes = np.asarray(usable['k_eff'], dtype=np.float64)
        for j in airglow_cols:
            if not np.isfinite(lam[j]):
                continue
            k_fit = float(np.interp(lam[j], lam_nodes, k_nodes,
                                    left=k_nodes[0], right=k_nodes[-1]))
            if clip_to_generic:
                k_clipped = float(np.clip(k_fit, 0.0, k_generic[j]))
                if k_clipped != k_fit:
                    n_clipped += 1
                k_fit = k_clipped
            k_out[j] = k_fit
            source[j] = 'fitted'

    k_airglow = k_out[airglow_cols].copy()  # airglow extinction, before the convention term
    if sky_rows_own_airmass:
        k_out[airglow_cols] -= k_generic[airglow_cols]

    if verbose:
        n_fit = sum(1 for s in source if s == 'fitted')
        print(f'Extinction resolved for {airglow_cols.size} airglow coefficients: '
              f'{n_fit} fitted, {airglow_cols.size - n_fit} generic.')
        if n_clipped:
            print(f'  {n_clipped} fitted value(s) clipped into [0, k_generic].')
        if airglow_cols.size:
            ratio = np.divide(k_airglow, k_generic[airglow_cols],
                              out=np.full(airglow_cols.size, np.nan),
                              where=k_generic[airglow_cols] > 0)
            with np.errstate(invalid='ignore'):
                print(f'  k_eff / k_generic: median {np.nanmedian(ratio):.3f}, '
                      f'range {np.nanmin(ratio):.3f}..{np.nanmax(ratio):.3f}')
            if sky_rows_own_airmass:
                print('  sky rows at own-airmass extinction (SKYEXT = OWN): the stored '
                      'exponent is k_eff - k_generic.')

    return k_out, source
