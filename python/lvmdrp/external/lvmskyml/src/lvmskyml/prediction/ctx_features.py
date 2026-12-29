"""Context features added to the rows: ecliptic, zodiacal and Moon priors, ionosphere, thermosphere, sky lines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.coordinates import (
    BarycentricMeanEcliptic,
    GeocentricMeanEcliptic,
    SkyCoord,
    get_sun,
)
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
import astropy.units as u

from lvmskyml.context.solar_activity import _solar_activity_lookup

MOON_MODEL_FEATURE_NAMES = ['moon_model_log_ratio']

# Per-arm features from the physics-only model of ``moon_model_cache``.
#
#   zodi_po_log10  log10 of the physics-only zodi integral, the quantity the
#                  decomposition's absolute Leinert bracket is stated against.
#                  Where the bracket binds, the fitted zodi is a fixed multiple
#                  of it.
#   moon_frac_po   the physics-only moon fraction int(moon)/int(moon+zodi), the
#                  quantity the moon-share bracket is stated in; also the gate
#                  of the zodi ceiling rule (`trainer.apply_zodi_ceiling_rule`).
#
# A row the physics-only model could not evaluate gets 0.0 in both, never NaN.
# `moon_frac_po == 0.0` is the invalid flag: a real fraction is never exactly
# zero (it bottoms out around 3e-5 with the moon well below the horizon).  Test
# it and not the log, for which 0.0 is a possible value.
ZODI_CEILING_FEATURE_NAMES = ['zodi_po_log10', 'moon_frac_po']


def _augment_triplet_with_moon_model(triplet, corpus_prefix, force=False,
                                     verbose=True, build_if_missing=True,
                                     n_workers=None, add_zodi_ceiling=True):
    """Append the physical model's moon transfer ratio, gated to moon-up rows.

    One feature, identical in all three ctx vectors:

        moon_model_log_ratio = log10(moon_model_sci / moon_model_near),
                               and exactly 0.0 wherever the moon is down.

    With ``add_zodi_ceiling``, ZODI_CEILING_FEATURE_NAMES are appended per arm.

    Reads the cache from ``lvmskyml.prediction.moon_model_cache`` and builds it
    if this corpus does not have one yet (``build_if_missing``).  It can also be
    built ahead of time with
    ``python -m lvmskyml.prediction.moon_model_cache <prefix> --n-workers 8``.

    The feature is the ratio and not the per-arm amplitude because
    ``log10(moon_total)`` spans several decades with a large step at the
    horizon, and below the horizon the model predicts nothing physical.  A
    robust scaler would compress the useful moon-up range against it; the ratio
    spans only ~0.2 dex.

    The value is the same in ctx_near / ctx_far / ctx_sci because a transfer
    ratio is a property of the exposure, not of an arm; it carries no
    arm-identifying information.

    Rows the model could not evaluate (e.g. a pointing below the horizon) get
    0.0, the same as moon-down, never NaN, which would propagate through the
    encoder.
    """
    from lvmskyml.prediction import moon_model_cache as _mmc

    names = [str(n) for n in triplet['ctx_names']]
    feat = MOON_MODEL_FEATURE_NAMES[0]
    _added = [feat] + (list(ZODI_CEILING_FEATURE_NAMES)
                       if add_zodi_ceiling else [])
    if feat in names and not force:
        return triplet
    if any(f in names for f in _added):
        keep = [i for i, n in enumerate(names) if n not in _added]
        for key in ('ctx_near', 'ctx_far', 'ctx_sci'):
            triplet[key] = np.asarray(triplet[key])[:, keep]
        names = [names[i] for i in keep]
    # An absent cache is built; a cache that exists but fails validation raises.
    # See moon_model_cache.load_or_build.
    cache = (_mmc.load_or_build(corpus_prefix, n_workers=n_workers,
                                verbose=verbose)
             if build_if_missing else _mmc.load(corpus_prefix))
    # Carried to the trained artifact so the inference path computes
    # zodi_po / moon_frac_po under the same Leinert correction the targets were
    # anchored with (load() has already refused a mismatched cache).
    triplet['zodi_correction'] = (str(cache['zodi_correction'])
                                  if 'zodi_correction' in cache else 'none')
    row_index = np.asarray(triplet['row_index'], dtype=np.int64)
    n_cache = int(cache['n_rows'])
    if row_index.size and (row_index.min() < 0 or row_index.max() >= n_cache):
        raise RuntimeError(
            f"triplet row_index spans [{row_index.min()}, {row_index.max()}] "
            f"but the moon-model cache at {_mmc.cache_path(corpus_prefix)} has "
            f"{n_cache} rows; the cache belongs to a different file")
    # Verify that the cache describes this file and not merely one with enough
    # rows: the row_index of a subsample also fits inside the cache of the full
    # corpus, where it means other exposures.
    if 'sci_ra' in cache and 'sci_ra' in triplet:
        want_ra = np.asarray(triplet['sci_ra'], dtype=np.float64)
        want_dec = np.asarray(triplet['sci_dec'], dtype=np.float64)
        have_ra = np.asarray(cache['sci_ra'], dtype=np.float64)[row_index]
        have_dec = np.asarray(cache['sci_dec'], dtype=np.float64)[row_index]
        bad = ~(np.isclose(want_ra, have_ra, rtol=0.0, atol=1e-6)
                & np.isclose(want_dec, have_dec, rtol=0.0, atol=1e-6))
        if np.any(bad):
            raise RuntimeError(
                f"the moon-model cache at {_mmc.cache_path(corpus_prefix)} does "
                f"not describe this triplet: {int(bad.sum())}/{bad.size} rows "
                f"have a different science pointing (first at row_index "
                f"{int(row_index[np.flatnonzero(bad)[0]])}: cache "
                f"({have_ra[np.flatnonzero(bad)[0]]:.5f}, "
                f"{have_dec[np.flatnonzero(bad)[0]]:.5f}) vs triplet "
                f"({want_ra[np.flatnonzero(bad)[0]]:.5f}, "
                f"{want_dec[np.flatnonzero(bad)[0]]:.5f})). Point it at the "
                f"prefix this triplet was built from.")
    ratio = _mmc.transfer_ratio(cache)[row_index]
    moon_up = np.asarray(cache['sci_moon_alt_deg'],
                         dtype=np.float64)[row_index] > 0.0
    col = np.where(moon_up & np.isfinite(ratio), ratio, 0.0).astype(np.float32)
    n_gated = int((~(moon_up & np.isfinite(ratio))).sum())
    _extra = {}
    if add_zodi_ceiling:
        _arm_of = {'ctx_near': 'near', 'ctx_far': 'far', 'ctx_sci': 'sci'}
        for _key, _arm in _arm_of.items():
            _zp = np.asarray(cache[f'{_arm}_zodi_total_po'],
                             dtype=np.float64)[row_index]
            _fp = np.asarray(cache[f'{_arm}_moon_frac_po'],
                             dtype=np.float64)[row_index]
            _good = np.isfinite(_zp) & (_zp > 0.0) & np.isfinite(_fp) & (_fp > 0.0)
            _extra[_key] = np.column_stack([
                np.where(_good, np.log10(np.where(_zp > 0.0, _zp, 1.0)), 0.0),
                np.where(_good, _fp, 0.0)]).astype(np.float32)
    for key in ('ctx_near', 'ctx_far', 'ctx_sci'):
        _cols = [np.asarray(triplet[key], dtype=np.float32), col[:, None]]
        if key in _extra:
            _cols.append(_extra[key])
        triplet[key] = np.hstack(_cols)
    triplet['ctx_names'] = names + [feat] + (
        list(ZODI_CEILING_FEATURE_NAMES) if add_zodi_ceiling else [])
    if verbose:
        _live = col[col != 0.0]
        print(f"  moon-model augment: added {feat} (n_ctx now "
              f"{len(triplet['ctx_names'])}); {n_gated}/{col.size} rows gated "
              f"to 0 (moon down or unmodellable); active rows p1/p50/p99 = "
              + (" / ".join(f"{np.percentile(_live, q):+.4f}" for q in (1, 50, 99))
                 if _live.size else "n/a"))
        if add_zodi_ceiling:
            _fsci = _extra['ctx_sci'][:, 1]
            print(f"    + {', '.join(ZODI_CEILING_FEATURE_NAMES)} per arm; "
                  f"{int((_fsci <= 0.0).sum())}/{_fsci.size} rows have no "
                  f"physics-only prediction (flagged by moon_frac_po == 0); "
                  f"moon_frac_po(sci) > 0.5 on "
                  f"{100.0 * float(np.mean(_fsci > 0.5)):.1f}% of rows")
    return triplet


ECLIPTIC_FEATURE_NAMES = ['ecl_beta_deg', 'ecl_lon_sin', 'ecl_lon_cos']
# Alternative names of ecliptic features, stripped before the features are added.
_LEGACY_ECLIPTIC_NAMES = [
    'sci_ecl_lat_sin', 'sci_ecl_lat_cos',
    'sci_ecl_lon_sin', 'sci_ecl_lon_cos',
    'ecl_lat_sin', 'ecl_lat_cos',
]


def _ecliptic_features(ra_deg, dec_deg):
    _coords = SkyCoord(ra=np.asarray(ra_deg) * u.deg,
                       dec=np.asarray(dec_deg) * u.deg, frame='icrs')
    _ecl = _coords.transform_to(BarycentricMeanEcliptic())
    _lat_deg = np.asarray(_ecl.lat.degree, dtype=np.float32)
    _lon_rad = np.asarray(_ecl.lon.radian, dtype=np.float64)
    return np.stack([_lat_deg,
                     np.sin(_lon_rad).astype(np.float32),
                     np.cos(_lon_rad).astype(np.float32)],
                    axis=1).astype(np.float32)


def _fill_arm_radec_from_meta_fits(triplet, meta_fits_path=None):
    """Attach near/far RA/Dec to triplet by reading a meta FITS directly.

    ``meta_fits_path`` is the ``_meta_only`` file or the median stack itself.
    """
    _row_idx = np.asarray(triplet['row_index'], dtype=int)
    _candidates = []
    if meta_fits_path is not None:
        _candidates.append(str(meta_fits_path))
    else:
        raise ValueError('meta_fits_path is needed to read the pointings of the sky telescopes')
    _meta = None
    _used_path = None
    for _p in _candidates:
        if not Path(_p).exists():
            continue
        try:
            with fits.open(_p) as _hdul:
                _meta = Table(_hdul['META'].data)
            _used_path = _p
            break
        except (KeyError, OSError) as _exc:
            print(f'  meta FITS candidate {_p} unusable: '
                  f'{type(_exc).__name__}: {_exc}')
    if _meta is None:
        print('  WARNING: no meta FITS available for per-arm RA/Dec fill; '
              'ecliptic will fall back to sci pointing for near/far arms')
        return
    _meta_up = {c.upper(): c for c in _meta.colnames}
    for _pref, _rakey, _deckey in (
        ('near', 'SKY_NEAR_RA', 'SKY_NEAR_DEC'),
        ('far', 'SKY_FAR_RA', 'SKY_FAR_DEC'),
    ):
        if f'{_pref}_ra' in triplet and f'{_pref}_dec' in triplet:
            continue
        if _rakey in _meta_up and _deckey in _meta_up:
            triplet[f'{_pref}_ra'] = np.asarray(
                _meta[_meta_up[_rakey]], dtype=np.float64)[_row_idx]
            triplet[f'{_pref}_dec'] = np.asarray(
                _meta[_meta_up[_deckey]], dtype=np.float64)[_row_idx]
    print(f'  filled per-arm RA/Dec from meta FITS ({_used_path})')


def _augment_triplet_with_ecliptic(triplet, force=True, meta_fits_path=None):
    """Append per-arm ecliptic features to ctx_near/ctx_far/ctx_sci in place.

    ``force=True`` (default): strip pre-existing ecliptic features and
    recompute from RA/Dec so re-running never leaves stale values in place.
    ``meta_fits_path``: optional override for the meta FITS used when the
    triplet is missing near/far RA/Dec (see ``_fill_arm_radec_from_meta_fits``).
    """
    _names = list(triplet.get('ctx_names', []))
    _to_strip = set(_LEGACY_ECLIPTIC_NAMES)
    if force:
        _to_strip.update(ECLIPTIC_FEATURE_NAMES)
    _strip_idx = [i for i, _n in enumerate(_names) if _n in _to_strip]
    if _strip_idx:
        _keep = [i for i in range(len(_names)) if i not in _strip_idx]
        for _arm in ('ctx_near', 'ctx_far', 'ctx_sci'):
            triplet[_arm] = np.asarray(triplet[_arm],
                                       dtype=np.float32)[:, _keep]
        _names = [_names[i] for i in _keep]
        triplet['ctx_names'] = _names
        print(f'  stripped {len(_strip_idx)} pre-existing ecliptic feature(s) '
              'so per-arm augment recomputes cleanly')
    if 'sci_ra' not in triplet or 'sci_dec' not in triplet:
        raise RuntimeError('triplet missing sci_ra/sci_dec; cannot compute '
                           'ecliptic features')
    if ('near_ra' not in triplet or 'far_ra' not in triplet
            or 'near_dec' not in triplet or 'far_dec' not in triplet):
        try:
            _fill_arm_radec_from_meta_fits(triplet, meta_fits_path=meta_fits_path)
        except Exception as _e:
            print(f'  meta FITS fallback failed: {type(_e).__name__}: {_e}')
    _sci_feats = _ecliptic_features(triplet['sci_ra'], triplet['sci_dec'])
    for _arm_prefix, _ctx_key in (('near', 'ctx_near'), ('far', 'ctx_far'),
                                  ('sci', 'ctx_sci')):
        if _arm_prefix == 'sci':
            _feats = _sci_feats
        elif f'{_arm_prefix}_ra' in triplet and f'{_arm_prefix}_dec' in triplet:
            _feats = _ecliptic_features(triplet[f'{_arm_prefix}_ra'],
                                        triplet[f'{_arm_prefix}_dec'])
        else:
            print(f'  WARNING: {_arm_prefix}_ra/{_arm_prefix}_dec unavailable; '
                  f'falling back to sci ecliptic for ctx_{_arm_prefix}')
            _feats = _sci_feats
        _prev = np.asarray(triplet[_ctx_key], dtype=np.float32)
        triplet[_ctx_key] = np.concatenate([_prev, _feats],
                                           axis=1).astype(np.float32)
    triplet['ctx_names'] = _names + ECLIPTIC_FEATURE_NAMES


# Physics priors: Leinert zodi V-band surface brightness and moon-derived features.

PHYSICS_PRIOR_FEATURE_NAMES = [
    'zodi_log10_v',
    'moon_fli',           # (1 - cos(phase))/2, 0=new .. 1=full
    'moon_up_smooth',     # sigmoid(moon_alt/5), smooth horizon step
    'moon_airmass_up',    # moon LOS airmass, zeroed below horizon
    'moon_signal_proxy',  # rough moon flux at pointing (Krisciunas-Schaefer-like)
    # Non-linear interactions of the moon and ecliptic features.
    'moon_fli_x_phase_cos',   # moon_fli * moon_phase_cos = (cos - cos^2)/2
    'moon_sig_x_lon_cos',     # moon-scatter x zodi anisotropy (cos)
    'moon_sig_x_lon_sin',     # moon-scatter x zodi anisotropy (sin)
]

# ---------------------------------------------------------------------------
# Leinert 1998 A&AS 127, 1, Table 17.  V-band zodi surface brightness in
# S10_sun/deg^2 units at 500 nm.  Grid: |helio-ecl-lon| (deg) x |ecl-lat| (deg).
# NaN corners = sun-avoidance zone, filled with the ecliptic-pole floor by
# _augment_triplet_with_physics_priors.  Values are 15-20% accurate for physics-prior purposes.
# ---------------------------------------------------------------------------
_LEINERT_LON = np.array([
      0,   5,  10,  15,  20,  25,  30,  35,  40,  45,
     50,  55,  60,  65,  70,  75,  80,  85,  90,  95,
    100, 105, 110, 115, 120, 125, 130, 135, 140, 145,
    150, 155, 160, 165, 170, 175, 180,
], dtype=np.float64)
_LEINERT_BETA = np.array([
      0,   5,  10,  15,  20,  25,  30,  45,  60,  75,  90,
], dtype=np.float64)
_LEINERT_BRIGHTNESS = np.array([
    # cols: |beta| =  0,    5,   10,   15,   20,   25,   30,   45,   60,   75,   90
    [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,  610,  260,  130,   85],  # lon=  0
    [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, 1400,   580,  245,  128,   84],   # lon=  5
    [np.nan, np.nan, np.nan, np.nan, np.nan, 1600, 1350,   560,  240,  126,   84],     # lon= 10
    [np.nan, np.nan, np.nan, np.nan, 2200, 1550, 1300,   550,  240,  125,   83],       # lon= 15
    [np.nan, np.nan, np.nan, 2600, 2100, 1500, 1300,   540,  240,  125,   83],         # lon= 20
    [np.nan, np.nan, 2900, 2400, 2000, 1450, 1250,   535,  235,  122,   82],           # lon= 25
    [np.nan, 3200, 2600, 2200, 1900, 1400, 1200,   520,  225,  122,   82],             # lon= 30
    [ 2600, 2500, 2300, 2000, 1700, 1300, 1100,   490,  215,  120,   82],              # lon= 35
    [ 2000, 1900, 1800, 1600, 1400, 1200, 1000,   475,  210,  120,   82],              # lon= 40
    [ 1800, 1700, 1550, 1370, 1180, 1050,  900,   460,  210,  118,   81],              # lon= 45
    [ 1400, 1400, 1300, 1200, 1050,  950,  830,   440,  200,  115,   81],              # lon= 50
    [ 1100, 1100, 1050, 1000,  900,  830,  760,   420,  200,  115,   81],              # lon= 55
    [  850,  830,  790,  740,  680,  620,  580,   380,  195,  112,   80],              # lon= 60
    [  700,  690,  670,  640,  600,  560,  520,   360,  190,  111,   80],              # lon= 65
    [  600,  590,  570,  550,  530,  490,  460,   340,  185,  110,   80],              # lon= 70
    [  500,  495,  475,  445,  410,  385,  360,   300,  180,  108,   80],              # lon= 75
    [  440,  435,  420,  400,  380,  360,  340,   280,  178,  107,   80],              # lon= 80
    [  390,  385,  370,  355,  340,  325,  310,   260,  175,  106,   80],              # lon= 85
    [  340,  335,  325,  315,  300,  285,  275,   240,  170,  105,   80],              # lon= 90
    [  290,  287,  280,  270,  260,  252,  245,   225,  165,  103,   80],              # lon= 95
    [  260,  258,  253,  247,  238,  228,  225,   210,  160,  101,   80],              # lon=100
    [  245,  240,  237,  232,  225,  220,  215,   200,  155,   99,   80],              # lon=105
    [  225,  223,  221,  218,  213,  207,  205,   192,  150,   97,   80],              # lon=110
    [  215,  213,  211,  208,  205,  200,  195,   185,  148,   96,   80],              # lon=115
    [  200,  200,  198,  194,  190,  185,  180,   175,  145,   95,   80],              # lon=120
    [  195,  195,  193,  190,  185,  181,  178,   172,  143,   95,   80],              # lon=125
    [  190,  190,  188,  185,  180,  177,  175,   170,  140,   94,   80],              # lon=130
    [  185,  185,  183,  180,  175,  172,  170,   165,  138,   93,   80],              # lon=135
    [  186,  186,  184,  181,  176,  173,  170,   165,  138,   93,   80],              # lon=140
    [  188,  188,  186,  183,  178,  176,  173,   168,  138,   93,   80],              # lon=145
    [  195,  195,  192,  188,  185,  182,  180,   175,  138,   93,   80],              # lon=150
    [  200,  200,  197,  192,  188,  186,  184,   178,  140,   93,   80],              # lon=155
    [  210,  210,  205,  200,  194,  190,  188,   180,  142,   94,   80],              # lon=160
    [  225,  225,  220,  213,  205,  200,  195,   185,  145,   95,   80],              # lon=165
    [  240,  240,  233,  225,  213,  207,  200,   187,  147,   95,   80],              # lon=170
    [  250,  250,  245,  235,  222,  212,  205,   188,  148,   95,   80],              # lon=175
    [  260,  260,  253,  242,  228,  216,  208,   190,  148,   95,   80],              # lon=180 (gegenschein)
], dtype=np.float64)


def _leinert_zodi_log10_v(helio_lon_deg, beta_deg):
    """Bilinear interpolant of Leinert Table 17; returns log10(S10)."""
    _lon = np.abs(((np.asarray(helio_lon_deg, dtype=np.float64) + 180.0) % 360.0)
                   - 180.0)
    _beta = np.abs(np.asarray(beta_deg, dtype=np.float64))
    _log_tab = np.log10(_LEINERT_BRIGHTNESS)
    _lo_i = np.clip(np.searchsorted(_LEINERT_LON, _lon, side='right') - 1,
                     0, len(_LEINERT_LON) - 2)
    _lo_j = np.clip(np.searchsorted(_LEINERT_BETA, _beta, side='right') - 1,
                     0, len(_LEINERT_BETA) - 2)
    _fl = ((_lon - _LEINERT_LON[_lo_i])
           / (_LEINERT_LON[_lo_i + 1] - _LEINERT_LON[_lo_i]))
    _fb = ((_beta - _LEINERT_BETA[_lo_j])
           / (_LEINERT_BETA[_lo_j + 1] - _LEINERT_BETA[_lo_j]))
    _v00 = _log_tab[_lo_i, _lo_j]
    _v01 = _log_tab[_lo_i, _lo_j + 1]
    _v10 = _log_tab[_lo_i + 1, _lo_j]
    _v11 = _log_tab[_lo_i + 1, _lo_j + 1]
    return ((1 - _fl) * ((1 - _fb) * _v00 + _fb * _v01)
            + _fl * ((1 - _fb) * _v10 + _fb * _v11))


def _sun_ecliptic_longitude_deg(obstime_mjd):
    _t = Time(np.asarray(obstime_mjd, dtype=np.float64),
              format='mjd', scale='utc')
    # Geocentric: the zodi geometry is the Sun as seen from the Earth; in
    # BarycentricMeanEcliptic the Sun sits almost at the origin and its longitude
    # is meaningless.  GeocentricMeanEcliptic has the same J2000 mean-ecliptic
    # orientation as the pointings' BarycentricMeanEcliptic coordinates
    # (identical for directions at infinity), so the difference is consistent.
    _sun = get_sun(_t).transform_to(GeocentricMeanEcliptic())
    return np.asarray(_sun.lon.degree, dtype=np.float64)


# Per-arm ionospheric context (lvmskyml.context.ionosphere).  Every value is vertical (vertical TEC at the arm's 285 km
# pierce point, its rate and local gradient, IGRF frame of the pierce point): the van Rhijn factor stays applied only
# once, in airglow_geometry_scale.  ``iono_sun_alt_conjugate`` is per exposure and repeated in all three arms.
IONOSPHERE_FEATURE_NAMES = (
    'iono_log10_vtec', 'iono_vtec_rms', 'iono_dlog10vtec_dt', 'iono_dlog10vtec_dlat', 'iono_dlog10vtec_dlon',
    'iono_dip_lat', 'iono_dx_mag_mer', 'iono_dx_mag_zon', 'iono_sun_alt_conjugate',
)
_IONOSPHERE_SOURCE = {
    'iono_log10_vtec': 'vtec', 'iono_vtec_rms': 'vtec_rms', 'iono_dlog10vtec_dt': 'dlog10vtec_dt',
    'iono_dlog10vtec_dlat': 'dlog10vtec_dlat', 'iono_dlog10vtec_dlon': 'dlog10vtec_dlon', 'iono_dip_lat': 'dip_lat',
    'iono_dx_mag_mer': 'ipp_dx_mag_mer', 'iono_dx_mag_zon': 'ipp_dx_mag_zon',
}


def _augment_triplet_with_ionosphere(triplet, force=True):
    """Append IONOSPHERE_FEATURE_NAMES to every arm's ctx, from each arm's own alt/az and obstime_mjd.

    Rows found in a bundled per-corpus table (``lvmskyml.context.ionosphere.CONTEXT_TABLE_DIR``, matched by obstime and
    by every arm's alt/az) are read from it; only the remaining rows touch the IONEX cache, downloading missing days.
    Records the per-row IONEX source of the Science arm in ``triplet['ionex_source']``.
    """
    from lvmskyml.context import ionosphere

    names = list(triplet['ctx_names'])
    present = [i for i, n in enumerate(names) if n in IONOSPHERE_FEATURE_NAMES]
    if present:
        if not force:
            return triplet
        keep = [i for i in range(len(names)) if i not in present]
        for arm in ('ctx_near', 'ctx_far', 'ctx_sci'):
            triplet[arm] = np.asarray(triplet[arm], dtype=np.float32)[:, keep]
        names = [names[i] for i in keep]
    idx = {n: i for i, n in enumerate(names)}
    missing = [n for n in ('alt', 'az_sin', 'az_cos') if n not in idx]
    if missing or 'obstime_mjd' not in triplet:
        raise RuntimeError(f'ionosphere augment needs ctx {missing} and obstime_mjd')
    mjd = np.asarray(triplet['obstime_mjd'], dtype=np.float64)
    roles = ionosphere.ROLES
    ctx = {r: np.asarray(triplet[f'ctx_{r}'], dtype=np.float64) for r in roles}
    alt = {r: ctx[r][:, idx['alt']] for r in roles}
    az = {r: np.degrees(np.arctan2(ctx[r][:, idx['az_sin']], ctx[r][:, idx['az_cos']])) % 360.0 for r in roles}
    n = mjd.size
    raw = {r: {f: np.full(n, np.nan) for f in set(_IONOSPHERE_SOURCE.values())} for r in roles}
    conj, source = np.full(n, np.nan), np.empty(n, dtype='<U8')

    found, rows = ionosphere.context_from_tables(mjd, alt, az, expnum=triplet.get('expnum'))
    if found.any():
        tab = ionosphere._bundled_tables()
        for r in roles:
            for f in raw[r]:
                raw[r][f][found] = tab[f'{r}_{f}'][rows]
        conj[found], source[found] = tab['sun_alt_conjugate'][rows], tab['sci_ionex_source'][rows]
    miss = ~found
    if miss.any():
        m = int(miss.sum())
        feats, src = ionosphere.telescope_features(np.tile(mjd[miss], len(roles)),
                                                   np.concatenate([alt[r][miss] for r in roles]),
                                                   np.concatenate([az[r][miss] for r in roles]))
        for k, r in enumerate(roles):
            for f in raw[r]:
                raw[r][f][miss] = feats[f][k * m:(k + 1) * m]
        conj[miss], source[miss] = ionosphere.sun_alt_conjugate(mjd[miss]), src[:m]
    print(f'ionosphere augment: {int(found.sum())} rows from bundled tables, {int(miss.sum())} computed from IONEX')
    for r in roles:
        raw[r]['vtec'] = np.log10(np.clip(raw[r]['vtec'], 0.1, None))
        cols = [raw[r][_IONOSPHERE_SOURCE[f]] for f in IONOSPHERE_FEATURE_NAMES[:-1]] + [conj]
        triplet[f'ctx_{r}'] = np.hstack([np.asarray(triplet[f'ctx_{r}'], dtype=np.float32),
                                         np.column_stack(cols).astype(np.float32)])
    triplet['ctx_names'] = names + list(IONOSPHERE_FEATURE_NAMES)
    triplet['ionex_source'] = source
    return triplet


THERMOSPHERE_FEATURE_NAMES = ('iono_hmf2', 'iono_log10_o2_hmf2', 'iono_tn_hmf2', 'iono_log10_model6300', 'iono_h6300',
                              'iono_wind_w')
_THERMOSPHERE_SOURCE = {'iono_hmf2': 'hmf2', 'iono_log10_o2_hmf2': 'log10_o2', 'iono_tn_hmf2': 'tn',
                        'iono_log10_model6300': 'log10_model6300', 'iono_h6300': 'h6300', 'iono_wind_w': 'wind_w'}
# The rest of the bundled thermosphere quantities (largely redundant with the six above; added with ``extra=True``).
THERMOSPHERE_EXTRA_NAMES = ('iono_log10_nmf2', 'iono_b_bot', 'iono_log10_tec_scale', 'iono_log10_n2_hmf2',
                            'iono_log10_o_hmf2', 'iono_log10_model7774', 'iono_wind_mer')
_THERMOSPHERE_SOURCE |= {'iono_log10_nmf2': 'log10_nmf2', 'iono_b_bot': 'b_bot', 'iono_log10_tec_scale': 'log10_tec_scale',
                         'iono_log10_n2_hmf2': 'log10_n2', 'iono_log10_o_hmf2': 'log10_o',
                         'iono_log10_model7774': 'log10_model7774', 'iono_wind_mer': 'wind_mer_mag'}
BUBBLE_PRIOR_NAMES = ('iono_bubble_p',)
SKY_LINE_NAMES = ('iono_sky_altimeter', 'iono_sky_q')
ROTI_NAMES = ('iono_log10_roti_max', 'iono_log10_roti_med', 'iono_roti_avail')
ROTI_QUIET = 0.05  # TECU/min, ~corpus median of the max: the value given to rows without GPS samples
ROTI_FLOOR = 0.005  # TECU/min, below the noise of a 5 min ROTI bin


def _augment_triplet_with_thermosphere(triplet, force=True, extra=False):
    """Append THERMOSPHERE_FEATURE_NAMES (IRI hmF2, MSIS [O2] and T_n at hmF2, model 6300) to every arm's ctx.

    Needs the ionospheric augment first (its ``iono_log10_vtec`` anchors the IRI profile).  Rows found in the bundled
    tables are read from ``lvmskyml.context.thermosphere.bundled_table``; the rest are computed with PyIRI and NRLMSIS.
    """
    from lvmskyml.context import ionosphere, thermosphere

    names = list(triplet['ctx_names'])
    wanted = THERMOSPHERE_FEATURE_NAMES + (THERMOSPHERE_EXTRA_NAMES if extra else ())
    present = [i for i, n in enumerate(names) if n in THERMOSPHERE_FEATURE_NAMES + THERMOSPHERE_EXTRA_NAMES]
    if present:
        if not force:
            return triplet
        keep = [i for i in range(len(names)) if i not in present]
        for arm in ('ctx_near', 'ctx_far', 'ctx_sci'):
            triplet[arm] = np.asarray(triplet[arm], dtype=np.float32)[:, keep]
        names = [names[i] for i in keep]
    idx = {n: i for i, n in enumerate(names)}
    if 'iono_log10_vtec' not in idx:
        raise RuntimeError('thermosphere augment needs the ionosphere augment first')
    mjd = np.asarray(triplet['obstime_mjd'], dtype=np.float64)
    roles = ionosphere.ROLES
    ctx = {r: np.asarray(triplet[f'ctx_{r}'], dtype=np.float64) for r in roles}
    alt = {r: ctx[r][:, idx['alt']] for r in roles}
    az = {r: np.degrees(np.arctan2(ctx[r][:, idx['az_sin']], ctx[r][:, idx['az_cos']])) % 360.0 for r in roles}
    n = mjd.size
    raw = {r: {f: np.full(n, np.nan) for f in _THERMOSPHERE_SOURCE.values()} for r in roles}
    found, rows = ionosphere.context_from_tables(mjd, alt, az, expnum=triplet.get('expnum'))
    tab = thermosphere.bundled_table() if found.any() else None
    if tab is None:
        found[:] = False
    else:
        for r in roles:
            for f in raw[r]:
                raw[r][f][found] = tab[f'{r}_{f}'][rows]
    miss = ~found
    if miss.any():
        f107_prev = _solar_activity_lookup(mjd[miss] - 1.0, 'f107').astype(np.float64)
        f107a = _solar_activity_lookup(mjd[miss], 'f107_81d').astype(np.float64)
        ap = thermosphere.kp_to_ap(_solar_activity_lookup(mjd[miss], 'kp').astype(np.float64))
        for r in roles:
            lat, lon, _, _ = ionosphere.pierce_point(alt[r][miss], az[r][miss])
            f = thermosphere.features(mjd[miss], lat, lon, 10 ** ctx[r][miss, idx['iono_log10_vtec']], f107_prev, f107a, ap)
            for k in raw[r]:
                raw[r][k][miss] = f[k]
    print(f'thermosphere augment: {int(found.sum())} rows from bundled tables, {int(miss.sum())} computed')
    triplet['thermosphere_source'] = np.where(found, 'table', 'computed')
    triplet['thermosphere_models'] = thermosphere.model_versions()
    for r in roles:
        cols = [raw[r][_THERMOSPHERE_SOURCE[f]] for f in wanted]
        triplet[f'ctx_{r}'] = np.hstack([np.asarray(triplet[f'ctx_{r}'], dtype=np.float32),
                                         np.column_stack(cols).astype(np.float32)])
    triplet['ctx_names'] = names + list(wanted)
    return triplet


def _drop_ctx(triplet, drop):
    names = list(triplet['ctx_names'])
    keep = [i for i, n in enumerate(names) if n not in drop]
    for arm in ('ctx_near', 'ctx_far', 'ctx_sci'):
        triplet[arm] = np.asarray(triplet[arm], dtype=np.float32)[:, keep]
    triplet['ctx_names'] = [names[i] for i in keep]


def _augment_triplet_with_bubble_prior(triplet, force=True):
    """Append ``iono_bubble_p``: Swarm IBP climatological bubble probability, calibrated in field-line apex height
    (``lvmskyml.context.bubbles``), at each arm's pierce point.  Needs the ionospheric augment (dip latitude)."""
    from lvmskyml.context import bubbles, ionosphere

    if any(n in BUBBLE_PRIOR_NAMES for n in triplet['ctx_names']):
        if not force:
            return triplet
        _drop_ctx(triplet, BUBBLE_PRIOR_NAMES)
    idx = {n: i for i, n in enumerate(triplet['ctx_names'])}
    mjd = np.asarray(triplet['obstime_mjd'], dtype=np.float64)
    for r in ionosphere.ROLES:
        ctx = np.asarray(triplet[f'ctx_{r}'], dtype=np.float64)
        az = np.degrees(np.arctan2(ctx[:, idx['az_sin']], ctx[:, idx['az_cos']])) % 360.0
        _, lon, _, _ = ionosphere.pierce_point(ctx[:, idx['alt']], az)
        apex = bubbles.apex_height_km(ctx[:, idx['iono_dip_lat']], ionosphere.IPP_HEIGHT_KM)
        p = bubbles.reach_probability(mjd, lon, apex, ctx[:, idx['f107']])
        triplet[f'ctx_{r}'] = np.hstack([np.asarray(triplet[f'ctx_{r}'], np.float32), p[:, None].astype(np.float32)])
    triplet['ctx_names'] = list(triplet['ctx_names']) + list(BUBBLE_PRIOR_NAMES)
    return triplet


def _augment_triplet_with_roti(triplet, force=True):
    """Append ROTI_NAMES: measured GNSS irregularity (``lvmskyml.context.roti``) at each arm's pierce point.

    log10 of the max and of the median ROTI of the GPS rays crossing 285 km within 200 km (field-aligned distance)
    and 10 min, and ``iono_roti_avail`` = 1 when there was at least one such ray.  Rows without rays get
    log10(ROTI_QUIET) and avail 0.  Rows in the bundled table are read from it; the rest come from the station-day
    cache, downloading missing days.  ROTI is a structure measure, not a column: it carries no van Rhijn factor.
    """
    from lvmskyml.context import ionosphere, roti

    if any(n in ROTI_NAMES for n in triplet['ctx_names']):
        if not force:
            return triplet
        _drop_ctx(triplet, ROTI_NAMES)
    idx = {n: i for i, n in enumerate(triplet['ctx_names'])}
    mjd = np.asarray(triplet['obstime_mjd'], dtype=np.float64)
    ctx = {r: np.asarray(triplet[f'ctx_{r}'], dtype=np.float64) for r in ionosphere.ROLES}
    alt = {r: ctx[r][:, idx['alt']] for r in ctx}
    az = {r: np.degrees(np.arctan2(ctx[r][:, idx['az_sin']], ctx[r][:, idx['az_cos']])) % 360.0 for r in ctx}
    raw = {r: np.full((mjd.size, 3), np.nan) for r in ctx}
    found, rows = ionosphere.context_from_tables(mjd, alt, az, expnum=triplet.get('expnum'))
    tab = roti.bundled_table() if found.any() else None
    if tab is None:
        found[:] = False
    else:
        for r in ctx:
            raw[r][found] = np.stack([tab[f'{r}_roti_max'][rows], tab[f'{r}_roti_med'][rows],
                                      tab[f'{r}_roti_n'][rows]], axis=1)
    miss = ~found
    for r in ctx:
        if miss.any():
            lat, lon, _, _ = ionosphere.pierce_point(alt[r][miss], az[r][miss])
            raw[r][miss] = roti.roti_at(mjd[miss], lat, lon, download=True, aligned=True)
        ok = raw[r][:, 2] > 0
        cols = [np.log10(np.maximum(np.where(ok, raw[r][:, k], ROTI_QUIET), ROTI_FLOOR)) for k in (0, 1)]
        triplet[f'ctx_{r}'] = np.hstack([np.asarray(triplet[f'ctx_{r}'], np.float32),
                                         np.stack(cols + [ok.astype(np.float64)], axis=1).astype(np.float32)])
    triplet['ctx_names'] = list(triplet['ctx_names']) + list(ROTI_NAMES)
    triplet['roti_source'] = np.where(found, 'table', 'computed')
    return triplet


def _augment_triplet_with_sky_lines(triplet, coef_near, coef_far, coef_names, force=True):
    """Append the sky telescopes' own F-layer diagnostics, from their decomposition amplitudes (never Science's).

    ``iono_sky_altimeter`` = log z6300 - 0.5 log z7774 (zenith-equivalent: each arm's coefficient divided by its own
    vanrhijn_285km): the O2 density at the layer, ~67 km per dex.  SkyNear and SkyFar carry their own value; the
    Science column carries SkyNear's, its nearest neighbour (26 km), because Science's own lines are the target.
    ``iono_sky_q`` = |(log z7774_near - log z7774_far) - 2 (log VTEC_near - log VTEC_far)|, identical in all arms:
    the near/far mismatch beyond the smooth map (bubble proxy).  Needs the ionospheric augment.
    """
    if any(n in SKY_LINE_NAMES for n in triplet['ctx_names']):
        if not force:
            return triplet
        _drop_ctx(triplet, SKY_LINE_NAMES)
    idx = {n: i for i, n in enumerate(triplet['ctx_names'])}
    names = [str(n) for n in coef_names]
    zen = {}
    for arm, coef in (('near', coef_near), ('far', coef_far)):
        v = np.asarray(triplet[f'ctx_{arm}'], np.float64)[:, idx['vanrhijn_285km']]
        c = np.asarray(coef, np.float64)
        zen[arm] = {k: np.log10(np.maximum(c[:, names.index(k)] / v, 1e-4)) for k in ('ATOM_Or', 'ATOM_Orc_OI0777')}
    alt = {a: zen[a]['ATOM_Or'] - 0.5 * zen[a]['ATOM_Orc_OI0777'] for a in zen}
    lv = {a: np.asarray(triplet[f'ctx_{a}'], np.float64)[:, idx['iono_log10_vtec']] for a in zen}
    q = np.abs((zen['near']['ATOM_Orc_OI0777'] - zen['far']['ATOM_Orc_OI0777']) - 2.0 * (lv['near'] - lv['far']))
    for arm, a in (('near', alt['near']), ('far', alt['far']), ('sci', alt['near'])):
        triplet[f'ctx_{arm}'] = np.hstack([np.asarray(triplet[f'ctx_{arm}'], np.float32),
                                           np.column_stack([a, q]).astype(np.float32)])
    triplet['ctx_names'] = list(triplet['ctx_names']) + list(SKY_LINE_NAMES)
    return triplet


OI6300_MODEL_NAMES = ('iono_sqrt_oi6300_model', 'iono_oi6300_model_avail')


def _augment_triplet_with_oi6300(triplet, coef, coef_near, coef_names, force=True):
    """Append OI6300_MODEL_NAMES: the Science [O I] 6300 of the dedicated model (``lvmskyml.prediction.oi6300``).

    ``coef`` (n_rows,) is the Science ``ATOM_Or`` coefficient that model predicts (``OI6300Model.corpus_coefficient``
    for a training corpus, ``oi6300_exposure.predict`` for an exposure); NaN where it gives no value.  The column
    holds its square root, the transform the compressor applies to the line coefficients of the sky telescopes, and
    the ctx scaler standardises it like every other column.  Rows without a model value carry the SkyNear
    coefficient of the exposure and ``iono_oi6300_model_avail`` = 0.  Identical in all three arms.
    """
    if any(n in OI6300_MODEL_NAMES for n in triplet['ctx_names']):
        if not force:
            return triplet
        _drop_ctx(triplet, OI6300_MODEL_NAMES)
    coef = np.asarray(coef, np.float64).ravel()
    near = np.asarray(coef_near, np.float64)[:, [str(n) for n in coef_names].index('ATOM_Or')]
    ok = np.isfinite(coef) & (coef > 0)
    cols = np.column_stack([np.sqrt(np.clip(np.where(ok, coef, near), 0.0, None)), ok]).astype(np.float32)
    for arm in ('ctx_near', 'ctx_far', 'ctx_sci'):
        triplet[arm] = np.hstack([np.asarray(triplet[arm], np.float32), cols])
    triplet['ctx_names'] = list(triplet['ctx_names']) + list(OI6300_MODEL_NAMES)
    return triplet




def _augment_triplet_with_physics_priors(triplet, force=True):
    """Append PHYSICS_PRIOR_FEATURE_NAMES to every arm's ctx.

    Requires ecl_beta_deg / ecl_lon_sin/cos (from
    _augment_triplet_with_ecliptic) and obstime_mjd for the sun ecliptic longitude used to project each arm's
    ecl_lon to helio-relative coordinates.
    """
    _names = list(triplet.get('ctx_names', []))
    _to_strip = set(PHYSICS_PRIOR_FEATURE_NAMES) if force else set()
    _strip_idx = [i for i, n in enumerate(_names) if n in _to_strip]
    if _strip_idx:
        _keep = [i for i in range(len(_names)) if i not in _strip_idx]
        for _arm in ('ctx_near', 'ctx_far', 'ctx_sci'):
            triplet[_arm] = np.asarray(
                triplet[_arm], dtype=np.float32)[:, _keep]
        _names = [_names[i] for i in _keep]
        triplet['ctx_names'] = _names
        print(f'  stripped {len(_strip_idx)} pre-existing physics-prior '
              f'feature(s) so augment recomputes cleanly')

    if 'obstime_mjd' not in triplet:
        raise RuntimeError('triplet missing obstime_mjd; cannot compute '
                            'Leinert zodi')

    _idx = {n: i for i, n in enumerate(_names)}
    _need = ('moon_alt', 'moon_sep', 'alt', 'moon_phase_cos',
             'ecl_beta_deg', 'ecl_lon_sin', 'ecl_lon_cos')
    _missing = [n for n in _need if n not in _idx]
    if _missing:
        raise RuntimeError(f'triplet ctx missing required features: '
                            f'{_missing}. Run _augment_triplet_with_ecliptic first.')

    _sun_lon = _sun_ecliptic_longitude_deg(triplet['obstime_mjd'])

    _new_cols = {}
    for _arm_key in ('ctx_near', 'ctx_far', 'ctx_sci'):
        _arm_ctx = np.asarray(triplet[_arm_key], dtype=np.float64)
        _lon_s = _arm_ctx[:, _idx['ecl_lon_sin']]
        _lon_c = _arm_ctx[:, _idx['ecl_lon_cos']]
        _lon = np.rad2deg(np.arctan2(_lon_s, _lon_c)) % 360.0
        _helio_lon = ((_lon - _sun_lon + 180.0) % 360.0) - 180.0
        _zodi = _leinert_zodi_log10_v(
            _helio_lon, _arm_ctx[:, _idx['ecl_beta_deg']])
        # Sun-avoidance NaN (< ~30 deg from sun) -> ecliptic-pole floor.
        _zodi = np.where(np.isfinite(_zodi), _zodi, np.log10(80.0))
        # Moon-derived physical scaffolding (explicit nonlinear projections
        # of moon_alt / moon_sep / moon_phase).
        _phase_cos = _arm_ctx[:, _idx['moon_phase_cos']]
        _fli = 0.5 * (1.0 - _phase_cos)
        _alt = _arm_ctx[:, _idx['moon_alt']]
        _up_smooth = 1.0 / (1.0 + np.exp(-_alt / 5.0))
        _alt_rad = np.deg2rad(np.clip(_alt, 1.0, 89.0))
        _X_moon = 1.0 / np.sin(_alt_rad)
        _airmass_up = _up_smooth * _X_moon
        # V-band Krisciunas-Schaefer extinction on the moon line of sight,
        # k_V = 0.15 mag/airmass.
        _moon_ext = 10.0 ** (-0.4 * 0.15 * _X_moon)
        _sep = _arm_ctx[:, _idx['moon_sep']]
        _signal_proxy = _fli * _up_smooth * _moon_ext / (1.0 + _sep / 45.0)**2
        _fli_x_phase_cos = _fli * _phase_cos
        _sig_x_lon_cos = _signal_proxy * _lon_c
        _sig_x_lon_sin = _signal_proxy * _lon_s
        _new_cols[_arm_key] = np.column_stack([
            _zodi, _fli, _up_smooth, _airmass_up, _signal_proxy,
            _fli_x_phase_cos, _sig_x_lon_cos, _sig_x_lon_sin,
        ]).astype(np.float32)

    for _arm_key, _new in _new_cols.items():
        _prev = np.asarray(triplet[_arm_key], dtype=np.float32)
        triplet[_arm_key] = np.concatenate(
            [_prev, _new], axis=1).astype(np.float32)
    triplet['ctx_names'] = _names + PHYSICS_PRIOR_FEATURE_NAMES

    print(f'  physics-prior augment applied: added '
          f'{PHYSICS_PRIOR_FEATURE_NAMES} per arm '
          f'(n_ctx now {len(triplet["ctx_names"])})')
