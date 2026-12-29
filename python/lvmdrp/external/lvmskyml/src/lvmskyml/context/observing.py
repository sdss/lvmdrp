"""Observing context of a telescope pointing: altitude, azimuth, Sun, Moon, van Rhijn factors, time."""

from __future__ import annotations


import numpy as np

from lvmskyml.context.solar_activity import SOLAR_ACTIVITY_FEATURES, _solar_activity_lookup

# The LVM site, as lvmdrp.core.constants LVM_LAT = '29.0146S', LVM_LON = '70.6926W', LVM_ELEVATION = 2380.0 m
# (tests/test_context_geometry.py checks them). Every alt/az and pierce point uses it.
LCO_LAT_DEG, LCO_LON_DEG, LCO_HEIGHT_M = -29.0146, -70.6926, 2380.0
LAYER_HEIGHTS_KM = {
    'mesospheric_oh': 87.0,
    'mesospheric_atomic': 95.0,
    'ionospheric_red': 285.0,
}

TIME_FEATURE_NAMES = {
    'obstime_year_sin',
    'obstime_year_cos',
    'obstime_day_sin',
    'obstime_day_cos',
    'obstime_lunation_sin',
    'obstime_lunation_cos',
}

VAN_RHIJN_FEATURES = {
    'vanrhijn_87km': LAYER_HEIGHTS_KM['mesospheric_oh'],
    'vanrhijn_95km': LAYER_HEIGHTS_KM['mesospheric_atomic'],
    'vanrhijn_285km': LAYER_HEIGHTS_KM['ionospheric_red'],
}


def _as_array(x):
    arr = np.asarray(x)
    if arr.dtype.kind in ('U', 'S', 'O'):
        return None
    return arr.astype(np.float32)


def _select_context_from_labels(meta, meta_upper, labels, base_name):
    e_key = f'SKYE_{base_name.upper()}'
    w_key = f'SKYW_{base_name.upper()}'
    if e_key not in meta_upper or w_key not in meta_upper:
        return None

    arr_e = _as_array(meta[meta_upper[e_key]])
    arr_w = _as_array(meta[meta_upper[w_key]])
    if arr_e is None or arr_w is None:
        raise ValueError(f'Labeled context columns for {base_name} are non-numeric.')

    is_e = labels == 'SKYE'
    is_w = labels == 'SKYW'
    if not np.all(is_e | is_w):
        bad = np.unique(labels[~(is_e | is_w)])
        raise ValueError(f'Unexpected label values: {bad}')

    return np.where(is_e, arr_e, arr_w).astype(np.float32)


def _altitude_to_zenith_deg(alt_deg):
    alt = np.asarray(alt_deg, dtype=np.float64)
    return np.clip(90.0 - alt, 0.0, 89.9)


def _van_rhijn_factor(alt_deg, layer_height_km, earth_radius_km=6371.0):
    z_rad = np.deg2rad(_altitude_to_zenith_deg(alt_deg))
    shell_ratio = float(earth_radius_km) / (float(earth_radius_km) + float(layer_height_km))
    denom = 1.0 - (shell_ratio * np.sin(z_rad)) ** 2
    denom = np.clip(denom, 1e-6, None)
    return (1.0 / np.sqrt(denom)).astype(np.float32)


def _extract_obstime_mjd(meta, meta_upper):
    from astropy.time import Time

    candidates = ('OBSTIME', 'MJD', 'MJD_OBS', 'MJD-OBS', 'DATE_OBS', 'DATE-OBS')
    for key in candidates:
        if key not in meta_upper:
            continue

        raw = np.asarray(meta[meta_upper[key]])
        if raw.dtype.kind in ('i', 'u', 'f'):
            return raw.astype(np.float64)

        s = np.asarray(raw).astype(str)
        try:
            return Time(s, format='isot', scale='utc').mjd.astype(np.float64)
        except ValueError:
            return Time(s).mjd.astype(np.float64)

    raise KeyError('Could not find an OBSTIME/MJD/DATE-OBS-like META column for time features')


def _build_obstime_feature(meta, meta_upper, feature_name):
    mjd = _extract_obstime_mjd(meta, meta_upper)
    two_pi = 2.0 * np.pi

    if feature_name == 'obstime_year_sin':
        return np.sin(two_pi * mjd / 365.2422).astype(np.float32)

    if feature_name == 'obstime_year_cos':
        return np.cos(two_pi * mjd / 365.2422).astype(np.float32)

    frac_day = mjd - np.floor(mjd)
    if feature_name == 'obstime_day_sin':
        return np.sin(two_pi * frac_day).astype(np.float32)

    if feature_name == 'obstime_day_cos':
        return np.cos(two_pi * frac_day).astype(np.float32)

    if feature_name == 'obstime_lunation_sin':
        return np.sin(two_pi * mjd / 29.53058867).astype(np.float32)

    if feature_name == 'obstime_lunation_cos':
        return np.cos(two_pi * mjd / 29.53058867).astype(np.float32)

    raise KeyError(f'Unsupported obstime feature name: {feature_name}')


# --- Astropy-computed pointing geometry ------------------------------------
# alt / az / airmass and sun / moon positions are computed from RA, DEC and
# obstime, not read from META, whose online-derived columns can be wrong.
# `moon_phase` is read from META.
ASTROPY_GEOMETRY_FEATURES = {
    'alt', 'az_sin', 'az_cos', 'airmass',
    'moon_alt', 'moon_az_sin', 'moon_az_cos', 'moon_sep',
    'sun_alt', 'sun_az_sin', 'sun_az_cos', 'sun_sep',
    'sci_sep',
}

# META columns stored as an angle in degrees that wraps at 0/360.
# `<stem>_sin` / `<stem>_cos` in context_cols pull the raw column and fold it.
CYCLIC_META_DEGREE_FEATURES = {'moon_phase'}

_LCO_EARTHLOCATION = None


def _lco_earth_location():
    """The LVM site (``LCO_*``, the values of lvmdrp.core.constants), cached at first use."""
    global _LCO_EARTHLOCATION
    if _LCO_EARTHLOCATION is None:
        import astropy.units as u
        from astropy.coordinates import EarthLocation

        _LCO_EARTHLOCATION = EarthLocation(lat=LCO_LAT_DEG * u.deg, lon=LCO_LON_DEG * u.deg,
                                           height=LCO_HEIGHT_M * u.m)
    return _LCO_EARTHLOCATION


def _pointing_ra_dec_columns(meta_upper, kind):
    """Return the META column names for the pointing RA / DEC of one kind.

    Uses SKY_NEAR_RA / SKY_NEAR_DEC and SKY_FAR_RA / SKY_FAR_DEC for the two
    sky arms: near and far are ordered by separation from Science, so the
    labels SKY_NEAR_LABEL / SKY_FAR_LABEL are not needed.
    """
    if kind == 'sci':
        ra_key = next((meta_upper[k] for k in ('SCI_RA', 'RA') if k in meta_upper), None)
        dec_key = next((meta_upper[k] for k in ('SCI_DEC', 'DEC') if k in meta_upper), None)
    elif kind == 'sky1':
        ra_key = meta_upper.get('SKY_NEAR_RA')
        dec_key = meta_upper.get('SKY_NEAR_DEC')
    elif kind == 'sky2':
        ra_key = meta_upper.get('SKY_FAR_RA')
        dec_key = meta_upper.get('SKY_FAR_DEC')
    else:
        raise ValueError(f'unexpected kind {kind!r}')
    if ra_key is None or dec_key is None:
        raise KeyError(f'RA / DEC columns for kind={kind!r} not found in META')
    return ra_key, dec_key


# Version of the astropy-derived context geometry, stored in every trained model:
# 1 = barycentric (ICRS) sun_sep / moon_sep and ecliptic longitude of the Sun,
# 2 = topocentric separations and a geocentric Sun.  load_ensemble warns when a
# model's version differs, because its inputs then differ from the training ones.
CTX_GEOMETRY_VERSION = 2


def _compute_astropy_geometry(meta, meta_upper, kind):
    """Compute all astropy-derived geometry features for one pointing kind.

    Returns a dict keyed by feature name (subset of ASTROPY_GEOMETRY_FEATURES)
    with float32 arrays of length n_rows. Pointing RA / DEC come from the
    kind-specific columns; obstime comes from `_extract_obstime_mjd`. Sun and
    Moon topocentric positions are computed at LCO for every obstime. Airmass
    is sec(z) = 1 / sin(alt), NaN below the horizon.
    """
    from astropy.coordinates import AltAz, SkyCoord, get_body, get_sun
    from astropy.time import Time
    import astropy.units as u

    ra_key, dec_key = _pointing_ra_dec_columns(meta_upper, kind)
    ra = np.asarray(meta[ra_key], dtype=np.float64)
    dec = np.asarray(meta[dec_key], dtype=np.float64)

    # Science pointing coords are needed for the sky-to-sci angular separation feature.
    sci_ra_key, sci_dec_key = _pointing_ra_dec_columns(meta_upper, 'sci')
    sci_ra_col = np.asarray(meta[sci_ra_key], dtype=np.float64)
    sci_dec_col = np.asarray(meta[sci_dec_key], dtype=np.float64)

    mjd = _extract_obstime_mjd(meta, meta_upper)
    time = Time(mjd, format='mjd', scale='utc')

    lco = _lco_earth_location()
    frame = AltAz(obstime=time, location=lco)

    pointing = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame='icrs')
    pointing_altaz = pointing.transform_to(frame)
    sci_pointing = SkyCoord(ra=sci_ra_col * u.deg, dec=sci_dec_col * u.deg, frame='icrs')
    sci_sep = pointing.separation(sci_pointing).to_value(u.deg)

    sun = get_sun(time)
    moon = get_body('moon', time, location=lco)
    sun_altaz = sun.transform_to(frame)
    moon_altaz = moon.transform_to(frame)

    # Separations are taken in the AltAz frame, where the pointing and the Sun and
    # Moon are directions from the same origin (LCO).  Do not use
    # `pointing.separation(sun)`: astropy then moves the body to ICRS, whose origin
    # is the solar-system barycentre, and gives a wrong angle without a warning.
    sun_sep = pointing_altaz.separation(sun_altaz).to_value(u.deg)
    moon_sep = pointing_altaz.separation(moon_altaz).to_value(u.deg)

    alt_deg = pointing_altaz.alt.to_value(u.deg)
    sinalt = np.sin(np.deg2rad(alt_deg))
    airmass = np.where(sinalt > 1e-6, 1.0 / np.clip(sinalt, 1e-6, None), np.nan)

    az_rad = np.deg2rad(pointing_altaz.az.to_value(u.deg))
    moon_az_rad = np.deg2rad(moon_altaz.az.to_value(u.deg))
    sun_az_rad = np.deg2rad(sun_altaz.az.to_value(u.deg))

    return {
        'alt': alt_deg.astype(np.float32),
        'az_sin': np.sin(az_rad).astype(np.float32),
        'az_cos': np.cos(az_rad).astype(np.float32),
        'airmass': airmass.astype(np.float32),
        'moon_alt': moon_altaz.alt.to_value(u.deg).astype(np.float32),
        'moon_az_sin': np.sin(moon_az_rad).astype(np.float32),
        'moon_az_cos': np.cos(moon_az_rad).astype(np.float32),
        'moon_sep': moon_sep.astype(np.float32),
        'sun_alt': sun_altaz.alt.to_value(u.deg).astype(np.float32),
        'sun_az_sin': np.sin(sun_az_rad).astype(np.float32),
        'sun_az_cos': np.cos(sun_az_rad).astype(np.float32),
        'sun_sep': sun_sep.astype(np.float32),
        'sci_sep': sci_sep.astype(np.float32),
    }


def _decode_cyclic_context(ctx_names, ctx_matrix):
    """Fold `<name>_sin`/`<name>_cos` pairs back into a single `<name>` in degrees [0, 360).

    For display only: the model reads the sin/cos pair.
    """
    names = list(ctx_names)
    mat = np.asarray(ctx_matrix, dtype=np.float64)
    out_names = []
    out_cols = []
    handled = set()
    for i, name in enumerate(names):
        if name in handled:
            continue
        if name.endswith('_sin'):
            stem = name[:-4]
            cos_name = stem + '_cos'
            if cos_name in names:
                cos_idx = names.index(cos_name)
                rad = np.arctan2(mat[:, i], mat[:, cos_idx])
                out_names.append(stem)
                out_cols.append((np.rad2deg(rad) % 360.0).astype(np.float32))
                handled.add(name)
                handled.add(cos_name)
                continue
        if name.endswith('_cos') and name in handled:
            continue
        out_names.append(name)
        out_cols.append(mat[:, i].astype(np.float32))
    return out_names, (np.column_stack(out_cols).astype(np.float32)
                       if out_cols else np.empty((mat.shape[0], 0), dtype=np.float32))


def _resolve_base_context_array(meta, meta_upper, labels, kind, base_name):
    key = base_name.upper()

    if kind == 'sci':
        sci_key = f'SCI_{key}'
        if sci_key in meta_upper:
            arr = _as_array(meta[meta_upper[sci_key]])
            if arr is None:
                raise ValueError(f'Context column {sci_key} is non-numeric.')
            return arr

    if key in meta_upper:
        arr = _as_array(meta[meta_upper[key]])
        if arr is None:
            raise ValueError(f'Context column {base_name} is non-numeric.')
        return arr

    if labels is not None:
        arr = _select_context_from_labels(meta, meta_upper, labels, base_name)
        if arr is not None:
            return arr

    return None


def _resolve_context_feature(meta, meta_upper, labels, kind, feature_name, cache):
    if feature_name in cache:
        return cache[feature_name]

    if feature_name in ('obstime_mjd', 'obstime_mjd_z'):
        raise ValueError('Direct time features are excluded from model context; use only periodic year/day/lunation sine and cosine terms.')

    if feature_name in ASTROPY_GEOMETRY_FEATURES:
        # Compute all astropy features in one pass the first time any is asked for.
        if '_astropy_computed' not in cache:
            for _name, _arr in _compute_astropy_geometry(meta, meta_upper, kind).items():
                cache[_name] = np.asarray(_arr, dtype=np.float32)
            cache['_astropy_computed'] = True
        return cache[feature_name]

    if feature_name in SOLAR_ACTIVITY_FEATURES:
        if '_solar_activity_computed' not in cache:
            _sa_mjd = _extract_obstime_mjd(meta, meta_upper)
            for _sa_name in SOLAR_ACTIVITY_FEATURES:
                cache[_sa_name] = np.asarray(
                    _solar_activity_lookup(_sa_mjd, _sa_name), dtype=np.float32)
            cache['_solar_activity_computed'] = True
        return cache[feature_name]

    if feature_name == 'ew':
        if kind == 'sci':
            arr = np.zeros(len(meta), dtype=np.float32)
        else:
            arr = np.where(labels == 'SKYE', 1.0,
                           np.where(labels == 'SKYW', -1.0, 0.0)).astype(np.float32)
        cache[feature_name] = arr
        return arr

    if feature_name in TIME_FEATURE_NAMES:
        arr = _build_obstime_feature(meta, meta_upper, feature_name)
    elif feature_name == 'zenith_deg':
        alt = _resolve_context_feature(meta, meta_upper, labels, kind, 'alt', cache)
        arr = _altitude_to_zenith_deg(alt).astype(np.float32)
    elif (feature_name.endswith('_sin') or feature_name.endswith('_cos')) \
            and feature_name[:-4] in CYCLIC_META_DEGREE_FEATURES:
        raw = _resolve_base_context_array(meta, meta_upper, labels, kind, feature_name[:-4])
        if raw is None:
            raise KeyError(feature_name)
        rad = np.deg2rad(np.asarray(raw, dtype=np.float64))
        arr = (np.sin(rad) if feature_name.endswith('_sin') else np.cos(rad)).astype(np.float32)
    elif feature_name in VAN_RHIJN_FEATURES:
        alt = _resolve_context_feature(meta, meta_upper, labels, kind, 'alt', cache)
        arr = _van_rhijn_factor(alt, VAN_RHIJN_FEATURES[feature_name])
    else:
        arr = _resolve_base_context_array(meta, meta_upper, labels, kind, feature_name)
        if arr is None:
            raise KeyError(feature_name)

    cache[feature_name] = np.asarray(arr, dtype=np.float32)
    return cache[feature_name]


def _build_context_matrix(meta, context_columns, kind):
    meta_upper = {c.upper(): c for c in meta.colnames}
    labels = None

    if kind in ('sky1', 'sky2'):
        label_col = 'SKY_NEAR_LABEL' if kind == 'sky1' else 'SKY_FAR_LABEL'
        if label_col not in meta_upper:
            raise KeyError(f'Missing required META label column: {label_col}')
        labels = np.char.upper(np.char.strip(np.asarray(meta[meta_upper[label_col]]).astype(str)))

    ctx_names = []
    ctx_cols = []
    missing_cols = []
    cache = {}

    for cname in context_columns:
        try:
            arr = _resolve_context_feature(meta, meta_upper, labels, kind, cname, cache)
        except KeyError:
            missing_cols.append(cname)
            continue
        ctx_names.append(cname)
        ctx_cols.append(arr)

    if missing_cols:
        raise KeyError(f'Missing requested context columns: {missing_cols}')
    if len(ctx_cols) == 0:
        raise ValueError('No usable context columns were assembled.')

    return np.column_stack(ctx_cols).astype(np.float32), ctx_names


