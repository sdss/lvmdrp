"""Ionospheric context for SkyML: IONEX vertical TEC at the F-region pierce point of each LVM telescope.

The van Rhijn factor is applied exactly once, and not here:
``prediction.coef_groups.airglow_geometry_scale`` gives the factor V(z, 285 km) (times extinction) by which the
airglow coefficients are divided, so the network models zenith-equivalent emission.  Here the line of sight enters
only through the horizontal position of the ionospheric pierce point (IPP).  Every TEC value returned is the vertical
TEC at that point, as published in the IONEX map; nothing is multiplied or divided by a mapping function or by V.

Maps, in order of preference: UPC quarter-hourly UQRG, UPC rapid 2-hourly UPRG, CODE final 1-hourly.  A day
whose file is missing, truncated or unparsable falls through to the next source; the source used is returned per row.
Daily files are cached in ``CACHE_DIR`` (override with the ``LVMSKY_IONEX_DIR`` environment variable) and never
re-downloaded once present.  A time no source covers raises instead of producing NaN, except while one exposure is
subtracted (``substitutes.allowed``): then an earlier map or typical values stand in and are recorded.  The per-corpus context tables
are read from ``CONTEXT_TABLE_DIR`` (override with ``LVMSKY_IONO_TABLES``).

``lvmskyml context`` builds the per-exposure table for the Science, SkyE and SkyW telescopes.
"""

import datetime as dt
import http.client
import os
import subprocess
import time
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from lvmskyml import paths
from lvmskyml.context import observing, substitutes
from lvmskyml.context.observing import LCO_LAT_DEG, LCO_LON_DEG

IPP_HEIGHT_KM = 285.0  # same F-region layer as observing.LAYER_HEIGHTS_KM['ionospheric_red']
EARTH_RADIUS_KM = 6371.0
TELESCOPES = ('sci', 'skye', 'skyw')
CACHE_DIR = paths.download_dir()
GEOMAG_GRID = paths.data_root() / 'geomag' / 'igrf_285km_lco.npz'
SOURCES = {  # tried in this order
    'UQRG': 'https://chapman.upc.es/tomion/rapid/{y}/{doy:03d}_{yymmdd}.15min/uqrg{doy:03d}0.{yy}i.Z',
    'UPRG': 'https://chapman.upc.es/tomion/rapid/{y}/{doy:03d}_{yymmdd}.15min/uprg{doy:03d}0.{yy}i.Z',
    'CODG': 'http://ftp.aiub.unibe.ch/CODE/{y}/COD0OPSFIN_{y}{doy:03d}0000_01D_01H_GIM.INX.gz',
}
_MJD0 = dt.datetime(1858, 11, 17)


def _mjd(y, mo, d, h=0, mi=0, s=0):
    """MJD of a calendar epoch; IONEX writes the end of day as hour 24."""
    return (dt.datetime(y, mo, d) - _MJD0).days + (h * 3600 + mi * 60 + s) / 86400.0


# The same daily files at the ESA GNSS Science Support Centre (IGS mirror): tried when the UPC server does
# not answer.
MIRRORS = {'UQRG': 'ftp://gssc.esa.int/gnss/products/ionex/{y}/{doy:03d}/uqrg{doy:03d}0.{yy}i.Z'}


def ionex_file(mjd_day, source, download=True):
    """Cached path of one source's IONEX file for integer MJD ``mjd_day``, downloading it if missing (UPC first,
    then ``MIRRORS``)."""
    day = _MJD0 + dt.timedelta(days=int(mjd_day))
    fmt = dict(y=day.year, yy=f'{day.year % 100:02d}', doy=day.timetuple().tm_yday, yymmdd=day.strftime('%y%m%d'))
    urls = [SOURCES[source].format(**fmt)] + ([MIRRORS[source].format(**fmt)] if source in MIRRORS else [])
    path = CACHE_DIR / source / urls[0].rsplit('/', 1)[1]
    if not path.exists():
        if not download:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        for k, url in enumerate(urls):
            try:
                req = urllib.request.Request(url, headers={'User-Agent': 'lvmskyml/1.0'})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    part = path.with_name(f'.{path.name}.{os.getpid()}.part')  # unique per worker
                    part.write_bytes(resp.read())
                break
            except OSError:
                if k == len(urls) - 1:
                    raise
        part.replace(path)
    return path


def _axis(first, last, step):
    return np.arange(first, last + step / 2, step)


def _rows_to_grid(rows, nlat, nlon):
    """(nlat, nlon) grid from per-latitude rows; a row of the wrong length stays NaN."""
    grid = np.full((nlat, nlon), np.nan)
    good = [i for i, row in enumerate(rows[:nlat]) if len(row) == nlon]
    for i in good:
        grid[i] = rows[i]
    return grid, nlat - len(good)


def read_ionex(path):
    """Parse an IONEX file: epochs [MJD], native lat/lon axes [deg], TEC and RMS maps [TECU].

    Missing values (9999, or the non-standard ``nan`` token some UQRG files carry) and any latitude row
    whose length differs from the longitude axis are returned as NaN; ``bad_rows`` counts those rows.
    """
    path = Path(path)
    raw = (subprocess.run(['gzip', '-dc', str(path)], check=True, capture_output=True).stdout
           if path.suffix in ('.Z', '.gz') else path.read_bytes())
    head, exponent, epochs = {}, -1, []
    maps, bad_rows = {'TEC': [], 'RMS': []}, {'TEC': 0, 'RMS': 0}
    kind, rows, map_exp = None, [], exponent
    for line in raw.decode('ascii', 'replace').splitlines():
        label = line[60:].strip()
        if not any(c.isalpha() for c in label):  # data record
            if kind and rows:
                text = line.rstrip()
                rows[-1].extend(float(text[k:k + 5]) for k in range(0, len(text), 5))
            continue
        if label in ('LAT1 / LAT2 / DLAT', 'LON1 / LON2 / DLON', 'HGT1 / HGT2 / DHGT'):
            head[label.split()[0]] = [float(v) for v in line[:60].split()]
        elif label == 'MAPPING FUNCTION':
            head['mapping'] = line[:60].strip()
        elif label == 'EXPONENT':  # header default, or inside a map (then it applies to that map only)
            if kind:
                map_exp = int(line[:60].split()[0])
            else:
                exponent = int(line[:60].split()[0])
        elif label in ('START OF TEC MAP', 'START OF RMS MAP'):
            kind, rows, map_exp = label.split()[2], [], exponent
        elif label == 'EPOCH OF CURRENT MAP' and kind == 'TEC':
            epochs.append(_mjd(*(int(v) for v in line[:36].split())))
        elif label.startswith('LAT/LON1') and kind:
            rows.append([])
        elif label in ('END OF TEC MAP', 'END OF RMS MAP') and kind:
            grid, n_bad = _rows_to_grid(rows, _axis(*head['LAT1']).size, _axis(*head['LON1']).size)
            bad_rows[kind] += n_bad
            maps[kind].append(np.where(grid == 9999, np.nan, grid * 10.0 ** map_exp))
            kind = None
    lat, lon = _axis(*head['LAT1']), _axis(*head['LON1'])
    shape = (len(epochs), lat.size, lon.size)
    tec = np.asarray(maps['TEC']).reshape(shape)
    rms = np.asarray(maps['RMS']).reshape(shape) if maps['RMS'] else np.full(shape, np.nan)
    return dict(epoch=np.asarray(epochs), lat=lat, lon=lon, tec=tec, rms=rms, bad_rows=bad_rows,
                height_km=head['HGT1'][0], mapping=head.get('mapping', ''))


@lru_cache(maxsize=4)
def _day_maps(mjd_day, download=True):
    """Maps of the first source in SOURCES whose file for this day downloads and parses."""
    errors = []
    for source in SOURCES:
        try:
            path = ionex_file(mjd_day, source, download=download)
            maps = read_ionex(path)
            if maps['epoch'].size < 2:
                raise ValueError(f'{path.name}: fewer than two maps')
            return maps | {'source': source, 'file': path.name}
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError, http.client.HTTPException) as exc:
            errors.append(f'{source}: {type(exc).__name__}: {exc}')
    day = _MJD0 + dt.timedelta(days=int(mjd_day))
    raise FileNotFoundError(f'No IONEX map for MJD {int(mjd_day)} ({day:%Y-%m-%d}); {"; ".join(errors)}. '
                            f'Place a daily file under {CACHE_DIR}/<SOURCE>/.')


def _tracked_day_maps(day, download, record):
    """``_day_maps``, counting in ``record`` the time spent on days that have no map."""
    started = time.monotonic()
    try:
        return _day_maps(day, download=download)
    except FileNotFoundError:
        record.failed_seconds += time.monotonic() - started
        raise


def _earlier_maps(day, download, record):
    """The latest earlier day's maps with their epochs moved to ``day`` and the lag in ``source``; None without one."""
    for lag in range(1, substitutes.MAX_MAP_LAG_DAYS + 1):
        fetch = download and record.failed_seconds < substitutes.MAX_FAILED_DOWNLOAD_SECONDS
        try:
            maps = _tracked_day_maps(day - lag, fetch, record)
        except FileNotFoundError:
            continue
        return maps | {'epoch': maps['epoch'] + lag, 'source': f'{maps["source"]}-{lag}d'}
    return None


def _candidate_maps(day, download):
    """Maps for ``day``: its own; where substitutes are allowed also the latest earlier ones."""
    record = substitutes.active()
    if record is None:
        yield _day_maps(day, download=download)
        return
    reason = 'the map of the day has gaps'
    if day not in record.missing_days:
        try:
            yield _tracked_day_maps(day, download, record)
        except FileNotFoundError as error:
            record.missing_days.add(day)
            reason = error
    else:
        reason = f'no map for MJD {day}'
    earlier = _earlier_maps(day, download, record)
    if earlier is not None:
        record.add('ionosphere', earlier['source'], reason)
        yield earlier


def _sample(maps, field, k, lat, lon):
    """Bilinear interpolation of ``maps[field][k]`` at (lat, lon) (IONEX 1.0 manual, eq. 2)."""
    lat_ax, lon_ax = maps['lat'], maps['lon']
    fy = (lat - lat_ax[0]) / (lat_ax[1] - lat_ax[0])
    fx = (np.mod(lon - lon_ax[0], 360.0)) / (lon_ax[1] - lon_ax[0])
    y0 = np.clip(np.floor(fy).astype(int), 0, lat_ax.size - 2)
    x0 = np.clip(np.floor(fx).astype(int), 0, lon_ax.size - 2)
    wy, wx = fy - y0, fx - x0
    g = maps[field]
    return ((1 - wy) * (1 - wx) * g[k, y0, x0] + (1 - wy) * wx * g[k, y0, x0 + 1]
            + wy * (1 - wx) * g[k, y0 + 1, x0] + wy * wx * g[k, y0 + 1, x0 + 1])


def vtec_at(mjd, lat, lon, *, download=True):
    """Vertical TEC and its RMS [TECU] at (mjd, lat, lon), plus the map source of each row.

    Rotated-map time interpolation between the two bracketing maps (IONEX 1.0 manual, eq. 3): each map is
    sampled at longitude lon + (t - T_i) * 360 deg/day, so the Sun-fixed ionosphere is not smeared.
    Each day file is parsed once per call, so pass every query of a batch together.
    Where substitutes are allowed, a row that no map covers has NaN and the source ``typical``.
    """
    mjd, lat, lon = (np.atleast_1d(np.asarray(a, np.float64)) for a in (mjd, lat, lon))
    out = {'tec': np.full(mjd.shape, np.nan), 'rms': np.full(mjd.shape, np.nan)}
    source = np.empty(mjd.shape, dtype='<U8')
    for day in np.unique(np.floor(mjd)).astype(int):
        rows = np.floor(mjd) == day
        for maps in _candidate_maps(day, download):
            source[rows] = maps['source']
            if mjd[rows].max() > maps['epoch'][-1]:  # last quarter-hour of the day: append next day's maps
                nxt = next(_candidate_maps(day + 1, download), None)
                if nxt is None:
                    continue
                maps = {k: np.concatenate([maps[k], nxt[k]]) for k in ('epoch', 'tec', 'rms')} | {
                    'lat': maps['lat'], 'lon': maps['lon']}
            t = mjd[rows]
            i = np.clip(np.searchsorted(maps['epoch'], t, side='right') - 1, 0, maps['epoch'].size - 2)
            t0, t1 = maps['epoch'][i], maps['epoch'][i + 1]
            w = (t - t0) / (t1 - t0)
            for field in ('tec', 'rms'):
                e0 = _sample(maps, field, i, lat[rows], lon[rows] + (t - t0) * 360.0)
                e1 = _sample(maps, field, i + 1, lat[rows], lon[rows] + (t - t1) * 360.0)
                out[field][rows] = (1 - w) * e0 + w * e1
            if np.isfinite(out['tec'][rows]).all() and np.isfinite(out['rms'][rows]).all():
                break
        else:
            if substitutes.active() is not None:
                substitutes.active().add('ionosphere', 'typical', f'no usable map for MJD {day} or the '
                                         f'{substitutes.MAX_MAP_LAG_DAYS} days before it')
                source[rows], out['tec'][rows], out['rms'][rows] = 'typical', np.nan, np.nan
    for key in ('tec', 'rms'):
        bad = ~np.isfinite(out[key]) & (source != 'typical')
        if bad.any():
            raise ValueError(f'{int(bad.sum())} {key.upper()} samples are not finite (map gaps)')
    return out['tec'], out['rms'], source


def pierce_point(alt_deg, az_deg, h_km=IPP_HEIGHT_KM, lat0=LCO_LAT_DEG, lon0=LCO_LON_DEG):
    """Geographic IPP of a line of sight from LCO, and its north/east offset [km] along the shell."""
    el, az, phi0 = np.radians(alt_deg), np.radians(az_deg), np.radians(lat0)
    psi = np.pi / 2 - el - np.arcsin(EARTH_RADIUS_KM / (EARTH_RADIUS_KM + h_km) * np.cos(el))
    lat = np.arcsin(np.sin(phi0) * np.cos(psi) + np.cos(phi0) * np.sin(psi) * np.cos(az))
    lon = lon0 + np.degrees(np.arcsin(np.sin(psi) * np.sin(az) / np.cos(lat)))
    s = (EARTH_RADIUS_KM + h_km) * psi
    return np.degrees(lat), lon, s * np.cos(az), s * np.sin(az)


@lru_cache(maxsize=1)
def _geomag_interp():
    g = np.load(GEOMAG_GRID)
    axes = (g['year'], g['lat'], g['lon'])
    return (RegularGridInterpolator(axes, g['declination_deg'].astype(np.float64)),
            RegularGridInterpolator(axes, g['inclination_deg'].astype(np.float64)))


def geomag_at(lat, lon, mjd):
    """IGRF declination, inclination and dip latitude [deg] at 285 km from the bundled grid (any IPP height)."""
    year = np.clip(2000.0 + (np.asarray(mjd, np.float64) - 51544.5) / 365.25, 2023.0, 2027.0)
    pts = np.column_stack(np.broadcast_arrays(year, lat, lon))
    dec_i, inc_i = _geomag_interp()
    dec, inc = dec_i(pts), inc_i(pts)
    return dec, inc, np.degrees(np.arctan(np.tan(np.radians(inc)) / 2.0))


def telescope_features(mjd, alt_deg, az_deg, h_km=IPP_HEIGHT_KM, *, download=True):
    """Ionospheric features of telescope pointings; all TEC values are vertical (see module docstring).

    ``dlog10vtec_dt`` is the centred +-30 min rate [dex/h]; ``dlog10vtec_dlat`` / ``dlog10vtec_dlon`` are the
    local map gradients at the pierce point [dex/deg], from +-half a grid cell (1.25 deg lat, 2.5 deg lon).
    """
    mjd = np.atleast_1d(np.asarray(mjd, np.float64))
    lat, lon, dn, de = pierce_point(alt_deg, az_deg, h_km)
    half, dlat, dlon = 0.5 / 24.0, 1.25, 2.5
    queries = [(mjd, lat, lon), (mjd + half, lat, lon), (mjd - half, lat, lon), (mjd, lat + dlat, lon),
               (mjd, lat - dlat, lon), (mjd, lat, lon + dlon), (mjd, lat, lon - dlon)]
    tec, rms, source = vtec_at(*(np.concatenate(q) for q in zip(*queries, strict=True)), download=download)
    n = mjd.size
    lt = np.log10(np.clip(tec, 0.1, None)).reshape(len(queries), n)
    dec, _, dip_lat = geomag_at(lat, lon, mjd)
    dec0 = np.radians(geomag_at(LCO_LAT_DEG, LCO_LON_DEG, mjd)[0])
    feats = {
        'ipp_lat': lat, 'ipp_lon': lon, 'vtec': tec[:n], 'vtec_rms': rms[:n],
        'dvtec_dt': tec[n:2 * n] - tec[2 * n:3 * n],  # TECU per hour, centred
        'dlog10vtec_dt': lt[1] - lt[2],
        'dlog10vtec_dlat': (lt[3] - lt[4]) / (2 * dlat),
        'dlog10vtec_dlon': (lt[5] - lt[6]) / (2 * dlon),
        'dip_lat': dip_lat, 'mag_dec': dec,
        'ipp_dx_mag_mer': dn * np.cos(dec0) + de * np.sin(dec0),  # along the magnetic meridian, +north
        'ipp_dx_mag_zon': -dn * np.sin(dec0) + de * np.cos(dec0),  # across it, +magnetic east
    }
    # The queries of a row can fall on two days: without a map for either, all its map values are typical ones.
    typical = (source.reshape(len(queries), n) == 'typical').any(axis=0)
    for key, value in substitutes.TYPICAL_TEC.items():
        feats[key] = np.where(typical, value, feats[key])
    return feats, np.where(typical, 'typical', source[:n])


def sun_alt_conjugate(mjd):
    """Solar altitude [deg] at the magnetic conjugate point of the LCO zenith pierce point (bundled IGRF trace).

    Conjugate photoelectrons heat the LCO F region once the conjugate point is sunlit, before local dawn.
    """
    import astropy.units as u
    from astropy.coordinates import AltAz, EarthLocation, get_sun
    from astropy.time import Time

    g = np.load(GEOMAG_GRID)
    mjd = np.atleast_1d(np.asarray(mjd, np.float64))
    year = np.clip(2000.0 + (mjd - 51544.5) / 365.25, g['year'][0], g['year'][-1])
    lat, lon = (np.interp(year, g['year'], g[k]) for k in ('conjugate_lat_deg', 'conjugate_lon_deg'))
    time = Time(mjd, format='mjd', scale='utc')
    frame = AltAz(obstime=time, location=EarthLocation(lat=lat * u.deg, lon=lon * u.deg, height=0 * u.m))
    return get_sun(time).transform_to(frame).alt.to_value(u.deg)


# --- Bundled per-corpus context tables --------------------------------------------------------------------------
# One npz per corpus in CONTEXT_TABLE_DIR holds the features of every META row for the three ctx roles (sci, near,
# far = the SCI / SKY_NEAR / SKY_FAR pointings), keyed by obstime_mjd.  ``prediction.ctx_features`` reads them
# first, so a known corpus needs no IONEX download; rows not found (new exposures, another corpus) are computed
# from IONEX.  The directory is part of the sky-model version (``context/``); LVMSKY_IONO_TABLES selects a working copy.
CONTEXT_TABLE_DIR = paths.context_dir()
# The tables that prepare-context writes for exposures outside the corpus; read after those of the version.
NEW_TABLE_DIR = paths.context_cache_dir()
ROLES = ('sci', 'near', 'far')
_ROLE_KIND = {'sci': 'sci', 'near': 'sky1', 'far': 'sky2'}
MIN_TABLE_ALT_DEG = 5.0
_TABLE_FEATURES = ('vtec', 'vtec_rms', 'dvtec_dt', 'dlog10vtec_dt', 'dlog10vtec_dlat', 'dlog10vtec_dlon', 'dip_lat',
                   'mag_dec', 'ipp_dx_mag_mer', 'ipp_dx_mag_zon', 'ipp_lat', 'ipp_lon')


def build_context_table(meta_fits, out):
    """Precompute the bundled context table of a corpus META (pointing geometry of ``observing``)."""
    from astropy.table import Table

    meta = Table.read(meta_fits, hdu='META')
    upper = {str(c).upper(): c for c in meta.colnames}
    mjd = np.asarray(observing._extract_obstime_mjd(meta, upper), np.float64)
    geo = {r: observing._compute_astropy_geometry(meta, upper, _ROLE_KIND[r]) for r in ROLES}
    # Rows with an arm below MIN_TABLE_ALT_DEG carry unphysical pointing metadata (some reach -45 deg) and never
    # enter training; they are left out.
    ok = np.all([np.asarray(geo[r]['alt'], np.float64) >= MIN_TABLE_ALT_DEG for r in ROLES], axis=0)
    mjd = mjd[ok]
    alt = {r: np.asarray(geo[r]['alt'], np.float64)[ok] for r in ROLES}
    az = {r: (np.degrees(np.arctan2(geo[r]['az_sin'], geo[r]['az_cos'])) % 360.0)[ok] for r in ROLES}
    print(f'context table: {mjd.size} of {ok.size} META rows ({int((~ok).sum())} with an arm below '
          f'{MIN_TABLE_ALT_DEG} deg)')
    table = context_table(mjd, alt, az) | {'source_meta': Path(meta_fits).name}
    np.savez_compressed(out, **table)
    return table


def context_table(mjd, alt, az):
    """Columns of a context table for n times and the pointings of ``ROLES`` (alt, az: role -> (n,) [deg])."""
    mjd = np.asarray(mjd, np.float64)
    alts, azs = (np.concatenate([np.asarray(x[r], np.float64) for r in ROLES]) for x in (alt, az))
    feats, source = telescope_features(np.tile(mjd, len(ROLES)), alts, azs)
    n = mjd.size
    table = {'obstime_mjd': mjd, 'ipp_height_km': IPP_HEIGHT_KM,
             'sun_alt_conjugate': sun_alt_conjugate(mjd).astype(np.float32)}
    for k, role in enumerate(ROLES):
        part = slice(k * n, (k + 1) * n)
        table |= {f'{role}_alt': alts[part].astype(np.float32), f'{role}_az': azs[part].astype(np.float32),
                  f'{role}_ionex_source': source[part]}
        table |= {f'{role}_{f}': np.asarray(feats[f][part], np.float32) for f in _TABLE_FEATURES}
    return table


def table_files(kind=''):
    """Files of one kind of table ('' ionosphere, 'roti', 'thermosphere', 'corpus'): the version's, then the cache's."""
    return [p for d in (CONTEXT_TABLE_DIR, NEW_TABLE_DIR) for p in sorted((d / kind).glob('*.npz'))
            if not p.name.startswith('.')]  # a file that is being written


@lru_cache(maxsize=1)
def _bundled_tables():
    files = table_files()
    tables = [dict(np.load(p, allow_pickle=False)) for p in files]
    if not tables:
        return None
    keys = [k for k in tables[0] if np.ndim(tables[0][k]) == 1 and k != 'source_meta']
    merged = {k: np.concatenate([t[k] for t in tables]) for k in keys}
    merged['expnum'] = np.concatenate([_table_expnum(p, t['obstime_mjd'])
                                       for p, t in zip(files, tables)])
    order = np.argsort(merged['obstime_mjd'], kind='stable')
    return {k: v[order] for k, v in merged.items()}


def _table_expnum(path, obstime_mjd):
    """Exposure numbers of the rows of the context table ``path``, from its corpus table; -1 where it has none."""
    corpus = path.parent / 'corpus' / path.name.replace('iono_ctx_', 'iono_corpus_', 1)
    if not corpus.exists():
        return np.full(len(obstime_mjd), -1, np.int64)
    c = np.load(corpus, allow_pickle=False)
    number = dict(zip(c['obstime_mjd'].tolist(), c['expnum'].tolist()))
    return np.array([number.get(m, -1) for m in np.asarray(obstime_mjd).tolist()], np.int64)


# Largest angle on the sky between a query direction and the stored one. Site coordinates that differ by 1.5 km
# change a direction by up to 0.014 deg; a different pointing (a stand-in sky arm) differs by degrees.
GEOMETRY_TOL_DEG = 0.1


def separation_deg(alt1, az1, alt2, az2):
    """Angle on the sky between two horizontal directions; all in degrees."""
    a1, z1, a2, z2 = (np.radians(np.asarray(x, np.float64)) for x in (alt1, az1, alt2, az2))
    cos = np.sin(a1) * np.sin(a2) + np.cos(a1) * np.cos(a2) * np.cos(z1 - z2)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def context_from_tables(mjd, alt_by_role, az_by_role, expnum=None, tol_deg=GEOMETRY_TOL_DEG):
    """Rows of the bundled tables for each query exposure, by exposure number, or by obstime without numbers.

    A row is kept only when all three arms' alt/az agree within ``tol_deg``. Returns ``(found, table_rows)``: a
    boolean mask over the queries and, for the found ones, their table row index.
    """
    tab = _bundled_tables()
    mjd = np.asarray(mjd, np.float64)
    if tab is None:
        return np.zeros(mjd.size, bool), np.zeros(0, int)
    if expnum is not None:
        number = np.broadcast_to(np.asarray(expnum, np.int64), mjd.shape)
        order = np.argsort(tab['expnum'], kind='stable')
        pos = order[np.clip(np.searchsorted(tab['expnum'][order], number), 0, order.size - 1)]
        found = (tab['expnum'][pos] == number) & (number >= 0)
    else:
        pos = np.clip(np.searchsorted(tab['obstime_mjd'], mjd), 0, tab['obstime_mjd'].size - 1)
        found = np.abs(tab['obstime_mjd'][pos] - mjd) < 1e-9
    for role in ROLES:
        found &= separation_deg(tab[f'{role}_alt'][pos], tab[f'{role}_az'][pos],
                                alt_by_role[role], az_by_role[role]) < tol_deg
    return found, pos[found]

