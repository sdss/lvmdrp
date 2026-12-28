"""Solar and geomagnetic activity (F10.7, Kp) from the GFZ archive."""

from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from lvmskyml import paths
from lvmskyml.context import substitutes

SOLAR_ACTIVITY_FEATURES = {'f107', 'f107_81d', 'kp'}
SOLAR_ACTIVITY_SOURCE_URL = 'https://kp.gfz.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt'
SOLAR_ACTIVITY_FILE = 'Kp_ap_Ap_SN_F107_since_1932.txt'

_SOLAR_ACTIVITY_TABLE = None  # module-level cache of parsed arrays


def _download_gfz_solar_activity(url, dest, timeout=60, verbose=True):
    """Fetch the GFZ Kp / ap / F10.7 archive to `dest` via a plain HTTP GET."""
    from urllib.request import Request, urlopen
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f'.{dest.name}.{os.getpid()}.part')  # unique per worker
    req = Request(url, headers={'User-Agent': 'lvmskyml'})
    try:
        with urlopen(req, timeout=timeout) as resp, open(tmp, 'wb') as fh:
            fh.write(resp.read())
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    if verbose:
        print(f'  solar-activity archive downloaded: {dest} '
              f'({dest.stat().st_size / 1e6:.2f} MB)')


def _parse_gfz_solar_activity_raw(path):
    """Parse the GFZ text file. Returns dict of arrays: kp (3-hourly) + F10.7 (daily)."""
    df = pd.read_csv(path, comment='#', sep=r'\s+', header=None, engine='python')
    if df.shape[1] < 26:
        raise RuntimeError(
            f'Unexpected GFZ Kp/F10.7 file layout: got {df.shape[1]} columns, '
            f'expected at least 26. First data row: {df.iloc[0].tolist()!r}.'
        )
    year = df.iloc[:, 0].astype(int).to_numpy()
    month = df.iloc[:, 1].astype(int).to_numpy()
    day = df.iloc[:, 2].astype(int).to_numpy()
    # columns 3-6 = bookkeeping (days since 1932-01-01, Bartels rotation number, day of rotation)
    kp_cols = df.iloc[:, 7:15].astype(float).to_numpy()   # 8 three-hourly Kp values (Kp1..Kp8)
    # columns 15-22 = 8 ap values; 23 = Ap daily; 24 = SN; 25 = F10.7 obs; 26 = F10.7 adj
    f107_obs = df.iloc[:, 25].astype(float).to_numpy()

    from astropy.time import Time
    iso = [f'{y:04d}-{m:02d}-{d:02d}' for y, m, d in zip(year, month, day)]
    mjd_day0 = Time(iso, format='iso', scale='utc').mjd.astype(np.float64)
    # 3-hour Kp windows start at 0h, 3h, 6h, ..., 21h UT.
    hour_offsets = np.arange(8, dtype=np.float64) * (3.0 / 24.0)
    kp_mjd_start = (mjd_day0[:, None] + hour_offsets[None, :]).reshape(-1)
    kp_value = kp_cols.reshape(-1)
    # Daily F10.7 attached to noon UT so np.interp reads it as a midday sample.
    f107_mjd = mjd_day0 + 0.5
    good_kp = np.isfinite(kp_value) & (kp_value >= 0.0)
    good_f107 = np.isfinite(f107_obs) & (f107_obs > 0.0)
    return {
        'kp_mjd_start': kp_mjd_start[good_kp],
        'kp_value': kp_value[good_kp],
        'f107_mjd': f107_mjd[good_f107],
        'f107_obs': f107_obs[good_f107],
    }


def _f107_running_mean(mjd, f107, window_days=81.0):
    """Symmetric running mean of daily F10.7 over `window_days` (~3 solar rotations)."""
    order = np.argsort(mjd)
    mjd_s = mjd[order]
    f107_s = f107[order].astype(np.float64)
    n = mjd_s.size
    half = float(window_days) / 2.0
    lo = np.searchsorted(mjd_s, mjd_s - half, side='left')
    hi = np.searchsorted(mjd_s, mjd_s + half, side='right')
    csum = np.concatenate([[0.0], np.cumsum(f107_s)])
    sums = csum[hi] - csum[lo]
    counts = (hi - lo).astype(np.float64)
    with np.errstate(invalid='ignore', divide='ignore'):
        out_s = np.where(counts > 0, sums / counts, np.nan)
    inv = np.empty(n, dtype=int)
    inv[order] = np.arange(n)
    return out_s[inv]


@lru_cache(maxsize=2)
def _read_table(path, mtime_ns):
    """Sorted arrays of the archive at ``path``; ``mtime_ns`` makes a replaced file read again."""
    parsed = _parse_gfz_solar_activity_raw(path)
    kp_order = np.argsort(parsed['kp_mjd_start'])
    f107_order = np.argsort(parsed['f107_mjd'])
    f107_mjd = parsed['f107_mjd'][f107_order].astype(np.float64)
    f107_obs = parsed['f107_obs'][f107_order].astype(np.float32)
    return {
        'kp_mjd_start': parsed['kp_mjd_start'][kp_order].astype(np.float64),
        'kp_value': parsed['kp_value'][kp_order].astype(np.float32),
        'f107_mjd': f107_mjd,
        'f107_obs': f107_obs,
        'f107_81d': _f107_running_mean(f107_mjd, f107_obs, window_days=81.0).astype(np.float32),
    }


def solar_activity_path():
    """The stored GFZ archive: part of the context tables (``lvmskyml.context.ionosphere.CONTEXT_TABLE_DIR``)."""

    return paths.context_dir() / 'solar_activity' / SOLAR_ACTIVITY_FILE


def load_solar_activity_table(url=SOLAR_ACTIVITY_SOURCE_URL, raw_path=None, force_refresh=False, verbose=True,
                              download=True):
    """Return sorted numpy arrays for 3-hourly Kp and daily F10.7 (obs + 81-day mean).

    Reads the stored GFZ archive (``solar_activity_path``).  Only ``force_refresh`` with ``download`` downloads it: the
    context step (``lvmskyml.context.iono_corpus.build_context``) does that for the stored file, ``_downloaded_table``
    for nights after its end.  A failed download keeps an existing file.
    """
    global _SOLAR_ACTIVITY_TABLE
    if _SOLAR_ACTIVITY_TABLE is not None and not force_refresh:
        return _SOLAR_ACTIVITY_TABLE

    raw_path = solar_activity_path() if raw_path is None else Path(raw_path)
    if not force_refresh and not raw_path.exists():
        raise RuntimeError(f'No solar activity archive at {raw_path}. It is part of the context tables: build them '
                           '(context step) or set LVMSKY_IONO_TABLES to the directory that holds them.')
    if force_refresh and download:
        try:
            _download_gfz_solar_activity(url, raw_path, verbose=verbose)
        except Exception as exc:
            if raw_path.exists():
                print(f'Solar-activity download failed '
                      f'({type(exc).__name__}: {exc}); reusing existing cache at {raw_path}.')
            else:
                raise RuntimeError(
                    f'Could not download solar-activity archive from {url} '
                    f'({type(exc).__name__}: {exc}); no local cache. '
                    f'Provide the file manually at {raw_path} to proceed.') from exc

    table = _read_table(raw_path, raw_path.stat().st_mtime_ns)
    _SOLAR_ACTIVITY_TABLE = table
    if verbose:
        kp_mjd_start, f107_mjd = table['kp_mjd_start'], table['f107_mjd']
        print(f'Solar-activity table ready: '
              f'{kp_mjd_start.size} Kp windows '
              f'(MJD {kp_mjd_start.min():.1f} .. {kp_mjd_start.max():.1f}), '
              f'{f107_mjd.size} daily F10.7 samples; read from {raw_path}.')
    return table


def _downloaded_table(mjd_max):
    """The archive in ``LVMSKY_SOLAR_ACTIVITY_DIR``, for nights after the end of the stored one.

    Downloaded when it does not reach ``mjd_max``, at most once a day.
    """
    global _SOLAR_ACTIVITY_TABLE
    stored, path = _SOLAR_ACTIVITY_TABLE, paths.solar_activity_dir() / SOLAR_ACTIVITY_FILE
    try:
        stale = path.exists() and time.time() - path.stat().st_mtime >= 86400
        table = load_solar_activity_table(raw_path=path, force_refresh=True, download=not path.exists())
        if mjd_max > table['f107_mjd'][-1] and stale:
            table = load_solar_activity_table(raw_path=path, force_refresh=True)
    finally:
        _SOLAR_ACTIVITY_TABLE = stored
    if mjd_max > table['f107_mjd'][-1]:
        raise RuntimeError(f'The solar activity archive {path} ends at MJD {table["f107_mjd"][-1]:.1f}, before MJD '
                           f'{mjd_max:.3f}.')
    return table


def _solar_activity_lookup(mjd_query, feature):
    """Evaluate one solar-activity feature at each observation MJD."""
    table = load_solar_activity_table() if solar_activity_path().exists() else None
    mjd_query = np.asarray(mjd_query, dtype=np.float64)
    if table is None or np.any(mjd_query > table['f107_mjd'][-1]):
        try:
            table = _downloaded_table(float(np.nanmax(mjd_query)))
        except (RuntimeError, OSError, ValueError) as error:
            if substitutes.active() is None:
                raise
            return _substitute(mjd_query, feature, table, error)
    return _evaluate(table, mjd_query, feature)


def _substitute(mjd_query, feature, stored, error):
    """The feature from the archive that reaches furthest, continued past its end as ``substitutes`` describes."""
    record, tables = substitutes.active(), [] if stored is None else [stored]
    path = paths.solar_activity_dir() / SOLAR_ACTIVITY_FILE
    try:
        tables.append(_read_table(path, path.stat().st_mtime_ns))
    except (RuntimeError, OSError, ValueError):
        pass  # no readable download: the stored archive or typical values
    if not tables:
        record.add('solar_activity', 'typical', error)
        value = substitutes.TYPICAL_KP if feature == 'kp' else substitutes.TYPICAL_F107
        return np.full(mjd_query.shape, value, np.float32)
    table = max(tables, key=lambda t: t['f107_mjd'][-1])
    end = table['f107_mjd'][-1]
    value = _evaluate(table, np.minimum(mjd_query, end), feature)
    gap = mjd_query - end
    if feature == 'f107':
        value = np.where(gap > substitutes.F107_LAST_DAYS, table['f107_81d'][-1], value)
    elif feature == 'kp':
        value = np.where(mjd_query <= table['kp_mjd_start'][-1] + 1.0, _evaluate(table, mjd_query, feature),
                         substitutes.TYPICAL_KP)
    if np.any(gap > 0):
        record.add('solar_activity', f'to_MJD{end:.0f}', error)
    return value.astype(np.float32)


def _evaluate(table, mjd_query, feature):
    """One feature of ``table`` at each MJD; F10.7 is NaN outside the table."""
    if feature == 'kp':
        # nearest 3-hour window that starts at or before the observation
        idx = np.searchsorted(table['kp_mjd_start'], mjd_query, side='right') - 1
        n_kp = table['kp_value'].size
        oob = (idx < 0) | (idx >= n_kp)
        idx = np.clip(idx, 0, n_kp - 1)
        val = table['kp_value'][idx].astype(np.float32).copy()
        val[oob] = np.nan
        return val
    if feature in ('f107', 'f107_81d'):
        src = table['f107_obs'] if feature == 'f107' else table['f107_81d']
        val = np.interp(mjd_query, table['f107_mjd'], src.astype(np.float64),
                        left=np.nan, right=np.nan)
        return val.astype(np.float32)
    raise KeyError(f'unknown solar-activity feature: {feature!r}')

