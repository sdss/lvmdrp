"""One table with every ionospheric and thermospheric quantity computed for the corpus, per exposure and telescope.

The corpus joins, row by row, the ionosphere, thermosphere and ROTI tables (``ionosphere.CONTEXT_TABLE_DIR``)
and adds what SkyML otherwise computes on the fly: the Swarm IBP bubble prior, the per-event dVTEC, the observed
F-region line coefficients of the decomposition, the sky-arm altimeter and q, exposure identifiers and solar
activity.  Columns are ``<arm>_<quantity>`` for the arms ``sci``, ``near``, ``far`` (``near`` is the sky telescope
named in ``sky_near_label``), or a plain name for per-exposure values.  ``COLUMNS`` gives unit, source and meaning;
it is also stored in the file as ``columns_json``.  All quantities are vertical or local except the observed line
coefficients, which are as seen along each line of sight (divide by ``<arm>_vanrhijn_<h>km`` for zenith-equivalent).

``build_context`` builds the three tables and the corpus of a decomposed median stack in one call, skipping what
exists (``paths``); ``exposure_columns`` gives the same quantities for any exposure (SkyML): read from a stored
corpus, computed for an exposure that is in none.  Run::

    python -m lvmskyml.context.iono_corpus --decomp-root DIR --stem STEM          # tables and corpus, what is missing

The build needs the corpus META and decomposition files; it downloads the solar activity archive (F10.7, Kp; stored
with the tables and read by every later step), the IONEX maps and the GNSS station-days it does not have, and needs
HWM14 built (``python -m lvmskyml.context.thermosphere build-hwm``).
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from lvmskyml.context import bubbles, ionosphere, roti, thermosphere
from lvmskyml.context import observing
from lvmskyml.context import solar_activity
from lvmskyml.context import stack_rows

from lvmskyml.paths import check_writable_context

ARMS = ('sci', 'near', 'far')
LINES = {'ATOM_Or': '6300', 'ATOM_Orc_OI0777': '7774', 'ATOM_Orc_OI0845': '8446', 'ATOM_N': '5199', 'ATOM_Og': '5577'}

_ROW = {  # per-exposure columns: unit, source, meaning
    'obstime_mjd': ('d', 'META', 'mid-exposure time, UT MJD'),
    'expnum': ('', 'META', 'exposure number'),
    'night_mjd': ('d', 'derived', 'evening MJD of the night, floor(obstime_mjd - 0.5)'),
    'tile_id': ('', 'META', 'tile'),
    'near_is_skye': ('bool', 'META', 'True when SkyE is the near sky telescope (otherwise SkyW)'),
    'sun_alt': ('deg', 'META', 'Sun altitude at LCO'),
    'sun_alt_conjugate': ('deg', 'ionosphere', 'Sun altitude at the IGRF magnetic conjugate point of the pierce point'),
    'f107': ('sfu', 'solar table', 'daily F10.7 of the observing day'),
    'f107_prev': ('sfu', 'solar table', 'F10.7 of the previous day (NRLMSIS input)'),
    'f107a': ('sfu', 'solar table', '81-day mean F10.7'),
    'kp': ('', 'solar table', '3-hour Kp'),
    'ap': ('nT', 'solar table', '3-hour ap from Kp'),
    'sky_q': ('dex', 'decomposition + map', '|(log z7774_near - log z7774_far) - 2 (log VTEC_near - log VTEC_far)|: '
              'near/far mismatch beyond the map (bubble proxy)'),
}
_ARM = {  # per-arm columns
    'alt': ('deg', 'META', 'pointing altitude'),
    'az': ('deg', 'META', 'pointing azimuth (N through E)'),
    'ipp_lat': ('deg', 'ionosphere', 'latitude of the 285 km pierce point'),
    'ipp_lon': ('deg', 'ionosphere', 'longitude of the 285 km pierce point'),
    'local_time': ('h', 'derived', 'solar local time at the pierce point, -6..18 around midnight'),
    'vanrhijn_95km': ('', 'derived', 'thin-shell slant factor at 95 km (5577, Na layer)'),
    'vanrhijn_285km': ('', 'derived', 'thin-shell slant factor at 285 km (F-region lines)'),
    'ionex_source': ('', 'ionosphere', 'IONEX map used: UQRG, UPRG or CODE'),
    'vtec': ('TECU', 'IONEX', 'vertical TEC at the pierce point'),
    'vtec_rms': ('TECU', 'IONEX', 'map RMS at the pierce point'),
    'dvtec_dt': ('TECU/h', 'IONEX', 'VTEC rate, +-30 min'),
    'dlog10vtec_dt': ('dex/h', 'IONEX', 'relative VTEC rate, +-30 min'),
    'dlog10vtec_dlat': ('dex/deg', 'IONEX', 'map gradient north-south'),
    'dlog10vtec_dlon': ('dex/deg', 'IONEX', 'map gradient east-west'),
    'dip_lat': ('deg', 'IGRF', 'magnetic dip latitude atan(tan I / 2)'),
    'mag_dec': ('deg', 'IGRF', 'magnetic declination'),
    'ipp_dx_mag_mer': ('km', 'IGRF', 'pierce-point offset from LCO along the magnetic meridian'),
    'ipp_dx_mag_zon': ('km', 'IGRF', 'pierce-point offset from LCO across the magnetic meridian'),
    'hmf2': ('km', 'IRI-2020', 'F2 peak height'),
    'log10_nmf2': ('log10 m^-3', 'IRI-2020', 'F2 peak density, profile scaled to the map VTEC'),
    'b_bot': ('km', 'IRI-2020', 'bottomside thickness'),
    'log10_tec_scale': ('dex', 'IRI-2020', 'map VTEC / IRI VTEC'),
    'log10_o2': ('log10 cm^-3', 'NRLMSIS 2.1', 'O2 density at hmF2'),
    'log10_n2': ('log10 cm^-3', 'NRLMSIS 2.1', 'N2 density at hmF2'),
    'log10_o': ('log10 cm^-3', 'NRLMSIS 2.1', 'O density at hmF2'),
    'tn': ('K', 'NRLMSIS 2.1', 'neutral temperature at hmF2'),
    'log10_model6300': ('log10 R', 'Link & Cogger', 'model zenith 6300 brightness from the two profiles'),
    'h6300': ('km', 'Link & Cogger', 'emission-weighted mean height of the 6300 emission'),
    'log10_model7774': ('log10, rel.', 'IRI-2020', 'column of n_e^2 (7774 proxy)'),
    'wind_mer_mag': ('m/s', 'HWM14', 'magnetic-meridional wind at 285 km (positive north)'),
    'wind_w': ('m/s', 'HWM14', 'vertical drift driven by that wind, -U sin I cos I'),
    'bubble_p': ('', 'Swarm IBP + IBI', 'calibrated probability that a bubble reaches this field line'),
    'roti_max': ('TECU/min', 'GNSS RINEX', 'max ROTI of GPS rays within 200 km (field-aligned) and 10 min; NaN: none'),
    'roti_med': ('TECU/min', 'GNSS RINEX', 'median ROTI of those rays'),
    'roti_n': ('', 'GNSS RINEX', 'number of those ray samples'),
    'dvtec_event': ('TECU', 'GNSS RINEX', 'high-passed vertical TEC on the nearest ray (el >= 30 deg, +-5 min)'),
    'dvtec_event_dist_km': ('km', 'GNSS RINEX', 'field-aligned distance of that ray'),
    'dvtec_event_el': ('deg', 'GNSS RINEX', 'elevation of that ray'),
    'sky_altimeter': ('dex', 'decomposition', 'log z6300 - 0.5 log z7774 (zenith-equivalent); sky arms only'),
}
_ARM |= {f'coef_{v}': ('decomp. units', 'decomposition', f'observed {v} line coefficient (line of sight)')
         for v in LINES.values()}
COLUMNS = {k: v for k, v in _ROW.items()} | {f'{a}_{k}': v for a in ARMS for k, v in _ARM.items()}


def _match(mjd, query):
    """Index into sorted-unique ``mjd`` of the entry within 1e-7 d of each query time, -1 where absent."""
    pos = np.minimum(np.maximum(np.searchsorted(mjd, query), 1), mjd.size - 1)
    pos = pos - (np.abs(mjd[pos - 1] - query) < np.abs(mjd[pos] - query))  # the nearer of the two neighbours
    return np.where(np.abs(mjd[pos] - query) < 1e-7, pos, -1)


def paths(stem, directory=None):
    """Files of a corpus stem: the ionosphere, thermosphere and ROTI tables and the corpus."""
    d = directory or ionosphere.CONTEXT_TABLE_DIR
    return {'iono': d / f'iono_ctx_{stem}.npz', 'thermo': d / 'thermosphere' / f'thermo_ctx_{stem}.npz',
            'roti': d / 'roti' / f'roti_ctx_{stem}.npz', 'corpus': d / 'corpus' / f'iono_corpus_{stem}.npz'}


def _derived(t, mjd):
    """Add the per-arm columns that follow from pointing, pierce point and solar activity already in ``t``."""
    for a in ARMS:
        el = np.asarray(t[f'{a}_alt'], np.float64)
        t[f'{a}_vanrhijn_95km'] = roti.mapping(el, 95.0).astype(np.float32)
        t[f'{a}_vanrhijn_285km'] = roti.mapping(el, ionosphere.IPP_HEIGHT_KM).astype(np.float32)
        t[f'{a}_local_time'] = bubbles.local_time_h(mjd, t[f'{a}_ipp_lon']).astype(np.float32)
        apex = bubbles.apex_height_km(np.asarray(t[f'{a}_dip_lat'], np.float64), ionosphere.IPP_HEIGHT_KM)
        t[f'{a}_bubble_p'] = bubbles.reach_probability(mjd, t[f'{a}_ipp_lon'], apex, t['f107']).astype(np.float32)


_PER_ARM = ('alt', 'az', 'ionex_source', *ionosphere._TABLE_FEATURES, *thermosphere.FEATURES, 'roti_max', 'roti_med',
            'roti_n', 'vanrhijn_95km', 'vanrhijn_285km', 'local_time', 'bubble_p')
EXPOSURE_COLUMNS = ('obstime_mjd', 'night_mjd', 'sun_alt_conjugate', 'f107', 'kp', 'f107_prev', 'f107a', 'ap',
                    *(f'{a}_{k}' for a in ARMS for k in _PER_ARM))
MAX_POINTING_DIFF_DEG = 0.05  # a stored row is the exposure only if the three telescopes point as stored


@lru_cache(maxsize=1)
def stored():
    """``EXPOSURE_COLUMNS`` of every stored corpus, sorted by time (None without a corpus)."""
    files = ionosphere.table_files('corpus')
    if not files:
        return None
    parts = [np.load(f, allow_pickle=False) for f in files]
    t = {k: np.concatenate([z[k] for z in parts]) for k in EXPOSURE_COLUMNS}
    _, first = np.unique(t['obstime_mjd'], return_index=True)
    return {k: v[first] for k, v in t.items()}


def exposure_columns(mjd, alt, az, download=True):
    """The corpus columns that need no decomposition (``EXPOSURE_COLUMNS``) for any exposures.

    mjd (n,) mid-exposure UT MJD; alt, az: dicts arm -> (n,) [deg] for ``ARMS``.  An exposure of a stored corpus
    (same time within 1e-7 d, same pointings within ``MAX_POINTING_DIFF_DEG``) is read from the corpus; this needs
    no download cache and no thermosphere model.  Any other exposure is computed (``compute_columns``).
    """
    mjd = np.atleast_1d(np.asarray(mjd, np.float64))
    tab = stored()
    row = np.full(mjd.size, -1) if tab is None else _match(tab['obstime_mjd'], mjd)
    for a in ARMS if tab is not None else ():
        off = ionosphere.separation_deg(tab[f'{a}_alt'][row], tab[f'{a}_az'][row], alt[a], az[a])
        row = np.where(off < MAX_POINTING_DIFF_DEG, row, -1)
    new = row < 0
    if new.all():
        return compute_columns(mjd, alt, az, download)
    t = {k: tab[k][row] for k in EXPOSURE_COLUMNS}
    if new.any():
        c = compute_columns(mjd[new], {a: np.asarray(alt[a])[new] for a in ARMS},
                            {a: np.asarray(az[a])[new] for a in ARMS}, download)
        for k in EXPOSURE_COLUMNS:
            t[k][new] = c[k]
    return t


def compute_columns(mjd, alt, az, download=True):
    """``EXPOSURE_COLUMNS`` computed with the functions and the precision of the corpus tables.

    IONEX maps, IRI / NRLMSIS / HWM14, GNSS station-days (downloaded if missing and ``download``), Swarm bubble
    prior.  The per-event dVTEC columns are not computed.
    """

    mjd = np.atleast_1d(np.asarray(mjd, np.float64))
    t = {'obstime_mjd': mjd, 'night_mjd': np.floor(mjd - 0.5).astype(np.int32),
         'sun_alt_conjugate': ionosphere.sun_alt_conjugate(mjd).astype(np.float32)}
    solar = lambda when, key: solar_activity._solar_activity_lookup(when, key).astype(np.float64)  # noqa: E731
    f107_prev, f107a, ap = solar(mjd - 1.0, 'f107'), solar(mjd, 'f107_81d'), thermosphere.kp_to_ap(solar(mjd, 'kp'))
    t |= {'f107': solar(mjd, 'f107').astype(np.float32), 'kp': solar(mjd, 'kp').astype(np.float32),
          'f107_prev': f107_prev.astype(np.float32), 'f107a': f107a.astype(np.float32), 'ap': ap.astype(np.float32)}
    for a in ARMS:
        el, azimuth = (np.asarray(x[a], np.float64).astype(np.float32) for x in (alt, az))  # as the tables store them
        f, source = ionosphere.telescope_features(mjd, el, azimuth, download=download)
        f = {k: np.asarray(f[k], np.float32) for k in ionosphere._TABLE_FEATURES}
        t |= {f'{a}_alt': el, f'{a}_az': azimuth, f'{a}_ionex_source': source} | {f'{a}_{k}': v for k, v in f.items()}
        th = thermosphere.features(mjd, f['ipp_lat'], f['ipp_lon'], f['vtec'], f107_prev, f107a, ap)
        t |= {f'{a}_{k}': np.asarray(th[k], np.float32) for k in thermosphere.FEATURES}
        r = roti.roti_at(mjd, f['ipp_lat'], f['ipp_lon'], download=download, aligned=True)
        t |= {f'{a}_roti_max': r[:, 0].astype(np.float32), f'{a}_roti_med': r[:, 1].astype(np.float32),
              f'{a}_roti_n': r[:, 2].astype(np.int32)}
    _derived(t, mjd)
    return t


def build_context(decomp_root, stem, workers=4, force=False):
    """Build what is missing of the context tables and the corpus of a decomposed median stack; returns ``paths``.

    Order: ionosphere table (IONEX maps of every night), GNSS station-days and the ROTI table, thermosphere table,
    corpus.  A table that is rebuilt forces everything after it; ``force`` rebuilds all four.
    """
    from lvmskyml.context.corpus_files import DataConfig

    cfg = DataConfig()
    cfg.decomp_data_root, cfg.decomp_stem = str(decomp_root), stem
    check_writable_context()
    p = paths(stem)
    print(f'context: tables in {ionosphere.CONTEXT_TABLE_DIR}, downloads in {ionosphere.CACHE_DIR}', flush=True)
    for f in p.values():
        f.parent.mkdir(parents=True, exist_ok=True)

    # Solar activity (F10.7, Kp) is downloaded here; the training steps read the stored archive.
    solar_activity.load_solar_activity_table(
        force_refresh=force or not solar_activity.solar_activity_path().exists() or not all(f.exists() for f in p.values()))

    def step(key, make):
        nonlocal force
        if force or not p[key].exists():
            print(f'context: building {p[key].name}', flush=True)
            make()
            force = True
        else:
            print(f'context: {p[key].name} exists', flush=True)

    step('iono', lambda: ionosphere.build_context_table(cfg.input_fits_meta, p['iono']))

    def make_roti():
        roti.fetch(np.unique(np.floor(np.load(p['iono'])['obstime_mjd'] - 0.5).astype(int)), workers)
        roti.build_table(p['iono'], p['roti'])

    step('roti', make_roti)
    step('thermo', lambda: thermosphere.build_table(p['iono'], p['thermo']))
    step('corpus', lambda: build(p['corpus'], decomp_root, stem))
    ionosphere._bundled_tables.cache_clear()
    thermosphere.bundled_table.cache_clear()
    stored.cache_clear()
    return p


def exposure_table(iono, thermo, rt):
    """``EXPOSURE_COLUMNS`` from the row-aligned ionosphere, thermosphere and ROTI tables of the same exposures."""

    mjd = np.asarray(iono['obstime_mjd'], np.float64)
    t = {'obstime_mjd': mjd, 'night_mjd': np.floor(mjd - 0.5).astype(np.int32),
         'sun_alt_conjugate': iono['sun_alt_conjugate']}
    for k in ('f107_prev', 'f107a', 'ap'):
        t[k] = thermo[k].astype(np.float32)
    t['f107'] = solar_activity._solar_activity_lookup(mjd, 'f107').astype(np.float32)
    t['kp'] = solar_activity._solar_activity_lookup(mjd, 'kp').astype(np.float32)
    for a in ARMS:
        for k in ('alt', 'az', 'ionex_source', *ionosphere._TABLE_FEATURES):
            t[f'{a}_{k}'] = iono[f'{a}_{k}']
        for k in thermosphere.FEATURES:
            t[f'{a}_{k}'] = thermo[f'{a}_{k}'].astype(np.float32)
        for k in ('roti_max', 'roti_med', 'roti_n'):
            t[f'{a}_{k}'] = rt[f'{a}_{k}']
    _derived(t, mjd)
    return t


def build(out, decomp_root, decomp_stem):
    """Join the three context tables of ``decomp_stem`` (``paths``) with the decomposition into the corpus."""
    from astropy.table import Table
    from lvmskyml.context.corpus_files import DataConfig

    p = paths(decomp_stem)
    iono, thermo, rt = ({k: v for k, v in np.load(p[key], allow_pickle=False).items() if np.ndim(v) == 1}
                        for key in ('iono', 'thermo', 'roti'))
    if not all(np.array_equal(x['obstime_mjd'], iono['obstime_mjd']) for x in (thermo, rt)):
        raise ValueError(f'the thermosphere or ROTI table of {decomp_stem} is not row-aligned with its ionosphere '
                         'table: rebuild them (build_context, force=True)')
    order = np.argsort(iono['obstime_mjd'], kind='stable')
    iono, thermo, rt = ({k: v[order] for k, v in x.items()} for x in (iono, thermo, rt))
    mjd = iono['obstime_mjd']
    n = mjd.size
    t = exposure_table(iono, thermo, rt)

    cfg = DataConfig()
    cfg.decomp_data_root, cfg.decomp_stem = decomp_root, decomp_stem
    meta = Table.read(cfg.input_fits_meta, hdu='META')
    upper = {str(c).upper(): c for c in meta.colnames}
    m_mjd = np.asarray(observing._extract_obstime_mjd(meta, upper), np.float64)
    order = np.argsort(m_mjd, kind='stable')
    j = order[_match(m_mjd[order], mjd)]
    if (_match(m_mjd[order], mjd) < 0).any():
        raise ValueError('some table rows have no META row')
    t['expnum'] = np.asarray(meta['expnum'])[j].astype(np.int64)
    t['tile_id'] = np.asarray(meta['tile_id'])[j].astype(np.int64)
    t['sun_alt'] = np.asarray(meta['sun_alt'], np.float32)[j]
    t['near_is_skye'] = np.char.lower(np.asarray(meta['sky_near_label']).astype(str))[j] == 'skye'

    for a in ARMS:
        t[f'{a}_dvtec_event'], t[f'{a}_dvtec_event_dist_km'], t[f'{a}_dvtec_event_el'] = (
            np.full(n, np.nan, np.float32) for _ in range(3))
    for night in np.unique(t['night_mjd']):
        parts = []
        for sta in roti.STATIONS:
            for d in (night, night + 1):
                try:
                    parts.append(roti.station_day(sta, d, download=False))
                except FileNotFoundError:
                    pass
        if not parts:
            continue
        smp = {k: np.concatenate([p[k] for p in parts]) for k in roti.SAMPLE_KEYS}
        r = t['night_mjd'] == night
        for a in ARMS:
            f = roti.dvtec_event(smp, mjd[r], t[f'{a}_ipp_lat'][r], t[f'{a}_ipp_lon'][r], min_el=30.0)
            t[f'{a}_dvtec_event'][r], t[f'{a}_dvtec_event_dist_km'][r], t[f'{a}_dvtec_event_el'][r] = f.T

    tri = stack_rows.build_triplet_coef_dataset(
        input_fits_path=cfg.input_fits_meta, sky_near_decomp_fits_path=cfg.coef_fits('sky1'),
        sky_far_decomp_fits_path=cfg.coef_fits('sky2'), sci_decomp_fits_path=cfg.coef_fits('sci'),
        context_columns=list(cfg.context_columns), return_err=False)
    names = [str(c) for c in tri['coef_names']]
    k = _match(mjd, np.asarray(tri['obstime_mjd'], np.float64))
    keep = k >= 0
    for a in ARMS:
        for line, v in LINES.items():
            col = np.full(n, np.nan, np.float32)
            col[k[keep]] = np.asarray(tri[f'coef_{a}'], np.float32)[keep, names.index(line)]
            t[f'{a}_coef_{v}'] = col
    zlog = {a: {v: np.log10(np.where(t[f'{a}_coef_{v}'] > 0, t[f'{a}_coef_{v}'], np.nan) / t[f'{a}_vanrhijn_285km'])
                for v in ('6300', '7774')} for a in ('near', 'far')}
    t['sci_sky_altimeter'] = np.full(n, np.nan, np.float32)  # Science's own lines are the prediction target
    for a in ('near', 'far'):
        t[f'{a}_sky_altimeter'] = (zlog[a]['6300'] - 0.5 * zlog[a]['7774']).astype(np.float32)
    t['sky_q'] = np.abs(zlog['near']['7774'] - zlog['far']['7774']
                        - 2 * np.log10(t['near_vtec'] / t['far_vtec'])).astype(np.float32)

    missing = set(COLUMNS) - set(t)
    if missing:
        raise RuntimeError(f'columns without values: {sorted(missing)}')
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, columns_json=json.dumps(COLUMNS), source_meta=Path(cfg.input_fits_meta).name,
                        models=json.dumps(thermosphere.model_versions()), **{c: t[c] for c in COLUMNS})
    print(f'wrote {out}: {n} rows, {len(COLUMNS)} columns')
    return t


def load(path):
    """The corpus as a dict of columns plus its column descriptions."""
    z = np.load(path, allow_pickle=False)
    cols = json.loads(str(z['columns_json']))
    return {c: z[c] for c in cols}, cols


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', help='build only the corpus, into this .npz (the three tables must exist)')
    ap.add_argument('--force', action='store_true', help='rebuild the tables and the corpus even if they exist')
    ap.add_argument('--workers', type=int, default=4, help='parallel downloads of GNSS station-days')
    ap.add_argument('--decomp-root', help='directory of the median stack and its decompositions')
    ap.add_argument('--stem', help='median-stack file stem (file name without .fits)')
    args = ap.parse_args(argv)
    if not (args.decomp_root and args.stem):
        ap.error('--decomp-root and --stem are required to build')
    if args.out:
        build(args.out, decomp_root=args.decomp_root, decomp_stem=args.stem)
    else:
        build_context(args.decomp_root, args.stem, args.workers, args.force)


if __name__ == '__main__':
    main()
