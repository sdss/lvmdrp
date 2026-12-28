# encoding: utf-8
"""Estimate of the geocoronal Hα emission in each telescope's spectrum.

Geocoronal Hα comes from hydrogen in the Earth's exosphere lit by the Sun. Its surface
brightness falls with the height of the Earth's shadow along the line of sight and rises
with airmass. The model (C1) is

    f = X**alpha * ( r0 * (1 + h / h0)**(-n) + rbg )        [Rayleigh]

with ``h`` the shadow height (km) and ``X`` the airmass of the telescope. ``h0``, ``n`` and
``alpha`` are fixed for the survey; ``r0`` and ``rbg`` are fitted for each half-night from
the Hα that the sky telescopes measure at the darkest WHAM fields. Each telescope gets its
own estimate, from its shadow height (``SKY <T>_SH_HGHT``) and its airmass (``SCIAM``,
``SKYEAM``, ``SKYWAM``); ``OBSTIME`` picks the half-night. The time of night enters only
through ``h`` and ``X``; the field observed is not part of the model.

The estimate is in the convention of the DRP products: the geocoronal Hα that the
telescope's spectrum contains, corrected for extinction at that telescope's own airmass,
as if it were celestial. It includes the faint level that does not fall with the shadow
height (``rbg``). The values are in Rayleigh; the header comments give 1 R as Hα line flux
in one fiber (``RAYLEIGH_FIBER``, erg/s/cm2), the units of the spectra.

The constants and the per-half-night values come from a table file in the calibration
directory (``geocoronal/<name>``, ``geocoronal_table`` in lvmdrp.yaml). Each row covers
one half-night (split at 04:30 UTC) and holds the half-night's own values (flag 3) or the
median of the fitted half-nights within 2, 5 or 50 nights (flag 2). An exposure outside the
table's rows gets the global values of the table header (flag 1). The error is the estimate
times the table's typical fractional error for the flag (``ERRF1`` to ``ERRF3``). Without a
table no estimate is written.
"""

import functools
import os
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
from astropy.io import fits
from astropy.time import Time

from lvmdrp import log

# 1 Rayleigh in erg/s/cm2/arcsec2 at Hα
RAYLEIGH_CGS = 5.661e-18
# a fiber on the sky (35.3 arcsec across), and 1 Rayleigh as Hα line flux in one fiber (erg/s/cm2), the
# units of the spectra
FIBER_DIAMETER = 35.3
FIBER_AREA = np.pi * (FIBER_DIAMETER / 2) ** 2
RAYLEIGH_FIBER = RAYLEIGH_CGS * FIBER_AREA
UNIT_COMMENT = f'[R={RAYLEIGH_FIBER:.3e} erg/s/cm2/fiber]'

TELESCOPES = ('SCI', 'SKYE', 'SKYW')
AIRMASS_KEYS = {'SCI': 'SCIAM', 'SKYE': 'SKYEAM', 'SKYW': 'SKYWAM'}

FLAG_OWN, FLAG_NEARBY, FLAG_GLOBAL, FLAG_NONE = 3, 2, 1, 0
MISSING = -999.0

TABLE_DIR = 'geocoronal'
CONFIG_KEY = 'geocoronal_table'
ROWS_EXTENSION = 'HALFNIGHTS'
ROW_COLUMNS = ('T_START', 'T_END', 'R0', 'RBG', 'FLAG')
HEADER_CONSTANTS = ('MODEL', 'H0', 'N', 'ALPHA', 'R0GLOB', 'RBGGLOB', 'ERRF1', 'ERRF2', 'ERRF3')


@dataclass(frozen=True)
class GeocoronalTable:
    """The model constants and the per-half-night values of a geocoronal table file.

    Attributes:
        name: the file name.
        model: the model name (``MODEL``).
        h0, n, alpha: the shape and airmass constants.
        r0_global, rbg_global: the global values, for flag 1.
        err_fraction: {flag: typical relative error}.
        t_start, t_end: the UTC range of each row, as MJD.
        r0, rbg: each row's values (R).
        flag: each row's flag (3 own half-night, 2 nearby half-nights).
    """
    name: str
    model: str
    h0: float
    n: float
    alpha: float
    r0_global: float
    rbg_global: float
    err_fraction: Dict[int, float]
    t_start: np.ndarray = field(repr=False)
    t_end: np.ndarray = field(repr=False)
    r0: np.ndarray = field(repr=False)
    rbg: np.ndarray = field(repr=False)
    flag: np.ndarray = field(repr=False)

    @classmethod
    def from_file(cls, path):
        """Reads a table file.

        Raises:
            ValueError: if a header constant or a row column is missing.
        """
        with fits.open(path) as hdus:
            hdr = hdus[0].header
            missing = [k for k in HEADER_CONSTANTS if k not in hdr]
            if missing:
                raise ValueError(f'{path}: header lacks {", ".join(missing)}')
            rows = hdus[ROWS_EXTENSION].data
            missing = [c for c in ROW_COLUMNS if c not in rows.columns.names]
            if missing:
                raise ValueError(f'{path}: {ROWS_EXTENSION} lacks {", ".join(missing)}')
            order = np.argsort(rows['T_START'])
            return cls(name=os.path.basename(path),
                       model=str(hdr['MODEL']), h0=float(hdr['H0']), n=float(hdr['N']),
                       alpha=float(hdr['ALPHA']), r0_global=float(hdr['R0GLOB']),
                       rbg_global=float(hdr['RBGGLOB']),
                       err_fraction={f: float(hdr[f'ERRF{f}']) for f in (1, 2, 3)},
                       t_start=np.asarray(rows['T_START'], float)[order],
                       t_end=np.asarray(rows['T_END'], float)[order],
                       r0=np.asarray(rows['R0'], float)[order],
                       rbg=np.asarray(rows['RBG'], float)[order],
                       flag=np.asarray(rows['FLAG'], int)[order])

    def row(self, mjd: float) -> Optional[int]:
        """The index of the row whose UTC range holds `mjd`, or None."""
        i = int(np.searchsorted(self.t_start, mjd, side='right')) - 1
        if i >= 0 and mjd < self.t_end[i]:
            return i
        return None

    def values(self, mjd: float):
        """(r0, rbg, flag) for a time: its row, or the global values (flag 1)."""
        i = self.row(mjd)
        if i is None or not (np.isfinite(self.r0[i]) and np.isfinite(self.rbg[i])):
            return self.r0_global, self.rbg_global, FLAG_GLOBAL
        return float(self.r0[i]), float(self.rbg[i]), int(self.flag[i])

    def predict(self, h: float, airmass: float, r0: float, rbg: float) -> float:
        """The model for one line of sight (R)."""
        return model_c1(h, airmass, r0, rbg, self.h0, self.n, self.alpha)



def model_c1(h, airmass, r0, rbg, h0, n, alpha):
    """Geocoronal Hα (R) for shadow height `h` (km, values below 0 taken as 0) and `airmass`."""
    h = np.maximum(h, 0.0)
    return airmass ** alpha * (r0 * (1 + h / h0) ** (-n) + rbg)


def _valid(value) -> bool:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return False
    return np.isfinite(v) and v != MISSING


def estimate(table: GeocoronalTable, obstime, shadow_heights: dict, airmasses: dict) -> dict:
    """The geocoronal Hα of each telescope.

    Args:
        table: the geocoronal table.
        obstime: the observation time (UTC; anything `astropy.time.Time` reads).
        shadow_heights: {telescope: shadow height in km}, telescopes as in `TELESCOPES`.
        airmasses: {telescope: airmass}.

    Returns:
        {telescope: {'best', 'flag', 'err', 'glob'}}, in R. A telescope without a valid
        shadow height or airmass gets `MISSING` values and flag 0.
    """
    mjd = Time(obstime, scale='utc').mjd
    r0, rbg, flag = table.values(mjd)
    out = {}
    for tel in TELESCOPES:
        h, x = shadow_heights.get(tel), airmasses.get(tel)
        if not (_valid(h) and _valid(x) and float(x) >= 1):
            out[tel] = dict(best=MISSING, flag=FLAG_NONE, err=MISSING, glob=MISSING)
            continue
        best = table.predict(float(h), float(x), r0, rbg)
        glob = table.predict(float(h), float(x), table.r0_global, table.rbg_global)
        out[tel] = dict(best=best, flag=flag, err=best * table.err_fraction[flag], glob=glob)
    return out


def header_cards(table: GeocoronalTable, obstime, shadow_heights: dict, airmasses: dict) -> dict:
    """The header cards of the estimate: {keyword: (value, comment)}.

    For each telescope ``SKY <T>_GEO_BEST``, ``_GEO_FLAG``, ``_GEO_ERR`` and ``_GEO_GLOB``;
    once ``SKY GEO_MODEL`` and ``SKY GEO_TABLE``. Values in R, rounded to 3 decimals so that
    the comments fit the 80-character cards.
    """
    cards = {}
    for tel, v in estimate(table, obstime, shadow_heights, airmasses).items():
        key = f'HIERARCH SKY {tel}_GEO'
        cards[f'{key}_BEST'] = (round(v['best'], 3), f'Ha best {UNIT_COMMENT}')
        cards[f'{key}_FLAG'] = (v['flag'], 'Ha flag (3 night, 2 nearby, 1 global, 0 none)')
        cards[f'{key}_ERR'] = (round(v['err'], 3), f'Ha err {UNIT_COMMENT}')
        cards[f'{key}_GLOB'] = (round(v['glob'], 3), f'Ha glob {UNIT_COMMENT}')
    cards['HIERARCH SKY GEO_MODEL'] = (table.model, 'geocoronal Ha model')
    cards['HIERARCH SKY GEO_TABLE'] = (table.name, 'geocoronal Ha table')
    return cards


def table_name(config=None) -> Optional[str]:
    """The table the reductions use (``geocoronal_table`` at the top of lvmdrp.yaml), or None."""
    if config is None:
        from lvmdrp import config
    return config.get(CONFIG_KEY) or None


def table_path(name: str, calib_dir: Optional[str] = None) -> str:
    """The path of a table in a calibration directory (default: the one in use)."""
    if calib_dir is None:
        from lvmdrp.core.constants import get_masters_dir
        calib_dir = get_masters_dir()
    return os.path.join(calib_dir, TABLE_DIR, name)


@functools.lru_cache(maxsize=4)
def _load(path: str) -> Optional[GeocoronalTable]:
    if not os.path.isfile(path):
        log.warning(f'no geocoronal table {path}: no geocoronal estimate in the headers')
        return None
    try:
        return GeocoronalTable.from_file(path)
    except (OSError, KeyError, ValueError) as e:
        log.warning(f'cannot read the geocoronal table {path} ({e}): no geocoronal estimate in the headers')
        return None


def configured_table() -> Optional[GeocoronalTable]:
    """The table the reductions use, or None if none is configured or it cannot be read."""
    name = table_name()
    if not name:
        return None
    return _load(table_path(name))


def sky_header_cards(header, shadow_heights: dict) -> dict:
    """The estimate's cards for a frame header, with the configured table (empty without one).

    Args:
        header: the frame header (``OBSTIME`` and the airmass cards ``SCIAM``, ``SKYEAM``,
            ``SKYWAM``).
        shadow_heights: {telescope: shadow height in km}.
    """
    table = configured_table()
    if table is None or 'OBSTIME' not in header:
        return {}
    airmasses = {tel: header.get(key) for tel, key in AIRMASS_KEYS.items()}
    return header_cards(table, header['OBSTIME'], shadow_heights, airmasses)


def geocoronal_columns() -> dict:
    """The drpall columns of the estimate: {column: (keyword, dtype)}."""
    cols = {}
    for tel in TELESCOPES:
        t = tel.lower()
        for part, dtype in (('best', 'float64'), ('flag', 'float64'), ('err', 'float64'), ('glob', 'float64')):
            cols[f'{t}_geo_{part}'] = (f'SKY {tel}_GEO_{part.upper()}', dtype)
    cols['geo_model'] = ('SKY GEO_MODEL', 'str')
    cols['geo_table'] = ('SKY GEO_TABLE', 'str')
    return cols
