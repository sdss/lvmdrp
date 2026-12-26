# encoding: utf-8
"""Reference sensitivity curves for the flux calibration.

The reference holds, for each channel (b, r, z) and each night, the sensitivity of the instrument as
the MOD flux calibration measures it: the mean curve of the ``FLUXCAL_MOD`` table of the FFrames, which
is free of the atmosphere (the telluric absorption is put back only when a frame is calibrated). The
throughput drifts slowly and jumps when the instrument changes (a wash of the mirrors, a long
shutdown), so the curves follow time:

1. **Nightly curves.** The median, pixel by pixel, of the MOD curves of the night's FFrames. A curve is
   used if at least :data:`MIN_GOOD_STANDARDS` standard stars have a sensitivity and its mean is
   positive and below :data:`MAX_MEAN_SENSITIVITY` (the limits of the flux calibration).
2. **Smoothing along time.** For each night, the median of the nightly curves within
   ``half_window`` nights, among the nights of the same segment. Segments are separated by the
   breaks: the first nights after a change of the instrument.
3. **Look-up.** A night takes the curve of the nearest night of its own segment, so that a night
   after the last one in the table takes the last curve of its segment.

The table is a file in the calibration directory, ``fluxcal/<name>``, with ``name`` given by
``fluxcal_reference`` under ``reduction_steps.science_reduction`` in lvmdrp.yaml. It is built from the
FFrames of a DRP version with ``drp fluxcal reference``.
"""

import datetime
import functools
import os
from multiprocessing import Pool
from typing import Optional

import numpy as np
from astropy.io import fits
from astropy.table import Table

from lvmdrp import log

CHANNELS = 'brz'
TABLE_DIR = 'fluxcal'
# the first epoch after each change of the throughput: the first wash of the siderostat mirrors
# (November 2025) and the end of the shutdown of the snow storm (August 2026)
DEFAULT_BREAKS = (60985, 61277)
DEFAULT_HALF_WINDOW = 7
# a MOD curve is used if this many standard stars have a sensitivity, as in apply_fluxcal
MIN_GOOD_STANDARDS = 8
MAX_MEAN_SENSITIVITY = 1e-12
# the check of the flux calibration against the reference: bands clear of the strong telluric absorption
# (lower, middle, upper edge, A), and the limit (100 ln, about per cent) on the shape within a channel and on
# the colour between channels; the level is recorded but not checked (clouds change it, and the curve of the
# exposure is then the right one)
CHECK_BANDS = {'b': (4000, 4750, 5500), 'r': (6000, 6400, 6800), 'z': (8400, 8650, 8900)}
CHECK_LIMIT = 10.0
# the method used instead of one that fails the check: the first of these that passes
CHECK_ORDER = ('MOD', 'SCI', 'STD')


class FluxReference:
    """The reference curves of one table: for each channel, one curve per night.

    Args:
        mjds: the nights of the table, sorted.
        waves: {channel: wavelengths}.
        curves: {channel: array (nights, wavelengths)}; NaN where a channel has no curve for a night.
        breaks: the first nights of the segments after the first.
        header: the primary header of the table.
    """

    def __init__(self, mjds, waves: dict, curves: dict, breaks=DEFAULT_BREAKS, header=None):
        self.mjds = np.asarray(mjds, dtype=int)
        self.waves = {c: np.asarray(w, dtype=float) for c, w in waves.items()}
        self.curves = {c: np.asarray(v, dtype=float) for c, v in curves.items()}
        self.breaks = tuple(sorted(int(b) for b in breaks))
        self.header = header if header is not None else fits.Header()
        self.segments = segment_of(self.mjds, self.breaks)

    @classmethod
    def from_file(cls, path: str) -> 'FluxReference':
        with fits.open(path) as hdus:
            header = hdus[0].header.copy()
            nights = Table(hdus['NIGHTS'].data)
            waves = {c: np.array(hdus[f'WAVE_{c.upper()}'].data) for c in CHANNELS if f'WAVE_{c.upper()}' in hdus}
            curves = {c: np.array(hdus[f'SENS_{c.upper()}'].data) for c in waves}
        breaks = [int(b) for b in str(header.get('BREAKS', '')).split(',') if b.strip()]
        return cls(nights['MJD'], waves, curves, breaks=breaks, header=header)

    def night(self, channel: str, mjd: int) -> Optional[int]:
        """The night of the table whose curve `mjd` takes: the nearest of its segment with a curve."""
        channel = str(channel).lower()
        if channel not in self.curves:
            return None
        ok = (self.segments == segment_of(mjd, self.breaks)) & np.isfinite(self.curves[channel]).any(axis=1)
        if not ok.any():
            return None
        i = np.flatnonzero(ok)
        return int(self.mjds[i[np.argmin(np.abs(self.mjds[i] - int(mjd)))]])

    def curve(self, channel: str, mjd: int, wave=None):
        """The reference curve of a channel for a night, on `wave` (default: the table's), or None."""
        channel = str(channel).lower()
        night = self.night(channel, mjd)
        if night is None:
            return None
        sens = self.curves[channel][np.flatnonzero(self.mjds == night)[0]]
        if wave is None:
            return sens
        good = np.isfinite(sens)
        return np.interp(np.asarray(wave, float), self.waves[channel][good], sens[good], left=np.nan, right=np.nan)


def night_of(header) -> int:
    """The night of a frame: ``SMJD`` (the MJD at the start of the night), else ``MJD``; -1 if neither."""
    for key in ('SMJD', 'MJD'):
        value = header.get(key)
        if value not in (None, ''):
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
    return -1


def segment_of(mjd, breaks):
    """The segment of a night (0 before the first break, 1 after it, ...), for one night or an array."""
    return np.searchsorted(np.asarray(sorted(breaks), dtype=int), np.asarray(mjd, dtype=int), side='right')


# --- the table the reductions use

def table_path(name: str, calib_dir: Optional[str] = None) -> str:
    """The path of a table in a calibration directory (default: the one in use)."""
    if calib_dir is None:
        from lvmdrp.core.constants import get_masters_dir
        calib_dir = get_masters_dir()
    return os.path.join(calib_dir, TABLE_DIR, name)


@functools.lru_cache(maxsize=4)
def _load(path: str) -> Optional[FluxReference]:
    if not os.path.isfile(path):
        log.warning(f'no flux-calibration reference {path}: SCI scales the fixed mean curves')
        return None
    try:
        return FluxReference.from_file(path)
    except (OSError, KeyError, ValueError) as e:
        log.warning(f'cannot read the flux-calibration reference {path} ({e}): SCI scales the fixed mean curves')
        return None


def load_reference(name: Optional[str], calib_dir: Optional[str] = None) -> Optional[FluxReference]:
    """The reference table `name` (``fluxcal_reference`` in lvmdrp.yaml) of the calibration directory.

    None if no name is given, or if the table is missing or cannot be read (with a warning).
    """
    if not name:
        return None
    return _load(table_path(name, calib_dir))


# --- the check of the flux calibration

def _log_ratio(wave, ratio, lo, hi):
    sel = (wave >= lo) & (wave <= hi) & np.isfinite(ratio) & (ratio > 0)
    return 100 * np.log(np.median(ratio[sel])) if sel.any() else np.nan


def compare_with_reference(ratios: dict, limit: float = CHECK_LIMIT) -> dict:
    """Each method's curve against the reference, per channel: level, shape and colour.

    Args:
        ratios: ``{channel: {method: (wave, ratio)}}``, ``ratio`` the method's curve over the reference
            (both with, or both without, the telluric absorption).
        limit: the largest shape and colour that pass.

    Returns:
        ``{channel: {method: dict(level, shape, colour, reason)}}``: ``level`` 100 ln of the median ratio in
        the band (:data:`CHECK_BANDS`), ``shape`` the level of the upper half of the band minus that of the
        lower half, ``colour`` the level minus the median level of the method's channels; ``reason`` is
        '' if the curve passes (or is missing), else 'shape', 'colour', 'shape, colour' or
        'not positive' (the median of the ratio is not above 0).
    """
    out, negative = {}, {}
    for channel, methods in ratios.items():
        lo, mid, hi = CHECK_BANDS[channel]
        out[channel] = {}
        for method, (wave, ratio) in methods.items():
            wave, ratio = np.asarray(wave, float), np.asarray(ratio, float)
            sel = (wave >= lo) & (wave <= hi) & np.isfinite(ratio)
            negative[channel, method] = sel.any() and np.median(ratio[sel]) <= 0
            out[channel][method] = dict(level=_log_ratio(wave, ratio, lo, hi),
                                        shape=_log_ratio(wave, ratio, mid, hi) - _log_ratio(wave, ratio, lo, mid))
    for method in {m for c in out.values() for m in c}:
        levels = [out[c][method]['level'] for c in out if method in out[c]]
        median = np.nanmedian(levels) if np.isfinite(levels).any() else np.nan
        for c in out:
            if method not in out[c]:
                continue
            row = out[c][method]
            row['colour'] = row['level'] - median
            reasons = [name for name in ('shape', 'colour') if np.isfinite(row[name]) and abs(row[name]) > limit]
            if negative[c, method]:
                reasons = ['not positive']
            row['reason'] = ', '.join(reasons)
    return out


def replacement(method: str, failed) -> str:
    """The method used instead of `method`: itself if it did not fail, else the first of
    :data:`CHECK_ORDER` that did not fail, else 'NONE'."""
    if method not in failed:
        return method
    for m in CHECK_ORDER:
        if m not in failed:
            return m
    return 'NONE'


# --- building a table

def table_file_name(drpver: str, date: Optional[datetime.date] = None) -> str:
    """``lvm-fluxref-drp<drpver>-<YYMMDD>.fits``, by default with today's date."""
    date = date or datetime.date.today()
    return f'lvm-fluxref-drp{drpver}-{date:%y%m%d}.fits'


def read_mod_curve(path: str) -> dict:
    """The MOD curve of one FFrame: channel, night, wavelengths, curve, and why it is not used ('' if it is)."""
    out = dict(path=path, channel='', mjd=-1, exptime=np.nan, wave=None, sens=None, reason='')
    try:
        with fits.open(path, memmap=False) as hdus:
            hdr = hdus[0].header
            out['channel'] = str(hdr.get('CCD', '')).strip()[:1].lower()
            out['mjd'] = night_of(hdr)
            out['exptime'] = float(hdr.get('EXPTIME', np.nan))
            wave = np.asarray(hdus['WAVE'].data, dtype=float)
            mod = hdus['FLUXCAL_MOD'].data
            names = [n for n in mod.columns.names if n not in ('mean', 'rms')]
            sens = np.asarray(mod['mean'], dtype=float)
            ngood = sum(np.isfinite(np.asarray(mod[n], dtype=float)).any() for n in names)
    except (OSError, KeyError, ValueError, TypeError) as e:
        out['reason'] = f'cannot read: {e}'[:80]
        return out
    out['wave'] = wave
    if out['channel'] not in CHANNELS:
        out['reason'] = f'no channel ({out["channel"]!r})'
    elif ngood < MIN_GOOD_STANDARDS:
        out['reason'] = f'{ngood} standards with a MOD sensitivity'
    elif not np.isfinite(sens).any() or not 0 < np.nanmean(sens) < MAX_MEAN_SENSITIVITY:
        out['reason'] = 'MOD mean sensitivity not positive or above the limit'
    else:
        out['sens'] = sens
    return out


def nightly_curves(rows: list) -> tuple:
    """The median MOD curve of each channel and night.

    Args:
        rows: :func:`read_mod_curve` results; those with a reason are left out.

    Returns:
        (waves {channel: wavelengths}, {channel: {night: (curve, number of frames)}})
    """
    waves, by_night = {}, {c: {} for c in CHANNELS}
    for r in rows:
        if r['reason'] or r['sens'] is None:
            continue
        c = r['channel']
        if c not in waves:
            waves[c] = r['wave']
        sens = r['sens']
        if len(r['wave']) != len(waves[c]) or not np.allclose(r['wave'], waves[c]):
            sens = np.interp(waves[c], r['wave'], sens, left=np.nan, right=np.nan)
        by_night[c].setdefault(r['mjd'], []).append(sens)
    medians = {c: {m: (np.nanmedian(np.vstack(v), axis=0), len(v)) for m, v in by_night[c].items()}
               for c in waves}
    return waves, medians


def smooth_nights(mjds, curves, breaks=DEFAULT_BREAKS, half_window=DEFAULT_HALF_WINDOW):
    """For each night, the median of the curves of the nights within `half_window` nights in its segment.

    Args:
        mjds: the nights, one per row of `curves`.
        curves: array (nights, wavelengths); a row of NaN is a night without a curve.

    Returns:
        array (nights, wavelengths), NaN for a night with no curve in its window.
    """
    mjds = np.asarray(mjds, dtype=int)
    curves = np.asarray(curves, dtype=float)
    seg = segment_of(mjds, breaks)
    has = np.isfinite(curves).any(axis=1)
    out = np.full_like(curves, np.nan)
    for k, m in enumerate(mjds):
        near = has & (seg == seg[k]) & (np.abs(mjds - m) <= half_window)
        if near.any():
            out[k] = np.nanmedian(curves[near], axis=0)
    return out


def reference_hdus(waves: dict, medians: dict, drpver: str, breaks=DEFAULT_BREAKS,
                   half_window=DEFAULT_HALF_WINDOW, built: str = '', exptime: Optional[float] = None) -> fits.HDUList:
    """The table: the primary header, one image of curves per channel (nights x wavelengths) with its
    wavelengths, and the nights with the number of frames per channel."""
    mjds = sorted({m for c in medians for m in medians[c]})
    primary = fits.PrimaryHDU()
    h = primary.header
    h['DRPVER'] = (drpver, 'DRP version of the FFrames')
    h['BREAKS'] = (','.join(str(int(b)) for b in sorted(breaks)), 'first nights of new segments')
    h['HALFWIN'] = (int(half_window), 'nights on each side in the median along time')
    h['MINSTD'] = (MIN_GOOD_STANDARDS, 'standard stars with a MOD sensitivity, at least')
    h['EXPTIME'] = ('all' if exptime is None else float(exptime), 'exposure time of the frames used (s)')
    h['BUILT'] = (built or datetime.date.today().isoformat(), 'date the table was built')
    h['NNIGHTS'] = (len(mjds), 'nights in the table')
    hdus = [primary]
    nights = Table({'MJD': np.array(mjds, dtype=np.int32)})
    for c in CHANNELS:
        if c not in waves:
            continue
        raw = np.full((len(mjds), len(waves[c])), np.nan)
        nframes = np.zeros(len(mjds), dtype=np.int32)
        for k, m in enumerate(mjds):
            if m in medians[c]:
                raw[k], nframes[k] = medians[c][m]
        smooth = smooth_nights(mjds, raw, breaks=breaks, half_window=half_window)
        hdus.append(fits.ImageHDU(smooth.astype(np.float32), name=f'SENS_{c.upper()}'))
        hdus.append(fits.ImageHDU(np.asarray(waves[c], dtype=np.float64), name=f'WAVE_{c.upper()}'))
        nights[f'NFRAMES_{c.upper()}'] = nframes
    hdus.append(fits.BinTableHDU(nights, name='NIGHTS'))
    return fits.HDUList(hdus)


def fframe_paths(drpall: Table, drpver: str, first_mjd: int = 0, last_mjd: int = 99999) -> list:
    """The FFrames of the exposures of a drpall, all three channels, those on disk."""
    from lvmdrp import path
    d = drpall[(np.asarray(drpall['mjd'], int) >= first_mjd) & (np.asarray(drpall['mjd'], int) <= last_mjd)]
    paths = []
    for r in d:
        for c in CHANNELS:
            p = path.full('lvm_frame', drpver=drpver, tileid=int(r['tileid']), mjd=int(r['mjd']),
                          expnum=int(r['expnum']), kind=f'FFrame-{c}')
            if os.path.isfile(p):
                paths.append(p)
    return paths


def read_drpall(path: str) -> Table:
    """A drpall file, FITS (extension ``DRP_ALL`` or the first table) or HDF5 (key ``summary``)."""
    if path.endswith('.h5'):
        import pandas as pd
        return Table.from_pandas(pd.read_hdf(path, 'summary'))
    try:
        return Table.read(path, hdu='DRP_ALL')
    except (KeyError, ValueError):
        return Table.read(path)


def build(drpver: str, first_mjd: int = 0, last_mjd: int = 99999, drpall_file: Optional[str] = None,
          paths: Optional[list] = None, breaks=DEFAULT_BREAKS, half_window: int = DEFAULT_HALF_WINDOW,
          output_name: Optional[str] = None, calib_dir: Optional[str] = None, n_jobs: int = 1,
          exptime: Optional[float] = None) -> str:
    """Build a reference table from the FFrames of a DRP version and write it into a calibration directory.

    Args:
        drpver: the DRP version whose FFrames are read.
        first_mjd, last_mjd: the nights to use, both included.
        drpall_file: the drpall file that lists the exposures; by default that of `drpver`.
        paths: the FFrames to read, instead of those of the drpall.
        breaks: the first nights of new segments.
        half_window: nights on each side in the median along time.
        output_name: the file name; by default :func:`table_file_name`.
        calib_dir: the calibration directory; by default the one in use.
        n_jobs: processes reading the FFrames.
        exptime: use only the frames of this exposure time (s); by default all.

    Returns:
        the path of the table. An existing table of that name is moved to ``<name>.old.fits``.
    """
    if paths is None:
        from lvmdrp.utils.metadata import drpall_path
        if drpall_file is None:
            drpall_file = drpall_path(drpver)
            if not os.path.isfile(drpall_file):
                drpall_file = os.path.splitext(drpall_file)[0] + '.h5'
        paths = fframe_paths(read_drpall(drpall_file), drpver, first_mjd, last_mjd)
        log.info(f'drpall {drpall_file}: {len(paths)} FFrames to read')
    if n_jobs > 1:
        with Pool(n_jobs) as pool:
            rows = pool.map(read_mod_curve, paths, chunksize=16)
    else:
        rows = [read_mod_curve(p) for p in paths]
    rows = [r for r in rows if first_mjd <= r['mjd'] <= last_mjd or r['reason']]
    if exptime is not None:
        for r in rows:
            if not r['reason'] and not np.isclose(r['exptime'], exptime):
                r['reason'] = f'exposure time not {exptime:g} s'
    used = sum(1 for r in rows if not r['reason'])
    log.info(f'{used} of {len(rows)} FFrames have a usable MOD curve')
    reasons = {}
    for r in rows:
        if r['reason']:
            key = r['reason'].split(':')[0] if r['reason'].startswith('cannot') else r['reason']
            reasons[key] = reasons.get(key, 0) + 1
    for k, n in sorted(reasons.items(), key=lambda x: -x[1]):
        log.info(f'  not used, {k}: {n}')
    waves, medians = nightly_curves(rows)
    if not waves:
        raise ValueError(f'no usable MOD curve in the {len(rows)} FFrames of {drpver}')
    hdus = reference_hdus(waves, medians, drpver, breaks=breaks, half_window=half_window, exptime=exptime)
    out = table_path(output_name or table_file_name(drpver), calib_dir=calib_dir)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.isfile(out):
        os.replace(out, os.path.splitext(out)[0] + '.old.fits')
    hdus.writeto(out)
    log.info(f'reference table {out}: {hdus[0].header["NNIGHTS"]} nights, channels '
             f'{", ".join(c for c in CHANNELS if c in waves)}')
    return out
