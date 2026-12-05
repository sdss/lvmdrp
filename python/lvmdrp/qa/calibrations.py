# encoding: utf-8
"""Data-quality tables of the calibration build.

Two tables, meant to find suspect frames and masters from numbers rather than figures:

- :func:`frame_qa_table`: one row per calibration frame and camera of an epoch built by a pipeline
  version, with the quality values that the reduction writes into the headers of the frame's
  ancillary and calibration files (overscan, gain and read noise per amplifier, fiber shift and
  width, wavelength and LSF fit RMS, twilight factors and gradient, ``DRPQUAL``, ``QAQUAL``). These
  values exist only in the per-frame files, so the table must be written before those are deleted.
- :func:`master_qa_table`: one row per master of every calibration epoch, with numbers measured
  from the master itself (bias level and noise per quadrant, trace positions and widths, wavelength
  and LSF at the reference column, twilight fiber flat statistics, bad fibers and pixels). It works
  on any calibration set, so masters made by different versions can be compared epoch by epoch.
"""

import os
import re
import warnings
from contextlib import contextmanager
from glob import glob

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table

from lvmdrp import log
from lvmdrp.core.constants import ARC_LAMPS, CAMERAS, CON_LAMPS, LVM_REFERENCE_COLUMN
from lvmdrp.qa.report import sandbox_qa_dir, version_qa_dir
from lvmdrp.utils.convert import tileid_grp


CALIB_TILEID = 11111

# quality keywords, after the camera or channel prefix ('B1 ' or 'B ') is taken off
QA_KEY_PATTERNS = [
    re.compile(r'^AMP[1-4] (OVERSCAN_MED|OVERSCAN_STD|GAIN|RDNOISE)$'),
    re.compile(r'^FIBER (SHIFT|CENT_(MIN|MAX|AVG|STD)|WIDTH_(MIN|MAX|AVG|STD))$'),
    re.compile(r'^WAVE (DISP|FWHM) RMS (MIN|MEDIAN|MAX)$'),
    re.compile(r'^FIBERFLAT (FACTOR|GCOEFF)\d+$'),
]
# keywords without a prefix
FRAME_KEYS = ['IMAGETYP', 'EXPTIME', 'MJD', 'SMJD', 'QAQUAL', 'DRPQUAL'] + CON_LAMPS + ARC_LAMPS
MASTER_KEYS = ['NFRAMES', 'DRPVER', 'COMMIT', 'DRPQUAL']

# per-frame file names: lvm-{kind}{imagetype}-{camera or channel}-{expnum}.fits (ancillary files), or
# lvm-{kind}-{camera}-{expnum}.fits (per-frame solutions in the calibration directories)
FRAME_FILE_RE = re.compile(r'^lvm-(?P<word>[a-z_]+)-(?P<cam>[brz][123]?)-(?P<expnum>\d{8})\.fits(\.gz)?$')
IMAGETYPES = ('bias', 'dark', 'flat', 'arc', 'object')
# order in which files of a frame are read; a value is taken from the first file that has it
KIND_ORDER = ['p', 'd', 'l', 'x', 'w', 'h', 'f']

# masters measured in master_qa_table: kind -> per camera (True) or per channel (False)
MASTER_KINDS = {
    'bias': True,
    'centroids': True,
    'sigmas': True,
    'wave': True,
    'lsf': True,
    'fiberflat_twilight': False,
}


def _qa_column(key):
    """Column name of a header keyword: lower case, spaces to underscores"""
    return key.lower().replace(' ', '_')


def header_qa_values(header, camera):
    """Quality values of one camera in a header.

    Parameters
    ----------
    header : astropy.io.fits.Header
        header to read
    camera : str
        camera, e.g. 'b1'; keywords prefixed with the camera ('B1 ...') or with its channel
        ('B ...') are read, those of other cameras are ignored

    Returns
    -------
    dict
        {column name: value} for the keywords of :data:`QA_KEY_PATTERNS` and :data:`FRAME_KEYS`
    """
    prefixes = (f'{camera.upper()} ', f'{camera[0].upper()} ')
    values = {}
    for key in header.keys():
        if key in FRAME_KEYS:
            values[_qa_column(key)] = header[key]
            continue
        for prefix in prefixes:
            if key.startswith(prefix):
                rest = key[len(prefix):]
                if any(p.match(rest) for p in QA_KEY_PATTERNS):
                    values[_qa_column(rest)] = header[key]
                break
    return values


def _classify(values, trace_nights, mjd):
    """Calibration kind of a frame from its image type and lamps, as in the metadata selection"""
    def on(lamp):
        value = values.get(lamp.lower(), 'OFF')
        return value is True or str(value).upper() in ('ON', 'TRUE', 'T')

    imagetyp = str(values.get('imagetyp', '')).lower()
    con = any(on(lamp) for lamp in CON_LAMPS)
    arc = any(on(lamp) for lamp in ARC_LAMPS)
    if imagetyp == 'bias':
        return 'bias'
    if con and not arc:
        return 'trace' if mjd in trace_nights else 'dome'
    if arc and not con:
        return 'wave'
    if imagetyp == 'flat' and not con and not arc:
        return 'twilight'
    return imagetyp or 'unknown'


def epoch_nights(epoch, epochs):
    """Nights of a calibration epoch, per calibration type.

    Parameters
    ----------
    epoch : int
        MJD of the calibration epoch
    epochs : dict
        epoch definitions, as loaded by :func:`lvmdrp.functions.run_calseq.load_epochs_file`

    Returns
    -------
    dict[str, list[int]]
        {calibration type: MJDs}
    """
    from lvmdrp.functions.run_calseq import get_epoch
    nights = get_epoch(mjd=epoch, epochs=epochs, epochs_kind='calibration')
    return {flavor: sorted(int(m) for m in (mjds if isinstance(mjds, (list, tuple)) else [mjds]))
            for flavor, mjds in nights.items()}


def night_dir(drpver, mjd, redux_dir=None):
    """Directory of a night of calibration frames in the reductions of a pipeline version"""
    redux_dir = redux_dir or os.getenv('LVM_SPECTRO_REDUX', '.')
    return os.path.join(redux_dir, drpver, tileid_grp(CALIB_TILEID), str(CALIB_TILEID), str(mjd))


def _frame_files(dirs):
    """Per-frame files found in some directories: {(expnum, camera or channel): {kind: path}}"""
    files = {}
    for d in dirs:
        for path in sorted(glob(os.path.join(d, 'lvm-*.fits*'))):
            m = FRAME_FILE_RE.match(os.path.basename(path))
            if m is None:
                continue
            word = m['word']
            imagetype = next((t for t in IMAGETYPES if word.endswith(t)), None)
            kind = word[:-len(imagetype)] if imagetype and word != imagetype else word
            key = (int(m['expnum']), m['cam'])
            files.setdefault(key, {}).setdefault(kind, path)
    return files


def frame_qa_table(epoch, drpver, epochs=None, epochs_path=None, redux_dir=None, cameras=CAMERAS):
    """Quality values of every calibration frame of an epoch, one row per frame and camera.

    The frames are those with a preprocessed (``p``) file in the ancillary directory of any night
    of the epoch. For each, the headers of all its per-frame files (ancillary ``p``, ``d``, ``l``,
    ``x``, ``w``, ``h``, the channel's ``f`` twilight flat, and the per-frame wavelength and LSF
    solutions in the calibration directories) are read, and the quality keywords of the camera
    are collected; a value is taken from the first file that has it, in the order of
    :data:`KIND_ORDER`, then the rest.

    Parameters
    ----------
    epoch : int
        MJD of the calibration epoch
    drpver : str
        pipeline version of the build
    epochs : dict, optional
        epoch definitions; by default loaded from ``epochs_path``
    epochs_path : str, optional
        calibration epochs file; by default the one in lvmcore
    redux_dir : str, optional
        reductions root directory; by default ``$LVM_SPECTRO_REDUX``
    cameras : list[str], optional
        cameras to include

    Returns
    -------
    pandas.DataFrame
        one row per frame and camera, sorted by exposure and camera, with ``epoch``, ``night``,
        ``expnum``, ``camera``, ``calib`` (bias, trace, dome, wave or twilight, from the image
        type and lamps), ``files`` (the kinds of file found), and one column per quality keyword
    """
    if epochs is None:
        from lvmdrp.functions.run_calseq import load_epochs_file
        epochs = load_epochs_file('calibration', epochs_path=epochs_path, verbose=False)
    nights = epoch_nights(epoch, epochs)
    all_nights = sorted(set(m for mjds in nights.values() for m in mjds))
    trace_nights = set(nights.get('trace', []))
    epoch_calib = os.path.join(night_dir(drpver, epoch, redux_dir), 'calib')

    rows = []
    for mjd in all_nights:
        ndir = night_dir(drpver, mjd, redux_dir)
        files = _frame_files([os.path.join(ndir, 'ancillary'), os.path.join(ndir, 'calib'), epoch_calib])
        frames = sorted((expnum, cam) for (expnum, cam), kinds in files.items() if 'p' in kinds and cam in cameras)
        log.info(f'night {mjd}: {len(frames)} calibration frames with a p file')
        for expnum, camera in frames:
            kinds = dict(files[(expnum, camera)])
            for kind, path in files.get((expnum, camera[0]), {}).items():
                kinds.setdefault(kind, path)
            order = [k for k in KIND_ORDER if k in kinds] + sorted(k for k in kinds if k not in KIND_ORDER)
            row = {}
            for kind in order:
                try:
                    header = fits.getheader(kinds[kind], 0)
                except (OSError, ValueError) as e:
                    log.warning(f'cannot read {kinds[kind]}: {e}')
                    continue
                for col, value in header_qa_values(header, camera).items():
                    row.setdefault(col, value)
            row = {'epoch': epoch, 'night': mjd, 'expnum': expnum, 'camera': camera,
                   'calib': _classify(row, trace_nights, mjd), 'files': ','.join(order), **row}
            rows.append(row)
    table = pd.DataFrame(rows)
    if len(table):
        table = table.sort_values(['expnum', 'camera']).reset_index(drop=True)
    return table


def master_path(epoch, kind, camera, calib_dir=None, drpver=None, redux_dir=None):
    """Path of a master of a calibration epoch.

    From the reductions of a pipeline version (``drpver``) when given, else from a calibration set
    (``calib_dir``, by default ``$LVM_MASTER_DIR``).

    Parameters
    ----------
    epoch : int
        MJD of the calibration epoch
    kind : str
        kind of master, e.g. 'bias' or 'fiberflat_twilight'
    camera : str
        camera (e.g. 'b1'), or channel for fiber flats
    calib_dir : str, optional
        calibration set directory, with one directory per epoch
    drpver : str, optional
        pipeline version whose masters are used instead
    redux_dir : str, optional
        reductions root directory for ``drpver``

    Returns
    -------
    str
        path of the master (it may not exist)
    """
    name = f'lvm-m{kind}-{camera}.fits'
    if drpver is not None:
        return os.path.join(night_dir(drpver, epoch, redux_dir), 'calib', name)
    calib_dir = calib_dir or os.getenv('LVM_MASTER_DIR', '.')
    return os.path.join(calib_dir, str(epoch), name)


@contextmanager
def _quiet():
    """Silence the warnings of NaN-only slices"""
    with warnings.catch_warnings(), np.errstate(all='ignore'):
        warnings.simplefilter('ignore', RuntimeWarning)
        yield


def _robust_std(x):
    """Standard deviation from the median absolute deviation"""
    return 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x))) if x.size else np.nan


def _masked(hdul, name='PRIMARY'):
    """Data of an extension with the BADPIX pixels as NaN"""
    data = np.asarray(hdul[name].data, dtype='float64')
    if 'BADPIX' in hdul:
        data = np.where(np.asarray(hdul['BADPIX'].data, dtype=bool), np.nan, data)
    return data


def _column_stats(data, ref_column, half_width=5):
    """Median over a few columns around the reference column, per fiber (row)"""
    ncols = data.shape[1]
    ref = min(max(ref_column, half_width), ncols - half_width - 1)
    with _quiet():
        return np.nanmedian(data[:, ref - half_width:ref + half_width + 1], axis=1)


def _measure_bias(hdul, ref_column):
    data = _masked(hdul)
    ny, nx = data.shape
    out = {'bad_pix_frac': float(np.isnan(data).mean())}
    quads = {'ll': data[:ny // 2, :nx // 2], 'lr': data[:ny // 2, nx // 2:],
             'ul': data[ny // 2:, :nx // 2], 'ur': data[ny // 2:, nx // 2:]}
    with _quiet():
        for q, d in quads.items():
            d = d[np.isfinite(d)]
            out[f'level_{q}'] = float(np.nanmedian(d)) if d.size else np.nan
            out[f'noise_{q}'] = float(_robust_std(d))
    return out


def _fiber_stats(values, prefix):
    good = np.isfinite(values)
    out = {'nfibers': int(values.size), 'bad_fibers': int((~good).sum())}
    with _quiet():
        out[f'{prefix}_median'] = float(np.nanmedian(values)) if good.any() else np.nan
        out[f'{prefix}_p05'] = float(np.nanpercentile(values, 5)) if good.any() else np.nan
        out[f'{prefix}_p95'] = float(np.nanpercentile(values, 95)) if good.any() else np.nan
    return out


def _measure_centroids(hdul, ref_column):
    cent = _column_stats(_masked(hdul), ref_column)
    out = _fiber_stats(cent, 'cent')
    good = np.where(np.isfinite(cent))[0]
    out['cent_first'] = float(cent[good[0]]) if good.size else np.nan
    out['cent_last'] = float(cent[good[-1]]) if good.size else np.nan
    with _quiet():
        out['cent_spacing'] = float(np.nanmedian(np.diff(cent))) if good.size > 1 else np.nan
    return out


def _measure_sigmas(hdul, ref_column):
    return _fiber_stats(_column_stats(_masked(hdul), ref_column), 'sigma')


def _measure_wave(hdul, ref_column):
    data = _masked(hdul)
    out = _fiber_stats(_column_stats(data, ref_column), 'wave')
    with _quiet():
        disp = _column_stats(np.gradient(data, axis=1), ref_column)
        out['disp_median'] = float(np.nanmedian(disp)) if np.isfinite(disp).any() else np.nan
    return out


def _measure_lsf(hdul, ref_column):
    return _fiber_stats(_column_stats(_masked(hdul), ref_column), 'fwhm')


def _measure_fiberflat(hdul, ref_column):
    data = _masked(hdul)
    with _quiet():
        fiber = np.nanmedian(data, axis=1)
    out = {'nfibers': int(fiber.size), 'bad_fibers': int((~np.isfinite(fiber)).sum())}
    if 'SLITMAP' in hdul:
        slitmap = hdul['SLITMAP'].data
        status = np.asarray(slitmap['fibstatus'])
        sci = (np.char.strip(np.asarray(slitmap['telescope']).astype(str)) == 'Sci') & (status == 0)
        out['fibstatus_bad'] = int((status != 0).sum())
    else:
        sci = np.isfinite(fiber)
    f = fiber[sci & np.isfinite(fiber)]
    with _quiet():
        out['sci_median'] = float(np.median(f)) if f.size else np.nan
        out['sci_scatter'] = float(_robust_std(f)) if f.size else np.nan
        out['sci_low'] = int((f < 0.5 * np.median(f)).sum()) if f.size else 0
    return out


MEASURE = {
    'bias': _measure_bias,
    'centroids': _measure_centroids,
    'sigmas': _measure_sigmas,
    'wave': _measure_wave,
    'lsf': _measure_lsf,
    'fiberflat_twilight': _measure_fiberflat,
}


def measure_master(path, kind, camera, ref_column=LVM_REFERENCE_COLUMN):
    """Quality numbers of one master, measured from its data and read from its header.

    Parameters
    ----------
    path : str
        path of the master
    kind : str
        kind of master, one of :data:`MASTER_KINDS`
    camera : str
        camera, or channel for fiber flats
    ref_column : int, optional
        column at which the trace, wavelength and LSF solutions are measured

    Returns
    -------
    dict
        the numbers measured (see the ``_measure_*`` functions), the keywords of
        :data:`MASTER_KEYS`, and for the wavelength and fiber flat masters their RMS and
        factor and gradient keywords (:data:`QA_KEY_PATTERNS`)
    """
    with fits.open(path, memmap=True) as hdul:
        header = hdul[0].header
        out = {_qa_column(k): header[k] for k in MASTER_KEYS if k in header}
        qa = header_qa_values(header, camera if len(camera) == 2 else camera + '1')
        out.update({k: v for k, v in qa.items() if k.startswith(('wave_', 'fiberflat_'))})
        out.update(MEASURE[kind](hdul, ref_column))
    return out


def master_qa_table(epochs, calib_dir=None, drpver=None, redux_dir=None, kinds=None, cameras=CAMERAS,
                    ref_column=LVM_REFERENCE_COLUMN):
    """Quality numbers of the masters of the calibration epochs, one row per epoch, kind and camera.

    Parameters
    ----------
    epochs : iterable of int
        MJDs of the calibration epochs
    calib_dir : str, optional
        calibration set directory; by default ``$LVM_MASTER_DIR``
    drpver : str, optional
        pipeline version whose masters are measured instead
    redux_dir : str, optional
        reductions root directory for ``drpver``
    kinds : list[str], optional
        kinds of master; by default all of :data:`MASTER_KINDS`
    cameras : list[str], optional
        cameras to include (their channels for the fiber flats)
    ref_column : int, optional
        column at which the trace, wavelength and LSF solutions are measured

    Returns
    -------
    pandas.DataFrame
        one row per epoch, kind and camera (or channel) with a master, with ``epoch``, ``kind``,
        ``camera``, ``path`` and the numbers of :func:`measure_master`
    """
    kinds = kinds or list(MASTER_KINDS)
    channels = sorted({c[0] for c in cameras}, key='brz'.index)
    rows = []
    for epoch in sorted(epochs):
        for kind in kinds:
            for cam in (cameras if MASTER_KINDS[kind] else channels):
                path = master_path(epoch, kind, cam, calib_dir=calib_dir, drpver=drpver, redux_dir=redux_dir)
                if not os.path.isfile(path):
                    continue
                try:
                    values = measure_master(path, kind, cam, ref_column=ref_column)
                except (OSError, ValueError, KeyError) as e:
                    log.warning(f'cannot measure {path}: {e}')
                    continue
                rows.append({'epoch': epoch, 'kind': kind, 'camera': cam, 'path': path, **values})
        log.info(f'epoch {epoch}: {sum(r["epoch"] == epoch for r in rows)} masters measured')
    return pd.DataFrame(rows)


def write_qa_table(table, path, overwrite=True):
    """Write a QA table as a FITS binary table.

    Missing values are NaN in number columns and empty in text columns.

    Parameters
    ----------
    table : pandas.DataFrame
        the table
    path : str
        output path
    overwrite : bool, optional
        overwrite an existing file
    """
    table = table.copy()
    for col in table.columns:
        if table[col].dtype == object:
            numeric = pd.to_numeric(table[col], errors='coerce')
            if numeric.notna().sum() == table[col].notna().sum() and table[col].notna().any() \
                    and not table[col].map(lambda v: isinstance(v, (str, bool, np.bool_))).any():
                table[col] = numeric
            else:
                table[col] = table[col].map(lambda v: '' if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Table.from_pandas(table).write(path, overwrite=overwrite)
    log.info(f'wrote {len(table)} rows to {path}')


def frame_qa_path(epoch, drpver, redux_dir=None):
    """Default path of the frame table: the calibration directory of the epoch.

    Named ``lvm-qa_frames-{epoch}.fits``, which the tagging of masters (``lvm-m*``) does not copy.
    """
    return os.path.join(night_dir(drpver, epoch, redux_dir), 'calib', f'lvm-qa_frames-{epoch}.fits')


def master_qa_path(calib_dir=None, drpver=None, redux_dir=None):
    """Default path of the master table: ``qa/calib`` of the version, or of the calibration set"""
    if drpver is not None:
        return os.path.join(version_qa_dir(drpver, 'calib', 'masters', redux_dir=redux_dir), 'lvm-qa_masters.fits')
    return os.path.join(sandbox_qa_dir('calib', 'masters', master_dir=calib_dir), 'lvm-qa_masters.fits')
