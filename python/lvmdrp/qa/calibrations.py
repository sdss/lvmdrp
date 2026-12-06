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

Checks on the tables, written into a short summary per epoch (:func:`epoch_summary`) or for all
the epochs of a master table (:func:`set_summary`):

- :func:`check_masters`: masters that differ from those of the neighbouring epochs, both earlier
  and later ones, so that a lasting change of the instrument (a step) is not taken for an outlier.
- :func:`check_frames`: frames that differ from the other frames of the same kind and camera of
  the epoch, and frames the pipeline flagged (``DRPQUAL``) or the observers did not mark good.

Figures of a master table (:func:`plot_master_checks`): the main quantities against epoch, every
quantity of each kind of master, and a map of where the checks fired.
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

# columns of the master table compared with the neighbouring epochs, per kind of master
MASTER_CHECKS = {
    'bias': ['level_ll', 'level_lr', 'level_ul', 'level_ur', 'noise_ll', 'noise_lr', 'noise_ul', 'noise_ur',
             'bad_pix_frac'],
    'centroids': ['cent_median', 'cent_first', 'cent_last', 'cent_spacing', 'bad_fibers'],
    'sigmas': ['sigma_median', 'sigma_p05', 'sigma_p95', 'bad_fibers'],
    'wave': ['wave_median', 'disp_median', 'bad_fibers'],
    'lsf': ['fwhm_median', 'fwhm_p05', 'fwhm_p95', 'bad_fibers'],
    'fiberflat_twilight': ['sci_median', 'sci_scatter', 'sci_low', 'bad_fibers'],
}
# smallest change of a master worth reporting, whatever the scatter between epochs (units of the
# column: electrons for the bias, pixels for traces, Angstrom for wavelength and LSF); chosen on the
# 1.3.2 masters of all epochs
MASTER_MIN_CHANGE = {
    'level_ll': 0.3, 'level_lr': 0.3, 'level_ul': 0.3, 'level_ur': 0.3,
    'noise_ll': 0.1, 'noise_lr': 0.1, 'noise_ul': 0.1, 'noise_ur': 0.1, 'bad_pix_frac': 0.001,
    'cent_median': 0.5, 'cent_first': 0.5, 'cent_last': 0.5, 'cent_spacing': 0.02,
    'sigma_median': 0.03, 'sigma_p05': 0.03, 'sigma_p95': 0.03,
    'wave_median': 0.5, 'disp_median': 0.005, 'fwhm_median': 0.05, 'fwhm_p05': 0.05, 'fwhm_p95': 0.05,
    'sci_median': 0.01, 'sci_scatter': 0.005, 'sci_low': 2, 'bad_fibers': 2,
}
# columns of the frame table compared between the frames of an epoch, and the smallest change worth
# reporting; the overscan level drifts by up to about 5 ADU between the frames of an epoch (frame
# tables of the 60465 and 60511 builds), which is harmless since the overscan is subtracted; the
# spectrograph factors fitted to each twilight differ by up to 1.7% between the twilights of an epoch
# (mostly the twilight sky, and removed before the twilights are combined), so 3% is listed
FRAME_CHECKS = [
    (re.compile(r'^amp[1-4]_overscan_med$'), 10.0),
    (re.compile(r'^amp[1-4]_overscan_std$'), 0.3),
    (re.compile(r'^amp[1-4]_rdnoise$'), 0.3),
    (re.compile(r'^amp[1-4]_gain$'), 0.05),
    (re.compile(r'^fiber_shift$'), 0.3),
    (re.compile(r'^fiber_cent_(min|max|avg)$'), 0.5),
    (re.compile(r'^fiber_width_(min|max|avg)$'), 0.05),
    (re.compile(r'^wave_(disp|fwhm)_rms_(min|median|max)$'), 0.0),
    (re.compile(r'^fiberflat_factor\d+$'), 0.03),
]
# fewest frames of a kind and camera for the frames to be compared with each other
MIN_FRAMES = 4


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
        ('B ...') are read, in either case (some steps write 'b FIBERFLAT ...'), and those of
        other cameras are ignored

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
        # astropy keeps the case of HIERARCH keywords
        upper = key.upper()
        for prefix in prefixes:
            if upper.startswith(prefix):
                rest = upper[len(prefix):]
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
        epoch definitions, as loaded by :func:`lvmdrp.functions.run_calseq.load_epochs_file`; an
        epoch not in them has its own MJD as the night of every type, as in the build

    Returns
    -------
    dict[str, list[int]]
        {calibration type: MJDs}
    """
    from lvmdrp.functions.run_calseq import get_epoch
    # as the build does: an MJD that is not in the epochs is its own night for every type
    nights = get_epoch(mjd=epoch, epochs=epochs, epochs_kind='calibration', error_on_missing_mjd=False)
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
        type and lamps), ``files`` (the kinds of file found), ``unread`` (those that could not be
        read), and one column per quality keyword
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
            row, unread = {}, []
            for kind in order:
                try:
                    header = fits.getheader(kinds[kind], 0)
                except (OSError, ValueError) as e:
                    log.warning(f'cannot read {kinds[kind]}: {e}')
                    unread.append(kind)
                    continue
                for col, value in header_qa_values(header, camera).items():
                    row.setdefault(col, value)
            row = {'epoch': epoch, 'night': mjd, 'expnum': expnum, 'camera': camera,
                   'calib': _classify(row, trace_nights, mjd), 'files': ','.join(order),
                   'unread': ','.join(unread), **row}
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


def _decode(table):
    """Text columns as str (FITS tables read back as bytes)"""
    table = table.copy()
    for col in table.columns:
        if table[col].dtype == object:
            table[col] = table[col].map(lambda v: v.decode() if isinstance(v, bytes) else v)
    return table


def master_departures(table, nsigma=5.0, neighbours=3, min_change=None):
    """How far every master departs from those of the neighbouring epochs.

    For each kind, camera and column of :data:`MASTER_CHECKS`, each epoch is compared with the
    median of the `neighbours` epochs before it and, separately, of those after it. The threshold is
    `nsigma` times the typical scatter between consecutive epochs (robust, over all epochs), and at
    least the column's smallest change (:data:`MASTER_MIN_CHANGE`). The score is the smaller of the
    two differences in units of the threshold, or 0 if they have opposite signs; a master is an
    outlier if its score is above 1. The first and last epochs have one side only (``one_sided``).

    Parameters
    ----------
    table : pandas.DataFrame
        a master table (:func:`master_qa_table`)
    nsigma : float, optional
        threshold in units of the scatter between consecutive epochs
    neighbours : int, optional
        epochs on each side forming the reference (odd, so that one outlier among them does
        not move their median)
    min_change : dict, optional
        smallest change per column, replacing those of :data:`MASTER_MIN_CHANGE`

    Returns
    -------
    pandas.DataFrame
        one row per epoch, kind, camera and column: ``value``, ``before`` and ``after`` (medians of
        the neighbouring epochs, NaN for a missing side), ``threshold``, ``nsigma`` (the smaller
        difference over the scatter), ``score``, ``one_sided`` and ``outlier``
    """
    min_change = {**MASTER_MIN_CHANGE, **(min_change or {})}
    rows = []
    for (kind, camera), group in _decode(table).groupby(['kind', 'camera']):
        group = group.sort_values('epoch').reset_index(drop=True)
        for col in MASTER_CHECKS.get(kind, []):
            if col not in group:
                continue
            values = pd.to_numeric(group[col], errors='coerce').to_numpy(dtype=float)
            good = np.where(np.isfinite(values))[0]
            if good.size < 3:
                continue
            with _quiet():
                scale = _robust_std(np.diff(values[good])) / np.sqrt(2)
            threshold = max(nsigma * scale if np.isfinite(scale) else 0.0, min_change.get(col, 0.0))
            for pos, i in enumerate(good):
                before = good[max(0, pos - neighbours):pos]
                after = good[pos + 1:pos + 1 + neighbours]
                ref_before = float(np.median(values[before])) if before.size else np.nan
                ref_after = float(np.median(values[after])) if after.size else np.nan
                diffs = [values[i] - r for r in (ref_before, ref_after) if np.isfinite(r)]
                diff = min(diffs, key=abs)
                if len({np.sign(d) for d in diffs}) != 1:
                    score = 0.0
                elif threshold > 0:
                    score = abs(diff) / threshold
                else:
                    score = np.inf if diff != 0 else 0.0
                rows.append({'epoch': int(group.epoch[i]), 'kind': kind, 'camera': camera, 'column': col,
                             'value': float(values[i]), 'before': ref_before, 'after': ref_after,
                             'threshold': threshold, 'nsigma': diff / scale if scale > 0 else np.inf,
                             'score': score, 'one_sided': len(diffs) == 1, 'outlier': score > 1})
    columns = ['epoch', 'kind', 'camera', 'column', 'value', 'before', 'after', 'threshold', 'nsigma',
               'score', 'one_sided', 'outlier']
    return pd.DataFrame(rows, columns=columns)


def check_masters(table, epochs=None, nsigma=5.0, neighbours=3, min_change=None):
    """Masters that differ from those of the neighbouring epochs.

    For each kind, camera and column of :data:`MASTER_CHECKS`, each epoch is compared with the
    median of the `neighbours` epochs before it and, separately, of those after it. It is an
    outlier if it differs from both, in the same direction, by more than the threshold: `nsigma`
    times the typical scatter between consecutive epochs (robust, over all epochs), and at least
    the column's smallest change (:data:`MASTER_MIN_CHANGE`). A lasting change of the instrument
    differs from one side only, so it is not reported. The first and last epochs have one side
    only; they are reported against it and marked ``one_sided``, since there an outlier cannot be
    told from a step.

    Parameters
    ----------
    table : pandas.DataFrame
        a master table (:func:`master_qa_table`), with as many epochs as possible: the epochs
        not checked are the reference
    epochs : iterable of int, optional
        epochs to report; by default all
    nsigma : float, optional
        threshold in units of the scatter between consecutive epochs
    neighbours : int, optional
        epochs on each side forming the reference (odd, so that one outlier among them does
        not move their median)
    min_change : dict, optional
        smallest change per column, replacing those of :data:`MASTER_MIN_CHANGE`

    Returns
    -------
    pandas.DataFrame
        one row per outlier: ``epoch``, ``kind``, ``camera``, ``column``, ``value``, ``before``
        and ``after`` (medians of the neighbouring epochs, NaN for a missing side), ``threshold``,
        ``nsigma`` (the smaller difference over the scatter) and ``one_sided``
    """
    departures = master_departures(table, nsigma=nsigma, neighbours=neighbours, min_change=min_change)
    outliers = departures[departures.outlier]
    if epochs is not None:
        outliers = outliers[outliers.epoch.isin(list(epochs))]
    columns = ['epoch', 'kind', 'camera', 'column', 'value', 'before', 'after', 'threshold', 'nsigma',
               'one_sided']
    return outliers[columns].reset_index(drop=True)


def check_frames(table, nsigma=5.0, min_frames=MIN_FRAMES):
    """Frames that differ from the other frames of the same kind and camera of the epoch.

    For each calibration kind (``calib``), camera and column of :data:`FRAME_CHECKS`, a frame is
    an outlier if it differs from the median of the other frames by more than `nsigma` times their
    robust scatter and by at least the column's smallest change. Kinds with fewer than
    `min_frames` frames of a camera are not compared. Frames with ``DRPQUAL`` not 0, or ``QAQUAL``
    other than GOOD, are reported too (column ``drpqual`` or ``qaqual``).

    Parameters
    ----------
    table : pandas.DataFrame
        a frame table (:func:`frame_qa_table`)
    nsigma : float, optional
        threshold in units of the scatter of the frames
    min_frames : int, optional
        fewest frames of a kind and camera to compare them

    Returns
    -------
    pandas.DataFrame
        one row per outlier: ``expnum``, ``night``, ``calib``, ``camera``, ``column``, ``value``,
        ``reference`` (median of the other frames), ``threshold`` and ``nsigma``
    """
    table = _decode(table)
    rows = []
    for (calib, camera), group in table.groupby(['calib', 'camera']):
        group = group.reset_index(drop=True)
        for col in group.columns:
            minimum = next((m for pattern, m in FRAME_CHECKS if pattern.match(col)), None)
            if minimum is None or len(group) < min_frames:
                continue
            values = pd.to_numeric(group[col], errors='coerce').to_numpy(dtype=float)
            for i in np.where(np.isfinite(values))[0]:
                others = np.delete(values, i)
                others = others[np.isfinite(others)]
                if others.size < min_frames - 1:
                    continue
                reference = float(np.median(others))
                scale = _robust_std(others)
                threshold = max(nsigma * scale, minimum)
                diff = values[i] - reference
                if abs(diff) > threshold:
                    rows.append({'expnum': int(group.expnum[i]), 'night': int(group.night[i]), 'calib': calib,
                                 'camera': camera, 'column': col, 'value': float(values[i]),
                                 'reference': reference, 'threshold': threshold,
                                 'nsigma': diff / scale if scale > 0 else np.inf})
    flagged = {}
    if 'drpqual' in table:
        flagged['drpqual'] = pd.to_numeric(table.drpqual, errors='coerce').fillna(0) != 0
    if 'qaqual' in table:
        qaqual = table.qaqual.fillna('').astype(str).str.strip()
        flagged['qaqual'] = (qaqual != '') & (qaqual != 'GOOD')
    for flag, bad in flagged.items():
        if bad.any():
            for _, frame in table[bad].iterrows():
                rows.append({'expnum': int(frame.expnum), 'night': int(frame.night), 'calib': frame.calib,
                             'camera': frame.camera, 'column': flag, 'value': frame[flag],
                             'reference': np.nan, 'threshold': np.nan, 'nsigma': np.nan})
    columns = ['expnum', 'night', 'calib', 'camera', 'column', 'value', 'reference', 'threshold', 'nsigma']
    return pd.DataFrame(rows, columns=columns)


def _number(value):
    return f'{value:.4g}' if isinstance(value, (float, np.floating)) and np.isfinite(value) else str(value)


def _master_lines(outliers):
    """One line per master outlier"""
    lines = []
    for _, o in outliers.sort_values(['kind', 'camera', 'column']).iterrows():
        sides = ', '.join(f'{name} {_number(o[name])}' for name in ('before', 'after') if np.isfinite(o[name]))
        lines.append(f'  {o.kind} {o.camera} {o.column}: {_number(o.value)} ({sides}; '
                     f'{_number(o.nsigma)} sigma{"; one-sided, may be a step" if o.one_sided else ""})')
    return lines


def set_summary(table, master_outliers, label=None):
    """Text summary of the master checks of all the epochs of a master table.

    The number of masters and outliers of each epoch first, then the outliers of each epoch that
    has any, one per line as in :func:`epoch_summary`.

    Parameters
    ----------
    table : pandas.DataFrame
        the master table that was checked
    master_outliers : pandas.DataFrame
        result of :func:`check_masters` on all its epochs
    label : str, optional
        pipeline version or calibration set, for the title

    Returns
    -------
    str
        the summary
    """
    epochs = sorted(int(e) for e in table.epoch.unique())
    title = f'Data quality of the masters of {len(epochs)} calibration epochs' + (f' ({label})' if label else '')
    one_sided = master_outliers.one_sided.astype(bool)
    lines = [title, '=' * len(title), '',
             (f'{len(table)} masters, {len(master_outliers)} outliers ({int(one_sided.sum())} one-sided, '
              f'in the first and last epochs, where an outlier cannot be told from a step)'), '',
             'epoch   masters  two-sided  one-sided   (outliers)']
    for epoch in epochs:
        mine = master_outliers.epoch == epoch
        lines.append(f'{epoch}  {int((table.epoch == epoch).sum()):7d}  {int((mine & ~one_sided).sum()):9d}  '
                     f'{int((mine & one_sided).sum()):9d}')
    for epoch in epochs:
        outliers = master_outliers[master_outliers.epoch == epoch]
        if len(outliers):
            lines.extend(['', f'{epoch}: {len(outliers)} outliers'] + _master_lines(outliers))
    return '\n'.join(lines) + '\n'


def epoch_summary(epoch, master_outliers=None, frame_outliers=None, n_masters=None, n_frames=None,
                  reference_epochs=None, label=None, notes=None):
    """Text summary of the checks of a calibration epoch: the outliers found, one per line.

    Parameters
    ----------
    epoch : int
        MJD of the calibration epoch
    master_outliers, frame_outliers : pandas.DataFrame, optional
        results of :func:`check_masters` and :func:`check_frames`; None if not checked
    n_masters, n_frames : int, optional
        number of masters and frames checked
    reference_epochs : list[int], optional
        epochs the masters were compared with
    label : str, optional
        pipeline version or calibration set, for the title
    notes : list[str], optional
        lines put under the title, e.g. where the frame table came from

    Returns
    -------
    str
        the summary
    """
    title = f'Data quality of calibration epoch {epoch}' + (f' ({label})' if label else '')
    lines = [title, '=' * len(title), ''] + (list(notes) + [''] if notes else [])
    if master_outliers is None:
        lines.append('masters: not checked')
    else:
        near = ''
        if reference_epochs:
            ref = sorted(e for e in reference_epochs if e != epoch)
            near = f', against {len(ref)} other epochs ({ref[0]} to {ref[-1]})' if ref else ''
        lines.append(f'masters: {n_masters if n_masters is not None else "?"} checked{near}; '
                     f'{len(master_outliers)} outliers')
        lines.extend(_master_lines(master_outliers))
    lines.append('')
    if frame_outliers is None:
        lines.append('frames: not checked')
    else:
        lines.append(f'frames: {n_frames if n_frames is not None else "?"} checked; {len(frame_outliers)} outliers')
        for _, o in frame_outliers.sort_values(['calib', 'camera', 'expnum', 'column']).iterrows():
            ref = '' if not np.isfinite(o.reference) else f' (others {_number(o.reference)}; {_number(o.nsigma)} sigma)'
            lines.append(f'  {o.calib} {o.camera} {o.expnum} (night {o.night}) {o.column}: {_number(o.value)}{ref}')
    return '\n'.join(lines) + '\n'


def missing_frames(table, chosen):
    """Frames chosen by the build whose quality values are not all in the frame table.

    Parameters
    ----------
    table : pandas.DataFrame
        a frame table (:func:`frame_qa_table`)
    chosen : dict[str, pandas.DataFrame or None]
        {calibration type: the frames the build chose for it}, as returned by the steps of the
        long-term build (one row per exposure and camera, with ``expnum`` and ``camera``); None for
        a step that did not list its frames

    Returns
    -------
    pandas.DataFrame
        one row per missing frame: ``calib``, ``expnum``, ``camera`` and ``reason`` ('no row', the
        frame has no row in the table; 'unreadable: <kinds>', some of its files could not be read;
        'frames not listed', for a step that did not list its frames, with expnum and camera empty)
    """
    rows = []
    found = {}
    if len(table):
        for _, r in table.iterrows():
            found[(int(r.expnum), str(r.camera))] = str(r.get('unread', '') or '')
    for calib, frames in chosen.items():
        if frames is None:
            rows.append({'calib': calib, 'expnum': None, 'camera': None, 'reason': 'frames not listed'})
            continue
        pairs = sorted({(int(e), str(c)) for e, c in zip(frames.expnum, frames.camera)})
        for expnum, camera in pairs:
            if (expnum, camera) not in found:
                rows.append({'calib': calib, 'expnum': expnum, 'camera': camera, 'reason': 'no row'})
            elif found[(expnum, camera)]:
                rows.append({'calib': calib, 'expnum': expnum, 'camera': camera,
                             'reason': f'unreadable: {found[(expnum, camera)]}'})
    return pd.DataFrame(rows, columns=['calib', 'expnum', 'camera', 'reason'])


# ancillary files kept when the others are deleted (kind + image type of the file name): the
# per-exposure fiber flats (fflat) and the extracted arcs (xarc), which long-term
# --remeasure-arcs and the wavelength QA reuse
KEEP_ANCILLARY = ('fflat', 'xarc')


def delete_ancillary_files(epoch, drpver, chosen, epochs=None, redux_dir=None, list_path=None):
    """Delete the ancillary files of the frames an epoch build chose, except those kept.

    Only files named like a frame's ancillary files (``lvm-<kind><imagetype>-<camera or
    channel>-<expnum>.fits``) of a chosen frame, in the ``ancillary`` folders of the epoch's
    nights, are deleted; the per-exposure fiber flats (``fflat``) and the extracted arcs (``xarc``)
    are kept (:data:`KEEP_ANCILLARY`), and so is everything else (figures, other frames' files).
    Call it only once the frame table of the epoch is complete (:func:`epoch_qa`).

    Parameters
    ----------
    epoch : int
        MJD of the calibration epoch
    drpver : str
        pipeline version of the build
    chosen : dict[str, pandas.DataFrame]
        {calibration type: frames chosen by the build}, with ``expnum`` and ``camera``
    epochs : dict, optional
        epoch definitions the build used; by default loaded from lvmcore
    redux_dir : str, optional
        reductions root directory; by default ``$LVM_SPECTRO_REDUX``
    list_path : str, optional
        text file listing the deleted files; not written if None

    Returns
    -------
    dict
        ``deleted`` and ``kept`` (numbers of files) and ``bytes`` (size deleted)
    """
    if epochs is None:
        from lvmdrp.functions.run_calseq import load_epochs_file
        epochs = load_epochs_file('calibration', verbose=False) or {}
    nights = epoch_nights(epoch, epochs)
    all_nights = sorted(set(m for mjds in nights.values() for m in mjds))
    frames = {(int(e), str(c)) for f in chosen.values() if f is not None for e, c in zip(f.expnum, f.camera)}
    # a channel-level file (e.g. the twilight fiber flat of channel b) belongs to the frame of any of its cameras
    frames |= {(e, c[0]) for e, c in frames}
    deleted, kept, size = [], 0, 0
    for mjd in all_nights:
        adir = os.path.join(night_dir(drpver, mjd, redux_dir), 'ancillary')
        for path in sorted(glob(os.path.join(adir, 'lvm-*.fits*'))):
            m = FRAME_FILE_RE.match(os.path.basename(path))
            if m is None or (int(m['expnum']), m['cam']) not in frames:
                continue
            if m['word'] in KEEP_ANCILLARY:
                kept += 1
                continue
            size += os.path.getsize(path)
            os.remove(path)
            deleted.append(path)
    if list_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(list_path)), exist_ok=True)
        with open(list_path, 'w') as f:
            f.write(''.join(f'{p}\n' for p in deleted))
    log.info(f'epoch {epoch}: deleted {len(deleted)} ancillary files ({size / 1024**3:.1f} GB), kept {kept} '
             f'({", ".join(KEEP_ANCILLARY)})')
    return {'deleted': len(deleted), 'kept': kept, 'bytes': size}


def epoch_qa(epoch, drpver, chosen, epochs=None, redux_dir=None, masters_table=None, nsigma=5.0):
    """Data quality of an epoch at the end of its build: frame table, checks and summary.

    Writes the frame table of the epoch (:func:`frame_qa_table`, at :func:`frame_qa_path`), with
    the keywords ``COMPLETE`` (every frame the build chose has a row and all its files were read),
    ``NCHOSEN`` and ``NMISSING`` in its header; checks the frames (:func:`check_frames`) and, if a
    master table of the version exists, the epoch's masters against those of the other epochs
    (:func:`check_masters`); and writes the summary beside the log of the build
    (:func:`epoch_summary_path`). The ancillary files may be deleted only if the frame table is
    complete.

    Parameters
    ----------
    epoch : int
        MJD of the calibration epoch
    drpver : str
        pipeline version of the build
    chosen : dict[str, pandas.DataFrame or None]
        {calibration type: frames chosen by the build}, see :func:`missing_frames`
    epochs : dict, optional
        epoch definitions the build used; by default loaded from lvmcore
    redux_dir : str, optional
        reductions root directory; by default ``$LVM_SPECTRO_REDUX``
    masters_table : str, optional
        master table of the other epochs; by default that of the version, if it exists
    nsigma : float, optional
        threshold of the checks

    Returns
    -------
    dict
        ``complete`` (bool), ``frames_table`` and ``summary`` (paths), ``missing`` (the result of
        :func:`missing_frames`)
    """
    table = frame_qa_table(epoch, drpver, epochs=epochs, redux_dir=redux_dir)
    missing = missing_frames(table, chosen)
    n_chosen = sum(len({(e, c) for e, c in zip(f.expnum, f.camera)}) for f in chosen.values() if f is not None)
    complete = len(table) > 0 and len(missing) == 0
    frames_table = frame_qa_path(epoch, drpver, redux_dir=redux_dir)
    if len(table):
        write_qa_table(table, frames_table, meta={'COMPLETE': complete, 'NCHOSEN': n_chosen,
                                                  'NMISSING': len(missing)})
    frame_outliers = check_frames(table, nsigma=nsigma) if len(table) else None

    masters_table = masters_table or master_qa_path(drpver=drpver, redux_dir=redux_dir)
    master_outliers, n_masters, reference = None, None, None
    if os.path.isfile(masters_table):
        own = master_qa_table([epoch], drpver=drpver, redux_dir=redux_dir)
        others = read_qa_table(masters_table)
        masters = pd.concat([others[others.epoch != epoch], own], ignore_index=True)
        if len(own) and masters.epoch.nunique() > 1:
            master_outliers = check_masters(masters, epochs=[epoch], nsigma=nsigma)
            n_masters, reference = len(own), sorted(masters.epoch.unique())

    summary = epoch_summary(epoch, master_outliers=master_outliers, frame_outliers=frame_outliers,
                            n_masters=n_masters, n_frames=len(table) if len(table) else None,
                            reference_epochs=reference, label=drpver)
    head = [f'frame table: {frames_table if len(table) else "not written (no frames found)"}',
            (f'frame table complete: {"yes" if complete else "NO"} ({n_chosen} frames chosen by the build, '
             f'{len(missing)} missing)')]
    for _, m in missing.iterrows():
        what = m.calib if m.expnum is None or pd.isna(m.expnum) else f'{m.calib} {m.camera} {int(m.expnum)}'
        head.append(f'  missing: {what}: {m.reason}')
    if master_outliers is None:
        head.append(f'masters: no master table of the version with other epochs ({masters_table}); '
                    'checked after the batch')
    lines = summary.splitlines()
    summary = '\n'.join(lines[:3] + head + [''] + lines[3:]) + '\n'
    summary_path = epoch_summary_path(epoch, drpver, redux_dir=redux_dir)
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, 'w') as f:
        f.write(summary)
    log.info(f'data quality of epoch {epoch}: frame table {"complete" if complete else "INCOMPLETE"} '
             f'({len(missing)} of {n_chosen} chosen frames missing), summary in {summary_path}')
    return {'complete': complete, 'frames_table': frames_table, 'summary': summary_path, 'missing': missing}


def refresh_frame_table(epoch, drpver, epochs=None, redux_dir=None, path=None, rebuild=True):
    """The frame table of an epoch build: rebuilt from the ancillary files if they are there.

    The table is made again from the frames' files (:func:`frame_qa_table`), so that it reflects
    the current code, whenever the epoch's ancillary files still exist. Safeguard: if a saved table
    exists and the rebuilt one lacks any of its frames (e.g. the ancillary files were deleted in
    part), the saved table is kept and not overwritten. A rebuilt table keeps the completeness
    keywords the build wrote (``COMPLETE``, ``NCHOSEN``, ``NMISSING``) and gets ``REBUILT = T``.
    Without ancillary files, or with `rebuild` False, the saved table is used.

    Parameters
    ----------
    epoch : int
        MJD of the calibration epoch
    drpver : str
        pipeline version of the build
    epochs : dict, optional
        epoch definitions; by default loaded from lvmcore
    redux_dir : str, optional
        reductions root directory; by default ``$LVM_SPECTRO_REDUX``
    path : str, optional
        the frame table; by default :func:`frame_qa_path`
    rebuild : bool, optional
        rebuild the table when the ancillary files are there

    Returns
    -------
    tuple[pandas.DataFrame or None, str]
        the table (None if there is none) and a line saying where it came from
    """
    path = path or frame_qa_path(epoch, drpver, redux_dir=redux_dir)
    saved = read_qa_table(path) if os.path.isfile(path) else None
    if not rebuild:
        if saved is None:
            return None, f'frame table: none ({path})'
        return saved, f'frame table: saved, {len(saved)} frames ({path})'
    if epochs is None:
        from lvmdrp.functions.run_calseq import load_epochs_file
        epochs = load_epochs_file('calibration', verbose=False) or {}
    table = frame_qa_table(epoch, drpver, epochs=epochs, redux_dir=redux_dir)
    if len(table) == 0:
        if saved is None:
            return None, f'frame table: none, and no ancillary files to make it ({path})'
        return saved, f'frame table: saved, {len(saved)} frames; no ancillary files to rebuild it ({path})'
    if saved is not None:
        have = set(zip(table.expnum.astype(int), table.camera.astype(str)))
        lost = sorted(set(zip(saved.expnum.astype(int), saved.camera.astype(str))) - have)
        if lost:
            log.warning(f'the rebuilt frame table of epoch {epoch} lacks {len(lost)} frames of the saved one '
                        f'(ancillary files deleted in part?); keeping the saved table {path}')
            return saved, (f'frame table: saved, {len(saved)} frames, KEPT: the ancillary files give only '
                           f'{len(table)} frames and lack {len(lost)} of the saved ones ({path})')
        meta = {k: v for k, v in fits.getheader(path, 1).items() if k in ('COMPLETE', 'NCHOSEN', 'NMISSING')}
    else:
        meta = {}
    write_qa_table(table, path, meta={**meta, 'REBUILT': True})
    was = f', replacing the saved one ({len(saved)} frames)' if saved is not None else ''
    return table, f'frame table: rebuilt from the ancillary files, {len(table)} frames{was} ({path})'


def epoch_summary_path(epoch, drpver, redux_dir=None):
    """Default path of the summary: beside the log and progress file of the epoch build"""
    return os.path.join(night_dir(drpver, epoch, redux_dir), f'lvm-calibrations-{CALIB_TILEID}-{epoch}-qa.txt')


def epoch_progress_path(epoch, drpver, redux_dir=None):
    """Path of the PROGRESS file of an epoch build, beside its log"""
    return os.path.join(night_dir(drpver, epoch, redux_dir), f'lvm-calibrations-{CALIB_TILEID}-{epoch}-progress.txt')


# outcome of an epoch build, as read from the files it leaves
BUILD_OUTCOMES = ('finished', 'check', 'failed', 'no end', 'not started', 'unknown')


def epoch_build_status(epoch, drpver, redux_dir=None):
    """Outcome of the latest long-term build of an epoch, read from the files the build leaves.

    The PROGRESS file (beside the log) holds a line when a run starts, when each step starts and
    ends, and when the run finishes or stops; runs are appended, and dry runs are ignored. The
    latest real run gives the outcome:

    - ``finished``: all steps done, and the summary of the epoch says its frame table is complete;
    - ``check``: all steps done, but the summary is missing or says the frame table is incomplete;
    - ``failed``: the run stopped in a step (the step and the error are given);
    - ``no end``: the run started but wrote no end line: still running, or killed (e.g. by Slurm
      at its time or memory limit);
    - ``not started``: no PROGRESS file and no log;
    - ``unknown``: a log but no PROGRESS file (a build made before the PROGRESS lines).

    Parameters
    ----------
    epoch : int
        MJD of the calibration epoch
    drpver : str
        version label of the build
    redux_dir : str, optional
        reductions root directory; by default ``$LVM_SPECTRO_REDUX``

    Returns
    -------
    dict
        ``epoch``, ``outcome``, ``step`` (step being run or stopped in, else ''), ``detail``,
        ``last`` (time of the last PROGRESS line, else ''), ``masters`` (number of ``lvm-m*`` files
        in the epoch's calib folder), ``ancillary`` (last line of the summary about them, else '')
    """
    progress = epoch_progress_path(epoch, drpver, redux_dir)
    summary = epoch_summary_path(epoch, drpver, redux_dir)
    log_path = progress.replace('-progress.txt', '.log')
    masters = len(glob(os.path.join(night_dir(drpver, epoch, redux_dir), 'calib', 'lvm-m*.fits*')))
    status = {'epoch': int(epoch), 'outcome': 'not started', 'step': '', 'detail': '', 'last': '',
              'masters': masters, 'ancillary': ''}
    summary_lines = open(summary).read().splitlines() if os.path.isfile(summary) else []
    status['ancillary'] = next((line for line in reversed(summary_lines) if line.startswith('ancillary files:')), '')

    if not os.path.isfile(progress):
        if os.path.isfile(log_path):
            status.update(outcome='unknown', detail='a log but no PROGRESS file')
        return status
    lines = [line.rstrip('\n') for line in open(progress) if ' (dry run): ' not in line and 'PROGRESS' in line]
    starts = [i for i, line in enumerate(lines) if line.split(': ', 1)[-1].startswith('started, ')]
    if not starts:
        status.update(outcome='unknown', detail='no run started in the PROGRESS file')
        return status
    run = lines[starts[-1]:]
    status['last'] = run[-1][:19]
    text = [line.split(': ', 1)[-1] for line in run]
    if text[-1].startswith('finished, '):
        complete = any(line.startswith('frame table complete: yes') for line in summary_lines)
        if complete:
            status.update(outcome='finished', detail=text[-1])
        else:
            why = 'no summary' if not summary_lines else 'frame table not complete'
            status.update(outcome='check', detail=f'all steps done, but {why}')
        return status
    if text[-1].startswith('STOPPED '):
        match = re.match(r'STOPPED in step (\S+)', text[-1])
        status.update(outcome='failed', step=match.group(1) if match else '', detail=text[-1])
        return status
    started = [re.match(r'step \d+/\d+ (\S+) started', t) for t in text]
    current = next((m.group(1) for m in reversed(started) if m), '')
    status.update(outcome='no end', step=current, detail=f'last line: {text[-1]}')
    return status


def build_status_summary(statuses, ended=False, drpver=None):
    """Text summary of the outcomes of several epoch builds, and the epochs to run again.

    Parameters
    ----------
    statuses : list[dict]
        results of :func:`epoch_build_status`
    ended : bool, optional
        the batch run has ended, so a build with no end line was killed and is run again
    drpver : str, optional
        version label, for the header line

    Returns
    -------
    tuple[str, list[int]]
        the summary, and the epochs to run again (failed, not started, and with `ended` those
        with no end line)
    """
    counts = {k: sum(s['outcome'] == k for s in statuses) for k in BUILD_OUTCOMES}
    rerun_outcomes = {'failed', 'not started'} | ({'no end'} if ended else set())
    rerun = [s['epoch'] for s in statuses if s['outcome'] in rerun_outcomes]
    head = f'long-term builds{" of " + drpver if drpver else ""}: {len(statuses)} epoch{"" if len(statuses) == 1 else "s"}; '
    lines = [head + ', '.join(f'{counts[k]} {k}' for k in BUILD_OUTCOMES if counts[k]), '']
    lines.append(f'{"epoch":>6} {"outcome":<12} {"step":<9} {"masters":>7}  {"last line":<19}  detail')
    for s in statuses:
        lines.append(f"{s['epoch']:>6} {s['outcome']:<12} {s['step'] or '-':<9} {s['masters']:>7}  "
                     f"{s['last'] or '-':<19}  {s['detail']}")
    lines.append('')
    if counts['no end']:
        lines.append('no end: still running, or killed' + (' (the batch has ended: run again)' if ended else
                                                             '; once the batch has ended, give --ended to run them again'))
    if counts['check']:
        lines.append('check: all steps done, but no summary or the frame table is not complete; not run again '
                     '(see the summary and log beside the masters)')
    if counts['unknown']:
        lines.append('unknown: a build without PROGRESS lines; see its log')
    if rerun:
        lines.append(f'to run again ({len(rerun)}): {",".join(map(str, rerun))}')
    else:
        lines.append('nothing to run again')
    return '\n'.join(lines) + '\n', rerun


# figures of a master table: quantities shown, with their titles, in the figure of the main quantities
# (kind, columns, title, combine the columns with their maximum, subtract the camera's median)
MAIN_QUANTITIES = [
    ('bias', ['level_ll', 'level_lr', 'level_ul', 'level_ur'], 'Bias: highest quadrant level (e-)', True, False),
    ('bias', ['noise_ll', 'noise_lr', 'noise_ul', 'noise_ur'], 'Bias: noisiest quadrant (e-)', True, False),
    ('centroids', ['cent_median'], 'Fiber position, change (pixels)', False, True),
    ('sigmas', ['sigma_median'], 'Fiber width, sigma (pixels)', False, False),
    ('wave', ['wave_median'], 'Wavelength at the reference column, change (A)', False, True),
    ('lsf', ['fwhm_median'], 'Line width, LSF FWHM (A)', False, False),
]
QUANTITY_TITLES = {
    'level_ll': 'level, lower-left quadrant (e-)', 'level_lr': 'level, lower-right quadrant (e-)',
    'level_ul': 'level, upper-left quadrant (e-)', 'level_ur': 'level, upper-right quadrant (e-)',
    'noise_ll': 'noise, lower-left quadrant (e-)', 'noise_lr': 'noise, lower-right quadrant (e-)',
    'noise_ul': 'noise, upper-left quadrant (e-)', 'noise_ur': 'noise, upper-right quadrant (e-)',
    'bad_pix_frac': 'fraction of bad pixels',
    'cent_median': 'median fiber position at the reference column (pixel row)',
    'cent_first': 'position of the first fiber (pixel row)', 'cent_last': 'position of the last fiber (pixel row)',
    'cent_spacing': 'median fiber spacing (pixels)', 'bad_fibers': 'bad fibers (count)',
    'sigma_median': 'median fiber width, sigma (pixels)', 'sigma_p05': 'fiber width, 5th percentile (pixels)',
    'sigma_p95': 'fiber width, 95th percentile (pixels)',
    'wave_median': 'median wavelength at the reference column (A)',
    'disp_median': 'median dispersion at the reference column (A/pixel)',
    'fwhm_median': 'median line width, FWHM (A)', 'fwhm_p05': 'line width, 5th percentile (A)',
    'fwhm_p95': 'line width, 95th percentile (A)',
    'sci_median': 'median of the science fibers', 'sci_scatter': 'scatter of the science fibers',
    'sci_low': 'science fibers below half the median (count)',
}
KIND_TITLES = {'bias': 'Master bias', 'centroids': 'Fiber positions (traces)', 'sigmas': 'Fiber widths (traces)',
               'wave': 'Wavelength solution', 'lsf': 'Line width (LSF)', 'fiberflat_twilight': 'Twilight fiber flat'}
# one colour and marker per spectrograph (the first slots of a colour-blind-safe categorical palette)
SPECTROGRAPH_STYLE = {'1': ('#257de0', 'o'), '2': ('#f47230', 's'), '3': ('#00b894', '^')}
MAP_COLORS = ['#ffffff', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']
MAP_BOUNDS = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 2, 4, np.inf]


def _new_figure(nrows, ncols, height, width=18, **kwargs):
    """A figure with a grid of axes, drawn without pyplot and in matplotlib's default style"""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(width, height), layout='constrained')
    axes = fig.subplots(nrows, ncols, squeeze=False, **kwargs)
    return fig, axes


def _epoch_axis(ax, epochs):
    ax.set_xticks(range(len(epochs)), [str(e) for e in epochs], rotation=90, fontsize=7)
    ax.set_xlabel('calibration epoch')


def _value_panel(ax, table, outliers, kind, cols, x_of, combine=False, relative=False, cameras=None):
    """One panel: the value of each camera against epoch, the outliers of the checks ringed"""
    for camera, (color, marker), label in cameras:
        group = table[(table.kind == kind) & (table.camera == camera)].sort_values('epoch')
        if group.empty or not set(cols).issubset(group.columns):
            continue
        values = group[cols].apply(pd.to_numeric, errors='coerce')
        values = (values.max(axis=1) if combine else values[cols[0]]).to_numpy(dtype=float)
        if relative:
            with _quiet():
                values = values - np.nanmedian(values)
        xs = [x_of[e] for e in group.epoch]
        ax.plot(xs, values, '-', color=color, lw=1.5, marker=marker, ms=4, label=label)
        mine = outliers[(outliers.kind == kind) & (outliers.camera == camera) & outliers.column.isin(cols)]
        for epoch, rows in mine.groupby('epoch'):
            y = values[list(group.epoch).index(epoch)]
            one = bool(rows.one_sided.all())
            ax.scatter([x_of[epoch]], [y], s=170, facecolors='none', edgecolors='black', zorder=5,
                       linewidths=1.2 if one else 1.8, linestyle='--' if one else '-')
    ax.grid(axis='y', color='#e0e0e0', lw=0.6)
    ax.spines[['top', 'right']].set_visible(False)


def _header(fig, axes, title, height):
    """Title, legend and room for them at the top of a figure of value panels (sizes in inches)"""
    fig.suptitle(title, fontsize=14, x=0.01, ha='left', y=1 - 0.08 / height)
    _legend(fig, axes, 1 - 0.38 / height)
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - 1.25 / height))


def _legend(fig, axes, top, extra=True):
    from matplotlib.lines import Line2D
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if extra:
        handles += [Line2D([], [], ls='none', marker='o', ms=12, mfc='none', mec='black', mew=1.8),
                    Line2D([], [], ls='none', marker='o', ms=12, mfc='none', mec='black', mew=1.2)]
        labels += ['outlier (differs from the epochs on both sides)', 'first/last epoch, one-sided (dashed ring)']
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, top), ncol=3, frameon=False,
               fontsize=13, markerscale=1.6)


def _spectrograph_cameras(channel):
    return [(channel + sp, style, f'spectrograph {sp} (cameras b{sp}, r{sp}, z{sp})')
            for sp, style in SPECTROGRAPH_STYLE.items()]


def plot_master_values(table, outliers, path, label=None):
    """Figure of the main quantities of the masters against epoch.

    One row of panels per quantity of :data:`MAIN_QUANTITIES`, one column per channel, one line per
    spectrograph; the outliers of :func:`check_masters` are ringed (dashed for the one-sided ones of
    the first and last epochs). Fiber positions and wavelengths are shown as the change from the
    camera's median over all epochs.

    Parameters
    ----------
    table : pandas.DataFrame
        a master table (:func:`master_qa_table`)
    outliers : pandas.DataFrame
        result of :func:`check_masters` on it
    path : str
        output PNG
    label : str, optional
        pipeline version or calibration set, for the title
    """
    import matplotlib
    table = _decode(table)
    epochs = sorted(int(e) for e in table.epoch.unique())
    x_of = {e: i for i, e in enumerate(epochs)}
    height = 3.0 * len(MAIN_QUANTITIES) + 1.2
    with matplotlib.style.context('default'):
        fig, axes = _new_figure(len(MAIN_QUANTITIES), 3, height, sharex=True)
        for r, (kind, cols, title, combine, relative) in enumerate(MAIN_QUANTITIES):
            for c, channel in enumerate('brz'):
                ax = axes[r, c]
                _value_panel(ax, table, outliers, kind, cols, x_of, combine=combine, relative=relative,
                             cameras=_spectrograph_cameras(channel))
                ax.set_title(title, fontsize=13, loc='left', weight='bold')
                if r == 0:
                    ax.annotate(f'channel {channel}', xy=(0.5, 1.22), xycoords='axes fraction', ha='center',
                                fontsize=16, weight='bold')
        for ax in axes[-1]:
            _epoch_axis(ax, epochs)
        name = f'{label} masters' if label else 'Masters'
        _header(fig, axes, f'{name}, {len(epochs)} epochs: the main quantities. "Change" = minus the camera\'s '
                'median over all epochs', height)
        fig.savefig(path, dpi=90)
    log.info(f'wrote {path}')


def plot_master_quantities(table, outliers, kind, path, label=None):
    """Figure of every quantity measured on one kind of master, as measured, against epoch.

    One row of panels per column of :data:`MASTER_CHECKS` for the kind, one column per channel, one
    line per spectrograph (one per channel for the fiber flats); outliers ringed as in
    :func:`plot_master_values`; the first and last epochs shaded.

    Parameters
    ----------
    table : pandas.DataFrame
        a master table (:func:`master_qa_table`)
    outliers : pandas.DataFrame
        result of :func:`check_masters` on it
    kind : str
        kind of master, one of :data:`MASTER_CHECKS`
    path : str
        output PNG
    label : str, optional
        pipeline version or calibration set, for the title
    """
    import matplotlib
    table = _decode(table)
    epochs = sorted(int(e) for e in table.epoch.unique())
    x_of = {e: i for i, e in enumerate(epochs)}
    cols = [c for c in MASTER_CHECKS[kind] if c in table.columns]
    height = 2.6 * len(cols) + 2.0
    with matplotlib.style.context('default'):
        fig, axes = _new_figure(len(cols), 3, height, sharex=True)
        for r, col in enumerate(cols):
            for c, channel in enumerate('brz'):
                ax = axes[r, c]
                cameras = ([(channel, ('#404040', 'o'), 'master of the channel')] if not MASTER_KINDS[kind]
                           else _spectrograph_cameras(channel))
                _value_panel(ax, table, outliers, kind, [col], x_of, cameras=cameras)
                ax.axvspan(-0.5, 0.5, color='#f0f0f0', zorder=0)
                ax.axvspan(len(epochs) - 1.5, len(epochs) - 0.5, color='#f0f0f0', zorder=0)
                ax.set_title(QUANTITY_TITLES.get(col, col), fontsize=13, loc='left', weight='bold')
                if r == 0:
                    ax.annotate(f'channel {channel}', xy=(0.5, 1.22), xycoords='axes fraction', ha='center',
                                fontsize=16, weight='bold')
        for ax in axes[-1]:
            _epoch_axis(ax, epochs)
        name = f'{label} ' if label else ''
        _header(fig, axes, f'{name}{KIND_TITLES[kind].lower()}: every quantity measured, as measured '
                '(grey bands: first and last epochs)', height)
        fig.savefig(path, dpi=80)
    log.info(f'wrote {path}')


def plot_master_map(departures, path, label=None):
    """Map of the master checks: where they fired.

    One panel per kind of master, one row per camera, one column per epoch; the colour is the
    largest score (:func:`master_departures`) over the master's quantities, so 1 is the threshold
    for reporting; outliers are marked with red dots, the one-sided ones of the first and last
    epochs with red rings.

    Parameters
    ----------
    departures : pandas.DataFrame
        result of :func:`master_departures`
    path : str
        output PNG
    label : str, optional
        pipeline version or calibration set, for the title
    """
    import matplotlib
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.lines import Line2D
    best = departures.groupby(['epoch', 'kind', 'camera']).agg(score=('score', 'max'),
                                                                one_sided=('one_sided', 'all')).reset_index()
    epochs = sorted(int(e) for e in best.epoch.unique())
    kinds = [k for k in MASTER_CHECKS if k in set(best.kind)]
    rows = {k: sorted(best[best.kind == k].camera.unique(), key=lambda c: ('brz'.index(c[0]), c)) for k in kinds}
    cmap, norm = ListedColormap(MAP_COLORS), BoundaryNorm(MAP_BOUNDS[:-1] + [1e9], len(MAP_COLORS))
    with matplotlib.style.context('default'):
        fig, axes = _new_figure(len(kinds), 1, 15, width=16, sharex=True,
                                gridspec_kw={'height_ratios': [len(rows[k]) for k in kinds]})
        for ax, kind in zip(axes[:, 0], kinds):
            grid = np.full((len(rows[kind]), len(epochs)), np.nan)
            one = np.zeros(grid.shape, dtype=bool)
            for _, b in best[best.kind == kind].iterrows():
                i, j = rows[kind].index(b.camera), epochs.index(int(b.epoch))
                grid[i, j], one[i, j] = b.score, b.one_sided
            image = ax.imshow(np.clip(grid, 0, 1e8), cmap=cmap, norm=norm, aspect='auto', interpolation='nearest')
            ax.set_xticks(np.arange(len(epochs) + 1) - 0.5, minor=True)
            ax.set_yticks(np.arange(len(rows[kind]) + 1) - 0.5, minor=True)
            ax.grid(which='minor', color='#d8d8d8', lw=0.5)
            ax.tick_params(which='minor', length=0)
            for mask, face, edge in (((grid > 1) & ~one, '#c00000', 'white'), ((grid > 1) & one, 'white', '#c00000')):
                yy, xx = np.where(mask)
                ax.scatter(xx, yy, s=70, marker='o', facecolors=face, edgecolors=edge, linewidths=1.5, zorder=5)
            ax.set_yticks(range(len(rows[kind])), rows[kind], fontsize=9)
            ax.set_title(KIND_TITLES[kind], fontsize=12, loc='left', weight='bold')
        _epoch_axis(axes[-1, 0], epochs)
        colorbar = fig.colorbar(image, ax=axes[:, 0].tolist(), ticks=MAP_BOUNDS[:-1], fraction=0.02, pad=0.01)
        colorbar.set_ticklabels(['0', '0.25', '0.5', '0.75', '1', '1.5', '2', '>=4'])
        colorbar.set_label('departure from the neighbouring epochs / threshold')
        handles = [Line2D([], [], ls='none', marker='o', ms=9, mfc='#c00000', mec='white'),
                   Line2D([], [], ls='none', marker='o', ms=9, mfc='white', mec='#c00000', mew=1.8)]
        fig.legend(handles, ['outlier: differs from the epochs on both sides',
                             'first or last epoch: one-sided, may be a step'],
                   loc='outside lower center', ncol=2, frameon=False, fontsize=11)
        name = f'{label} masters' if label else 'Masters'
        fig.suptitle(f'{name}: how far each master departs from the neighbouring epochs (largest over its '
                     'quantities; 1 = the threshold for reporting)', fontsize=12, x=0.01, ha='left')
        fig.savefig(path, dpi=100)
    log.info(f'wrote {path}')


def plot_master_checks(table, outdir, label=None, nsigma=5.0, prefix='lvm-qa_masters'):
    """Write all the figures of a master table into a directory.

    ``{prefix}-values.png`` (:func:`plot_master_values`), ``{prefix}-values-{kind}.png`` for each kind
    of master (:func:`plot_master_quantities`) and ``{prefix}-map.png`` (:func:`plot_master_map`).

    Parameters
    ----------
    table : pandas.DataFrame
        a master table (:func:`master_qa_table`)
    outdir : str
        output directory
    label : str, optional
        pipeline version or calibration set, for the titles
    nsigma : float, optional
        threshold of the checks
    prefix : str, optional
        start of the file names

    Returns
    -------
    list[str]
        the paths written
    """
    table = _decode(table)
    os.makedirs(outdir, exist_ok=True)
    departures = master_departures(table, nsigma=nsigma)
    outliers = departures[departures.outlier]
    paths = [os.path.join(outdir, f'{prefix}-values.png')]
    plot_master_values(table, outliers, paths[0], label=label)
    for kind in MASTER_CHECKS:
        if (table.kind == kind).any():
            paths.append(os.path.join(outdir, f'{prefix}-values-{kind}.png'))
            plot_master_quantities(table, outliers, kind, paths[-1], label=label)
    paths.append(os.path.join(outdir, f'{prefix}-map.png'))
    plot_master_map(departures, paths[-1], label=label)
    return paths


def write_qa_table(table, path, overwrite=True, meta=None):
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
    meta : dict, optional
        keywords for the header of the table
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
    out = Table.from_pandas(table)
    out.meta.update(meta or {})
    out.write(path, overwrite=overwrite)
    log.info(f'wrote {len(table)} rows to {path}')


def read_qa_table(path):
    """Read a QA table written by :func:`write_qa_table` as a pandas.DataFrame, text as str"""
    return _decode(Table.read(path).to_pandas())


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
