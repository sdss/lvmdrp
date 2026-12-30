# encoding: utf-8
"""Problems of the calibration epochs: a short list, in plain words, of what is wrong with the masters.

The checks of :mod:`lvmdrp.qa.calibrations` look for numbers that differ from those of other frames
or epochs. The list made here holds what is known to be wrong, whatever the other epochs look like:
a master that does not exist, a master made from too few exposures, standard fibers whose flat was
not measured, frames marked bad, and the warnings the build wrote into its PROGRESS file.

Each problem has a level:

- ``ERROR``: do not use the calibration before someone has looked at it;
- ``WARNING``: the calibration can be used, but not everything was as it should be.

The long-term build writes the list of its epoch beside its log (:func:`epoch_problems_path`);
:func:`set_problems` makes one list for all the epochs of a build or calibration set. Everything is
read from the files a build leaves, so the list can also be made for an older one.

A calibration set has a list for each epoch beside the masters (:func:`write_set_problems`), as a table.
The reduction of a science exposure reads it to flag the channels with an ``ERROR``
(:func:`lvmdrp.qa.quality.record_calibration_problems`).
"""

import os
import re

import pandas as pd
from astropy.io import fits

from lvmdrp import log
from lvmdrp.core.constants import CAMERAS
from lvmdrp.qa.calibrations import (MASTER_KINDS, epoch_progress_path, epoch_summary_path, frame_qa_path,
                                    master_path, read_qa_table, write_qa_table)
from lvmdrp.utils.bitmask import QualityFlag


COLUMNS = ['epoch', 'level', 'calib', 'problem', 'channels']
LEVELS = ('ERROR', 'WARNING')
CALIBS = ('build', 'bias', 'trace', 'wave', 'dome', 'twilight')
# calibration each kind of master belongs to
KIND_CALIB = {'bias': 'bias', 'centroids': 'trace', 'sigmas': 'trace', 'wave': 'wave', 'lsf': 'wave',
              'fiberflat_twilight': 'twilight'}

# list of an epoch in a calibration set, named like the masters so that drp get-calibs downloads it with them
PROBLEMS_LIST = 'lvm-mproblems-all.fits'

# standard fibers of the ring in use, one lit per twilight, and arcs of a complete set (one per standard fiber)
N_STANDARDS = 12
N_ARCS = 12
# fewest standard fibers for a flux calibration with the standard stars (fluxCalMethod.apply_fluxcal)
MIN_STANDARDS = 8
# fewest bias frames; complete epochs have 55 to 150
MIN_BIAS = 30

_SKIPPED_RE = re.compile(r'^(?P<what>.*\barc \d+ skipped) in camera (?P<camera>[brz][123])$')
_LAMPS_RE = re.compile(r'^(?P<what>.*\b)arc (?P<expnum>\d+) (?P<has>has (lamps|no camera) .*)$')
_STOPPED_RE = re.compile(r'^STOPPED in step (?P<step>\w+)')
_UNLIT_RE = re.compile(r'^standard fiber (?P<fiber>P\d-\d+) not lit in twilight (?P<expnum>\d+)')


def _problem(epoch, level, calib, problem, cameras='brz'):
    """One row of the table; `cameras` are the cameras or channels that have the problem"""
    channels = ''.join(c for c in 'brz' if any(name.startswith(c) for name in cameras))
    return {'epoch': int(epoch), 'level': level, 'calib': calib, 'problem': problem, 'channels': channels}


def _table(rows):
    table = pd.DataFrame(rows, columns=COLUMNS)
    if len(table) == 0:
        return table
    order = table.level.map(LEVELS.index) * 100 + table.calib.map(lambda c: CALIBS.index(c) if c in CALIBS else 99)
    return table.assign(_order=order).sort_values(['epoch', '_order'], kind='stable').drop(columns='_order').reset_index(drop=True)


def build_problems(epoch, drpver, redux_dir=None):
    """Problems noted by the latest long-term build of an epoch in its PROGRESS file.

    The notes starting with ``WARNING`` of the latest real run, and a run that stopped. Notes that
    say the same of several cameras or fibers are put together.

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
    pandas.DataFrame
        one row per problem: ``epoch``, ``level``, ``calib``, ``problem``, ``channels``
    """
    path = epoch_progress_path(epoch, drpver, redux_dir=redux_dir)
    if not os.path.isfile(path):
        return _table([])
    with open(path) as f:
        lines = [line.rstrip('\n') for line in f if 'PROGRESS' in line and ' (dry run): ' not in line]
    texts = [line.split(': ', 1)[-1] for line in lines]
    starts = [i for i, text in enumerate(texts) if text.startswith('started, ')]
    rows, skipped, lamps, unlit = [], {}, {}, {}
    for text in texts[starts[-1] if starts else 0:]:
        if text.startswith('STOPPED '):
            rows.append(_problem(epoch, 'ERROR', 'build', text))
            continue
        step, _, note = text.partition(': WARNING ')
        if not note:
            continue
        match = _SKIPPED_RE.match(note)
        if match:
            skipped.setdefault((step, match['what']), []).append(match['camera'])
            continue
        match = _LAMPS_RE.match(note)
        if match:
            lamps.setdefault((step, match['what'], match['has']), []).append(match['expnum'])
            continue
        match = _UNLIT_RE.match(note)
        if match:
            unlit.setdefault((step, match['fiber']), set()).add(int(match['expnum']))
            continue
        row = _problem(epoch, 'WARNING', step, note)
        if row not in rows:
            rows.append(row)
    for (step, what, has), expnums in lamps.items():
        expnums = list(dict.fromkeys(expnums))
        arcs = f'arc {expnums[0]} {has}' if len(expnums) == 1 else f'arcs {", ".join(expnums)}: each {has}'
        rows.append(_problem(epoch, 'WARNING', step, f'{what}{arcs}'))
    for (step, what), cameras in skipped.items():
        rows.append(_problem(epoch, 'WARNING', step, f'{what} in camera {", ".join(dict.fromkeys(cameras))}', cameras))
    by_step = {}
    for (step, fiber), expnums in unlit.items():
        by_step.setdefault(step, []).append(f'{fiber} ({", ".join(map(str, sorted(expnums)))})')
    for step, fibers in by_step.items():
        rows.append(_problem(epoch, 'WARNING', step, f'{len(fibers)} standard fibers named in the header (CALIBFIB) '
                             f'but not lit (exposure): {", ".join(fibers)}'))
    return _table(rows)


def _few(epoch, calib, what, numbers, expected):
    """One problem per number of exposures below the expected one, with the cameras that have it"""
    rows = []
    for n in sorted({n for n in numbers.values() if n is not None and n < expected}):
        cameras = [c for c, m in numbers.items() if m == n]
        rows.append(_problem(epoch, 'WARNING', calib, f'master {what} made from {n} exposures (fewer than {expected}): '
                             f'{", ".join(cameras) if len(cameras) < len(CAMERAS) else "all cameras"}', cameras))
    return rows


def _standards(epoch, channel, header):
    """Problem of the standard fibers in the twilight master of a channel, as (level, text), or None"""
    n = header.get('STDFMEAS')
    if n is None:
        return 'WARNING', ('no record of how many standard fibers have a measured flat (STDFMEAS): '
                           'they may all be interpolated')
    if n >= N_STANDARDS:
        return None
    missing = str(header.get('STDFMISS', '') or '').strip()
    text = f'{n} of {N_STANDARDS} standard fibers have a measured flat, the others are interpolated'
    if missing:
        text += f' (P1-{", ".join(missing.split(","))})'
    if n < MIN_STANDARDS:
        return 'ERROR', text + '; do not flux calibrate with the standard stars'
    return 'WARNING', text


def master_problems(epoch, calib_dir=None, drpver=None, redux_dir=None):
    """Problems read from the masters of an epoch: missing, or made from too little.

    Parameters
    ----------
    epoch : int
        MJD of the calibration epoch
    calib_dir : str, optional
        calibration set directory; by default ``$LVM_MASTER_DIR``
    drpver : str, optional
        pipeline version whose masters are read instead
    redux_dir : str, optional
        reductions root directory for ``drpver``

    Returns
    -------
    pandas.DataFrame
        one row per problem: ``epoch``, ``level``, ``calib``, ``problem``, ``channels``
    """
    rows, headers = [], {}
    for kind, per_camera in MASTER_KINDS.items():
        names = CAMERAS if per_camera else ['b', 'r', 'z']
        missing = []
        for name in names:
            path = master_path(epoch, kind, name, calib_dir=calib_dir, drpver=drpver, redux_dir=redux_dir)
            if not os.path.isfile(path):
                missing.append(name)
                continue
            try:
                headers[kind, name] = fits.getheader(path, 0)
            except (OSError, ValueError) as e:
                rows.append(_problem(epoch, 'ERROR', KIND_CALIB[kind], f'cannot read {os.path.basename(path)}: {e}', [name]))
        if missing:
            which = 'all' if len(missing) == len(names) else ', '.join(missing)
            rows.append(_problem(epoch, 'ERROR', KIND_CALIB[kind], f'no master {kind}: {which}', missing))

    for kind, expected in (('bias', MIN_BIAS), ('wave', N_ARCS)):
        numbers = {c: headers[kind, c].get('NFRAMES') for c in CAMERAS if (kind, c) in headers}
        rows.extend(_few(epoch, KIND_CALIB[kind], kind, numbers, expected))

    found = {}
    for channel in 'brz':
        if ('fiberflat_twilight', channel) in headers:
            problem = _standards(epoch, channel, headers['fiberflat_twilight', channel])
            if problem is not None:
                found.setdefault(problem, []).append(channel)
    for (level, text), channels in found.items():
        rows.append(_problem(epoch, level, 'twilight', f'channel {", ".join(channels)}: {text}', channels))
    return _table(rows)


def frame_problems(epoch, drpver, redux_dir=None):
    """Problems of the frames of an epoch build, from its frame table.

    Frames marked other than GOOD by the observers (``QAQUAL``) or flagged by the pipeline
    (``DRPQUAL``), and a frame table that is missing or lacks frames chosen by the build.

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
    pandas.DataFrame
        one row per problem: ``epoch``, ``level``, ``calib``, ``problem``, ``channels``
    """
    path = frame_qa_path(epoch, drpver, redux_dir=redux_dir)
    if not os.path.isfile(path):
        return _table([_problem(epoch, 'WARNING', 'build', 'no frame table: the frames were not checked')])
    table, header, rows = read_qa_table(path), fits.getheader(path, 1), []
    if header.get('NMISSING', 0):
        rows.append(_problem(epoch, 'WARNING', 'build', f'{header["NMISSING"]} of {header.get("NCHOSEN", "?")} frames '
                             'chosen by the build are not in the frame table (listed in the -qa.txt file)'))
    reasons = {}
    for _, frame in table.iterrows():
        qaqual = str(frame.get('qaqual', '') or '').strip()
        if qaqual not in ('', 'GOOD', 'nan', 'None'):
            reasons.setdefault((frame.calib, f'marked {qaqual} (QAQUAL)'), set()).add(int(frame.expnum))
        drpqual = pd.to_numeric(frame.get('drpqual', 0), errors='coerce')
        if pd.notna(drpqual) and int(drpqual) != 0:
            names = [flag.name for flag in QualityFlag if int(drpqual) & int(flag)]
            reasons.setdefault((frame.calib, f'flagged {", ".join(names) or int(drpqual)} (DRPQUAL)'),
                               set()).add(int(frame.expnum))
    for (calib, reason), expnums in sorted(reasons.items()):
        rows.append(_problem(epoch, 'WARNING', calib, f'{len(expnums)} exposures {reason}: '
                             f'{", ".join(map(str, sorted(expnums)))}'))
    return _table(rows)


def epoch_problems(epoch, calib_dir=None, drpver=None, redux_dir=None):
    """All the problems of a calibration epoch, the errors first.

    For a build (``drpver``), those of :func:`build_problems`, :func:`master_problems` and
    :func:`frame_problems`; for a calibration set (``calib_dir``), which holds only masters, those of
    :func:`master_problems`. The parameters are those of :func:`master_problems`.

    Returns
    -------
    pandas.DataFrame
        one row per problem: ``epoch``, ``level``, ``calib``, ``problem``, ``channels``
    """
    tables = [master_problems(epoch, calib_dir=calib_dir, drpver=drpver, redux_dir=redux_dir)]
    if drpver is not None:
        tables.append(build_problems(epoch, drpver, redux_dir=redux_dir))
        tables.append(frame_problems(epoch, drpver, redux_dir=redux_dir))
    return _table([row for table in tables for row in table.to_dict('records')])


def set_problems(epochs, calib_dir=None, drpver=None, redux_dir=None):
    """The problems of several epochs, see :func:`epoch_problems`"""
    return _table([row for epoch in sorted(epochs)
                   for row in epoch_problems(epoch, calib_dir=calib_dir, drpver=drpver,
                                             redux_dir=redux_dir).to_dict('records')])


def problems_text(problems, epochs, label=None):
    """The list of problems as text: the numbers, then the errors, then the warnings, one per line.

    A problem that several epochs share word for word takes one line, with the epochs.

    Parameters
    ----------
    problems : pandas.DataFrame
        result of :func:`epoch_problems` or :func:`set_problems`
    epochs : iterable of int
        the epochs that were checked, with or without problems
    label : str, optional
        pipeline version or calibration set, for the title

    Returns
    -------
    str
        the text
    """
    epochs = sorted(int(e) for e in epochs)
    what = f'calibration epoch {epochs[0]}' if len(epochs) == 1 else f'{len(epochs)} calibration epochs'
    title = f'Problems of {what}' + (f' ({label})' if label else '')
    lines = [title, '=' * len(title), '']
    bad = {level: problems[problems.level == level] for level in LEVELS}
    if len(problems) == 0:
        return '\n'.join(lines + ['no problems found']) + '\n'
    clean = len(epochs) - problems.epoch.nunique()
    lines.append(f'{len(bad["ERROR"])} errors, {len(bad["WARNING"])} warnings'
                 + (f'; {clean} of {len(epochs)} epochs without problems' if len(epochs) > 1 else ''))
    meaning = {'ERROR': 'do not use before looking at it', 'WARNING': 'usable, but not everything was as it should be'}
    for level in LEVELS:
        if len(bad[level]):
            lines.extend(['', f'{level}: {meaning[level]}'])
            for (calib, problem), same in bad[level].groupby(['calib', 'problem'], sort=False):
                which = [str(e) for e in same.epoch]
                where = which[0] if len(which) == 1 else 'all epochs' if len(which) == len(epochs) else ', '.join(which)
                lines.append(f'  {where}  {calib}: {problem}')
    return '\n'.join(lines) + '\n'


def epoch_problems_path(epoch, drpver, redux_dir=None):
    """Path of the list of problems of an epoch build, beside its log"""
    return epoch_summary_path(epoch, drpver, redux_dir=redux_dir).replace('-qa.txt', '-problems.txt')


def write_epoch_problems(epoch, drpver, redux_dir=None):
    """Writes the list of problems of an epoch build beside its log, and logs how many there are.

    Returns
    -------
    str
        path of the list
    """
    problems = epoch_problems(epoch, drpver=drpver, redux_dir=redux_dir)
    path = epoch_problems_path(epoch, drpver, redux_dir=redux_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(problems_text(problems, [epoch], label=drpver))
    errors = int((problems.level == 'ERROR').sum())
    text = f'problems of epoch {epoch}: {errors} errors, {len(problems) - errors} warnings, listed in {path}'
    (log.error if errors else log.warning if len(problems) else log.info)(text)
    return path


def set_problems_path(epoch, calib_dir=None):
    """Path of the list of problems of an epoch in a calibration set, beside its masters"""
    return os.path.join(os.path.dirname(master_path(epoch, 'bias', 'b1', calib_dir=calib_dir)), PROBLEMS_LIST)


def _notes_of_copied(epoch, drpver, copied, redux_dir=None):
    """Problems a build noted about the calibrations in `copied`, without those read from the masters"""
    rows = []
    for table in (build_problems(epoch, drpver, redux_dir=redux_dir), frame_problems(epoch, drpver, redux_dir=redux_dir)):
        for row in table.to_dict('records'):
            stopped = _STOPPED_RE.match(row['problem'])
            if stopped and stopped['step'] in CALIBS:
                # the steps before the one that stopped were finished
                if any(CALIBS.index(calib) >= CALIBS.index(stopped['step']) for calib in copied):
                    rows.append(row)
            elif row['calib'] == 'build' or row['calib'] in copied:
                rows.append(row)
    return rows


def write_set_problems(epoch, calib_dir, drpver=None, kinds=(), redux_dir=None):
    """Writes the list of problems of an epoch of a calibration set, beside its masters.

    The masters of the set are read again. What the builds noted is not in the masters: it is added for
    the masters copied from a build, and kept from the list already there for the others. The list is
    written also if it is empty, which says that the epoch was looked at.

    Parameters
    ----------
    epoch : int
        MJD of the calibration epoch
    calib_dir : str
        calibration set directory
    drpver : str, optional
        version label of the build some masters were copied from
    kinds : iterable of str, optional
        kinds of the masters copied from it, e.g. 'bias'
    redux_dir : str, optional
        reductions root directory for ``drpver``

    Returns
    -------
    str
        path of the list
    """
    from lvmdrp.utils.calibset import own_epoch_dir
    path = set_problems_path(epoch, calib_dir)
    copied = {KIND_CALIB.get(kind, 'trace') for kind in kinds}
    replaced = copied | ({'build'} if copied >= set(KIND_CALIB.values()) else set())
    rows = master_problems(epoch, calib_dir=calib_dir).assign(source='masters').to_dict('records')
    if os.path.isfile(path):
        old = read_qa_table(path)
        rows += old[(old.source == 'build') & ~old.calib.isin(replaced)].to_dict('records')
    if drpver is not None:
        rows += [{**row, 'source': 'build'} for row in _notes_of_copied(epoch, drpver, copied, redux_dir=redux_dir)]
    table = pd.DataFrame(rows, columns=COLUMNS + ['source']).drop_duplicates()
    # never through a link, of the list or of its directory, which leads to another calibration set
    own_epoch_dir(os.path.dirname(path))
    if os.path.islink(path):
        os.remove(path)
    write_qa_table(table, path)
    errors = int((table.level == 'ERROR').sum())
    (log.error if errors else log.info)(f'problems of epoch {epoch} in {calib_dir}: {errors} errors, '
                                        f'{len(table) - errors} warnings')
    return path


def channel_errors(path):
    """The calibrations with a problem of level ``ERROR``, for each channel.

    Parameters
    ----------
    path : str
        list of an epoch of a calibration set (:func:`set_problems_path`)

    Returns
    -------
    dict or None
        {channel: calibrations with an error, e.g. ['twilight']}; None if there is no list or it can't be read
    """
    if not os.path.isfile(path):
        return None
    try:
        table = read_qa_table(path)
        errors = [row for row in table.to_dict('records') if row['level'] == 'ERROR']
        return {channel: list(dict.fromkeys(row['calib'] for row in errors if channel in row['channels']))
                for channel in 'brz'}
    except Exception as e:
        log.warning(f'cannot read the problems of the calibrations in {path}: {e}')
        return None
