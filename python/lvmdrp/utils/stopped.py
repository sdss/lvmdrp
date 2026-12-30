# encoding: utf-8
"""Records of the exposures whose reduction did not reach its end.

An exposure that stops has no lvmSFrame, so nothing would say in the drpall that it was tried, or why
it stopped. The run writes a record when it starts an exposure (:func:`started`), adds the reason if
the reduction stops (:func:`stopped`) and removes the record if it finishes (:func:`finished`). So a
record that exists says that the last attempt did not finish, also if the process was killed.

The records, ``<redux>/<drpver>/<tilegrp>/<tileid>/logs/lvm-stopped-<expnum>.json``, are read when the
drpall is updated or rebuilt (:func:`lvmdrp.utils.metadata.update_summary_file`).
"""

import json
import os
import pathlib
import re
from datetime import datetime, timezone

from lvmdrp import log


NOT_FINISHED = 'started, not finished'
MAX_REASON = 120


class ReductionStopped(RuntimeError):
    """The reduction of an exposure can't go on; the message says why"""


def record_path(drpver: str, tileid: int, expnum: int) -> pathlib.Path:
    """Path of the record of an exposure"""
    from lvmdrp.utils.convert import tileid_grp
    return (pathlib.Path(os.getenv('LVM_SPECTRO_REDUX')) / drpver / tileid_grp(tileid) / str(tileid) / 'logs'
            / f'lvm-stopped-{int(expnum):08d}.json')


def reason_of(error: BaseException) -> str:
    """One line of printable ASCII saying what the error was"""
    text = str(error) if isinstance(error, ReductionStopped) and str(error) else f'{type(error).__name__}: {error}'
    text = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', text)
    return ' '.join(''.join(c if ' ' <= c <= '~' else ' ' for c in text).split())[:MAX_REASON]


def _write(drpver, tileid, mjd, expnum, reason):
    path = record_path(drpver, tileid, expnum)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        new = path.with_name(f'{path.name}.{os.getpid()}')
        new.write_text(json.dumps({'tileid': int(tileid), 'mjd': int(mjd), 'expnum': int(expnum), 'reason': reason,
                                   'time': datetime.now(timezone.utc).isoformat(timespec='seconds')}) + '\n')
        os.replace(new, path)
    except OSError as err:
        # never a reason to stop a reduction
        log.warning(f'could not write {path}: {err}')


def started(drpver: str, tileid: int, mjd: int, expnum: int):
    """Writes the record of an exposure whose reduction starts"""
    _write(drpver, tileid, mjd, expnum, NOT_FINISHED)


def stopped(drpver: str, tileid: int, mjd: int, expnum: int, error: BaseException) -> str:
    """Writes the reason into the record of an exposure whose reduction stopped, and returns it"""
    reason = reason_of(error)
    _write(drpver, tileid, mjd, expnum, reason)
    return reason


def finished(drpver: str, tileid: int, expnum: int):
    """Removes the record of an exposure whose reduction finished"""
    try:
        record_path(drpver, tileid, expnum).unlink(missing_ok=True)
    except OSError as err:
        log.warning(f'could not remove the record of exposure {expnum}: {err}')


def read_records(drpver: str) -> list:
    """The records of a DRP version, sorted by exposure number: dicts with tileid, mjd, expnum, reason, time"""
    records = []
    for path in (pathlib.Path(os.getenv('LVM_SPECTRO_REDUX')) / drpver).glob('*/*/logs/lvm-stopped-*.json'):
        try:
            record = json.loads(path.read_text())
            records.append({**record, **{k: int(record[k]) for k in ('tileid', 'mjd', 'expnum')},
                            'reason': str(record['reason'])})
        except (OSError, ValueError, KeyError, TypeError) as err:
            log.warning(f'could not read {path}: {err}')
    return sorted(records, key=lambda r: r['expnum'])
