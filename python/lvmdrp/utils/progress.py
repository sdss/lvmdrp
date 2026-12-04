# encoding: utf-8
#
# progress.py

"""Progress lines for long calibration runs

A long-term calibration build takes many hours and logs every fit, so its log does not
show where the run is. :class:`Progress` adds a few lines, all starting with ``PROGRESS``,
when the run starts, when each step starts and ends (with its duration), at the main
stages inside a step, and when the run ends or stops. The lines go to the log as usual
and are also appended to a small text file next to it, so that either
``grep PROGRESS <log>`` or ``cat <progress file>`` answers "where is the run?".
"""

import datetime
import time

from lvmdrp import log


PREFIX = 'PROGRESS'

# the run being reported, so that the calibration steps can add notes without being passed it
_current = None


def format_duration(seconds: float) -> str:
    """Returns a duration as '2 h 05 min', '7 min' or '42 s'."""
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f'{hours} h {minutes:02d} min'
    if minutes:
        return f'{minutes} min'
    return f'{secs} s'


def note(text: str) -> None:
    """Reports a stage inside the current step; does nothing when no run is being reported."""
    if _current is not None:
        _current.note(text)


class Progress:
    """Reports the progress of a calibration run made of named steps.

    Used as a context manager around the whole run, with :meth:`step` around each step::

        with Progress('long-term', 60465, ['bias', 'trace'], path=progress_path) as progress:
            with progress.step('bias'):
                create_bias(...)

    On leaving the run it writes a final line: all steps done, with their durations, or the
    step in which it stopped and the error, which is then raised again.

    Args:
        routine: the name of the run, e.g. 'long-term'.
        mjd: the MJD (calibration epoch) of the run.
        steps: the names of the steps, in the order they will run.
        path: text file to which the lines are appended as well, or None.
        dry_run: say in the lines that this is a dry run.
    """

    def __init__(self, routine: str, mjd: int, steps: list, path=None, dry_run: bool = False):
        self.routine = routine
        self.mjd = mjd
        self.steps = list(steps)
        self.path = path
        self.dry_run = dry_run
        self.durations = {}
        self.current_step = None
        self._t0 = None

    def write(self, text: str) -> None:
        """Logs a progress line and appends it, with the time, to the progress file."""
        label = f'{self.routine} {self.mjd}' + (' (dry run)' if self.dry_run else '')
        line = f'{PREFIX} {label}: {text}'
        log.info(line)
        if self.path is not None:
            stamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            with open(self.path, 'a') as f:
                f.write(f'{stamp} {line}\n')

    def note(self, text: str) -> None:
        """Reports a stage inside the current step."""
        where = f'{self.current_step}: ' if self.current_step else ''
        self.write(f'{where}{text}')

    def __enter__(self):
        global _current
        _current = self
        self._t0 = time.monotonic()
        nsteps = len(self.steps)
        self.write(f'started, {nsteps} step{"" if nsteps == 1 else "s"}: {", ".join(self.steps) or "none"}')
        return self

    def __exit__(self, exc_type, exc, tb):
        global _current
        total = format_duration(time.monotonic() - self._t0)
        times = ', '.join(f'{name} {format_duration(t)}' for name, t in self.durations.items())
        if exc_type is None:
            self.write(f'finished, all {len(self.steps)} step{"" if len(self.steps) == 1 else "s"} done in {total}' + (f' ({times})' if times else ''))
        else:
            where = f'in step {self.current_step}' if self.current_step else 'before the first step'
            self.write(f'STOPPED {where} after {total}: {exc_type.__name__}: {exc}'
                       + (f' (done: {times})' if times else ''))
        _current = None
        return False

    def step(self, name: str):
        """Returns a context manager that reports the start and end of a step."""
        return _Step(self, name)


class _Step:
    """The context manager returned by :meth:`Progress.step`."""

    def __init__(self, progress: Progress, name: str):
        self.progress = progress
        self.name = name
        self._t0 = None

    def _position(self) -> str:
        steps = self.progress.steps
        index = steps.index(self.name) + 1 if self.name in steps else '?'
        return f'step {index}/{len(steps)} {self.name}'

    def __enter__(self):
        self.progress.current_step = None
        self.progress.write(f'{self._position()} started')
        self.progress.current_step = self.name
        self._t0 = time.monotonic()
        return self

    def __exit__(self, exc_type, exc, tb):
        elapsed = time.monotonic() - self._t0
        if exc_type is None:
            self.progress.durations[self.name] = elapsed
            self.progress.current_step = None
            self.progress.write(f'{self._position()} done ({format_duration(elapsed)})')
        else:
            # leave current_step set, so that the final line names the step that failed
            self.progress.write(f'{self._position()} FAILED after {format_duration(elapsed)}')
        return False
