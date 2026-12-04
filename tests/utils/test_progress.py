# encoding: utf-8
#
# test_progress.py

import pathlib

import pytest

from lvmdrp.utils import progress
from lvmdrp.functions import run_calseq


def _lines(path):
    # drop the time stamp (date and time) at the start of each line
    return [line.split(' ', 2)[2] for line in pathlib.Path(path).read_text().splitlines()]


def test_format_duration():
    assert progress.format_duration(42) == '42 s'
    assert progress.format_duration(7 * 60 + 10) == '7 min'
    assert progress.format_duration(2 * 3600 + 5 * 60) == '2 h 05 min'


def test_progress_reports_steps_notes_and_the_end(tmp_path):
    path = tmp_path / 'progress.txt'
    with progress.Progress('long-term', 60465, ['bias', 'trace'], path=path) as run:
        with run.step('bias'):
            progress.note('combining camera b1 (1/9)')
        with run.step('trace'):
            pass
    lines = _lines(path)
    assert lines[0] == 'PROGRESS long-term 60465: started, 2 steps: bias, trace'
    assert lines[1] == 'PROGRESS long-term 60465: step 1/2 bias started'
    assert lines[2] == 'PROGRESS long-term 60465: bias: combining camera b1 (1/9)'
    assert lines[3].startswith('PROGRESS long-term 60465: step 1/2 bias done (')
    assert lines[4] == 'PROGRESS long-term 60465: step 2/2 trace started'
    assert lines[-1].startswith('PROGRESS long-term 60465: finished, all 2 steps done in ')
    assert '(bias ' in lines[-1] and ', trace ' in lines[-1]
    # notes outside a reported run do nothing
    progress.note('not reported')
    assert len(_lines(path)) == len(lines)


def test_peak_memory_is_reported_per_step_and_for_the_run(tmp_path, monkeypatch):
    path = tmp_path / 'progress.txt'
    peaks = iter([2.5, 7.25])
    monkeypatch.setattr(progress, 'peak_memory', lambda: next(peaks, 1.0))
    monkeypatch.setattr(progress, 'reset_peak_memory', lambda: True)
    with progress.Progress('long-term', 60465, ['bias', 'trace'], path=path) as run:
        with run.step('bias'):
            pass
        with run.step('trace'):
            pass
    lines = _lines(path)
    assert lines[2].endswith(', peak memory 2.5 GB)')
    assert lines[4].endswith(', peak memory 7.2 GB)')
    assert lines[-1].endswith(', peak memory 7.2 GB')


def test_peak_memory_without_reset_is_marked_so_far(tmp_path, monkeypatch):
    path = tmp_path / 'progress.txt'
    monkeypatch.setattr(progress, 'reset_peak_memory', lambda: False)
    with progress.Progress('long-term', 60465, ['bias'], path=path) as run:
        with run.step('bias'):
            pass
    assert _lines(path)[2].endswith(' GB so far)')


def test_peak_memory_of_this_process():
    assert 0.01 < progress.peak_memory() < 1000


def test_progress_names_the_failed_step_and_raises(tmp_path):
    path = tmp_path / 'progress.txt'
    with pytest.raises(RuntimeError, match='no arcs'):
        with progress.Progress('long-term', 60465, ['bias', 'wave'], path=path) as run:
            with run.step('bias'):
                pass
            with run.step('wave'):
                raise RuntimeError('no arcs')
    lines = _lines(path)
    assert lines[-2].startswith('PROGRESS long-term 60465: step 2/2 wave FAILED after ')
    assert lines[-1].startswith('PROGRESS long-term 60465: STOPPED in step wave after ')
    assert 'RuntimeError: no arcs' in lines[-1]
    assert '(done: bias ' in lines[-1]
    assert progress._current is None


def test_reduce_longterm_sequence_writes_progress_file(tmp_path, monkeypatch):
    logpath = tmp_path / 'lvm-calibrations-11111-60465.log'
    monkeypatch.setattr(run_calseq, 'start_logging', lambda *args, **kwargs: logpath)
    called = []

    def fake_step(name):
        def run(**kwargs):
            progress.note(f'working on {name}')
            called.append(name)
        return run

    for name, func in [('bias', 'create_bias'), ('trace', 'create_traces'), ('wave', 'create_wavelengths'),
                       ('twilight', 'create_twilight_fiberflats')]:
        monkeypatch.setattr(run_calseq, func, fake_step(name))

    run_calseq.reduce_longterm_sequence(60465, only_cals={'twilight', 'bias', 'wave', 'trace'},
                                        link_pixelmasks=False)

    assert called == ['bias', 'trace', 'wave', 'twilight']
    lines = _lines(tmp_path / 'lvm-calibrations-11111-60465-progress.txt')
    assert lines[0] == 'PROGRESS long-term 60465: started, 4 steps: bias, trace, wave, twilight'
    assert 'PROGRESS long-term 60465: step 3/4 wave started' in lines
    assert 'PROGRESS long-term 60465: wave: working on wave' in lines
    assert lines[-1].startswith('PROGRESS long-term 60465: finished, all 4 steps done in ')


def test_reduce_longterm_sequence_dry_run_is_labelled(tmp_path, monkeypatch):
    logpath = tmp_path / 'lvm-calibrations-11111-60465.log'
    monkeypatch.setattr(run_calseq, 'start_logging', lambda *args, **kwargs: logpath)
    monkeypatch.setattr(run_calseq, 'create_bias', lambda **kwargs: None)
    run_calseq.reduce_longterm_sequence(60465, only_cals={'bias'}, link_pixelmasks=False, dry_run=True)
    lines = _lines(tmp_path / 'lvm-calibrations-11111-60465-progress.txt')
    assert lines[0] == 'PROGRESS long-term 60465 (dry run): started, 1 step: bias'
