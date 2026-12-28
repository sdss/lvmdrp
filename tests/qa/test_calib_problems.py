# encoding: utf-8
"""Tests of the list of problems of the calibration epochs (lvmdrp.qa.calib_problems)."""

import os

import pandas as pd
import pytest
from astropy.io import fits
from click.testing import CliRunner

from lvmdrp.core.constants import CAMERAS
from lvmdrp.qa.calib_problems import (build_problems, channel_errors, epoch_problems, epoch_problems_path,
                                      frame_problems, master_problems, problems_text, set_problems,
                                      set_problems_path, write_epoch_problems, write_set_problems)
from lvmdrp.qa.calibrations import MASTER_KINDS, epoch_progress_path, frame_qa_path, master_path, read_qa_table, write_qa_table


DRPVER = 'qatest'


def _masters(epoch, redux, drop=(), **cards):
    """The masters of an epoch without problems, except those in `drop`; `cards` = {kind: header cards}"""
    good = {'bias': {'NFRAMES': 95}, 'wave': {'NFRAMES': 12}, 'fiberflat_twilight': {'STDFMEAS': 12, 'STDFMISS': ''}}
    for kind, per_camera in MASTER_KINDS.items():
        for name in CAMERAS if per_camera else 'brz':
            if (kind, name) in drop:
                continue
            path = master_path(epoch, kind, name, drpver=DRPVER, redux_dir=redux)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            fits.PrimaryHDU(header=fits.Header({**good.get(kind, {}), **cards.get(kind, {})})).writeto(path)


def _frames(epoch, redux, qaqual=('GOOD', 'GOOD'), drpqual=(0, 0), **meta):
    table = pd.DataFrame({'epoch': epoch, 'night': epoch, 'expnum': [1000, 1001], 'camera': 'b1', 'calib': 'twilight',
                          'qaqual': qaqual, 'drpqual': drpqual})
    write_qa_table(table, frame_qa_path(epoch, DRPVER, redux_dir=redux), meta={'NCHOSEN': 2, 'NMISSING': 0, **meta})


def _progress(epoch, redux, *texts, dry_run=False):
    path = epoch_progress_path(epoch, DRPVER, redux_dir=redux)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    label = f'long-term {epoch}' + (' (dry run)' if dry_run else '')
    with open(path, 'a') as f:
        for text in texts:
            f.write(f'2026-12-26 10:00:00 PROGRESS {label}: {text}\n')


@pytest.fixture
def redux(tmp_path):
    return str(tmp_path / 'redux')


def test_no_problems(redux):
    _masters(60100, redux)
    _frames(60100, redux)
    _progress(60100, redux, 'started, 1 steps: bias', 'bias: camera b1 (1/9)', 'finished, 1 steps in 1 h 00 min')
    problems = epoch_problems(60100, drpver=DRPVER, redux_dir=redux)
    assert len(problems) == 0
    assert 'no problems found' in problems_text(problems, [60100])


def test_missing_masters(redux):
    _masters(60100, redux, drop=[('wave', 'z2'), ('wave', 'z3')])
    problems = master_problems(60100, drpver=DRPVER, redux_dir=redux)
    assert problems.values.tolist() == [[60100, 'ERROR', 'wave', 'no master wave: z2, z3', 'z']]
    problems = master_problems(60200, drpver=DRPVER, redux_dir=redux)
    assert len(problems) == len(MASTER_KINDS) and (problems.level == 'ERROR').all()
    assert problems.problem.str.endswith(': all').all()


@pytest.mark.parametrize('cards, level, text', [
    ({'STDFMEAS': 2, 'STDFMISS': '3,4,5,6,7,8,9,10,11,12'}, 'ERROR', '(P1-3, 4, 5, 6, 7, 8, 9, 10, 11, 12); do not flux'),
    ({'STDFMEAS': 11, 'STDFMISS': '2'}, 'WARNING', '11 of 12 standard fibers have a measured flat'),
    ({'STDFMEAS': 0, 'STDFMISS': ''}, 'ERROR', '0 of 12')])
def test_standard_fibers_not_measured(redux, cards, level, text):
    _masters(60100, redux, fiberflat_twilight=cards)
    problems = master_problems(60100, drpver=DRPVER, redux_dir=redux)
    # the three channels in one line
    assert len(problems) == 1 and problems.level[0] == level and problems.calib[0] == 'twilight'
    assert problems.problem[0].startswith('channel b, r, z: ') and text in problems.problem[0]


def test_standard_fibers_not_recorded(redux):
    _masters(60100, redux, drop=[('fiberflat_twilight', c) for c in 'brz'])
    for channel in 'brz':
        fits.PrimaryHDU().writeto(master_path(60100, 'fiberflat_twilight', channel, drpver=DRPVER, redux_dir=redux))
    problems = master_problems(60100, drpver=DRPVER, redux_dir=redux)
    assert problems.level.tolist() == ['WARNING'] and 'no record' in problems.problem[0]


def test_few_exposures(redux):
    _masters(60100, redux, bias={'NFRAMES': 15}, wave={'NFRAMES': 5})
    problems = master_problems(60100, drpver=DRPVER, redux_dir=redux)
    assert problems.problem.tolist() == ['master bias made from 15 exposures (fewer than 30): all cameras',
                                         'master wave made from 5 exposures (fewer than 12): all cameras']


def test_build_problems_latest_run(redux):
    _progress(60100, redux, 'started, 2 steps: wave, twilight', 'wave: WARNING old problem', 'STOPPED in step wave: old')
    _progress(60100, redux, 'started, 2 steps: wave, twilight',
              'wave: WARNING incomplete arc set: arc 3466 skipped in camera b1',
              'wave: WARNING incomplete arc set: arc 3466 skipped in camera r2',
              'twilight: WARNING standard fiber P1-4 not lit in twilight 15477',
              'twilight: WARNING standard fiber P1-4 not lit in twilight 15477',
              'twilight: WARNING standard fiber P1-5 not lit in twilight 15478', 'finished, 2 steps in 1 h 00 min')
    _progress(60100, redux, 'started, 1 steps: wave', 'wave: WARNING dry', dry_run=True)
    problems = build_problems(60100, DRPVER, redux_dir=redux)
    assert problems.problem.tolist() == [
        'incomplete arc set: arc 3466 skipped in camera b1, r2',
        '2 standard fibers named in the header (CALIBFIB) but not lit (exposure): P1-4 (15477), P1-5 (15478)']
    _progress(60100, redux, 'started, 2 steps: wave, twilight', 'STOPPED in step wave: no arcs')
    problems = build_problems(60100, DRPVER, redux_dir=redux)
    assert problems[['level', 'problem']].values.tolist() == [['ERROR', 'STOPPED in step wave: no arcs']]


def test_similar_problems_together(redux):
    _progress(60100, redux, 'started, 1 steps: wave',
              'wave: WARNING incomplete arc set: arc 3453 has lamps argon on, not neon, hgne, xenon',
              'wave: WARNING incomplete arc set: arc 3454 has lamps argon on, not neon, hgne, xenon',
              'wave: WARNING incomplete arc set: arc 3457 has lamps neon on, not hgne, argon, xenon')
    assert build_problems(60100, DRPVER, redux_dir=redux).problem.tolist() == [
        'incomplete arc set: arcs 3453, 3454: each has lamps argon on, not neon, hgne, xenon',
        'incomplete arc set: arc 3457 has lamps neon on, not hgne, argon, xenon']
    problems = pd.DataFrame([[e, 'WARNING', 'bias', 'same'] for e in (1, 2, 3)] + [[2, 'ERROR', 'wave', 'one']],
                            columns=['epoch', 'level', 'calib', 'problem'])
    assert '  1, 2, 3  bias: same' in problems_text(problems, [1, 2, 3, 4])
    assert '  all epochs  bias: same' in problems_text(problems, [1, 2, 3])
    assert '  2  wave: one' in problems_text(problems, [1, 2, 3])


def test_frame_problems(redux):
    assert 'no frame table' in frame_problems(60100, DRPVER, redux_dir=redux).problem[0]
    _frames(60100, redux, qaqual=('GOOD', 'BAD'), drpqual=(1, 0), NMISSING=1)
    text = ' | '.join(frame_problems(60100, DRPVER, redux_dir=redux).problem)
    assert '1 of 2 frames chosen' in text and 'marked BAD (QAQUAL): 1001' in text
    assert 'flagged CHANNELB (DRPQUAL): 1000' in text


def test_write_and_command(redux, tmp_path):
    from lvmdrp.cli.drp import qa_calib_problems_cli
    _masters(60100, redux)
    _frames(60100, redux)
    _masters(60200, redux, bias={'NFRAMES': 15}, fiberflat_twilight={'STDFMEAS': 2, 'STDFMISS': '3,4'})
    _frames(60200, redux)
    path = write_epoch_problems(60200, DRPVER, redux_dir=redux)
    assert path == epoch_problems_path(60200, DRPVER, redux_dir=redux) and '1 errors, 1 warnings' in open(path).read()
    assert set_problems([60200, 60100], drpver=DRPVER, redux_dir=redux).epoch.tolist() == [60200, 60200]
    output = str(tmp_path / 'problems.txt')
    result = CliRunner().invoke(qa_calib_problems_cli, ['-e', '60100,60200', '-d', DRPVER, '--redux-dir', redux, '-o', output])
    assert result.exit_code == 0, result.output
    text = open(output).read()
    assert '1 errors, 1 warnings; 1 of 2 epochs without problems' in text
    assert text.index('ERROR:') < text.index('WARNING:')


def _set(epoch, calib_dir, redux, **kwargs):
    """The masters of :func:`_masters` in a calibration set"""
    _masters(epoch, redux, **kwargs)
    source = os.path.dirname(master_path(epoch, 'bias', 'b1', drpver=DRPVER, redux_dir=redux))
    os.makedirs(calib_dir, exist_ok=True)
    os.rename(source, os.path.join(calib_dir, str(epoch)))


def test_channels(redux):
    _progress(60100, redux, 'started, 1 steps: wave', 'wave: WARNING incomplete arc set: arc 3466 skipped in camera b1',
              'wave: WARNING incomplete arc set: arc 3466 skipped in camera z2')
    assert build_problems(60100, DRPVER, redux_dir=redux).channels.tolist() == ['bz']
    _masters(60100, redux, drop=[('bias', 'r1'), ('lsf', 'b1'), ('lsf', 'z1')], wave={'NFRAMES': 3})
    problems = master_problems(60100, drpver=DRPVER, redux_dir=redux)
    assert dict(zip(problems.problem.str.split(':').str[0], problems.channels)) == {
        'no master bias': 'r', 'no master lsf': 'bz', 'master wave made from 3 exposures (fewer than 12)': 'brz'}


def test_list_of_a_set(redux, tmp_path):
    calib = str(tmp_path / 'calib')
    path = set_problems_path(60100, calib)
    assert channel_errors(path) is None
    # nothing wrong: a list without rows, not the same as no list
    _set(60100, calib, redux)
    assert write_set_problems(60100, calib) == path and len(read_qa_table(path)) == 0
    assert channel_errors(path) == {'b': [], 'r': [], 'z': []}
    # a warning is not an error
    _set(60200, calib, redux, bias={'NFRAMES': 15})
    path = write_set_problems(60200, calib)
    assert len(read_qa_table(path)) == 1 and channel_errors(path) == {'b': [], 'r': [], 'z': []}
    _set(60300, calib, redux, drop=[('wave', 'z2'), ('bias', 'r1'), ('lsf', 'z1')])
    assert channel_errors(write_set_problems(60300, calib)) == {'b': [], 'r': ['bias'], 'z': ['wave']}
    with open(path, 'w') as f:
        f.write('not a table')
    assert channel_errors(path) is None


def test_list_keeps_notes_of_masters_not_copied(redux, tmp_path):
    calib = str(tmp_path / 'calib')
    _set(60100, calib, redux)
    _frames(60100, redux)
    _progress(60100, redux, 'started, 2 steps: bias, wave', 'bias: WARNING one', 'wave: WARNING two')
    path = write_set_problems(60100, calib, drpver=DRPVER, kinds=['bias', 'wave'], redux_dir=redux)
    assert set(read_qa_table(path).problem) == {'one', 'two'}
    # only the wavelengths copied again, from a better build
    _progress(60100, redux, 'started, 1 steps: wave', 'finished')
    write_set_problems(60100, calib, drpver=DRPVER, kinds=['wave', 'lsf'], redux_dir=redux)
    assert set(read_qa_table(path).problem) == {'one'}
    # the list written again without a build: the notes stay
    write_set_problems(60100, calib)
    assert set(read_qa_table(path).problem) == {'one'}
    # stopped after the masters copied were made, or before
    _progress(60100, redux, 'started, 3 steps: bias, wave, twilight', 'STOPPED in step wave: no arcs')
    write_set_problems(60100, calib, drpver=DRPVER, kinds=['bias'], redux_dir=redux)
    assert channel_errors(path)['b'] == []
    write_set_problems(60100, calib, drpver=DRPVER, kinds=['bias', 'fiberflat_twilight'], redux_dir=redux)
    assert channel_errors(path) == {c: ['build'] for c in 'brz'}


def test_list_is_not_written_through_a_link(redux, tmp_path):
    source, calib = str(tmp_path / 'source'), str(tmp_path / 'calib')
    _set(60100, source, redux)
    _set(60100, calib, redux, drop=[('bias', 'r1')])
    old = write_set_problems(60100, source)
    os.symlink(old, set_problems_path(60100, calib))
    path = write_set_problems(60100, calib)
    assert not os.path.islink(path) and channel_errors(path)['r'] == ['bias'] and channel_errors(old)['r'] == []


def test_command_into_set(redux, tmp_path):
    from lvmdrp.cli.drp import qa_calib_problems_cli
    from lvmdrp.utils.calibset import check_calibration_set, write_manifest
    calib, output = str(tmp_path / 'calib'), str(tmp_path / 'problems.txt')
    _set(60100, calib, redux)
    _set(60200, calib, redux, fiberflat_twilight={'STDFMEAS': 2})
    write_manifest(calib)
    args = ['-e', '60100,60200', '-o', output]
    assert CliRunner().invoke(qa_calib_problems_cli, [*args, '-d', DRPVER, '--into-set']).exit_code != 0
    assert CliRunner().invoke(qa_calib_problems_cli, [*args, '--calib-dir', calib]).exit_code == 0
    assert not os.path.exists(set_problems_path(60100, calib))
    result = CliRunner().invoke(qa_calib_problems_cli, [*args, '--calib-dir', calib, '--into-set'])
    assert result.exit_code == 0, result.output
    assert channel_errors(set_problems_path(60100, calib))['b'] == []
    assert channel_errors(set_problems_path(60200, calib))['b'] == ['twilight']
    assert not any(check_calibration_set(calib).values())
