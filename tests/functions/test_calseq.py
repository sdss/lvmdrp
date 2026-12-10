# encoding: utf-8
#
# test_calseq.py

import numpy as np
import pandas as pd
import pytest

from lvmdrp.core.constants import LVM_NBLOCKS
from lvmdrp.functions.run_calseq import SLITMAP, choose_sequence, get_sequence_iterator


def _frames(expnums, calibfibs=None, cameras=("b1", "r1", "z1")):
    calibfibs = calibfibs or [None] * len(expnums)
    rows = [{"mjd": 60500, "tileid": 11111, "expnum": expnum, "camera": camera, "calibfib": calibfib,
             "imagetyp": "flat", "ldls": True, "quartz": False}
            for expnum, calibfib in zip(expnums, calibfibs) for camera in cameras]
    return pd.DataFrame(rows)


def test_choose_sequence_nightly_keeps_all_cameras_of_first_exposures():
    frames = _frames([103, 101, 102])
    chosen, expnums = choose_sequence(frames, calibration="wave", kind="nightly")
    np.testing.assert_array_equal(expnums, [101, 102])
    assert len(chosen) == 2 * 3
    assert set(chosen.camera) == {"b1", "r1", "z1"}


def test_get_sequence_iterator_without_exposed_standards_fits_all_blocks():
    frames = _frames([101, 102], cameras=("b1",))
    exposed, unexposed = get_sequence_iterator(frames, camera="b1")
    assert list(exposed) == [101]
    std_fiberid, block_idxs = exposed[101]
    assert std_fiberid is None
    assert block_idxs == list(range(LVM_NBLOCKS))
    nstds = ((SLITMAP["spectrographid"] == 1) & (SLITMAP["telescope"] == "Spec")).sum()
    assert len(unexposed) == nstds


def test_get_sequence_iterator_assigns_missing_blocks_to_first_exposed_standard():
    slitmap = SLITMAP[(SLITMAP["spectrographid"] == 1) & (SLITMAP["telescope"] == "Spec")]
    std = slitmap["orig_ifulabel"][0]
    block = int(slitmap["blockid"][0][1:]) - 1
    frames = _frames([101, 102], calibfibs=[None, std], cameras=("b1",))
    exposed, unexposed = get_sequence_iterator(frames, camera="b1")
    assert list(exposed) == [102]
    assert exposed[102][0] == std
    assert sorted(exposed[102][1]) == list(range(LVM_NBLOCKS))
    assert block in exposed[102][1]
    assert std not in unexposed


def _selection_frames(expnums, cameras=('b1', 'b2', 'b3', 'r1', 'r2', 'r3', 'z1', 'z2', 'z3'), mjd=60100):

    return pd.DataFrame([{'mjd': mjd, 'expnum': e, 'camera': c, 'qaqual': 'GOOD'} for e in expnums for c in cameras])


@pytest.fixture
def selection_steps(monkeypatch):
    """Stand-ins for the steps of the build: {calib: frames} per epoch, set by the test"""
    import lvmdrp.functions.run_calseq as rc
    frames = {}
    for name, calib in (('create_bias', 'bias'), ('create_traces', 'trace'), ('create_wavelengths', 'wave'),
                        ('create_dome_fiberflats', 'dome'), ('create_twilight_fiberflats', 'twilight')):
        def step(*args, calib=calib, mjd=None, dry_run=False, **kwargs):
            assert dry_run
            result = frames[(mjd, calib)]
            if isinstance(result, Exception):
                raise result
            return result
        monkeypatch.setattr(rc, name, step)
    return frames


def test_longterm_frame_selection(selection_steps):
    from lvmdrp.functions.run_calseq import longterm_frame_selection
    epochs = {60100: {'flavors': {'bias': '60100', 'trace': '60101', 'wave': '60101', 'twilight': '60102'}},
              60200: {'flavors': {'bias': '60200-602000', 'trace': '60201', 'wave': '60201', 'twilight': '60202'}}}
    selection_steps.update({(60100, 'bias'): _selection_frames(range(100)), (60100, 'trace'): _selection_frames(range(200, 212)),
                            (60100, 'wave'): None, (60100, 'twilight'): ValueError('broken metadata')})
    table, problems = longterm_frame_selection(60100, epochs=epochs)
    assert set(table.calib) == {'bias', 'trace'} and len(table) == 112 * 9
    assert list(table.columns[:2]) == ['epoch', 'calib'] and set(table.epoch) == {60100}
    assert problems == [{'epoch': 60100, 'calib': 'wave', 'problem': 'no frames found'},
                        {'epoch': 60100, 'calib': 'twilight', 'problem': 'selection failed: broken metadata'}]
    # a mistyped range of nights: not selected (the step is not even called), reported
    selection_steps.update({(60200, 'trace'): _selection_frames([1]), (60200, 'wave'): _selection_frames([2]),
                            (60200, 'twilight'): _selection_frames([3])})
    table, problems = longterm_frame_selection(60200, epochs=epochs)
    assert set(table.calib) == {'trace', 'wave', 'twilight'}
    assert problems[0]['calib'] == 'bias' and "541801 nights in the epochs file ('60200-602000')" in problems[0]['problem']


def test_frame_selection_summary():

    from lvmdrp.functions.run_calseq import frame_selection_summary
    parts = []
    for epoch, nbias in ((60100, 100), (60200, 110), (60300, 15)):
        for calib, frames in (('bias', _selection_frames(range(nbias))), ('wave', _selection_frames(range(500, 524)))):
            frames = frames.copy()
            frames.insert(0, 'calib', calib)
            frames.insert(0, 'epoch', epoch)
            parts.append(frames)
    table = pd.concat(parts, ignore_index=True)
    # one camera missing from the arcs of 60200
    table = table[~((table.epoch == 60200) & (table.calib == 'wave') & (table.camera == 'z3'))]
    problems = [{'epoch': 60400, 'calib': 'bias', 'problem': 'no frames found'}]
    text = frame_selection_summary(table, problems)
    assert 'Frames chosen by the long-term build, 4 epochs (dry run)' in text
    assert '60100            100          24' in text
    assert '60200            110      24 (8)  *' in text
    assert '60300             15          24  *' in text
    assert 'epochs to look at: 3' in text
    assert '  60200: wave: 8 cameras of 9' in text
    assert '  60300: bias: 15 exposures, median of the epochs 100' in text
    assert '  60400: bias: no frames found' in text


def test_selection_summary_cli(selection_steps, tmp_path):
    import yaml
    from click.testing import CliRunner
    from lvmdrp.cli.drp import cli
    epochs_file = str(tmp_path / 'epochs.yaml')
    with open(epochs_file, 'w') as f:
        yaml.safe_dump({'epochs': {60100: {'flavors': {'bias': '60100', 'trace': '60101', 'wave': '60101',
                                                       'twilight': '60102'}}}}, f)
    for calib, expnums in (('bias', range(100)), ('trace', range(200, 212)), ('wave', range(300, 324)),
                           ('twilight', range(400, 412))):
        selection_steps[(60100, calib)] = _selection_frames(expnums)
    out = str(tmp_path / 'selection.txt')
    result = CliRunner().invoke(cli, ['calibrations', 'selection-summary', '--epochs-file', epochs_file, '-o', out])
    assert result.exit_code == 0, result.output
    assert '60100            100          12          24          12' in open(out).read()
    frames = pd.read_csv(str(tmp_path / 'selection.csv'))
    assert len(frames) == (100 + 12 + 24 + 12) * 9
