# encoding: utf-8
#
# Tests of the records of exposures that stopped, and of their rows in the drpall

import pandas as pd
import pytest

import lvmdrp.main as main
from lvmdrp.utils import metadata, stopped
from lvmdrp.utils.bitmask import ReductionStatus
from lvmdrp.utils.metadata import drpall_path, get_frames_metadata, update_summary_file

TILE = 1054755
VERSION = 'test'


@pytest.fixture(autouse=True)
def version(monkeypatch):
    """ the label of the fake frames, whatever was imported first """
    monkeypatch.setattr(main, 'drpver', VERSION)
    monkeypatch.setattr(metadata, 'DRPVER', VERSION)
    # these runs reduce nothing: no flux-calibration reference is needed
    monkeypatch.setattr(main.fluxref, 'load_reference', lambda name: None)


@pytest.fixture()
def redux(tmp_path, monkeypatch):
    monkeypatch.setenv('LVM_SPECTRO_REDUX', str(tmp_path / 'redux'))
    return tmp_path / 'redux'


def _drpall(out):
    return pd.read_hdf(drpall_path(VERSION, output_dir=str(out)).replace('.fits', '.h5'),
                       'summary').set_index('expnum')


def test_records(redux):
    assert stopped.read_records('v') == []
    stopped.started('v', TILE, 60311, 9611)
    assert [r['reason'] for r in stopped.read_records('v')] == [stopped.NOT_FINISHED]
    assert stopped.stopped('v', TILE, 60311, 9611, ValueError('bad\n \x1b[31mvalue\x1b[0m')) == 'ValueError: bad value'
    stopped.stopped('v', 11111, 60310, 9600, stopped.ReductionStopped('no stacked file'))
    records = stopped.read_records('v')
    assert [(r['expnum'], r['mjd'], r['tileid'], r['reason']) for r in records] == [
        (9600, 60310, 11111, 'no stacked file'), (9611, 60311, TILE, 'ValueError: bad value')]
    # a file that can't be read does not hide the others
    stopped.record_path('v', 11111, 9601).write_text('{')
    assert len(stopped.read_records('v')) == 2
    stopped.finished('v', TILE, 9611)
    stopped.finished('v', TILE, 9611)
    assert [r['expnum'] for r in stopped.read_records('v')] == [9600]
    assert len(stopped.reason_of(ValueError('x' * 1000))) == stopped.MAX_REASON


@pytest.mark.parametrize('stopped_first', [False, True])
def test_rows(make_fits, make_framefits, tmp_path, stopped_first):
    """ the row of a stopped exposure leaves the types and values of the others as they are """
    mjd = 60316 if stopped_first else 60313
    good, bad = (9622, 9623) if stopped_first else (9620, 9621)
    for expnum in (good, bad):
        make_fits(tileid=TILE, mjd=mjd, cameras=['b1'], expnum=expnum)
    get_frames_metadata(mjd)
    sframe = make_framefits(kind='S', tileid=TILE, mjd=mjd, expnum=good)
    pars = dict(tileid=TILE, mjd=mjd, drpver=VERSION)
    update_summary_file(sframe, expnum=good, master_mjd=60255, output_dir=str(tmp_path / 'alone'), **pars)
    alone = _drpall(tmp_path / 'alone')

    out = str(tmp_path / 'both')
    steps = [lambda: update_summary_file(sframe, expnum=good, master_mjd=60255, output_dir=out, **pars),
             lambda: update_summary_file(None, expnum=bad, master_mjd=-999, output_dir=out,
                                         stopped='GaiaUnavailable: no Gaia', **pars)]
    for step in steps[::-1] if stopped_first else steps:
        step()
    both = _drpall(out)
    assert set(both.index) == {good, bad}
    pd.testing.assert_series_equal(both.loc[good], alone.loc[good])
    kinds = {c: (alone[c].dtype.kind, both[c].dtype.kind) for c in alone if (alone[c].dtype.kind == 'O') != (both[c].dtype.kind == 'O')}
    assert kinds == {}
    row = both.loc[bad]
    assert row['stopped'] == 'GaiaUnavailable: no Gaia' and row['status'] == ReductionStatus.FAILED.value
    assert (row['filename'], row['location'], row['fluxcal'], row['drpqual'], row['tileid']) == ('None', 'None', 'None', -999, TILE)
    assert both.loc[good, 'stopped'] == 'None' and both.loc[good, 'status'] == ReductionStatus.FINISHED.value
    # reduced again, with success
    update_summary_file(sframe, expnum=bad, master_mjd=60255, output_dir=out, **pars)
    again = _drpall(out)
    assert len(again) == 2 and (again['stopped'] == 'None').all()


def test_rebuild(make_fits, make_framefits, monkeypatch, tmp_path):
    """ drp summary adds the stopped exposures; a record is newer than an lvmSFrame of the exposure """
    monkeypatch.setattr(main, 'get_master_mjd', lambda mjd: 60255)
    mjd, good, bad, killed = 60314, 9630, 9631, 9632
    for expnum in (good, bad, killed):
        make_fits(tileid=TILE, mjd=mjd, cameras=['b1'], expnum=expnum)
    get_frames_metadata(mjd)
    for expnum in (good, bad):
        make_framefits(kind='S', tileid=TILE, mjd=mjd, expnum=expnum)
    stopped.stopped(VERSION, TILE, mjd, bad, ValueError('no good'))
    stopped.started(VERSION, TILE, mjd, killed)
    try:
        main.create_drpall(drp_version=VERSION, overwrite=True, output_dir=str(tmp_path))
        drpall = _drpall(tmp_path)
        assert drpall.loc[[good, bad, killed], 'stopped'].tolist() == ['None', 'ValueError: no good', stopped.NOT_FINISHED]
        assert drpall.loc[[good, bad, killed], 'status'].tolist() == [2, 4, 1]
        from astropy.table import Table
        table = Table.read(drpall_path(VERSION, output_dir=str(tmp_path)))
        assert 'ValueError: no good' in [str(x) for x in table['stopped']]
    finally:
        for expnum in (bad, killed):
            stopped.finished(VERSION, TILE, expnum)


@pytest.mark.parametrize('result, options, reason', [
    (True, {}, None), (None, {}, 'stopped before its end, see the log'), (ValueError('broken'), {}, 'ValueError: broken'),
    (ValueError('broken'), {'skip_drpall': True}, 'ValueError: broken')])
def test_run_drp(tmp_path, redux, monkeypatch, result, options, reason):
    """ a run records an exposure that stops, on disk and in the drpall, and forgets one that finishes """
    (tmp_path / 'raw' / '60315').mkdir(parents=True)
    monkeypatch.setenv('LVM_DATA_S', str(tmp_path / 'raw'))
    frames = pd.DataFrame({'expnum': 9640, 'mjd': 60315, 'tileid': TILE, 'camera': ['b1', 'r1'], 'imagetyp': 'object',
                           'qaqual': 'GOOD'})
    monkeypatch.setattr(main, 'update_metadata', lambda mjd: None)
    monkeypatch.setattr(main, 'get_frames_metadata', lambda mjd: frames)
    monkeypatch.setattr(main, 'load_excludes', lambda: None)
    monkeypatch.setattr(main, 'remove_excluded_frames', lambda frames, excludes: frames)
    rows = []

    def reduce(expnum, **kwargs):
        # the record is there while the exposure is being reduced
        assert [r['reason'] for r in stopped.read_records(VERSION)] == [stopped.NOT_FINISHED]
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(main, 'science_reduction', reduce)
    monkeypatch.setattr(main, 'start_logging', lambda *a: 'log')
    monkeypatch.setattr(main, 'update_summary_file', lambda *a, **k: rows.append(k['stopped']))
    assert main.run_drp(mjd=60315, expnum=9640, **options) == {9640: 'done' if reason is None else 'failed'}
    assert [r['reason'] for r in stopped.read_records(VERSION)] == ([] if reason is None else [reason])
    assert rows == ([] if reason is None or options else [reason])


@pytest.mark.parametrize('options', [{'from_cframe': True, 'new_cframe': True}, {'from_cframe': True, 'from_frame': True}])
def test_run_drp_no_record(tmp_path, redux, monkeypatch, options):
    """ trials and options that exclude each other leave no record """
    (tmp_path / 'raw' / '60315').mkdir(parents=True)
    monkeypatch.setenv('LVM_DATA_S', str(tmp_path / 'raw'))
    frames = pd.DataFrame({'expnum': [9640], 'mjd': 60315, 'tileid': TILE, 'camera': 'b1', 'imagetyp': 'object', 'qaqual': 'GOOD'})
    monkeypatch.setattr(main, 'update_metadata', lambda mjd: None)
    monkeypatch.setattr(main, 'get_frames_metadata', lambda mjd: frames)
    monkeypatch.setattr(main, 'load_excludes', lambda: None)
    monkeypatch.setattr(main, 'remove_excluded_frames', lambda frames, excludes: frames)
    monkeypatch.setattr(main, 'start_logging', lambda *a: 'log')
    monkeypatch.setattr(main, 'science_reduction', lambda *a, **k: None)
    assert main.run_drp(mjd=60315, expnum=9640, **options) == {9640: 'failed'}
    assert stopped.read_records(VERSION) == []
