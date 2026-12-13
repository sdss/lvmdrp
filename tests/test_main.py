# encoding: utf-8
#

import os


def test_mock_sas():
    assert 'pytest' in os.getenv("SAS_BASE_DIR")
    assert os.getenv("LVMDRP_VERSION") == 'test'


def test_mock_drpver():
    from lvmdrp import __version__
    assert __version__ == 'test'

def test_run_drp_passes_every_option_to_each_night(monkeypatch, tmp_path):
    """ with several nights (drp run -e, -m list or range), run_drp calls itself once per night:
    the sky method and the calibration directory must reach those calls """
    import inspect

    from lvmdrp import main

    calib = tmp_path / 'calib'
    calib.mkdir()
    monkeypatch.setenv('LVM_MASTER_DIR', str(calib))
    run_drp, calls = main.run_drp, []
    monkeypatch.setattr(main, 'run_drp', lambda **kw: calls.append(kw) or {})
    run_drp(mjd=[60520, 60521], sky_method='farlines_nearcont', calib_dir=str(calib), from_cframe=True)
    assert [c['mjd'] for c in calls] == [60520, 60521]
    assert all(c['sky_method'] == 'farlines_nearcont' and c['from_cframe'] for c in calls)
    assert all(os.path.samefile(c['calib_dir'], calib) for c in calls)
    # every option of run_drp is passed on, so that none is lost again
    options = set(inspect.signature(run_drp).parameters) - {'mjd'}
    assert options <= set(calls[0])
