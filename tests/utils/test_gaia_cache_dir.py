# encoding: utf-8
#
# The Gaia cache and the cache of the sky subtraction do not depend on the calibration directory in use

import subprocess

import pytest

from lvmdrp.core import xsky
from lvmdrp.core.constants import get_gaia_cache_dir, get_skyml_cache_dir, set_masters_dir
from lvmdrp.utils.gaiacache import default_cache_dir


def test_gaia_cache_default(monkeypatch, tmp_path):
    monkeypatch.delenv('LVM_GAIA_CACHE_DIR', raising=False)
    monkeypatch.setenv('SAS_BASE_DIR', '/sas')
    expected = '/sas/sdsswork/lvm/sandbox/calib/gaia_cache'
    assert get_gaia_cache_dir() == expected
    # another calibration directory does not move the cache
    monkeypatch.setenv('LVM_MASTER_DIR', str(tmp_path))
    set_masters_dir(str(tmp_path))
    assert get_gaia_cache_dir() == expected
    assert str(default_cache_dir()) == expected


def test_gaia_cache_env(monkeypatch, tmp_path):
    monkeypatch.setenv('LVM_GAIA_CACHE_DIR', str(tmp_path / 'cache'))
    assert get_gaia_cache_dir() == str(tmp_path / 'cache')
    assert str(default_cache_dir()) == str(tmp_path / 'cache')


def test_skyml_cache(monkeypatch, tmp_path):
    monkeypatch.delenv('LVMSKY_CACHE_DIR', raising=False)
    monkeypatch.setenv('SAS_BASE_DIR', '/sas')
    monkeypatch.setenv('LVM_MASTER_DIR', str(tmp_path))
    assert get_skyml_cache_dir() == '/sas/sdsswork/lvm/sandbox/skyml_cache'
    monkeypatch.setenv('LVMSKY_CACHE_DIR', str(tmp_path / 'cache'))
    assert get_skyml_cache_dir() == str(tmp_path / 'cache')


def test_skyml_cache_used_by_lvmskyml(monkeypatch, tmp_path):
    """lvmskyml, started as run_skyml starts it, keeps everything of its own in this cache"""
    monkeypatch.delenv('LVMSKY_CACHE_DIR', raising=False)
    monkeypatch.setenv('SAS_BASE_DIR', str(tmp_path / 'sas'))
    for name in ('LVMSKY_CONTEXT_CACHE', 'LVMSKY_SOLAR_ACTIVITY_DIR', 'LVMSKY_IONEX_DIR'):
        monkeypatch.delenv(name, raising=False)
    data_dir = tmp_path / 'sky'
    (data_dir / 'data').mkdir(parents=True)
    (data_dir / 'data' / 'bundle_manifest.json').touch()
    (data_dir / 'model.pt').touch()
    run = subprocess.run

    def ask_paths(command, env, **kwargs):
        code = ('from lvmskyml import paths as p; '
                'print(p.cache_dir(), p.context_cache_dir(), p.solar_activity_dir(), p.download_dir(), sep="\\n")')
        return run([command[0], '-c', code], env=env, **kwargs)

    monkeypatch.setattr(xsky.subprocess, 'run', ask_paths)
    messages = []
    monkeypatch.setattr(xsky.log, 'debug', messages.append)
    with pytest.raises(xsky.XSkyError):  # nothing is written
        xsky.run_skyml(tmp_path / 'cframe.fits', tmp_path / 'out' / 'product.fits', data_dir, gaia_dir=tmp_path)
    cache = tmp_path / 'sas' / 'sdsswork' / 'lvm' / 'sandbox' / 'skyml_cache'
    assert [m.removeprefix('lvmskyml: ') for m in messages] == [
        str(cache), str(cache / 'context'), str(cache / 'solar_activity'), str(cache / 'ionosphere')]
