# encoding: utf-8
#
# The Gaia cache does not depend on the calibration directory in use

from lvmdrp.core.constants import get_gaia_cache_dir, set_masters_dir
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
