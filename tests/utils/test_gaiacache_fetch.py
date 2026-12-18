# encoding: utf-8
#
# The fetch of utils.gaiacache: what is missing, where it may come from, and in which order

import pandas as pd
import pytest

from lvmdrp.utils import gaiacache


def _exposures():
    return pd.DataFrame([
        {'expnum': 1, 'field_list': True, 'std_missing': '11 12', 'field_missing': '', 'note': ''},
        {'expnum': 2, 'field_list': False, 'std_missing': '', 'field_missing': '', 'note': ''},
        {'expnum': 3, 'field_list': False, 'std_missing': '', 'field_missing': '',
         'note': 'field list unreadable: bad'},
        {'expnum': 4, 'field_list': True, 'std_missing': '', 'field_missing': '12 13', 'note': ''},
    ])


def test_missing_files():
    names = gaiacache.missing_files(_exposures())
    # field lists first; an unreadable list is not asked for again; each star once, two files each
    assert names == ['2_ids.ecsv',
                     'gaia_spec_11.csv', 'gaia_spec_11_sampling.csv',
                     'gaia_spec_12.csv', 'gaia_spec_12_sampling.csv',
                     'gaia_spec_13.csv', 'gaia_spec_13_sampling.csv']


def test_utah_cache_path(monkeypatch, tmp_path):
    monkeypatch.setenv('SAS_BASE_DIR', str(tmp_path))
    assert gaiacache.utah_cache_path(tmp_path / gaiacache.UTAH_CACHE)
    assert not gaiacache.utah_cache_path(tmp_path / 'elsewhere' / 'gaia_cache')


def test_fetch_from_utah_needs_utah_path(monkeypatch, tmp_path):
    monkeypatch.setenv('SAS_BASE_DIR', str(tmp_path))
    cache = tmp_path / 'elsewhere'
    cache.mkdir()
    (cache / 'gaia_spec_11.csv').write_text('x')
    copied, not_copied = gaiacache.fetch_from_utah(['gaia_spec_11.csv', 'gaia_spec_12.csv'], cache_dir=cache)
    # a file already here is not asked for; nothing is copied into a cache that is not at Utah's path
    assert copied == [] and not_copied == ['gaia_spec_12.csv']


# Utah is asked until it has nothing more to give (here one copy, then none), then Gaia
@pytest.mark.parametrize('sources, expected', [
    ('utah,gaia', ['check', 'utah', 'check', 'utah', 'gaia', 'check']),
    ('gaia', ['check', 'gaia', 'check']),
    ('utah', ['check', 'utah', 'check', 'utah', 'check']),
])
def test_fetch_order(monkeypatch, sources, expected):
    calls = []
    copies = iter([['2_ids.ecsv'], []])

    def check(mjds, cache_dir=None, exposures_csv=None, nights_csv=None):
        calls.append('check')
        return _exposures(), None

    def utah(names, cache_dir=None):
        calls.append('utah')
        return next(copies), []

    def gaia(ids, cache_dir=None, failed_csv=None):
        calls.append('gaia')
        assert ids == [11, 12, 13]
        return ids, pd.DataFrame()

    monkeypatch.setattr(gaiacache, 'check_gaia_cache', check)
    monkeypatch.setattr(gaiacache, 'fetch_from_utah', utah)
    monkeypatch.setattr(gaiacache, 'fetch_missing', gaia)
    gaiacache.main(['60502', '--fetch', '--sources', sources])
    assert calls == expected


def test_unknown_source():
    with pytest.raises(SystemExit):
        gaiacache.main(['60502', '--fetch', '--sources', 'mast'])
