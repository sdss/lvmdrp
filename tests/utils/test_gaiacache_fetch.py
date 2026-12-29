# encoding: utf-8
#
# The fetch of utils.gaiacache: what is missing, where it may come from, and in which order

import os
import shutil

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
    assert names == ['2_field_G16.5.ecsv', '2_sci_stars.ecsv',
                     'gaia_spec_11.csv', 'gaia_spec_11_sampling.csv',
                     'gaia_spec_12.csv', 'gaia_spec_12_sampling.csv',
                     'gaia_spec_13.csv', 'gaia_spec_13_sampling.csv']


def _fake_sdss_access(monkeypatch, at_utah):
    """An sdss_access whose commit copies, from `at_utah`, the files asked for to the same path
    below $SAS_BASE_DIR as at Utah, as the real one does."""
    import sys
    import types

    class Access:
        def __init__(self):
            self.base = os.environ['SAS_BASE_DIR']
            self.paths = []

        def remote(self):
            pass

        def add_file(self, path, input_type=None):
            self.paths.append(path)

        def set_stream(self):
            pass

        def commit(self):
            for path in self.paths:
                source = at_utah / os.path.relpath(path, self.base)
                if source.is_file():
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    shutil.copy(source, path)

    monkeypatch.setitem(sys.modules, 'sdss_access', types.SimpleNamespace(Access=Access))


def test_fetch_from_utah_through_a_link(monkeypatch, tmp_path):
    # the cache is reached through a symbolic link (refused by rsync 3.5): the files go through a
    # temporary directory; a file already here is not asked for; $SAS_BASE_DIR is restored
    utah = tmp_path / 'utah'
    (utah / gaiacache.UTAH_CACHE).mkdir(parents=True)
    (utah / gaiacache.UTAH_CACHE / 'gaia_spec_12.csv').write_text('y')
    _fake_sdss_access(monkeypatch, utah)
    monkeypatch.setenv('SAS_BASE_DIR', str(tmp_path / 'sas'))
    (tmp_path / 'disk' / 'gaia_cache').mkdir(parents=True)
    (tmp_path / 'sas').mkdir()
    (tmp_path / 'sas' / 'calib').symlink_to(tmp_path / 'disk')
    cache = tmp_path / 'sas' / 'calib' / 'gaia_cache'
    (cache / 'gaia_spec_11.csv').write_text('x')
    copied, not_copied, error = gaiacache.fetch_from_utah(
        ['gaia_spec_11.csv', 'gaia_spec_12.csv', 'gaia_spec_13.csv'], cache_dir=cache)
    assert copied == ['gaia_spec_12.csv'] and not_copied == ['gaia_spec_13.csv'] and error is None
    assert (tmp_path / 'disk' / 'gaia_cache' / 'gaia_spec_12.csv').read_text() == 'y'
    assert os.environ['SAS_BASE_DIR'] == str(tmp_path / 'sas')


# Utah is asked until it has nothing more to give (here one copy, then none), then Gaia
@pytest.mark.parametrize('sources, expected', [
    ('utah,gaia', ['check', 'utah', 'check', 'utah', 'gaia', 'check']),
    ('gaia', ['check', 'gaia', 'check']),
    ('utah', ['check', 'utah', 'check', 'utah', 'check']),
])
def test_fetch_order(monkeypatch, tmp_path, sources, expected):
    monkeypatch.chdir(tmp_path)
    calls = []
    copies = iter([['2_sci_stars.ecsv'], []])

    def check(mjds, cache_dir=None, exposures_csv=None, nights_csv=None):
        calls.append('check')
        return _exposures(), None

    def utah(names, cache_dir=None):
        calls.append('utah')
        return next(copies), [], None

    def gaia(ids, cache_dir=None, failed_csv=None):
        calls.append('gaia')
        assert ids == [11, 12, 13]
        return ids, pd.DataFrame()

    monkeypatch.setattr(gaiacache, 'check_gaia_cache', check)
    monkeypatch.setattr(gaiacache, 'fetch_from_utah', utah)
    monkeypatch.setattr(gaiacache, 'fetch_missing', gaia)
    monkeypatch.setattr(gaiacache, 'at_utah', lambda: False)
    gaiacache.main(['60502', '--fetch', '--sources', sources])
    assert calls == expected


def test_at_utah_skips_utah(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    # at Utah the cache is Utah's: nothing is copied from Utah, Gaia is asked directly
    calls = []
    monkeypatch.setattr(gaiacache, 'check_gaia_cache', lambda *a, **k: (calls.append('check'), (_exposures(), None))[1])
    monkeypatch.setattr(gaiacache, 'fetch_from_utah', lambda *a, **k: calls.append('utah'))
    monkeypatch.setattr(gaiacache, 'fetch_missing', lambda ids, **k: (calls.append('gaia'), (ids, pd.DataFrame()))[1])
    monkeypatch.setattr(gaiacache, 'at_utah', lambda: True)
    gaiacache.check_or_fetch([60502], fetch=True, fetch_from=['utah', 'gaia'])
    assert calls == ['check', 'gaia', 'check']


@pytest.mark.parametrize('sas, expected', [
    ('/uufs/chpc.utah.edu/common/home/sdss', True),
    ('/Users/someone/sas', False),
    ('', False),
])
def test_at_utah(monkeypatch, sas, expected):
    monkeypatch.setenv('SAS_BASE_DIR', sas)
    monkeypatch.setattr(gaiacache.pathlib.Path, 'resolve', lambda self: self)
    assert gaiacache.at_utah() is expected


def test_unknown_source():
    with pytest.raises(SystemExit):
        gaiacache.main(['60502', '--fetch', '--sources', 'mast'])


# the summary: one row per source, how it did, and what is still missing
def _fetch(monkeypatch, tmp_path, utah, gaia, after):
    # the checks: before, after each Utah copy that brought something, and at the end
    monkeypatch.chdir(tmp_path)
    checks = iter([_exposures()] * (len(after) - 1) + [after[-1]])
    monkeypatch.setattr(gaiacache, 'check_gaia_cache', lambda *a, **k: (next(checks), None))
    monkeypatch.setattr(gaiacache, 'fetch_from_utah', utah)
    monkeypatch.setattr(gaiacache, 'fetch_missing', gaia)
    monkeypatch.setattr(gaiacache, 'at_utah', lambda: False)
    gaiacache.check_or_fetch([61389, 61391], fetch=True, table_prefix='t')
    return pd.read_csv(tmp_path / 't_fetch_summary.csv', keep_default_na=False).set_index('source')


def test_summary_all_failed(monkeypatch, tmp_path):
    table = _fetch(monkeypatch, tmp_path,
                   utah=lambda names, cache_dir=None: ([], names, 'no netrc'),
                   gaia=lambda ids, **k: ([], pd.DataFrame({'source_id': ids, 'reason': ['service: HTTP 503'] * 3})),
                   after=[_exposures(), _exposures()])
    assert table.loc['utah', 'status'] == 'failed' and table.loc['utah', 'detail'] == 'no netrc'
    assert table.loc['utah', 'asked'] == '8' and table.loc['utah', 'got'] == '0'
    assert table.loc['gaia', 'status'] == 'failed' and table.loc['gaia', 'detail'] == 'HTTP 503'
    assert table.loc['still missing', 'status'] == 'incomplete'
    assert table.loc['still missing', 'detail'] == '3 spectra, 1 field lists, sky stars of 0 exposures'
    assert set(table['nights']) == {'61389-61391'} and table['host'].iloc[0]


def test_summary_complete(monkeypatch, tmp_path):
    done = _exposures().assign(field_list=True, std_missing='', field_missing='')
    table = _fetch(monkeypatch, tmp_path,
                   utah=lambda names, cache_dir=None: (['2_sci_stars.ecsv'], names[1:], None),
                   gaia=lambda ids, **k: (ids[:2], pd.DataFrame({'source_id': ids[2:],
                                                                'reason': ['no XP spectrum in Gaia']})),
                   after=[_exposures(), _exposures(), _exposures(), done])
    assert table.loc['utah', 'status'] == 'partly' and table.loc['utah', 'got'] == '2'  # one file a pass
    assert table.loc['gaia', 'status'] == 'partly' and table.loc['gaia', 'detail'] == '1 have no XP spectrum in Gaia'
    assert table.loc['still missing', 'status'] == 'complete'


@pytest.mark.parametrize('asked, got, error, expected', [
    (0, 0, None, 'nothing to ask'), (5, 5, None, 'ok'), (5, 2, None, 'partly'), (5, 0, None, 'none'),
    (5, 0, 'down', 'failed'), (5, 2, 'down', 'partly'),
])
def test_status(asked, got, error, expected):
    assert gaiacache._status(asked, got, error) == expected


# sdss_access does not raise when rsync fails: the reason is read from its error logs
class _Access:
    def __init__(self, codes, logs, tmp_path):
        streamlets = []
        for i, text in enumerate(logs):
            path = tmp_path / f'sdss_access_{i:02d}'
            (tmp_path / f'sdss_access_{i:02d}.err').write_text(text)
            streamlets.append({'path': str(path)})
        self.stream = type('S', (), {'cli': type('C', (), {'returncode': codes})(), 'streamlet': streamlets})()


@pytest.mark.parametrize('codes, logs, expected', [
    ((0, 0), ['', ''], None),
    ((23, 23), ['rsync: [generator] recv_generator: mkdir "/x/gaia_cache" failed: Too many levels of symbolic '
                'links (40)\n*** Skipping any contents from this failed directory ***\nrsync error: some '
                'files/attrs were not transferred (see previous errors) (code 23)\n', ''],
     'rsync: [generator] recv_generator: mkdir "/x/gaia_cache" failed: Too many levels of symbolic links (40)'),
    # a file Utah does not have: not a failure
    ((0, 23), ['', 'rsync: [sender] link_stat "/sas/gaia_spec_1.csv" failed: No such file or directory (2)\n'
                   'rsync error: some files/attrs were not transferred (see previous errors) (code 23)\n'], None),
    # a stream of files Utah does not have
    ((0, 23), ['', 'rsync(60255): warning: receiver has empty file list: exiting\n'], None),
])
def test_transfer_error(tmp_path, codes, logs, expected):
    assert gaiacache.transfer_error(_Access(codes, logs, tmp_path)) == expected


# the fetch from Gaia: AIP in batches, then the bulk files for the batches AIP did not answer for
def _fake_gaia(monkeypatch, aip, bulk, groups):
    import lvmdrp.core.fluxcal as fluxcal
    cached = []

    class Gaia:
        def __init__(self, cache_dir=None):
            pass

        def _not_in_cache(self, ids):
            return list(ids)

        def fetch_xp_coeffs(self, ids):
            return aip(ids)

        def fetch_xp_coeffs_bulk(self, ids):
            return bulk(ids)

        def cache_xp_spectra(self, coeffs):
            cached.extend(coeffs['source_id'])

    monkeypatch.setattr(fluxcal, 'GaiaXPSpectra', Gaia)
    monkeypatch.setattr(fluxcal, 'xp_bulk_files_of', lambda ids: {k: set(v) & set(ids) for k, v in groups.items()})
    return cached


def _down(ids):
    raise ConnectionError('HTTP 503')


def test_fetch_missing_falls_back_to_bulk(monkeypatch, tmp_path):
    # batch 1 from AIP; batch 2 AIP never answers: from the bulk files, one star there has no spectrum
    # and one is in no file
    def aip(ids):
        if 4 in ids:
            raise ConnectionError('HTTP 503')
        return pd.DataFrame({'source_id': ids})
    cached = _fake_gaia(monkeypatch, aip, lambda ids: pd.DataFrame({'source_id': [i for i in ids if i != 5]}),
                        groups={'a.csv.gz': {4}, 'b.csv.gz': {5}})
    fetched, failed = gaiacache.fetch_missing([1, 2, 3, 4, 5, 6], cache_dir=tmp_path, batch_size=3, retries=2,
                                              wait=0)
    assert sorted(fetched) == [1, 2, 3, 4] and sorted(cached) == [1, 2, 3, 4]
    assert dict(zip(failed['source_id'], failed['reason'])) == {5: 'no XP spectrum in Gaia', 6: 'no XP spectrum in Gaia'}


def test_fetch_missing_both_down(monkeypatch, tmp_path):
    _fake_gaia(monkeypatch, _down, _down, groups={'a.csv.gz': {1, 2}})
    fetched, failed = gaiacache.fetch_missing([1, 2], cache_dir=tmp_path, retries=2, wait=0)
    assert fetched == []
    assert set(failed['reason']) == {'service: AIP: HTTP 503; ESA bulk: HTTP 503'}


# the stars for the sky subtraction
def _stars(ra, dec):
    from astropy.table import Table
    return Table({'source_id': range(1, len(ra) + 1), 'ra': ra, 'dec': dec, 'phot_g_mean_mag': [15.0] * len(ra),
                  'phot_g_mean_flux_over_error': [9.0] * len(ra)})


def _positions(ra=10.0):
    from astropy.io import fits
    return fits.Header({'POSCIRA': ra, 'POSCIDE': -60.0, 'POSKYERA': 40.0, 'POSKYEDE': 10.0})


def _no_coadds(monkeypatch):
    monkeypatch.setattr(gaiacache.path, 'full', lambda *a, **k: '/nowhere/coadd.fits')


def test_sky_stars_checked_and_fetched(monkeypatch, tmp_path):
    _no_coadds(monkeypatch)
    asked = []

    def fetch(circles, what):
        asked.append(len(circles))
        return _stars([10.0, 40.0], [-60.0, 10.0]), 'MAST'
    monkeypatch.setattr(gaiacache.skygaia, 'fetch_circles', fetch)

    def check(expnum, header):
        return gaiacache.check_sky_stars(60502, expnum, header, gaiacache.cached_files(tmp_path), tmp_path)
    headers = {1: _positions(), 2: _positions(10.01), 3: _positions(30.0)}
    rows = pd.DataFrame([{'mjd': 60502, 'expnum': e, **dict(zip(('sky_stars', 'sky_missing'), check(e, h)))}
                         for e, h in headers.items()])
    missing = gaiacache.sky_missing(rows)
    assert [(m[1], len(m[2])) for m in missing] == [(1, 2), (2, 2), (3, 2)]
    done, failed = gaiacache.fetch_sky_stars(missing, cache_dir=tmp_path)
    assert done == [1, 2, 3] and not len(failed)
    assert asked == [2, 1]  # exposure 2 is dithered from 1; 3 has another tile and the same sky field
    assert all(check(e, h) == (True, '') for e, h in headers.items())
    # the telescope was elsewhere than when the stars were fetched
    assert check(1, _positions(12.0))[0] is False
    # the stars in the fibers, left by an earlier reduction, are enough
    (tmp_path / 'lvmGAIA-sources-00000009.fits').touch()
    assert check(9, _positions(12.0)) == (True, '')


def test_sky_stars_not_fetched(monkeypatch, tmp_path):
    def fetch(circles, what):
        raise gaiacache.fluxcal.GaiaUnavailable('no Gaia route answered')
    monkeypatch.setattr(gaiacache.skygaia, 'fetch_circles', fetch)
    done, failed = gaiacache.fetch_sky_stars([(60502, 1, [(10.0, -60.0, 0.27)]), (60502, 2, [])], cache_dir=tmp_path,
                                             failed_csv=tmp_path / 'failed.csv')
    assert done == [] and failed['reason'].tolist() == ['service: no Gaia route answered', 'no telescope position']
    assert len(pd.read_csv(tmp_path / 'failed.csv')) == 2


def test_either_sky_file_from_utah_is_enough():
    rows = pd.DataFrame([{'mjd': 60502, 'expnum': 5, 'field_list': True, 'note': '', 'sky_stars': False,
                          'sky_missing': '10,-60,0.27'}])
    names = gaiacache.missing_files(rows)
    assert names == ['lvmGAIA-field-00000005.fits', 'lvmGAIA-sources-00000005.fits']
    assert len(gaiacache._needs(names)) == 1
    assert gaiacache.still_missing(rows) == (0, 0, 1)
