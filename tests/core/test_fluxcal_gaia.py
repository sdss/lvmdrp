# encoding: utf-8
#
# Tests for how flux calibration handles Gaia services that do not answer

import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits
from astropy.table import Table

import lvmdrp.core.fluxcal as fluxcal
from lvmdrp.core.rss import RSS
from lvmdrp.functions.fluxCalMethod import apply_fluxcal, _require_gaia
from lvmdrp.main import read_fibermap


@pytest.fixture(autouse=True)
def no_waits(monkeypatch):
    """ no sleeping between attempts, and no service remembered as down from another test """
    monkeypatch.setattr(fluxcal, 'GAIA_RETRY_WAITS', (0, 0))
    monkeypatch.setattr(fluxcal, '_gaia_down', {})


def _failing(n_failures, result='answer'):
    """ a query that fails n_failures times, then answers; counts the calls """
    calls = []

    def query():
        calls.append(1)
        if len(calls) <= n_failures:
            raise ConnectionError('HTTP 503')
        return result
    return query, calls


def test_query_gaia_retries_then_answers():
    query, calls = _failing(2)
    assert fluxcal.query_gaia('AIP', 'XP spectra', query) == 'answer'
    assert len(calls) == 3


def test_query_gaia_gives_up_and_remembers():
    query, calls = _failing(10)
    with pytest.raises(fluxcal.GaiaUnavailable, match='AIP did not answer') as err:
        fluxcal.query_gaia('AIP', 'XP spectra', query)
    assert err.value.service == 'AIP'
    assert len(calls) == 3
    # asked again soon after: not tried at all
    with pytest.raises(fluxcal.GaiaUnavailable, match='not asked'):
        fluxcal.query_gaia('AIP', 'XP spectra', query)
    assert len(calls) == 3
    # another service is still asked
    other, other_calls = _failing(0)
    assert fluxcal.query_gaia('ESA', 'field stars', other) == 'answer'
    assert len(other_calls) == 1


def test_query_gaia_asks_again_after_the_wait(monkeypatch):
    monkeypatch.setattr(fluxcal, 'GAIA_DOWN_SECONDS', 0)
    query, calls = _failing(3)
    with pytest.raises(fluxcal.GaiaUnavailable):
        fluxcal.query_gaia('AIP', 'XP spectra', query)
    assert fluxcal.query_gaia('AIP', 'XP spectra', query) == 'answer'
    assert len(calls) == 4


def test_query_gaia_routes_falls_back():
    """ the first route fails every attempt, the second answers """
    first, first_calls = _failing(10, 'first')
    second, second_calls = _failing(0, 'second')
    assert fluxcal.query_gaia_routes('XP spectra', [('AIP', first), ('ESA bulk', second)]) == 'second'
    assert len(first_calls) == 3 and len(second_calls) == 1
    # the route that failed is skipped next time
    assert fluxcal.query_gaia_routes('XP spectra', [('AIP', first), ('ESA bulk', second)]) == 'second'
    assert len(first_calls) == 3 and len(second_calls) == 2


def test_query_gaia_routes_all_fail():
    first, _ = _failing(10)
    second, _ = _failing(10)
    with pytest.raises(fluxcal.GaiaUnavailable, match='no Gaia route answered') as err:
        fluxcal.query_gaia_routes('field stars', [('ESA', first), ('AIP', second)])
    assert err.value.service == 'ESA, AIP'


def test_read_xp_bulk(tmp_path):
    """ stars are found in the file that holds their HEALPix pixel; a star not there is left out """
    import gzip
    columns = ['source_id', 'solution_id'] + fluxcal.XP_ARRAY_COLUMNS
    # pixel 1 holds source_ids 2**43 .. 2*2**43 - 1
    ids = [2**43 + 5, 2**43 + 9, 2**43 + 20]
    rows = [f'{sid},1,' + ','.join(f'"[{sid % 100}.5,{k}.25]"' for k in range(6)) for sid in ids]
    with gzip.open(tmp_path / 'XpContinuousMeanSpectrum_000000-000003.csv.gz', 'wt') as f:
        f.write('# a comment\n' + ','.join(columns) + '\n' + '\n'.join(rows) + '\n')
    files = tmp_path / 'files.csv'
    files.write_text('# bulk files\nfirst_pixel,last_pixel,file,bytes\n'
                     '0,3,XpContinuousMeanSpectrum_000000-000003.csv.gz,100\n'
                     '4,7,XpContinuousMeanSpectrum_000004-000007.csv.gz,100\n')
    coeffs = fluxcal.read_xp_bulk([ids[2], ids[0], 2**43 + 7], files=files, url=tmp_path.as_uri() + '/')
    assert list(coeffs.columns) == columns
    assert sorted(coeffs['source_id']) == [ids[0], ids[2]]
    row = coeffs[coeffs['source_id'] == ids[2]].iloc[0]
    np.testing.assert_array_equal(row['bp_coefficients'], [ids[2] % 100 + 0.5, 0.25])
    np.testing.assert_array_equal(row['rp_coefficient_correlations'], [ids[2] % 100 + 0.5, 5.25])
    # no file holds the stars: an empty table
    assert len(fluxcal.read_xp_bulk([], files=files, url=tmp_path.as_uri() + '/')) == 0


@pytest.mark.parametrize('cards', [{}, {'GAIA_SCI': 'ok'}, {'GAIA_STD': 'unavailable (AIP)'}])
def test_require_gaia_passes(cards):
    _require_gaia(fits.Header(cards), 'SCI')


def test_require_gaia_stops():
    with pytest.raises(fluxcal.GaiaUnavailable, match='reduce this exposure again later'):
        _require_gaia(fits.Header({'GAIA_SCI': 'unavailable (ESA)'}), 'SCI')


def _h_file(path, n_good_std, gaia):
    """ a minimal resampled spectra file (the input of apply_fluxcal) with STD and SCI tables """
    slitmap = read_fibermap(as_table=True)
    nfib, nwave = len(slitmap), 4401
    wave = 3600 + 0.5 * np.arange(nwave)
    header = fits.Header({'EXPOSURE': 1, 'CCD': 'b', 'SCIAM': 1.2, 'EXPTIME': 900.0})
    std_fibs = [f for f in slitmap['orig_ifulabel'] if f.startswith('P1-')][:12]
    for i, fib in enumerate(std_fibs, start=1):
        header[f'STD{i}FIB'] = fib
        header[f'STD{i}EXP'] = 75.0
    header.update(gaia)
    unit = u.Unit('erg / (ct cm2)')
    std = Table({f'STD{i}SEN': np.full(nwave, 6e-14 if i <= n_good_std else np.nan) for i in range(1, 13)})
    sci = Table({f'SCI{i}SEN': np.full(nwave, np.nan) for i in range(1, 16)})
    mod = Table({f'STD{i}SEN': np.full(nwave, np.nan) for i in range(1, 13)})
    for t in (std, sci, mod):
        for c in t.colnames:
            t[c].unit = unit
    rss = RSS(data=np.ones((nfib, nwave)), error=np.ones((nfib, nwave)), mask=np.zeros((nfib, nwave), dtype=bool),
              wave=wave, lsf=np.full((nfib, nwave), 2.0), header=header, slitmap=slitmap)
    rss.set_fluxcal(std, source='std')
    rss.set_fluxcal(sci, source='sci')
    rss.set_fluxcal(mod, source='mod')
    rss.writeFitsData(str(path))
    with fits.open(path, mode='update') as hdul:
        hdul.append(fits.ImageHDU(wave.astype('float32'), name='WAVE'))
    return str(path)


def test_apply_fluxcal_stops_when_the_fallback_lacks_gaia(tmp_path):
    """ STD with too few standards falls back to SCI; SCI's Gaia data are missing: stop """
    h = _h_file(tmp_path / 'h.fits', n_good_std=5, gaia={'GAIA_STD': 'ok', 'GAIA_SCI': 'unavailable (ESA)'})
    with pytest.raises(fluxcal.GaiaUnavailable, match='SCI flux calibration needs Gaia data'):
        apply_fluxcal(in_rss=h, out_fframe=str(tmp_path / 'f.fits'), method='STD')


def test_apply_fluxcal_ignores_a_method_not_used(tmp_path):
    """ STD has enough standards; SCI's Gaia data are missing but SCI is not used: calibrate with STD """
    h = _h_file(tmp_path / 'h.fits', n_good_std=12, gaia={'GAIA_STD': 'ok', 'GAIA_SCI': 'unavailable (ESA)'})
    fframe = apply_fluxcal(in_rss=h, out_fframe=str(tmp_path / 'f.fits'), method='STD')
    assert fframe._header['FLUXCAL'] == 'STD'
    assert fframe._header['GAIA_SCI'] == 'unavailable (ESA)'
