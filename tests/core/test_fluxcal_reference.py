# encoding: utf-8
#
# Tests for the SCI flux calibration that scales the reference curves

import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits
from astropy.table import Table

from lvmdrp.core import extinction, fluxcal, fluxref
from lvmdrp.core.rss import RSS
from lvmdrp.functions.fluxCalMethod import (_sci_star_weights, apply_fluxcal, reference_check, sci_common_factor,
                                            sci_quality)
from lvmdrp.main import read_fibermap

WAVE_B = 3600 + 0.5 * np.arange(4401)
TRANSMISSION = 0.9


class _Telluric:
    """ a stand-in for the telluric model (whose file is in the calibration directory): transmission 0.9 """
    def match_to_data(self, wave, lsf, pwv, airmass=1.0, lsf_in_wavelength=True):
        return np.full(np.asarray(wave).shape, TRANSMISSION)


@pytest.fixture(autouse=True)
def telluric(monkeypatch):
    monkeypatch.setattr(fluxcal, 'TelluricCalculator', _Telluric)


def _header_file(path, cam, factors, ratios=None, refn=60500, nstars=10, error=3.0):
    """ a file with only the header cards of sci_common_factor """
    cards = {'CCD': cam.lower(), 'SMJD': 60500, f'SCINST{cam}': nstars, f'SCIERR{cam}': error}
    if refn is not None:
        cards['SCIREFN'] = refn
    for i, k in enumerate(factors, start=1):
        cards[f'SCI{i}{cam}K'] = k
        cards[f'SCI{i}{cam}RT'] = 1.0 if ratios is None else ratios[i - 1]
    fits.PrimaryHDU(header=fits.Header(cards)).writeto(path)
    return str(path)


def test_sci_common_factor_is_the_median_of_the_channels(tmp_path):
    paths = [_header_file(tmp_path / 'b.fits', 'B', [1.10, 1.10, 1.10]),
             _header_file(tmp_path / 'r.fits', 'R', [1.00, 1.00, 1.00]),
             _header_file(tmp_path / 'z.fits', 'Z', [0.90, 0.90, 5.00], ratios=[1.0, 1.0, 0.1])]
    assert sci_common_factor(paths) == pytest.approx(1.0)
    for p, cam, own in zip(paths, 'BRZ', (1.10, 1.00, 0.90)):
        h = fits.getheader(p)
        assert h['SCIK'] == pytest.approx(1.0)
        # z: the star below the net/sky floor is left out
        assert h[f'SCIK{cam}'] == pytest.approx(own, rel=1e-4)


def test_sci_common_factor_leaves_out_unreliable_channels(tmp_path):
    # z has too large an expected error: the median of b and r; two good channels are enough
    paths = [_header_file(tmp_path / 'b.fits', 'B', [1.02] * 3), _header_file(tmp_path / 'r.fits', 'R', [1.00] * 3),
             _header_file(tmp_path / 'z.fits', 'Z', [0.50] * 3, error=9.0)]
    assert sci_common_factor(paths) == pytest.approx(1.01)
    assert [fits.getheader(p)[f'SCIFLG{c}'] for p, c in zip(paths, 'BRZ')] == ['ok'] * 3
    # only r is good: its factor, and the exposure is flagged in all channels
    paths = [_header_file(tmp_path / 'b2.fits', 'B', [1.40] * 2, nstars=2, error=-999.9),
             _header_file(tmp_path / 'r2.fits', 'R', [1.00] * 3),
             _header_file(tmp_path / 'z2.fits', 'Z', [0.50] * 3, error=9.0)]
    assert sci_common_factor(paths) == pytest.approx(1.0)
    assert [fits.getheader(p)[f'SCIFLG{c}'] for p, c in zip(paths, 'BRZ')] == ['unreliable'] * 3
    # none is good: still a factor, the median of all
    paths = [_header_file(tmp_path / f'{c}3.fits', c, [k] * 2, nstars=2, error=-999.9)
             for c, k in zip('BRZ', (1.4, 1.1, 0.9))]
    assert sci_common_factor(paths) == pytest.approx(1.1)


def test_sci_common_factor_takes_out_the_level_against_mod(tmp_path):
    levels = {'b': [10.0], 'r': [0.0], 'z': [-10.0]}
    ref = fluxref.FluxReference([60500], {}, {}, breaks=(), levels=levels)
    paths = [_header_file(tmp_path / f'{c}.fits', c, [1.05 * np.exp(levels[c.lower()][0] / 100)] * 3) for c in 'BRZ']
    assert sci_common_factor(paths, ref) == pytest.approx(1.05, rel=1e-4)
    h = fits.getheader(paths[0])
    # the channel's own factor is kept as measured, the level next to it
    assert h['SCIKB'] == pytest.approx(1.05 * np.exp(0.1), rel=1e-4) and h['SCILEVB'] == 10.0
    # a reference without levels
    ref = fluxref.FluxReference([60500], {}, {}, breaks=())
    assert sci_common_factor([_header_file(tmp_path / f'{c}n.fits', c, [1.05] * 3) for c in 'BRZ'], ref) == pytest.approx(1.05)
    assert 'SCILEVB' not in fits.getheader(tmp_path / 'Bn.fits')


def test_star_weights():
    h = {'SCI1BRT': 0.4, 'SCI2BRT': 1.0, 'SCI3BRT': 9.0, 'SCI4BRT': 1.0, 'SCI4DIS': 9.0}
    cols = [f'SCI{i}SEN' for i in range(1, 6)]
    # below the limit: 0; capped at 4; half the weight at 9 arcsec; no measurement: 0
    assert np.allclose(_sci_star_weights(h, cols, 'b'), [0, 1, 16, 0.5, 0])
    # no star reaches the limit: those above 0.2
    h = {'SCI1BRT': 0.4, 'SCI2BRT': 0.1}
    assert np.allclose(_sci_star_weights(h, cols[:2], 'b'), [0.16, 0])


def test_sci_quality():
    # equal stars: the smallest scatter allowed (8 %) over the square root of their number
    assert sci_quality([1.0] * 16, [1.0] * 16, [2.0] * 16) == (16, pytest.approx(2.0))
    # one star with nearly all the weight counts as one
    assert sci_quality([1.0] * 5, [16, 1e-3, 1e-3, 1e-3, 1e-3], [2.0] * 5)[1] == pytest.approx(8.0, rel=1e-2)
    # stars that disagree: +-20 %
    n, error = sci_quality([0.8, 1.0, 1.25, 1.0, 0.8, 1.25, 1.0], [1.0] * 7, [2.0] * 7)
    assert n == 7 and error == pytest.approx(1.4826 * 100 * np.log(1.25) / np.sqrt(7), rel=0.02)
    # faint, not measured or negative stars don't count; too few give no error
    n, error = sci_quality([1.0, 1.0, np.nan, -1.0, 1.0], [1.0] * 5, [2.0, 2.0, 2.0, 2.0, 0.3])
    assert n == 2 and np.isnan(error)


def test_sci_common_factor_without_a_reference(tmp_path):
    paths = [_header_file(tmp_path / f'{c}.fits', c.upper(), [1.0], refn=None) for c in 'brz']
    assert sci_common_factor(paths) is None
    assert 'SCIK' not in fits.getheader(paths[0])


def _h_file(path, cards, std_upper=6e-14, n_negative=0):
    """ a minimal resampled b frame with the SCI table, its stars' curves all 9e-14; STD 6e-14, from 4750 A
    `std_upper`; MOD 6e-14, the first `n_negative` stars -6e-14 """
    slitmap = read_fibermap(as_table=True)
    nfib, nwave = len(slitmap), WAVE_B.size
    header = fits.Header({'EXPOSURE': 1, 'CCD': 'b', 'SCIAM': 1.2, 'SKYEAM': 1.2, 'SKYWAM': 1.2, 'EXPTIME': 900.0,
                          'GAIA_STD': 'ok', 'GAIA_SCI': 'ok', 'SMJD': 60500})
    std_fibs = [f for f in slitmap['orig_ifulabel'] if f.startswith(('P1-', 'P2-'))][:15]
    for i, fib in enumerate(std_fibs, start=1):
        header[f'STD{i}FIB'] = fib
        header[f'STD{i}EXP'] = 60.0
        header[f'STD{i}AM'] = 1.2
    for i in range(1, 4):
        header[f'SCI{i}BRT'] = 1.0
    header.update(cards)
    unit = u.Unit('erg / (ct cm2)')
    std = Table({f'STD{i}SEN': np.where(WAVE_B < 4750, 6e-14, std_upper) for i in range(1, 16)})
    sci = Table({f'SCI{i}SEN': np.full(nwave, 9e-14 if i <= 3 else np.nan) for i in range(1, 41)})
    mod = Table({f'STD{i}SEN': np.full(nwave, -6e-14 if i <= n_negative else 6e-14) for i in range(1, 16)})
    for t in (std, sci, mod):
        for c in t.colnames:
            t[c].unit = unit
    rss = RSS(data=np.ones((nfib, nwave)), error=np.ones((nfib, nwave)), mask=np.zeros((nfib, nwave), dtype=bool),
              wave=WAVE_B, lsf=np.full((nfib, nwave), 2.0), header=header, slitmap=slitmap)
    rss.set_fluxcal(std, source='std')
    rss.set_fluxcal(sci, source='sci')
    rss.set_fluxcal(mod, source='mod')
    rss.writeFitsData(str(path))
    with fits.open(path, mode='update') as hdul:
        hdul.append(fits.ImageHDU(WAVE_B.astype('float32'), name='WAVE'))
    return str(path), slitmap


@pytest.fixture
def reference():
    return fluxref.FluxReference([60500], {'b': WAVE_B}, {'b': np.full((1, WAVE_B.size), 5e-14)}, breaks=(),
                                 name='ref.fits')


def test_apply_fluxcal_sci_scales_the_reference(tmp_path, reference):
    h, slitmap = _h_file(tmp_path / 'h.fits', {'SCIK': 1.1, 'SCIREFN': 60500})
    fframe = apply_fluxcal(in_rss=h, out_fframe=str(tmp_path / 'f.fits'), method='SCI', reference=reference)
    assert fframe._header['FLUXCAL'] == 'SCI'
    assert fframe._header['FLUXREF'] == 'ref.fits'
    assert np.allclose(fframe._fluxcal_sci['mean'].value, 1.1 * 5e-14, rtol=1e-6, atol=0)
    # science rows: the reference times the factor, with the telluric transmission at the Science airmass
    expected = 1.1 * 5e-14 / TRANSMISSION * 10 ** (0.4 * extinction.extinction_curve(WAVE_B) * 1.2) / 900.0
    row = np.flatnonzero(slitmap['targettype'] == 'science')[0]
    assert np.allclose(fframe._data[row], expected, rtol=1e-5, atol=0)


@pytest.mark.parametrize('flag, method', [
    # well measured: kept, however high (an exposure that got light for part of its time)
    ('ok', 'SCI'),
    # unreliable and too high in r: STD, also in b, where SCI is below the limit
    ('unreliable', 'STD')])
def test_apply_fluxcal_high_sci_is_decided_for_the_exposure(tmp_path, flag, method):
    curves = {'b': np.full((1, WAVE_B.size), 4e-14), 'r': np.full((1, WAVE_B.size), 8e-14)}
    ref = fluxref.FluxReference([60500], {c: WAVE_B for c in curves}, curves, breaks=())
    # factor 16: a mean sensitivity of 6.4e-13 in b and 1.28e-12 in r; the limit is 1e-12
    h, _ = _h_file(tmp_path / 'h.fits', {'SCIK': 16.0, 'SCIREFN': 60500, 'SCIFLGB': flag})
    fframe = apply_fluxcal(in_rss=h, out_fframe=str(tmp_path / 'f.fits'), method='SCI', reference=ref)
    assert fframe._header['FLUXCAL'] == method


@pytest.mark.parametrize('flag, method', [('ok', 'SCI'), ('unreliable', 'STD')])
def test_apply_fluxcal_high_sci_in_the_channel_itself(tmp_path, flag, method):
    ref = fluxref.FluxReference([60500], {'b': WAVE_B}, {'b': np.full((1, WAVE_B.size), 8e-14)}, breaks=())
    h, _ = _h_file(tmp_path / 'h.fits', {'SCIK': 16.0, 'SCIREFN': 60500, 'SCIFLGB': flag})
    fframe = apply_fluxcal(in_rss=h, out_fframe=str(tmp_path / 'f.fits'), method='SCI', reference=ref)
    assert fframe._header['FLUXCAL'] == method
    if method == 'SCI':
        assert np.allclose(fframe._fluxcal_sci['mean'].value, 16 * 8e-14, rtol=1e-6, atol=0)


def test_apply_fluxcal_sci_without_the_factor(tmp_path, reference):
    # no SCIK (no reference when the stars were measured): SCI combines its stars' curves as before
    h, _ = _h_file(tmp_path / 'h.fits', {})
    fframe = apply_fluxcal(in_rss=h, out_fframe=str(tmp_path / 'f.fits'), method='SCI', reference=reference)
    assert np.allclose(fframe._fluxcal_sci['mean'].value, 9e-14, rtol=1e-6, atol=0)


def test_reference_check_switches_a_failing_method(tmp_path, reference):
    # STD 50 % higher in the upper half of the band: its shape fails; MOD and SCI pass
    h, _ = _h_file(tmp_path / 'h.fits', {}, std_upper=9e-14)
    results = reference_check([h], reference)
    assert results['b']['STD']['reason'] == 'shape' and results['b']['MOD']['reason'] == ''
    header = fits.getheader(h)
    assert header['FRFAILB'] == 'STD' and header['FRREFNB'] == 60500
    assert header['FRMODLB'] == pytest.approx(100 * np.log(6 / 5), abs=0.01)
    fframe = apply_fluxcal(in_rss=h, out_fframe=str(tmp_path / 'f.fits'), method='STD', reference=reference)
    assert fframe._header['FLUXCAL'] == 'MOD'


def test_reference_check_without_a_reference(tmp_path):
    h, _ = _h_file(tmp_path / 'h.fits', {}, std_upper=9e-14)
    assert reference_check([h], None) is None
    assert 'FRFAILB' not in fits.getheader(h)
    fframe = apply_fluxcal(in_rss=h, out_fframe=str(tmp_path / 'f.fits'), method='STD')
    assert fframe._header['FLUXCAL'] == 'STD'


@pytest.mark.parametrize('n_negative, used', [(0, 'MOD'), (3, 'MOD'), (15, 'SCI')])
@pytest.mark.parametrize('checked', [False, True])
def test_mod_stars_with_a_negative_sensitivity_are_not_used(tmp_path, reference, n_negative, used, checked):
    h, _ = _h_file(tmp_path / 'h.fits', {}, n_negative=n_negative)
    if checked:
        reference_check([h], reference)
    fframe = apply_fluxcal(in_rss=h, out_fframe=str(tmp_path / 'f.fits'), method='MOD', reference=reference)
    assert fframe._header['FLUXCAL'] == used
    if used == 'MOD':
        assert np.allclose(fframe._fluxcal_mod['mean'].value, 6e-14, rtol=1e-6, atol=0)
    stars = [c for c in fframe._fluxcal_mod.colnames if c not in ('mean', 'rms')]
    assert np.isnan(fframe._fluxcal_mod[stars].to_pandas().values).all(axis=0).sum() == n_negative
