""" the header cards that say how well the standard stars measure MOD """
import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits
from astropy.stats import biweight_location, biweight_scale
from astropy.table import Table

from lvmdrp.core import fluxcal
from lvmdrp.core.rss import RSS
from lvmdrp.functions.fluxCalMethod import MOD_ERROR_MIN_STARS, apply_fluxcal, mod_quality
from lvmdrp.main import read_fibermap
from lvmdrp.qa import quality
from lvmdrp.utils.bitmask import ChannelQuality


def _curves(levels, nwave=50):
    return np.outer(np.linspace(1, 2, nwave), np.asarray(levels, dtype=float))


def test_error_is_the_scatter_over_the_root_of_the_number_of_stars():
    levels = 3e-14 * (1 + 0.05 * np.random.default_rng(1).normal(size=400))
    nstars, error = mod_quality(_curves(levels))
    assert nstars == 400
    assert error == pytest.approx(5 / 20, rel=0.15)


def test_unused_stars_do_not_count_and_an_outlier_hardly_does():
    levels = [1.00, 1.04, 0.96, 1.02, 0.98, 1.03, 0.97, 1.01]
    nstars, error = mod_quality(_curves(levels))
    assert mod_quality(_curves(levels + [np.nan, np.nan])) == (nstars, error)
    with_outlier = mod_quality(_curves(levels + [5.0]))
    assert with_outlier[0] == 9
    assert with_outlier[1] < 1.5 * error


@pytest.mark.parametrize('nstars', range(MOD_ERROR_MIN_STARS))
def test_too_few_stars_give_no_error(nstars):
    n, error = mod_quality(_curves([1.0] * nstars + [np.nan] * 3))
    assert n == nstars
    assert np.isnan(error)


LEVELS = 3e-14 * np.array([1.00, 1.04, 0.96, 1.02, 0.98, 1.03, 0.97, 1.01])


def _mod_table(nwave, levels=LEVELS):
    table = Table({f'STD{i}SEN': np.full(nwave, level) for i, level in enumerate(levels, start=1)})
    for c in table.colnames:
        table[c].unit = u.Unit('erg / (ct cm2)')
    return table


def _h_file(tmp_path, levels=LEVELS):
    slitmap = read_fibermap(as_table=True)
    nfib, wave = len(slitmap), 3600 + 0.5 * np.arange(4401)
    header = fits.Header({'EXPOSURE': 1, 'CCD': 'b', 'SCIAM': 1.2, 'EXPTIME': 900.0})
    for i, fib in enumerate([f for f in slitmap['orig_ifulabel'] if f.startswith('P1-')][:8], start=1):
        header[f'STD{i}FIB'], header[f'STD{i}EXP'] = fib, 75.0
    rss = RSS(data=np.ones((nfib, wave.size)), error=np.ones((nfib, wave.size)),
              mask=np.zeros((nfib, wave.size), dtype=bool), wave=wave, lsf=np.full((nfib, wave.size), 2.0),
              header=header, slitmap=slitmap)
    for source in ('std', 'sci', 'mod'):
        rss.set_fluxcal(_mod_table(wave.size, levels), source=source)
    path = str(tmp_path / 'h.fits')
    rss.writeFitsData(path)
    with fits.open(path, mode='update') as hdul:
        hdul.append(fits.ImageHDU(wave.astype('float32'), name='WAVE'))
    return path


def test_apply_fluxcal_records_the_quality_and_the_rms_of_the_stars_only(tmp_path):
    path = _h_file(tmp_path)
    # the cards are written whatever is applied; STD needs no table of the telluric transmission
    fframe = apply_fluxcal(in_rss=path, out_fframe=str(tmp_path / 'f.fits'), method='STD')
    assert fframe._header['MODNSTB'] == 8
    assert fframe._header['MODERRB'] == pytest.approx(
        100 * biweight_scale(LEVELS) / biweight_location(LEVELS) / np.sqrt(8), abs=0.006)
    for table in (fframe._fluxcal_mod, fframe._fluxcal_std):
        assert np.allclose(np.asarray(table['rms']), biweight_scale(LEVELS), rtol=1e-5)


@pytest.mark.parametrize('method, spread, flagged, checked', [
    ('MOD', 1, False, True),
    ('MOD', 5, True, True),
    ('STD', 5, False, False),  # MOD is not what was applied
])
def test_an_uncertain_mod_is_flagged(tmp_path, monkeypatch, method, spread, flagged, checked):
    class NoTellurics:
        """ the model of the atmosphere is in the calibration directory, which the tests do not have """
        def match_to_data(self, wave, *args, **kwargs):
            return np.ones(len(wave))

    monkeypatch.setattr(fluxcal, 'TelluricCalculator', NoTellurics)
    path = _h_file(tmp_path, 3e-14 + spread * (LEVELS - 3e-14))
    header = apply_fluxcal(in_rss=path, out_fframe=str(tmp_path / 'f.fits'), method=method)._header
    assert header['FLUXCAL'] == method
    assert (header['MODERRB'] >= quality.MIN_UNCERTAIN_MOD_ERROR) == (spread == 5)
    flags, checks = quality.read(header, 'b')
    assert (ChannelQuality.MODUNCERTAIN in flags, ChannelQuality.MODUNCERTAIN in checks) == (flagged, checked)


def test_from_channels_keeps_the_rms_of_the_calibration_tables():
    slitmap = read_fibermap(as_table=True)
    nfib, frames = len(slitmap), []
    waves = {'b': np.arange(3600, 5800.1, 0.5), 'r': np.arange(5775, 7570.1, 0.5), 'z': np.arange(7520, 9800.1, 0.5)}
    for channel, wave in waves.items():
        header = fits.Header({'EXPOSURE': 1, 'CCD': channel, 'FLUXCAL': 'MOD'})
        for i, fib in enumerate([f for f in slitmap['orig_ifulabel'] if f.startswith('P1-')][:8], start=1):
            header[f'STD{i}FIB'] = fib
        rss = RSS(data=np.ones((nfib, wave.size)), error=np.ones((nfib, wave.size)),
                  mask=np.zeros((nfib, wave.size), dtype=bool), wave=wave, lsf=np.full((nfib, wave.size), 2.0),
                  header=header, slitmap=slitmap)
        table = _mod_table(wave.size)
        table['mean'], table['rms'] = np.full(wave.size, 3e-14), np.full(wave.size, 1e-15)
        rss.set_fluxcal(table, source='mod')
        frames.append(rss)
    joined = RSS.from_channels(*frames).get_fluxcal('mod')
    assert np.allclose(np.asarray(joined['mean']), 3e-14, rtol=1e-6)
    assert np.allclose(np.asarray(joined['rms']), 1e-15, rtol=1e-6)
