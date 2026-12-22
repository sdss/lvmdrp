# encoding: utf-8
#
# Tests for the method each channel's flux calibration ends with, and the curve it applies

import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits
from astropy.table import Table

from lvmdrp.core import extinction
from lvmdrp.core.rss import RSS
from lvmdrp.functions.fluxCalMethod import apply_fluxcal
from lvmdrp.main import read_fibermap

GOOD, BAD = 6e-14, 2e-12   # BAD: a mean sensitivity above 1e-12, rejected by the final checks
SCIAM, EXPTIME = 1.2, 900.0


def _h_file(path, std, sci, channel='b'):
    """ a minimal resampled spectra file (the input of apply_fluxcal): 15 standards of sensitivity
    `std`, 15 field stars of sensitivity `sci` (all with a good net/sky ratio), no MOD curves """
    slitmap = read_fibermap(as_table=True)
    nfib, nwave = len(slitmap), 4401
    wave = 3600 + 0.5 * np.arange(nwave)
    header = fits.Header({'EXPOSURE': 1, 'CCD': channel, 'SCIAM': SCIAM, 'EXPTIME': EXPTIME})
    std_fibs = [f for f in slitmap['orig_ifulabel'] if f.startswith(('P1-', 'P2-'))][:15]
    for i, fib in enumerate(std_fibs, start=1):
        header[f'STD{i}FIB'] = fib
        header[f'STD{i}EXP'] = 75.0
    for i in range(1, 16):
        header[f'SCI{i}{channel.upper()}RT'] = 1.0
    unit = u.Unit('erg / (ct cm2)')
    tables = (Table({f'STD{i}SEN': np.full(nwave, std) for i in range(1, 16)}),
              Table({f'SCI{i}SEN': np.full(nwave, sci) for i in range(1, 16)}),
              Table({f'STD{i}SEN': np.full(nwave, np.nan) for i in range(1, 16)}))
    for t in tables:
        for c in t.colnames:
            t[c].unit = unit
    rss = RSS(data=np.ones((nfib, nwave)), error=np.ones((nfib, nwave)), mask=np.zeros((nfib, nwave), dtype=bool),
              wave=wave, lsf=np.full((nfib, nwave), 2.0), header=header, slitmap=slitmap)
    for t, source in zip(tables, ('std', 'sci', 'mod')):
        rss.set_fluxcal(t, source=source)
    rss.writeFitsData(str(path))
    with fits.open(path, mode='update') as hdul:
        hdul.append(fits.ImageHDU(wave.astype('float32'), name='WAVE'))
    return str(path)


def _applied_curve(fframe):
    """ the sensitivity curve applied to the science fibers (data were 1) """
    sci = np.flatnonzero(np.asarray(fframe._slitmap['targettype']) == 'science')[0]
    ext = extinction.extinction_curve(fframe._wave)
    return fframe._data[sci] * EXPTIME / 10 ** (0.4 * ext * SCIAM)


@pytest.mark.parametrize('requested, std, sci, method, curve', [
    # the replacement is both the method named and the curve applied
    ('SCI', GOOD, BAD, 'STD', GOOD),
    ('STD', BAD, GOOD, 'SCI', GOOD),
    # nothing usable: no calibration
    ('SCI', np.nan, BAD, 'NONE', None),
    ('STD', BAD, BAD, 'NONE', None),
])
def test_apply_fluxcal_final_checks_apply_the_curve_they_name(tmp_path, requested, std, sci, method, curve):
    h = _h_file(tmp_path / 'h.fits', std=std, sci=sci)
    fframe = apply_fluxcal(in_rss=h, out_fframe=str(tmp_path / 'f.fits'), method=requested)
    assert fframe._header['FLUXCAL'] == method
    if curve is None:
        assert fframe._header['BUNIT'] == 'electron / (Angstrom s)'
    else:
        assert np.allclose(_applied_curve(fframe), curve, rtol=1e-6, atol=0)


def _channel(channel, wave, method):
    """ a flux-calibrated channel for the join """
    slitmap = read_fibermap(as_table=True)
    nfib = len(slitmap)
    header = fits.Header({'EXPOSURE': 1, 'CCD': channel, 'FLUXCAL': method})
    return RSS(data=np.ones((nfib, wave.size)), error=np.ones((nfib, wave.size)),
               mask=np.zeros((nfib, wave.size), dtype=bool), wave=wave, lsf=np.full((nfib, wave.size), 2.0),
               header=header, slitmap=slitmap)


def test_from_channels_keeps_the_method_of_each_channel():
    waves = {'b': np.arange(3600, 5800.1, 0.5), 'r': np.arange(5775, 7570.1, 0.5),
             'z': np.arange(7520, 9800.1, 0.5)}
    methods = {'b': 'SCI', 'r': 'MOD', 'z': 'NONE'}
    joined = RSS.from_channels(*(_channel(c, waves[c], methods[c]) for c in 'brz'))
    h = joined._header
    assert [h['FLUXCALB'], h['FLUXCALR'], h['FLUXCALZ']] == ['SCI', 'MOD', 'NONE']
    assert h['FLUXCAL'] == 'NONE'
    keys = list(h.keys())
    assert keys.index('FLUXCALB') == keys.index('FLUXCAL') + 1
    assert keys[keys.index('FLUXCALB'):keys.index('FLUXCALB') + 3] == ['FLUXCALB', 'FLUXCALR', 'FLUXCALZ']
