""" exposures whose light stopped before they ended: found by their standards, calibrated with SCI """
import numpy as np
import pytest
from astropy import units as u
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time, TimeDelta

from lvmdrp.core.rss import RSS
from lvmdrp.functions.fluxCalMethod import apply_fluxcal, light_from_standards, lost_light
from lvmdrp.main import read_fibermap
from lvmdrp.qa import quality
from lvmdrp.utils.bitmask import ExposureQuality

MOD, EXPTIME = 3e-14, 900.0
TIMES = {slot: (75.0 * (slot - 1), 75.0 * (slot - 1) + 46) for slot in range(1, 13)}


@pytest.mark.parametrize('lit, acquired, stop', [
    (range(1, 13), range(1, 13), None),
    (range(1, 9), range(1, 13), 585.5),
    # a star that was missed before the light stopped does not matter
    ([1, 2, 4, 5], range(1, 13), 360.5),
    # one dark star is enough if those after it were not acquired
    (range(1, 9), range(1, 10), 585.5),
    (range(1, 9), range(1, 9), None),
    # only the last one is dark; no star has light
    (range(1, 12), range(1, 13), None),
    ([], range(1, 13), None),
])
def test_light_from_standards(lit, acquired, stop):
    assert light_from_standards({slot: TIMES[slot] for slot in acquired}, set(lit), EXPTIME) == stop


def _files(tmp_path, nlit, sci, flag='ok', clock=0.0):
    """ the resampled frames of an exposure with light in the first `nlit` standards, and SCI = `sci` x MOD """
    slitmap = read_fibermap(as_table=True)
    nfib, paths, start = len(slitmap), [], Time('2024-03-01T02:00:00')
    fibers = [f for f in slitmap['orig_ifulabel'] if f.startswith('P1-')][:12]
    for channel, wave in zip('brz', (3600 + 0.5 * np.arange(4401), 5775 + 0.5 * np.arange(3591), 7520 + 0.5 * np.arange(4561))):
        cam = channel.upper()
        header = fits.Header({'EXPOSURE': 1, 'CCD': channel, 'SCIAM': 1.2, 'EXPTIME': EXPTIME, 'INTSTART': start.isot,
                              f'SCIFLG{cam}': flag})
        data = np.ones((nfib, wave.size))
        curves = {}
        for slot, fiber in enumerate(fibers, start=1):
            header[f'STD{slot}ACQ'], header[f'STD{slot}FIB'], header[f'STD{slot}EXP'] = True, fiber, 46.0
            header[f'STD{slot}T0'] = (start + TimeDelta(TIMES[slot][0] + clock, format='sec')).isot
            data[np.flatnonzero(slitmap['orig_ifulabel'] == fiber)[0]] = 1000.0 if slot <= nlit else 4.0
            curves[f'STD{slot}SEN'] = np.full(wave.size, MOD if slot <= nlit else np.nan)
        for i in range(1, 11):
            header[f'SCI{i}{cam}RT'] = 1.0
        rss = RSS(data=data, error=np.ones_like(data), mask=np.zeros(data.shape, dtype=bool), wave=wave,
                  lsf=np.full(data.shape, 2.0), header=header, slitmap=slitmap)
        unit = u.Unit('erg / (ct cm2)')
        field = {f'SCI{i}SEN': np.full(wave.size, sci * MOD) for i in range(1, 11)}
        for source, table in (('std', curves), ('mod', curves), ('sci', field)):
            rss.set_fluxcal(Table({k: v * unit for k, v in table.items()}), source=source)
        path = str(tmp_path / f'h-{channel}.fits')
        rss.writeFitsData(path)
        with fits.open(path, mode='update') as hdul:
            hdul.append(fits.ImageHDU(wave.astype('float32'), name='WAVE'))
        paths.append(path)
    return paths


@pytest.mark.parametrize('nlit, sci, sciflag, clock, flag, light', [
    (12, 1.0, 'ok', 0, 'none', 900.0),
    (8, 1.5, 'ok', 0, 'lost', 585.5),
    # a clock that runs behind: the times are counted from the first standard
    (8, 1.5, 'ok', -120, 'lost', 585.5),
    # the field stars have all their light: the later standards were missed
    (8, 1.0, 'ok', 0, 'none', 900.0),
    (8, 1.5, 'unreliable', 0, 'suspected', 585.5),
    (0, 1.0, 'ok', 0, 'unknown', -999.9),
])
def test_lost_light(tmp_path, nlit, sci, sciflag, clock, flag, light):
    paths = _files(tmp_path, nlit, sci, sciflag, clock)
    assert lost_light(paths) == flag
    for path in paths:
        header = fits.getheader(path)
        assert header['LITFLAG'] == flag
        assert header['LITTIME'] == pytest.approx(light, abs=0.1)
        both = ExposureQuality.LIGHTLOST | ExposureQuality.LIGHTSUSPECT
        expected = {'lost': ExposureQuality.LIGHTLOST, 'suspected': ExposureQuality.LIGHTSUSPECT}
        flags, checks = quality.read(header)
        assert flags & both == expected.get(flag, ExposureQuality(0))
        assert checks & both == (ExposureQuality(0) if flag == 'unknown' else both)


def test_lost_light_with_a_masked_camera(tmp_path):
    """ its standards are seen in the other channels, and SCI and MOD in these """
    paths = _files(tmp_path, 8, 1.5)
    with fits.open(paths[0], mode='update') as hdul:
        hdul[0].data[:] = np.nan
        for name in ('FLUXCAL_MOD', 'FLUXCAL_SCI'):
            for column in hdul[name].columns.names:
                hdul[name].data[column][:] = np.nan
    assert lost_light(paths) == 'lost'
    assert fits.getheader(paths[0])['LITSCI'] == pytest.approx(1.5, rel=1e-3)


@pytest.mark.parametrize('method', ['MOD', 'STD'])
def test_sci_is_applied_if_light_was_lost(tmp_path, method):
    # far above the limit of 1e-12 for a mean sensitivity: only a small part of the light is left
    paths = _files(tmp_path, 8, 50.0)
    with fits.open(paths[0], mode='update') as hdul:
        hdul[0].header['LITFLAG'], hdul[0].header['LITTIME'] = 'lost', 18.0
    fframe = apply_fluxcal(in_rss=paths[0], out_fframe=str(tmp_path / 'f.fits'), method=method)
    assert fframe._header['FLUXCAL'] == 'SCI'
    assert np.allclose(np.asarray(fframe._fluxcal_sci['mean']), 50 * MOD, rtol=1e-5)


def test_the_method_is_kept_if_light_is_only_suspected(tmp_path):
    paths = _files(tmp_path, 8, 1.5, 'unreliable')
    lost_light(paths)
    fframe = apply_fluxcal(in_rss=paths[0], out_fframe=str(tmp_path / 'f.fits'), method='STD')
    assert fframe._header['FLUXCAL'] == 'STD'
