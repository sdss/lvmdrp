# encoding: utf-8
#
# Tests for the reference sensitivity curves of the flux calibration

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from lvmdrp.core import fluxref

WAVES = {'b': np.arange(3600, 3610, 0.5), 'r': np.arange(5775, 5785, 0.5), 'z': np.arange(7520, 7530, 0.5)}


def _fframe(path, channel, smjd, level, nstd=12, mjd=None, exptime=900.0):
    """ a minimal FFrame: header, WAVE and a FLUXCAL_MOD table of 15 standards, `nstd` of them measured """
    wave = WAVES[channel]
    header = fits.Header({'CCD': channel, 'SMJD': smjd, 'MJD': smjd if mjd is None else mjd, 'EXPTIME': exptime})
    cols = {f'STD{i}SEN': np.full(wave.size, level if i <= nstd else np.nan) for i in range(1, 16)}
    cols['mean'] = np.full(wave.size, level)
    cols['rms'] = np.zeros(wave.size)
    hdus = fits.HDUList([fits.PrimaryHDU(header=header), fits.ImageHDU(wave, name='WAVE'),
                         fits.BinTableHDU(Table(cols), name='FLUXCAL_MOD')])
    hdus.writeto(path)
    return str(path)


def test_segment_of():
    assert list(fluxref.segment_of([60984, 60985, 61276, 61277, 61300], (60985, 61277))) == [0, 1, 1, 2, 2]
    assert fluxref.segment_of(60000, ()) == 0


@pytest.mark.parametrize('cards, night', [({'SMJD': 60478, 'MJD': 60477}, 60478), ({'SMJD': '', 'MJD': 60477}, 60477),
                                          ({'MJD': 60477}, 60477), ({}, -1)])
def test_night_of(cards, night):
    assert fluxref.night_of(fits.Header(cards)) == night


def test_smooth_nights_stays_within_a_segment():
    mjds = [60980, 60983, 60985, 60986]
    curves = np.array([[1.0], [3.0], [10.0], [np.nan]])
    smooth = fluxref.smooth_nights(mjds, curves, breaks=(60985,), half_window=7)
    # before the break: the median of 60980 and 60983; after it: 60985 alone, also for 60986
    assert smooth[:, 0].tolist() == [2.0, 2.0, 10.0, 10.0]
    # a narrow window: each night alone, a night without a curve stays empty
    smooth = fluxref.smooth_nights(mjds, curves, breaks=(60985,), half_window=0)
    assert smooth[:2, 0].tolist() == [1.0, 3.0] and np.isnan(smooth[3, 0])


def test_read_mod_curve_reasons(tmp_path):
    good = fluxref.read_mod_curve(_fframe(tmp_path / 'a.fits', 'b', 60500, 5e-14))
    assert good['reason'] == '' and good['mjd'] == 60500 and good['channel'] == 'b'
    few = fluxref.read_mod_curve(_fframe(tmp_path / 'b.fits', 'b', 60500, 5e-14, nstd=4))
    assert few['reason'] == '4 standards with a MOD sensitivity' and few['sens'] is None
    high = fluxref.read_mod_curve(_fframe(tmp_path / 'c.fits', 'b', 60500, 2e-12))
    assert high['reason'].startswith('MOD mean sensitivity')
    assert fluxref.read_mod_curve(str(tmp_path / 'missing.fits'))['reason'].startswith('cannot read')


def test_build_and_look_up(tmp_path):
    paths = []
    # three nights before the break, one after it; the night is SMJD even where MJD is the day before
    for k, (smjd, level) in enumerate([(60970, 4e-14), (60972, 6e-14), (60974, 5e-14), (60990, 8e-14)]):
        for c in 'brz':
            paths.append(_fframe(tmp_path / f'f{k}{c}.fits', c, smjd, level, mjd=smjd - 1))
    # a second frame on 60970, and one too few standards (left out)
    paths.append(_fframe(tmp_path / 'g.fits', 'b', 60970, 6e-14))
    paths.append(_fframe(tmp_path / 'h.fits', 'b', 60970, 9e-14, nstd=3))
    out = fluxref.build('test', paths=paths, calib_dir=str(tmp_path / 'calib'), output_name='ref.fits',
                        breaks=(60985,), half_window=7)
    assert out == str(tmp_path / 'calib' / 'fluxcal' / 'ref.fits')
    ref = fluxref.FluxReference.from_file(out)
    assert ref.mjds.tolist() == [60970, 60972, 60974, 60990] and ref.breaks == (60985,)
    nights = Table.read(out, hdu='NIGHTS')
    assert nights['NFRAMES_B'].tolist() == [2, 1, 1, 1]
    # 60970 is the median of 4 and 6 (5); the window of 60972 holds 5, 6 and 5
    assert ref.curve('b', 60970)[0] == pytest.approx(5e-14)
    assert ref.curve('b', 60972)[0] == pytest.approx(5e-14)
    # a night takes the nearest of its own segment: 60984 from 60974, 60985 and later from 60990
    assert ref.night('r', 60984) == 60974
    assert ref.night('r', 60985) == 60990 and ref.night('r', 61500) == 60990
    assert ref.curve('z', 61500)[0] == pytest.approx(8e-14)
    # interpolated onto other wavelengths, NaN outside the channel
    on = ref.curve('b', 60990, wave=np.array([3601.25, 5000.0]))
    assert on[0] == pytest.approx(8e-14) and np.isnan(on[1])
    # an existing table is kept as .old.fits
    fluxref.build('test', paths=paths, calib_dir=str(tmp_path / 'calib'), output_name='ref.fits')
    assert (tmp_path / 'calib' / 'fluxcal' / 'ref.old.fits').exists()


def test_no_night_in_the_segment():
    ref = fluxref.FluxReference([60970], {'b': WAVES['b']}, {'b': np.full((1, WAVES['b'].size), 5e-14)},
                                breaks=(60985,))
    assert ref.night('b', 60990) is None and ref.curve('b', 60990) is None
    assert ref.curve('r', 60970) is None


def test_compare_with_reference():
    wave = {c: np.linspace(lo - 50, hi + 50, 500) for c, (lo, _, hi) in fluxref.CHECK_BANDS.items()}
    grey = {c: (wave[c], np.full(500, 1.2)) for c in 'brz'}
    # MOD: all channels 20 % low (clouds), it passes; STD: z with a slope; SCI: b 30 % off the others
    ratios = {c: {'MOD': grey[c],
                  'STD': (wave[c], np.where(wave[c] > fluxref.CHECK_BANDS[c][1], 1.3, 1.0) if c == 'z'
                          else np.ones(500)),
                  'SCI': (wave[c], np.full(500, 1.3 if c == 'b' else 1.0))} for c in 'brz'}
    out = fluxref.compare_with_reference(ratios)
    assert out['r']['MOD']['level'] == pytest.approx(100 * np.log(1.2))
    assert all(out[c]['MOD']['reason'] == '' and abs(out[c]['MOD']['color']) < 1e-9 for c in 'brz')
    assert out['z']['STD']['shape'] == pytest.approx(100 * np.log(1.3)) and 'shape' in out['z']['STD']['reason']
    assert out['b']['SCI']['reason'] == 'color' and out['r']['SCI']['reason'] == ''
    # a method without a curve has no level and no reason
    out = fluxref.compare_with_reference({'b': {'STD': (wave['b'], np.full(500, np.nan))}})
    assert np.isnan(out['b']['STD']['level']) and out['b']['STD']['reason'] == ''
    # a negative curve fails
    out = fluxref.compare_with_reference({'b': {'MOD': (wave['b'], np.full(500, -0.9))}})
    assert out['b']['MOD']['reason'] == 'not positive'


@pytest.mark.parametrize('method, failed, used', [('MOD', [], 'MOD'), ('STD', ['STD'], 'MOD'),
                                                  ('MOD', ['MOD'], 'SCI'), ('SCI', ['SCI', 'MOD'], 'STD'),
                                                  ('STD', ['MOD', 'STD', 'SCI'], 'NONE')])
def test_replacement(method, failed, used):
    assert fluxref.replacement(method, failed) == used


def test_load_reference(tmp_path):
    paths = [_fframe(tmp_path / f'{c}.fits', c, 60500, 5e-14) for c in 'brz']
    fluxref.build('test', paths=paths, calib_dir=str(tmp_path), output_name='ref.fits')
    ref = fluxref.load_reference('ref.fits', calib_dir=str(tmp_path))
    assert ref.night('B', 60501) == 60500
    assert ref.name == 'ref.fits'
    # no name: no reference
    assert fluxref.load_reference(None) is None
    # a table that is named must be there and be readable
    with pytest.raises(fluxref.FluxReferenceError, match='does not exist') as error:
        fluxref.load_reference('missing.fits', calib_dir=str(tmp_path))
    assert f'drp get-calibs --calib-dir {tmp_path},' in str(error.value)
    (tmp_path / 'fluxcal' / 'broken.fits').write_text('not a table')
    with pytest.raises(fluxref.FluxReferenceError, match='cannot read'):
        fluxref.load_reference('broken.fits', calib_dir=str(tmp_path))


def test_run_stops_without_the_named_reference(tmp_path, monkeypatch):
    """ drp run reduces nothing if the table named in lvmdrp.yaml is missing; runs that don't use it go on """
    from lvmdrp import main

    reached = []
    monkeypatch.setattr(main, 'set_masters_dir', lambda d: d)
    monkeypatch.setattr(main, 'get_config_options', lambda *a, **k: {'fluxcal_reference': 'missing.fits'})
    monkeypatch.setattr(fluxref, 'table_path', lambda name, calib_dir=None: str(tmp_path / name))
    monkeypatch.setattr(main, 'parse_mjds', lambda mjd: reached.append(mjd) or [])
    assert main.run_drp(mjd=60500, calib_dir=str(tmp_path)) == {} and not reached
    for option in ('no_sci', 'skip_fluxcal', 'from_cframe'):
        main.run_drp(mjd=60500, calib_dir=str(tmp_path), **{option: True})
    monkeypatch.setattr(main, 'get_config_options', lambda *a, **k: {'fluxcal_reference': None})
    main.run_drp(mjd=60500, calib_dir=str(tmp_path))
    assert len(reached) == 4


def test_science_reduction_takes_every_configured_option():
    """ drp run passes each key of reduction_steps.science_reduction in lvmdrp.yaml to science_reduction """
    import inspect

    from lvmdrp.main import get_config_options, science_reduction
    keys = set(get_config_options('reduction_steps.science_reduction'))
    assert 'fluxcal_reference' in keys
    assert keys <= set(inspect.signature(science_reduction).parameters)


def test_build_one_exposure_time(tmp_path):
    paths = [_fframe(tmp_path / 'a.fits', 'b', 60500, 5e-14),
             _fframe(tmp_path / 'b.fits', 'b', 60500, 9e-14, exptime=300.0)]
    out = fluxref.build('test', paths=paths, calib_dir=str(tmp_path), output_name='all.fits')
    assert fluxref.FluxReference.from_file(out).curve('b', 60500)[0] == pytest.approx(7e-14)
    assert fits.getheader(out)['EXPTIME'] == 'all'
    out = fluxref.build('test', paths=paths, calib_dir=str(tmp_path), output_name='900.fits', exptime=900)
    assert fluxref.FluxReference.from_file(out).curve('b', 60500)[0] == pytest.approx(5e-14)
    assert fits.getheader(out)['EXPTIME'] == 900.0


def _level_frame(path, channel, smjd, sci, mod, **cards):
    cam = channel.upper()
    header = fits.Header({'CCD': channel, 'SMJD': smjd, 'FLUXCAL': 'MOD', f'SCINST{cam}': 10, f'SCIERR{cam}': 2.0,
                          f'SCIK{cam}': float(np.exp(sci / 100)), f'FRMODL{cam}': mod})
    header.update(cards)
    fits.PrimaryHDU(header=header).writeto(path)
    return str(path)


def test_sci_level(tmp_path):
    curves = [_fframe(tmp_path / f'{m}{c}.fits', c, m, 5e-14) for m in (60900, 60984, 60990, 61200) for c in 'brz']
    fluxref.build('test', paths=curves, calib_dir=str(tmp_path), output_name='ref.fits', breaks=(60985,))
    assert fluxref.FluxReference.from_file(tmp_path / 'fluxcal' / 'ref.fits').sci_level('b', 60900) is None
    # SCI 5 % above MOD before the break and 3 % below after it; MOD itself 12 % from the reference
    paths = [_level_frame(tmp_path / f's{k}{c}.fits', c, m, 12 + v, 12.0) for c in 'br'
             for k, (m, v) in enumerate([(60970, 4), (60975, 5), (60980, 6), (60990, -3), (60995, -3), (61000, -3)])]
    # not used: calibrated with SCI, or too few stars, or too large an error
    paths += [_level_frame(tmp_path / 'n1.fits', 'b', 60975, 90, 0.0, FLUXCAL='SCI'),
              _level_frame(tmp_path / 'n2.fits', 'b', 60975, 90, 0.0, SCINSTB=2),
              _level_frame(tmp_path / 'n3.fits', 'b', 60975, 90, 0.0, SCIERRB=9.0)]
    out = fluxref.add_sci_level('ref.fits', 'test', paths=paths, calib_dir=str(tmp_path))
    ref = fluxref.FluxReference.from_file(out)
    assert ref.sci_level('b', 60984) == pytest.approx(5.0, abs=1e-3)
    assert ref.sci_level('r', 60985) == pytest.approx(-3.0, abs=1e-3)
    # 60900 is 70 nights from the first exposure: from the wider window; 61200 has none, the nearest night's
    assert ref.sci_level('b', 60900) == pytest.approx(5.0, abs=1e-3)
    assert ref.sci_level('b', 61200) == pytest.approx(-3.0, abs=1e-3)
    # z was not measured; the curves are those of the first table, which is kept
    assert ref.sci_level('z', 60984) is None and ref.curve('b', 60984)[0] == pytest.approx(5e-14)
    assert (tmp_path / 'fluxcal' / 'ref.old.fits').exists()
    assert Table.read(out, hdu='SCI_LEVEL')['NEXP_B'].tolist()[1] == 3
    with pytest.raises(ValueError):
        fluxref.add_sci_level('ref.fits', 'test', paths=paths[-3:], calib_dir=str(tmp_path))
    with pytest.raises(ValueError, match='fewer than 3'):
        fluxref.add_sci_level('ref.fits', 'test', paths=paths[:2], calib_dir=str(tmp_path))
