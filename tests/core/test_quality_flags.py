# encoding: utf-8
#
# Tests for the quality flags the pipeline writes in DRPQUAL

import numpy as np
import pytest
from astropy.io import fits

from lvmdrp.core import fluxcal
from lvmdrp.core.rss import RSS
from lvmdrp.functions import imageMethod
from lvmdrp.functions.fluxCalMethod import apply_fluxcal
from lvmdrp.main import read_fibermap
from lvmdrp.qa import quality
from lvmdrp.utils.bitmask import ChannelQuality, ExposureQuality, FiberQuality

from test_fluxcal_fallback import BAD, GOOD, _h_file


def _names(header, channel=None, checks=False):
    """ names of the flags set, or of the checks made """
    return set(filter(None, quality.read(header, channel)[checks].get_name().split(',')))


def test_flag_values_do_not_change():
    """ the values are in the headers and the documentation """
    for kind, names in (
            (ExposureQuality, 'CHANNELB CHANNELR CHANNELZ RAWBAD HDRDEFAULT SCIPOSITION SKYEPOSITION SKYWPOSITION '
                              'NOPOSITION FLUXCALMIXED SKYINPUT SKYFALLBACK SENSBR SENSRZ'),
            (ChannelQuality, 'FLUXCALNONE FLUXCALFALLBACK FLUXCALNOREF PWVDEFAULT FLATNONE FLATMODEL SHIFTNONE '
                             'SHIFTSUBST WAVENONE SATURATED SKYFAIL SCIUNRELIABLE CALIBPROBLEM'),
            (FiberQuality, 'SHIFTSUBSTB SHIFTSUBSTR SHIFTSUBSTZ WAVENONEB WAVENONER WAVENONEZ NOSKYB NOSKYR NOSKYZ')):
        assert {f.name: f.value for f in kind} == {name: 2**i for i, name in enumerate(names.split())}


def test_record():
    header = fits.Header()
    quality.record(header, 'RAWBAD', False)
    quality.record(header, 'FLATNONE', True, 'r')
    quality.record(header, 'SATURATED', False, 'r')
    assert _names(header) == {'CHANNELR'} and _names(header, checks=True) == {'CHANNELR', 'RAWBAD'}
    assert _names(header, 'r') == {'FLATNONE'} and _names(header, 'r', checks=True) == {'FLATNONE', 'SATURATED'}
    assert 'DRPQUALB' not in header
    # a check repeated replaces the outcome, also for the exposure
    quality.record(header, 'FLATNONE', False, 'r')
    assert _names(header) == set() and _names(header, 'r') == set()
    with pytest.raises(KeyError):
        quality.record(header, 'FLATNONE', True)
    with pytest.raises(ValueError):
        quality.record(header, 'FLATNONE', True, 'b1')
    quality.start(header)
    assert header['DRPQUAL'] == header['DRPCHK'] == 0 and 'DRPQUALR' not in header


def test_names_of_several_flags():
    assert ChannelQuality(0).get_name() == ''
    assert ChannelQuality.SATURATED.get_name() == 'SATURATED'
    assert (ChannelQuality.SATURATED | ChannelQuality.WAVENONE).get_name() == 'WAVENONE,SATURATED'


@pytest.mark.parametrize('requested, std, sci, flags', [
    ('SCI', GOOD, GOOD, set()),
    ('SCI', GOOD, BAD, {'FLUXCALFALLBACK'}),
    ('STD', BAD, GOOD, {'FLUXCALFALLBACK'}),
    ('MOD', GOOD, GOOD, {'FLUXCALFALLBACK'}),
    ('STD', BAD, BAD, {'FLUXCALNONE'}),
    ('NONE', GOOD, GOOD, {'FLUXCALNONE'}),
])
def test_apply_fluxcal_flags(tmp_path, monkeypatch, requested, std, sci, flags):
    class NoTellurics:
        """ the model of the atmosphere is in the calibration directory, which the tests do not have """
        def match_to_data(self, wave, *args, **kwargs):
            return np.ones(len(wave))

    monkeypatch.setattr(fluxcal, 'TelluricCalculator', NoTellurics)
    h = _h_file(tmp_path / 'h.fits', std=std, sci=sci)
    fits.setval(h, 'BUNIT', value='electron / Angstrom')
    apply_fluxcal(in_rss=h, out_fframe=str(tmp_path / 'f.fits'), method=requested)
    header = fits.getheader(tmp_path / 'f.fits')
    assert _names(header, 'b') == flags
    assert {'FLUXCALNONE'} <= _names(header, 'b', checks=True)


def _frame(ccd, wave, flags=(), method=None):
    slitmap = read_fibermap(as_table=True).copy()
    shape = (len(slitmap), wave.size)
    header = fits.Header({'EXPOSURE': 1, 'CCD': ccd})
    for name in flags:
        quality.record(header, name, True, ccd[0])
    if method is not None:
        header['FLUXCAL'] = method
    return RSS(data=np.ones(shape), error=np.ones(shape), mask=np.zeros(shape, dtype=bool), wave=wave,
               lsf=np.full(shape, 2.0), header=header, slitmap=slitmap)


def test_from_channels_keeps_all_flags():
    waves = [np.arange(3600, 5800.1, 0.5), np.arange(5775, 7570.1, 0.5), np.arange(7520, 9800.1, 0.5)]
    frames = [_frame(c, w, f, m) for c, w, f, m in zip(
        'brz', waves, (['FLUXCALNONE'], ['SATURATED', 'FLATNONE'], []), ('NONE', 'MOD', 'MOD'))]
    quality.record(frames[2]._header, 'SATURATED', False, 'z')
    quality.flag_fibers(frames[0]._slitmap, 'WAVENONE', [3, 5], 'b')
    quality.flag_fibers(frames[1]._slitmap, 'SHIFTSUBST', [5], 'r')
    joined = RSS.from_channels(*frames)
    hdr = joined._header
    assert _names(hdr) == {'CHANNELB', 'CHANNELR', 'FLUXCALMIXED'}
    assert _names(hdr, 'b') == {'FLUXCALNONE'} and _names(hdr, 'r') == {'SATURATED', 'FLATNONE'}
    assert _names(hdr, 'z') == set() and _names(hdr, 'z', checks=True) == {'SATURATED'}
    fibers = quality.fiber_flags(joined._slitmap)
    assert np.flatnonzero(fibers).tolist() == [3, 5]
    assert FiberQuality(int(fibers[5])).get_name() == 'SHIFTSUBSTR,WAVENONEB'
    # without flags in the frames, as those made before
    old = RSS.from_channels(*(_frame(c, w, (), 'MOD') for c, w in zip('brz', waves)))
    assert old._header['DRPQUAL'] == 0 and 'DRPQUALB' not in old._header
    assert _names(old._header, checks=True) == {'FLUXCALMIXED'}


@pytest.mark.parametrize('methods, levels, expected, flags', [
    (('MOD', 'MOD', 'MOD'), (30., 29., 28.5), (1.0, 0.5), set()),       # clouds: all alike
    (('MOD', 'MOD', 'MOD'), (1., -4.5, 0.), (5.5, -4.5), {'SENSBR'}),
    (('MOD', 'SCI', 'MOD'), (0., 8., 0.), (-8., 8.), {'SENSBR', 'SENSRZ', 'FLUXCALMIXED'}),
    (('MOD', 'MOD', 'NONE'), (0., 1., 2.), (-1., None), {'FLUXCALMIXED'}),
    (('MOD', 'MOD', 'MOD'), (0., -999.9, 2.), (None, None), set()),
    (('MOD', 'MOD', 'MOD'), None, (None, None), set())])
def test_sensitivities_between_channels(methods, levels, expected, flags):
    """ the level of the method applied in each channel is compared, not those of one method """
    waves = [np.arange(3600, 5800.1, 0.5), np.arange(5775, 7570.1, 0.5), np.arange(7520, 9800.1, 0.5)]
    frames = [_frame(c, w, (), m) for c, w, m in zip('brz', waves, methods)]
    for i, frame in enumerate(frames if levels else ()):
        for method in ('MOD', 'STD', 'SCI'):
            frame._header[f"FR{method}L{'BRZ'[i]}"] = levels[i] if method == methods[i] else 99.
    header = RSS.from_channels(*frames)._header
    assert (header.get('SENSBR'), header.get('SENSRZ')) == expected
    assert _names(header) == flags
    checked = _names(header, checks=True)
    assert ('SENSBR' in checked, 'SENSRZ' in checked) == tuple(e is not None for e in expected)


@pytest.mark.parametrize('bad', ['b', 'r', 'z', 'br', 'brz', ''])
def test_channel_without_flux_calibration_is_masked(bad):
    """ its counts reach neither its own range nor the range shared with a calibrated channel """
    waves = [np.arange(3600, 5800.1, 0.5), np.arange(5775, 7570.1, 0.5), np.arange(7520, 9800.1, 0.5)]
    frames = [_frame(c, w, (), 'NONE' if c in bad else 'MOD') for c, w in zip('brz', waves)]
    for frame, c in zip(frames, 'brz'):
        frame._data = frame._data * (1000. if c in bad else 1.)
        frame._header['BUNIT'] = 'electron / (Angstrom s)' if c in bad else 'erg / (Angstrom s cm2)'
    joined = RSS.from_channels(*frames)
    wave = joined._wave
    if bad in ('brz', ''):
        # all alike: nothing is masked
        assert not joined._mask.any() and np.allclose(joined._data, 1000. if bad else 1.)
        return
    assert joined._header['BUNIT'] == 'erg / (Angstrom s cm2)'
    good = np.any([(wave >= w[0]) & (wave <= w[-1]) for c, w in zip('brz', waves) if c not in bad], axis=0)
    assert (joined._mask == ~good).all()
    assert np.allclose(joined._data[:, good], 1.) and not (joined._data[:, ~good] > 1.).any()
    # the frames of the channels stay as they were
    assert all((f._data == (1000. if c in bad else 1.)).all() and not f._mask.any() for f, c in zip(frames, 'brz'))


def test_overlap_is_masked_only_where_both_channels_are():
    waves = [np.arange(3600, 5800.1, 0.5), np.arange(5775, 7570.1, 0.5), np.arange(7520, 9800.1, 0.5)]
    frames = [_frame(c, w, (), 'MOD') for c, w in zip('brz', waves)]
    for i, where in ((0, 5780.), (1, 5780.), (0, 5790.), (1, 7540.), (2, 7540.), (2, 7550.)):
        frames[i]._mask[7, np.searchsorted(waves[i], where)] = True
    joined = RSS.from_channels(*frames)
    assert np.argwhere(joined._mask).tolist() == [[7, np.searchsorted(joined._wave, w)] for w in (5780., 7540.)]


def test_from_spectrographs_keeps_all_flags():
    wave = np.arange(3600, 3700.1, 0.5)
    frames = [_frame(f'b{i}', wave, f) for i, f in ((1, ['SATURATED']), (2, ['SHIFTNONE']), (3, []))]
    quality.record(frames[1]._header, 'SATURATED', False, 'b')
    quality.record(frames[2]._header, 'SATURATED', False, 'b')
    quality.flag_fibers(frames[0]._slitmap, 'SHIFTSUBST', [7], 'b')
    joined = RSS.from_spectrographs(*frames)
    assert _names(joined._header, 'b') == {'SATURATED', 'SHIFTNONE'}
    # made in all the spectrographs
    assert _names(joined._header, 'b', checks=True) == {'SATURATED'}
    assert np.flatnonzero(joined._slitmap['drpqual']).tolist() == [7]


@pytest.mark.parametrize('n, channel_flags', [
    (0, set()), (3, set()), (4, {'SHIFTSUBST'}), (18, {'SHIFTSUBST', 'SHIFTNONE'})])
def test_block_shifts(n, channel_flags):
    header, slitmap = fits.Header(), read_fibermap(as_table=True).copy()
    quality.record_block_shifts(header, slitmap, np.arange(18) < n, 'b', 2)
    assert header['HIERARCH B2 FIBER NSUBST'] == n
    assert _names(header, 'b') == channel_flags
    flagged = np.flatnonzero(slitmap['drpqual'])
    assert flagged.size == n * 36
    assert set(slitmap['spectrographid'][flagged]) == ({2} if n else set())


def test_sky():
    waves = {'b': (3600, 5800), 'r': (5775, 7570), 'z': (7520, 9800)}
    wave, slitmap, header = np.arange(3600, 9800.1, 5), read_fibermap(as_table=True).copy(), fits.Header()
    sky = np.ones((len(slitmap), wave.size))
    science = np.asarray(slitmap['telescope']).astype(str) == 'Sci'
    sky[science[:, None] & (wave > 7570)] = 0
    one = np.flatnonzero(science & (np.asarray(slitmap['fibstatus']) == 0))[0]
    sky[one] = np.nan
    quality.record_sky(header, slitmap, wave, sky, waves)
    assert _names(header, 'z') == {'SKYFAIL'} and _names(header, 'b') == _names(header, 'r') == set()
    assert FiberQuality(int(slitmap['drpqual'][one])).get_name() == 'NOSKYB,NOSKYR,NOSKYZ'
    assert (slitmap['drpqual'][~science] == 0).all()


@pytest.mark.parametrize('changes, flags', [
    ({}, set()), ({'SCIASRC': 'CMD position'}, {'SCIPOSITION'}), ({'SKYEASRC': 'TES position'}, {'SKYEPOSITION'}),
    ({'SKYWASRC': 'CMD position', 'SKYWRA': 0.0, 'SKYWDEC': 0.0}, {'SKYWPOSITION', 'NOPOSITION'})])
def test_positions(changes, flags):
    header = fits.Header({f'{tel}{key}': value for tel in ('SCI', 'SKYE', 'SKYW')
                          for key, value in (('ASRC', 'GDR coadd'), ('RA', 0.0), ('DEC', -30.0))})
    header.update(changes)
    quality.record_positions(header)
    assert _names(header) == flags


@pytest.mark.parametrize('nrows, value, flagged', [(50, 65535, True), (50, 65534, False), (10, 65535, False)])
def test_saturated(tmp_path, monkeypatch, nrows, value, flagged):
    """ pixels at the largest raw value set the flag above 1% of the CCD, and are not masked """
    monkeypatch.setattr(imageMethod, 'save_fig', lambda *a, **k: None)
    raw = np.full((4080, 4120), 1000, dtype='uint16')
    raw += (np.arange(4120) % 3).astype('uint16')
    raw[100:100 + nrows, 10:2000] = value
    raw[3000:3000 + nrows, 2100:4100] = value
    header = fits.Header({'EXPOSURE': 1, 'CCD': 'r1', 'IMAGETYP': 'bias', 'EXPTIME': 0.0, 'OBSERVAT': 'LCO',
                          'MJD': 60000, 'SMJD': 60000, 'OBSTIME': '2023-02-25T03:00:00.000'})
    for i in range(1, 5):
        header[f'GAIN{i}'], header[f'RDNOISE{i}'] = 2.7, 3.0
    name = tmp_path / 'sdR-s-r1-00000001.fits'
    fits.PrimaryHDU(raw, header=header).writeto(name)
    out = tmp_path / 'lvm-pbias-r1-00000001.fits'
    imageMethod.preproc_raw_frame(in_image=str(name), out_image=str(out), overscan_model='const')
    with fits.open(out) as hdul:
        assert _names(hdul[0].header, 'r') == ({'SATURATED'} if flagged else set())
        # this raw frame has no TRIMSEC and BIASSEC
        assert _names(hdul[0].header) == {'HDRDEFAULT'} | ({'CHANNELR'} if flagged else set())
        assert np.isfinite(hdul[0].data[100:100 + nrows, 10:2000]).all()
