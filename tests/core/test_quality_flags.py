# encoding: utf-8
#
# Tests for the quality flags the pipeline writes in DRPQUAL

import re
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from lvmdrp.core import fluxcal
from lvmdrp import main
from lvmdrp.core.provenance import read_inputs
from lvmdrp.core.rss import RSS, lvmFrame
from lvmdrp.functions import fluxCalMethod, imageMethod
from lvmdrp.functions.fluxCalMethod import apply_fluxcal
from lvmdrp.functions.rssMethod import mask_uncalibrated_cameras
from lvmdrp.main import read_fibermap
from lvmdrp.qa import quality
from lvmdrp.utils.bitmask import ChannelQuality, ExposureQuality, FiberQuality
from lvmdrp.utils.stopped import ReductionStopped

from test_fluxcal_fallback import BAD, GOOD, _h_file


def _names(header, channel=None, checks=False):
    """ names of the flags set, or of the checks made """
    return set(filter(None, quality.read(header, channel)[checks].get_name().split(',')))


def test_flag_values_do_not_change():
    """ the values are in the headers and the documentation """
    for kind, names in (
            (ExposureQuality, 'CHANNELB CHANNELR CHANNELZ RAWBAD HDRDEFAULT SCIPOSITION SKYEPOSITION SKYWPOSITION '
                              'NOPOSITION FLUXCALMIXED SKYINPUT SKYFALLBACK SENSBR SENSRZ '
                              'LIGHTLOST LIGHTSUSPECT NOEXPTIME'),
            (ChannelQuality, 'FLUXCALNONE FLUXCALFALLBACK FLUXCALNOREF PWVDEFAULT FLATNONE FLATMODEL SHIFTNONE '
                             'SHIFTSUBST WAVENONE SATURATED SKYFAIL SCIUNRELIABLE CALIBPROBLEM CALIBMISSING '
                             'MODUNCERTAIN SENSLOW SENSPOOR SENSHIGH'),
            (FiberQuality, 'SHIFTSUBSTB SHIFTSUBSTR SHIFTSUBSTZ WAVENONEB WAVENONER WAVENONEZ NOSKYB NOSKYR NOSKYZ '
                           'CALIBMISSINGB CALIBMISSINGR CALIBMISSINGZ')):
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
    (('MOD', 'MOD', 'MOD'), (60., 60., 60.), (0., 0.), {'CHANNELB', 'CHANNELR', 'CHANNELZ'}),  # many clouds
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


@pytest.mark.parametrize('lost, missing', [
    ('', ''), ('bias', 'bias'), ('flat', 'pixel flat'), ('mask', 'pixel mask'), ('gain', 'gain'),
    ('mask gain bias flat', 'gain, pixel mask, bias, pixel flat')])
@pytest.mark.parametrize('imagetyp', ['object', 'flat'])
def test_missing_calibrations(tmp_path, monkeypatch, imagetyp, lost, missing):
    """ a science frame that lacks a calibration is flagged, with its fibers; other frames are not """
    monkeypatch.setattr(imageMethod, 'save_fig', lambda *a, **k: None)
    for name in ('plot_detrend', 'plot_error', 'plot_strips'):
        monkeypatch.setattr(imageMethod, name, lambda *a, **k: None)
    header = fits.Header({'EXPOSURE': 1, 'CCD': 'r2', 'IMAGETYP': imagetyp, 'EXPTIME': 900.0, 'OBSERVAT': 'LCO',
                          'MJD': 60000, 'SMJD': 60000, 'OBSTIME': '2023-02-25T03:00:00.000'})
    for i in range(1, 5):
        header[f'RDNOISE{i}'] = 3.0
        if 'gain' not in lost:
            header[f'GAIN{i}'] = 2.7
    raw = np.full((4080, 4120), 1000, dtype='uint16') + (np.arange(4120) % 3).astype('uint16')
    # raw frames are in a directory named after the MJD
    (tmp_path / '60000').mkdir()
    name = tmp_path / '60000' / 'sdR-s-r2-00000001.fits'
    fits.PrimaryHDU(raw, header=header).writeto(name)
    files = {}
    for kind, value in (('bias', 0.), ('flat', 1.), ('mask', 0.)):
        files[kind] = str(tmp_path / f'{kind}.fits')
        if kind not in lost:
            data = np.full((4080, 4086), value, dtype='float32')
            fits.HDUList([fits.PrimaryHDU(data), fits.ImageHDU(np.zeros(data.shape, 'uint8'), name='BADPIX')]).writeto(files[kind])
    pre, out = str(tmp_path / 'p.fits'), str(tmp_path / 'd.fits')
    imageMethod.preproc_raw_frame(in_image=str(name), out_image=pre, in_mask=files['mask'], overscan_model='const')
    slitmap = read_fibermap(as_hdu=True)
    imageMethod.detrend_frame(in_image=pre, out_image=out, in_bias=files['bias'], in_pixelflat=files['flat'],
                              in_slitmap=slitmap, reject_cr=False)
    with fits.open(out) as hdul:
        header, table = hdul[0].header, Table(hdul['SLITMAP'].data)
    # the masters that were read are recorded, and only those
    used = {row['kind'] for row in read_inputs(header)}
    assert used == {name for name, kind in (('bias', 'bias'), ('pixel flat', 'flat'), ('pixel mask', 'mask')) if kind not in lost}
    flagged = quality.uncalibrated_fibers(table, 'r')
    if imagetyp == 'object' and lost:
        assert _names(header, 'r') == {'CALIBMISSING'} and header['R2 CALIB MISSING'] == missing
        assert (flagged == (table['spectrographid'] == 2)).all()
    else:
        assert _names(header, 'r') == set() and 'R2 CALIB MISSING' not in header and not flagged.any()
    assert ('CALIBMISSING' in _names(header, 'r', checks=True)) == (imagetyp == 'object')
    assert not quality.uncalibrated_fibers(table, 'b').any() and 'drpqual' not in slitmap.columns.names


@pytest.mark.parametrize('imagetyp', ['object', 'flat'])
def test_header_fixes_not_applied(tmp_path, monkeypatch, imagetyp):
    """ stops a science exposure only """
    def fix(*args, **kwargs):
        raise ValueError('bad fix')
    monkeypatch.setattr(imageMethod, 'apply_hdrfix', fix)
    header = fits.Header({'CCD': 'r1', 'IMAGETYP': imagetyp, 'MJD': 60000, 'OBSTIME': '2023-02-25T03:00:00.000'})
    (tmp_path / '60000').mkdir()
    name = tmp_path / '60000' / 'sdR-s-r1-00000001.fits'
    fits.PrimaryHDU(np.zeros((10, 10), 'uint16'), header=header).writeto(name)
    # without EXPTIME a frame that is not refused fails in the next step
    with pytest.raises(ReductionStopped if imagetyp == 'object' else KeyError, match='bad fix' if imagetyp == 'object' else 'EXPTIME'):
        imageMethod.preproc_raw_frame(in_image=str(name), out_image=str(tmp_path / 'p.fits'))


def test_mask_uncalibrated_cameras(tmp_path):
    """ the fibers of the camera are masked, the others stay, and a frame without a flag is not written """
    nfib, npix = 1944, 20
    slitmap = read_fibermap(as_table=True)
    trace = Table({'FUNC': ['poly'] * nfib, 'XMIN': np.zeros(nfib, int), 'XMAX': np.full(nfib, npix - 1), 'COEFF': np.ones((nfib, 2))})

    def write(name, slitmap):
        frame = lvmFrame(data=np.ones((nfib, npix), 'float32'), error=np.ones((nfib, npix), 'float32'),
                         mask=np.zeros((nfib, npix), bool), cent_trace=trace, width_trace=trace, wave_trace=trace, lsf_trace=trace,
                         header=fits.Header({'CCD': 'z', 'BUNIT': 'electron'}), slitmap=slitmap, superflat=np.ones((nfib, npix), 'float32'))
        frame.writeFitsData(str(tmp_path / name))
        return tmp_path / name

    good = write('good.fits', slitmap)
    before = good.read_bytes()
    assert mask_uncalibrated_cameras(str(good)) == [] and good.read_bytes() == before
    rows = np.asarray(slitmap['spectrographid']) == 3
    quality.flag_fibers(slitmap, 'CALIBMISSING', rows, 'z')
    quality.flag_fibers(slitmap, 'CALIBMISSING', ~rows, 'b')
    bad = write('bad.fits', slitmap)
    assert mask_uncalibrated_cameras(str(bad)) == ['z3']
    with fits.open(bad) as hdul:
        assert ((hdul['MASK'].data != 0).all(axis=1) == rows).all() and ((hdul['MASK'].data != 0).any(axis=1) == rows).all()
        assert (np.isnan(hdul['FLUX'].data).all(axis=1) == rows).all() and (hdul['FLUX'].data[~rows] == 1).all()


def test_calibrations_missing_for_all_cameras(tmp_path):
    """ a wrong setup stops the exposure, one camera without a file does not """
    kinds = ('bias', 'pixflat', 'pixmask', 'centroids', 'sigmas', 'wave', 'lsf', 'fiberflat_twilight')
    calibs = {kind: {c: str(tmp_path / f'{kind}-{c}.fits') for c in ('b1', 'b2')} for kind in kinds}
    with pytest.raises(ReductionStopped, match='any camera: bias, pixflat, pixmask, centroids'):
        main._check_calibrations(calibs)
    main._check_calibrations({}, skip_2d=True, skip_1d=True, skip_wavecal=True)
    for kind in kinds:
        (tmp_path / f'{kind}-b2.fits').touch()
    main._check_calibrations(calibs)
    (tmp_path / 'wave-b2.fits').unlink()
    main._check_calibrations(calibs, skip_wavecal=True)
    with pytest.raises(ReductionStopped, match='any camera: wave$'):
        main._check_calibrations(calibs, skip_2d=True)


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


@pytest.mark.parametrize('lost', [0, 1, 2])
def test_standard_star_without_data(tmp_path, monkeypatch, lost):
    """ a star on a masked camera is left out in all channels, and the others keep their own spectra """
    monkeypatch.setattr(fluxcal, 'gaia_ids_without_xp_continuous', lambda ids: [])
    files = [_h_file(tmp_path / f'lvm-hobject-{c}-00000001.fits', GOOD, GOOD, channel=c) for c in 'brz']
    fibers = RSS.from_file(files[0])._header['STD*FIB'].values()
    stars = [(i + 1, fiber, 100 + i, 1.0, 1.0, 10.0 * i) for i, fiber in enumerate(list(fibers)[:3])]
    monkeypatch.setattr(fluxcal, 'retrieve_header_stars', lambda rss: list(stars))
    for ic, file in enumerate(files):
        with fits.open(file, mode='update') as hdul:
            rows = [int(np.flatnonzero(hdul['SLITMAP'].data['orig_ifulabel'] == s[1])[0]) for s in stars]
            for i, row in enumerate(rows):
                hdul[0].data[row] = 1000.0 * (i + 1) if (i, ic) != (1, lost) else np.nan
    monkeypatch.setattr(RSS, 'eval_master_sky', lambda self: RSS(data=np.zeros_like(self._data)))
    _, nns, gaia_ids, names, spectra, _, normalized, errors, lsf, original, zenith, left = fluxCalMethod.prepare_spec(files)
    assert (nns, gaia_ids, zenith) == ([1, 3], [100, 102], [0.0, 20.0])
    assert names == [stars[0][1], stars[2][1]] and left == [stars[0], stars[2]]
    for kind in (spectra, normalized, errors, lsf, original):
        assert [len(channel) for channel in kind] == [2, 2, 2]
    for channel in original:
        assert np.median(channel[1]) / np.median(channel[0]) == pytest.approx(3.0, rel=1e-3)


@pytest.mark.parametrize('stars, masked, method', [
    (8, False, 'MOD'), (7, False, 'SCI'), (7, True, 'MOD'), (6, True, 'MOD'), (5, True, 'SCI')])
def test_fewest_standards_with_a_masked_camera(tmp_path, monkeypatch, stars, masked, method):
    """ the stars lost with a camera of one channel are lost in all of them: MOD is kept with fewer """
    class NoTellurics:
        def match_to_data(self, wave, *args, **kwargs):
            return np.ones_like(wave)
    monkeypatch.setattr(fluxcal, 'TelluricCalculator', NoTellurics)
    files = [_h_file(tmp_path / f'lvm-hobject-{c}-00000001.fits', GOOD, GOOD, channel=c) for c in 'br']
    with fits.open(files[1], mode='update') as hdul:
        quality.record(hdul[0].header, 'CALIBMISSING', masked, 'r')
    minimum = fluxCalMethod._min_standards(files)
    assert minimum == (6 if masked else 8)
    with fits.open(files[0], mode='update') as hdul:
        hdul[0].header['MODMIN'] = minimum
        for i in range(1, stars + 1):
            hdul['FLUXCAL_MOD'].data[f'STD{i}SEN'] = GOOD
    fframe = apply_fluxcal(in_rss=files[0], out_fframe=str(tmp_path / 'f.fits'), method='MOD')
    assert fframe._header['FLUXCAL'] == method
    assert _names(fframe._header, 'b') >= ({'FLUXCALFALLBACK'} if method == 'SCI' else set())


def test_calibration_problems():
    errors = {'b': [], 'r': ['bias', 'twilight'], 'z': []}
    header = fits.Header()
    quality.start(header)
    # no list: not checked
    quality.record_calibration_problems(header, None, 'r')
    assert 'DRPCHKR' not in header
    for channel in 'br':
        quality.record_calibration_problems(header, errors, channel)
        assert _names(header, channel, checks=True) == {'CALIBPROBLEM'}
    assert _names(header, 'b') == set() and 'B CALIB PROBLEM' not in header
    assert _names(header, 'r') == {'CALIBPROBLEM'} and header['R CALIB PROBLEM'] == 'bias, twilight'
    assert _names(header) == {'CHANNELR'}


@pytest.mark.parametrize('level, flags, grade', [
    (0., set(), 'GOOD'), (-20., set(), 'GOOD'), (40., set(), 'GOOD'), (41., {'SENSLOW'}, 'PROBLEMATIC'),
    (109., {'SENSLOW'}, 'PROBLEMATIC'), (111., {'SENSLOW', 'SENSPOOR'}, 'REJECT'), (-42., {'SENSHIGH'}, 'REJECT')])
def test_little_light(level, flags, grade):
    """ clouds in all channels alike: the sensitivity decides """
    waves = [np.arange(3600, 5800.1, 0.5), np.arange(5775, 7570.1, 0.5), np.arange(7520, 9800.1, 0.5)]
    frames = [_frame(c, w, (), 'MOD') for c, w in zip('brz', waves)]
    for frame, c in zip(frames, 'brz'):
        quality.record(frame._header, 'FLUXCALNONE', False, c)
        frame._header[f'FRMODL{c.upper()}'] = level
    header = RSS.from_channels(*frames)._header
    for c in 'brz':
        assert _names(header, c) == flags and header[f'DRPGRD{c.upper()}'] == grade
        assert header[f'SENSFAC{c.upper()}'] == round(np.exp(level / 100), 3)
        assert {'SENSLOW', 'SENSPOOR', 'SENSHIGH'} <= _names(header, c, checks=True)
    assert header['DRPGRADE'] == grade


def _checked(flags=(), checks=('FLUXCALNONE', 'SENSLOW', 'FLUXCALNOREF')):
    return tuple(sum(int(ChannelQuality[n]) for n in names) for names in (flags, set(flags) | set(checks)))


@pytest.mark.parametrize('exposure, b, overall, grades, why', [
    ((), (), 'GOOD', 'GOOD GOOD', []),
    ((), ('FLATMODEL',), 'GOOD', 'GOOD GOOD', []),
    (('CHANNELB',), ('PWVDEFAULT',), 'ACCEPTABLE', 'ACCEPTABLE GOOD', ['PWVDEFAULT']),
    (('CHANNELB', 'LIGHTLOST'), ('SENSLOW',), 'PROBLEMATIC', 'PROBLEMATIC ACCEPTABLE', ['SENSLOW']),
    (('CHANNELB',), ('FLUXCALNONE', 'SENSLOW'), 'REJECT', 'REJECT GOOD', ['FLUXCALNONE']),
    # of the exposure: for all channels, but not a comparison of channels
    (('RAWBAD',), (), 'REJECT', 'REJECT REJECT', ['RAWBAD']),
    (('SENSBR', 'FLUXCALMIXED'), (), 'ACCEPTABLE', 'GOOD GOOD', ['FLUXCALMIXED', 'SENSBR'])])
def test_grade(exposure, b, overall, grades, why):
    flags = sum(int(ExposureQuality[name]) for name in exposure)
    result = quality.grade(flags, {'b': _checked(b), 'r': _checked()})
    assert result == (overall, dict(zip('br', grades.split())), why)


@pytest.mark.parametrize('flags, checks, expected', [
    ((), (), 'ACCEPTABLE'),                                          # made without a reference
    (('FLUXCALNOREF',), ('FLUXCALNONE',), 'ACCEPTABLE'),             # no reference curve for the night
    ((), ('FLUXCALNONE', 'FLUXCALNOREF'), 'PROBLEMATIC')])           # a reference, but no valid level
def test_grade_without_level(flags, checks, expected):
    result = quality.grade(0, {'b': _checked(flags, checks)})
    assert result[0] == expected and 'NOTCHECKED' in result[2]


def test_every_flag_has_a_grade():
    """ a new flag must be given a grade, or be listed here as information """
    assert set(quality.EXPOSURE_GRADES) == set(ExposureQuality.__members__) - {'CHANNELB', 'CHANNELR', 'CHANNELZ'}
    assert set(quality.CHANNEL_GRADES) == set(ChannelQuality.__members__) - {'FLATMODEL'}
    assert {*quality.EXPOSURE_GRADES.values(), *quality.CHANNEL_GRADES.values()} == set(quality.GRADES[1:])


def test_record_grade():
    header = fits.Header()
    for channel in 'brz':
        for name in ('FLUXCALNONE', 'SENSLOW', 'SKYFAIL'):
            quality.record(header, name, False, channel)
    quality.record_grade(header)
    assert [header[k] for k in ('DRPGRADE', 'DRPGRDB', 'DRPGRDR', 'DRPGRDZ', 'DRPGRWHY')] == ['GOOD'] * 4 + ['none']
    # a later step replaces it
    quality.record(header, 'SKYFAIL', True, 'z')
    quality.record_grade(header)
    assert [header[k] for k in ('DRPGRADE', 'DRPGRDB', 'DRPGRDZ', 'DRPGRWHY')] == ['REJECT', 'GOOD', 'REJECT', 'SKYFAIL']
    # many reasons still fit
    for name in quality.CHANNEL_GRADES:
        quality.record(header, name, quality.CHANNEL_GRADES[name] == 'PROBLEMATIC', 'r')
    quality.record(header, 'SKYFAIL', False, 'z')
    quality.record_grade(header)
    assert set(header['DRPGRWHY'].split(',')) >= {'SENSLOW', 'CALIBPROBLEM'} and header['DRPGRADE'] == 'PROBLEMATIC'
    assert fits.Header.fromstring(header.tostring())['DRPGRWHY'] == header['DRPGRWHY']


@pytest.mark.parametrize('imagetyp, exptime, expected', [
    ('object', 900., set()), ('object', 0., {'NOEXPTIME'}), ('object', None, {'NOEXPTIME'}), ('bias', 0., None)])
def test_no_exposure_time(imagetyp, exptime, expected):
    header = fits.Header({'IMAGETYP': imagetyp})
    if exptime is not None:
        header['EXPTIME'] = exptime
    quality.record_exposure_time(header)
    if expected is None:
        assert 'DRPQUAL' not in header
        return
    assert _names(header) == expected and _names(header, checks=True) == {'NOEXPTIME'}
    assert quality.grade(header['DRPQUAL'], {'b': _checked()})[0] == ('REJECT' if expected else 'GOOD')


def test_documentation_lists_each_flag_under_its_grade():
    source = Path(__file__).parents[2] / 'docs' / 'sphinx' / 'source' / 'DataQuality.rst'
    text = source.read_text()
    listed = {}
    for grade in quality.GRADES[1:]:
        section = re.search(rf'\n{grade}\n~+\n(.*?)(?=\n[A-Z]+\n~~~|\n\.\. _)', text, re.S)[1]
        listed.update({name: grade for name in re.findall(r'\* - ``([A-Z]+)``', section)})
    assert listed == {**quality.EXPOSURE_GRADES, **quality.CHANNEL_GRADES}
    # and the values of all flags
    for kind in (ExposureQuality, ChannelQuality, FiberQuality):
        for flag in kind:
            assert f'* - ``{flag.name}``\n     - {flag.value}\n' in text
