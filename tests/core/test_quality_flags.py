# encoding: utf-8
#
# Tests for the quality flags the pipeline writes in DRPQUAL

import numpy as np
import pytest
from astropy.io import fits

from lvmdrp.core import astrometry, fluxcal
from lvmdrp.core.rss import RSS
from lvmdrp.functions import imageMethod
from lvmdrp.functions.fluxCalMethod import apply_fluxcal
from lvmdrp.main import read_fibermap
from lvmdrp.utils.bitmask import QualityFlag, add_quality_flags

from test_fluxcal_fallback import BAD, GOOD, _h_file


def _names(header):
    return set(filter(None, QualityFlag(header.get('DRPQUAL', 0)).get_name().split(',')))


def test_flag_values_do_not_change():
    """ the values are in the headers and the documentation """
    assert {f.name: f.value for f in QualityFlag if f.value >= 2**22} == {
        'SATURATED': 4194304, 'FLUXCALNONE': 8388608, 'FLUXCALFALLBACK': 16777216,
        'FLUXCALMIXED': 33554432, 'SKYPOSITION': 67108864}


def test_add_quality_flags_keeps_the_others():
    header = fits.Header()
    add_quality_flags(header)
    assert header['DRPQUAL'] == 0
    add_quality_flags(header, 'SATURATED')
    add_quality_flags(header, 'SKYPOSITION', QualityFlag.FLUXCALNONE.value, 0)
    add_quality_flags(header, 'SKYPOSITION')
    assert _names(header) == {'SATURATED', 'SKYPOSITION', 'FLUXCALNONE'}


def test_names_of_several_flags():
    assert QualityFlag(0).get_name() == ''
    assert QualityFlag.SATURATED.get_name() == 'SATURATED'
    assert (QualityFlag.SKYPOSITION | QualityFlag.SATURATED).get_name() == 'SATURATED,SKYPOSITION'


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
    assert _names(header) == flags


def _frame(ccd, wave, quality, method=None):
    slitmap = read_fibermap(as_table=True)
    shape = (len(slitmap), wave.size)
    header = fits.Header({'EXPOSURE': 1, 'CCD': ccd})
    if quality is not None:
        header['DRPQUAL'] = quality
    if method is not None:
        header['FLUXCAL'] = method
    return RSS(data=np.ones(shape), error=np.ones(shape), mask=np.zeros(shape, dtype=bool), wave=wave,
               lsf=np.full(shape, 2.0), header=header, slitmap=slitmap)


@pytest.mark.parametrize('methods, qualities, flags', [
    (('MOD', 'MOD', 'MOD'), (0, 0, 0), set()),
    (('MOD', 'MOD', 'MOD'), (None, None, None), set()),
    (('MOD', 'SCI', 'MOD'), (0, 'FLUXCALFALLBACK', 0), {'FLUXCALFALLBACK', 'FLUXCALMIXED'}),
    (('NONE', 'MOD', 'MOD'), ('FLUXCALNONE', 'SATURATED', 0), {'FLUXCALNONE', 'SATURATED', 'FLUXCALMIXED'}),
])
def test_from_channels_keeps_all_flags(methods, qualities, flags):
    waves = [np.arange(3600, 5800.1, 0.5), np.arange(5775, 7570.1, 0.5), np.arange(7520, 9800.1, 0.5)]
    qualities = [QualityFlag[q].value if isinstance(q, str) else q for q in qualities]
    joined = RSS.from_channels(*(_frame(c, w, q, m) for c, w, q, m in zip('brz', waves, qualities, methods)))
    assert _names(joined._header) == flags


def test_from_spectrographs_keeps_all_flags():
    wave = np.arange(3600, 3700.1, 0.5)
    one, two = QualityFlag.SATURATED.value, QualityFlag.SKYPOSITION.value
    joined = RSS.from_spectrographs(*(_frame(f'b{i}', wave, q) for i, q in ((1, one), (2, two), (3, 0))))
    assert _names(joined._header) == {'SATURATED', 'SKYPOSITION'}


class _Image:
    def __init__(self):
        self._header = fits.Header({'TESKYERA': 10.0, 'TESKYEDE': -20.0, 'POSKYWRA': 30.0, 'POSKYWDE': -40.0,
                                    'POSCIRA': 50.0, 'POSCIDE': -60.0, 'DRPQUAL': 0})

    def getSlitmap(self):
        return True

    def getHeader(self):
        return self._header

    def setHdrValue(self, key, value, comment=''):
        self._header[key] = (value, comment)

    def add_header_comment(self, text):
        self._header['COMMENT'] = text


@pytest.mark.parametrize('telescope, source, flags', [
    ('SkyE', 'TES position', {'SKYPOSITION'}), ('SkyW', 'CMD position', {'SKYPOSITION'}),
    ('Sci', 'CMD position', set())])
@pytest.mark.filterwarnings('ignore')
def test_sky_position_not_from_the_guider(telescope, source, flags):
    image = _Image()
    astrometry.set_telescope_astrometry(telescope, None, image)
    assert image._header[f'{telescope.upper()}ASRC'] == source
    assert _names(image._header) == flags


def test_sky_position_from_the_guider(monkeypatch):
    monkeypatch.setattr(astrometry, 'telescope_center', lambda *a: (1.0, 2.0, 3.0, 'GDR coadd'))
    monkeypatch.setattr(astrometry, 'GUIDER_IMG_KEYWORDS', [])
    image = _Image()
    astrometry.set_telescope_astrometry('SkyE', fits.Header(), image)
    assert _names(image._header) == set()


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
        assert _names(hdul[0].header) == ({'SATURATED'} if flagged else set())
        assert np.isfinite(hdul[0].data[100:100 + nrows, 10:2000]).all()
