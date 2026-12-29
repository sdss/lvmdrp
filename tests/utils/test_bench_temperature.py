""" the temperatures of the science telescope bench in the headers: a recorded value is never replaced """
import gzip

import numpy as np
import pytest
from astropy.io import fits
from astropy.time import Time

from lvmdrp.utils import bench_temperature as bt

START = '2026-04-28T09:50:00'
T0 = Time(START, scale='utc').unix


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """ a record from 2 h before to 2 h after START, inside rising by 1 C/h from 10, and a guide-camera file """
    (tmp_path / 'temperatures').mkdir()
    times = T0 + np.arange(-7200, 7201, 300)
    with gzip.open(tmp_path / bt.RECORD, 'wt') as f:
        f.write('# a comment\ntime,inside,outside\n')
        f.writelines(f'{t:.0f},{10 + (t - T0) / 3600:.4f},5.0\n' for t in times)
    monkeypatch.setenv('LVMCORE_DIR', str(tmp_path))
    guider = tmp_path / 'coadd.fits'
    monkeypatch.setattr(bt.path, 'full', lambda *args, **kwargs: str(guider))
    bt.read_record.cache_clear()
    bt.read_guider.cache_clear()
    yield guider
    bt.read_record.cache_clear()
    bt.read_guider.cache_clear()


def _header(**cards):
    return fits.Header({'EXPOSURE': 1, 'OBSTIME': START, 'EXPTIME': 900.0, **cards})


def _guider(filename, **cards):
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(header=fits.Header(cards))]).writeto(filename)


def test_record_at_the_middle_of_the_exposure(setup):
    header = bt.add_bench_temperatures(_header(), 61158)
    assert header['BENTEMPI'] == pytest.approx(10.125, abs=0.01)
    assert header['BENTEMPO'] == 5.0
    assert (header['BENSRCI'], header['BENSRCO']) == ('record', 'record')
    assert (header['BENRATEI'], header['BENRATEO']) == (1.0, 0.0)


def test_guide_camera_before_the_record(setup):
    _guider(setup, BENTEMPI=7.3, BENTEMPO=-999.0)
    header = bt.add_bench_temperatures(_header(), 61158)
    assert (header['BENTEMPI'], header['BENSRCI']) == (7.3, 'guider')
    # each sensor on its own: the guide camera has no value for this one
    assert (header['BENTEMPO'], header['BENSRCO']) == (5.0, 'record')


def test_value_in_the_frame_is_not_touched(setup):
    _guider(setup, BENTEMPI=7.3, BENTEMPO=7.4)
    header = _header(BENTEMPI=1.234567, BENTEMPO=0.0)
    header.comments['BENTEMPI'] = 'as recorded'
    bt.add_bench_temperatures(header, 61158)
    assert (header['BENTEMPI'], header.comments['BENTEMPI'], header['BENSRCI']) == (1.234567, 'as recorded', 'frame')
    assert (header['BENTEMPO'], header['BENSRCO']) == (0.0, 'frame')


def test_no_value(setup, monkeypatch, tmp_path):
    # outside the record: nothing is made up
    header = bt.add_bench_temperatures(_header(OBSTIME='2026-04-28T15:00:00'), 61158)
    assert (header['BENSRCI'], header['BENSRCO']) == ('none', 'none')
    assert not {'BENTEMPI', 'BENTEMPO', 'BENRATEI', 'BENRATEO'} & set(header)
    # an lvmcore without the file, and a header without a time
    monkeypatch.setenv('LVMCORE_DIR', str(tmp_path / 'other'))
    bt.read_record.cache_clear()
    assert bt.add_bench_temperatures(_header(), 61158)['BENSRCI'] == 'none'
    assert bt.add_bench_temperatures(fits.Header({'EXPOSURE': 1}), 61158)['BENSRCI'] == 'none'


def test_gap_of_the_record():
    record = bt.pd.DataFrame({'time': [0, 300, 10000, 10300], 'inside': [1.0, 2.0, 8.0, 9.0]})
    assert bt.temperature_at(record, 150, 'inside') == 1.5
    assert bt.temperature_at(record, 500, 'inside') == 2.0
    assert bt.temperature_at(record, 5000, 'inside') is None
    assert bt.temperature_at(record, 9800, 'inside') == 8.0
    assert bt.temperature_at(record, 20000, 'inside') is None
