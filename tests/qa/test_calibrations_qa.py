# encoding: utf-8
"""Tests of the data-quality tables of the calibration build (lvmdrp.qa.calibrations)."""

import os

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from lvmdrp.qa.calibrations import (frame_qa_table, header_qa_values, master_qa_table, master_path,
                                    night_dir, write_qa_table)


DRPVER = 'qatest'
EPOCH = 60100
EPOCHS = {EPOCH: {'flavors': {'bias': '60100', 'trace': '60101', 'dome': '60101', 'wave': '60101',
                              'twilight': '60102'}}}


def _write(path, cards, data=None):
    """Write a FITS file with a primary header of the given cards"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    header = fits.Header()
    for key, value in cards.items():
        header[f'HIERARCH {key}' if ' ' in key else key] = value
    fits.PrimaryHDU(data=data, header=header).writeto(path, overwrite=True)


def _anc(redux, mjd, name):
    return os.path.join(night_dir(DRPVER, mjd, redux), 'ancillary', name)


@pytest.fixture
def build(tmp_path):
    """A small calibration build: one bias, trace, arc and twilight frame on b1, plus a stray b2 file"""
    redux = str(tmp_path / 'redux')
    off = {'LDLS': 'OFF', 'QUARTZ': 'OFF', 'NEON': 'OFF', 'HGNE': 'OFF', 'ARGON': 'OFF', 'XENON': 'OFF'}
    _write(_anc(redux, 60100, 'lvm-pbias-b1-00001000.fits'),
           {'IMAGETYP': 'bias', 'QAQUAL': 'GOOD', 'DRPQUAL': 0, **off,
            'B1 AMP1 OVERSCAN_MED': 972.0, 'B1 AMP1 OVERSCAN_STD': 1.1, 'B1 AMP1 RDNOISE': 3.0,
            'B2 AMP1 OVERSCAN_MED': 500.0})
    _write(_anc(redux, 60101, 'lvm-pflat-b1-00001010.fits'),
           {'IMAGETYP': 'flat', 'DRPQUAL': 0, **off, 'LDLS': 'ON', 'B1 AMP1 OVERSCAN_MED': 973.0})
    _write(_anc(redux, 60101, 'lvm-dcounts_guessflat-b1-00001010.fits'), {'B1 FIBER SHIFT': 9.9})
    _write(_anc(redux, 60101, 'lvm-parc-b1-00001020.fits'),
           {'IMAGETYP': 'arc', 'DRPQUAL': 0, **off, 'NEON': 'ON', 'B1 AMP1 OVERSCAN_MED': 974.0})
    _write(_anc(redux, 60101, 'lvm-xarc-b1-00001020.fits'),
           {'B1 FIBER SHIFT': 0.12, 'B1 FIBER WIDTH_AVG': 0.75, 'B1 AMP1 OVERSCAN_MED': 1.0})
    _write(os.path.join(night_dir(DRPVER, EPOCH, redux), 'calib', 'lvm-wave-b1-00001020.fits'),
           {'B1 WAVE DISP RMS MEDIAN': 0.02, 'B1 WAVE FWHM RMS MAX': 0.3})
    _write(_anc(redux, 60102, 'lvm-pflat-b1-00001030.fits'),
           {'IMAGETYP': 'flat', 'DRPQUAL': 1, **off, 'B1 AMP1 OVERSCAN_MED': 975.0})
    _write(_anc(redux, 60102, 'lvm-fflat-b-00001030.fits'),
           {'B FIBERFLAT FACTOR1': 1.05, 'B FIBERFLAT GCOEFF1': 2.6})
    # extracted arc on b2 without a p file: not a frame of the table
    _write(_anc(redux, 60101, 'lvm-xarc-b2-00001020.fits'), {'B2 FIBER SHIFT': 0.5})
    return redux


def test_header_qa_values_keeps_own_camera_and_channel():
    header = fits.Header()
    header['HIERARCH B1 AMP2 GAIN'] = 2.7
    header['HIERARCH B2 AMP2 GAIN'] = 9.9
    header['HIERARCH B FIBERFLAT FACTOR2'] = 0.93
    header['HIERARCH R FIBERFLAT FACTOR2'] = 9.9
    header['HIERARCH B1 SOMETHING ELSE'] = 1
    header['DRPQUAL'] = 4
    values = header_qa_values(header, 'b1')
    assert values == {'amp2_gain': 2.7, 'fiberflat_factor2': 0.93, 'drpqual': 4}


def test_frame_qa_table(build):
    table = frame_qa_table(EPOCH, DRPVER, epochs=EPOCHS, redux_dir=build)
    assert list(table.expnum) == [1000, 1010, 1020, 1030]
    assert list(table.camera) == ['b1'] * 4
    assert list(table.calib) == ['bias', 'trace', 'wave', 'twilight']
    assert list(table.night) == [60100, 60101, 60101, 60102]
    # values of the p file come first
    assert list(table.amp1_overscan_med) == [972.0, 973.0, 974.0, 975.0]
    rows = table.set_index('expnum')
    assert rows.loc[1000, 'amp1_rdnoise'] == 3.0
    assert rows.loc[1020, 'fiber_shift'] == 0.12
    assert rows.loc[1020, 'wave_disp_rms_median'] == 0.02
    assert rows.loc[1030, 'fiberflat_factor1'] == 1.05
    assert rows.loc[1030, 'drpqual'] == 1
    assert rows.loc[1020, 'files'] == 'p,x,wave'
    # a value found only in a file outside the main kinds is still taken
    assert rows.loc[1010, 'fiber_shift'] == 9.9
    assert np.isnan(rows.loc[1000, 'fiber_shift'])


def test_frame_qa_table_round_trip(build, tmp_path):
    table = frame_qa_table(EPOCH, DRPVER, epochs=EPOCHS, redux_dir=build)
    path = str(tmp_path / 'out' / 'frames.fits')
    write_qa_table(table, path)
    back = Table.read(path)
    assert len(back) == 4
    assert list(back['calib']) == ['bias', 'trace', 'wave', 'twilight']
    assert back['amp1_overscan_med'].dtype.kind == 'f'
    assert np.isnan(fits.getdata(path, 1)['fiber_shift'][0])


@pytest.fixture
def calib_set(tmp_path):
    """Masters of one epoch with known numbers"""
    calib_dir = str(tmp_path / 'calib')
    path = master_path(EPOCH, 'bias', 'b1', calib_dir=calib_dir)
    data = np.zeros((8, 8), dtype='float32')
    data[:4, :4], data[:4, 4:], data[4:, :4], data[4:, 4:] = 1.0, 2.0, 3.0, 4.0
    badpix = np.zeros((8, 8), dtype='uint8')
    badpix[0, 0] = 1
    data[0, 0] = 1000.0
    os.makedirs(os.path.dirname(path))
    header = fits.Header({'NFRAMES': 131, 'DRPVER': '1.3.0dev'})
    fits.HDUList([fits.PrimaryHDU(data, header=header), fits.ImageHDU(badpix, name='BADPIX')]).writeto(path)

    cent = np.tile(np.arange(4, dtype='float32')[:, None] * 5.0 + 100.0, (1, 30))
    fits.HDUList([fits.PrimaryHDU(cent), fits.ImageHDU(np.zeros_like(cent, dtype='uint8'), name='BADPIX')]).writeto(
        master_path(EPOCH, 'centroids', 'b1', calib_dir=calib_dir))
    wave = np.tile(4000.0 + 0.5 * np.arange(30, dtype='float64'), (4, 1))
    header = fits.Header()
    header['HIERARCH B1 WAVE DISP RMS MEDIAN'] = 0.03
    fits.PrimaryHDU(wave, header=header).writeto(master_path(EPOCH, 'wave', 'b1', calib_dir=calib_dir))

    flat = np.ones((4, 30))
    flat[1] = 0.9
    flat[2] = 0.2
    slitmap = Table({'telescope': ['Sci', 'Sci', 'Sci', 'SkyE'], 'fibstatus': [0, 0, 0, 1]})
    header = fits.Header()
    header['HIERARCH B FIBERFLAT FACTOR1'] = 1.05
    header['HIERARCH B1 AMP1 OVERSCAN_MED'] = 972.0
    slitmap_hdu = fits.table_to_hdu(slitmap)
    slitmap_hdu.name = 'SLITMAP'
    fits.HDUList([fits.PrimaryHDU(flat, header=header), slitmap_hdu]).writeto(
        master_path(EPOCH, 'fiberflat_twilight', 'b', calib_dir=calib_dir))
    return calib_dir


def test_master_qa_table(calib_set):
    table = master_qa_table([EPOCH], calib_dir=calib_set, cameras=['b1'], ref_column=10)
    rows = table.set_index('kind')
    assert sorted(rows.index) == ['bias', 'centroids', 'fiberflat_twilight', 'wave']

    bias = rows.loc['bias']
    assert (bias.level_ll, bias.level_lr, bias.level_ul, bias.level_ur) == (1.0, 2.0, 3.0, 4.0)
    assert bias.noise_ll == 0.0
    assert bias.bad_pix_frac == 1 / 64
    assert bias.nframes == 131

    cent = rows.loc['centroids']
    assert (cent.cent_first, cent.cent_last, cent.cent_spacing) == (100.0, 115.0, 5.0)
    assert cent.bad_fibers == 0

    wave = rows.loc['wave']
    assert wave.wave_median == 4005.0
    assert wave.disp_median == 0.5
    assert wave.wave_disp_rms_median == 0.03

    flat = rows.loc['fiberflat_twilight']
    assert flat.camera == 'b'
    assert flat.fiberflat_factor1 == 1.05
    assert flat.fibstatus_bad == 1
    assert flat.sci_median == 0.9
    assert flat.sci_low == 1
    # quality values of a single input frame are not carried from the master header
    assert 'amp1_overscan_med' not in table.columns
