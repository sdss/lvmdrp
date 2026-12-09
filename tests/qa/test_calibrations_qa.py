# encoding: utf-8
"""Tests of the data-quality tables of the calibration build (lvmdrp.qa.calibrations)."""

import os
from glob import glob

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from lvmdrp.qa.calibrations import (check_frames, check_masters, epoch_summary, frame_qa_table,
                                    header_qa_values, master_qa_table, master_path, night_dir,
                                    write_qa_table)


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


def test_header_qa_values_reads_lower_case_prefixes():
    # fit_fiberflat and the wavelength fit write 'b FIBERFLAT ...' and 'b1 WAVE ...', and astropy
    # keeps the case of HIERARCH keywords, also after writing and reading the file
    header = fits.Header()
    header['HIERARCH b FIBERFLAT FACTOR1'] = 0.97
    header['HIERARCH b FIBERFLAT GCOEFF2'] = 0.01
    header['HIERARCH b1 WAVE DISP RMS MIN'] = 0.02
    header['HIERARCH r FIBERFLAT FACTOR1'] = 9.9
    header = fits.Header.fromstring(header.tostring())
    assert header_qa_values(header, 'b1') == {'fiberflat_factor1': 0.97, 'fiberflat_gcoeff2': 0.01,
                                              'wave_disp_rms_min': 0.02}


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


def _master_series(values, kind='bias', column='noise_ll', camera='b1', start=60000):
    """A master table with one value per epoch, epochs 10 days apart"""
    import pandas as pd
    return pd.DataFrame({'epoch': [start + 10 * i for i in range(len(values))], 'kind': kind,
                         'camera': camera, column: values})


def test_check_masters_outlier_but_not_step():
    rng = np.random.default_rng(1)
    values = 0.1 + 0.005 * rng.standard_normal(20)
    values[5] = 0.5                     # one noisy master
    values[12:] += 0.4                  # a lasting change from epoch 12 on
    table = _master_series(values)
    outliers = check_masters(table)
    assert list(outliers.epoch) == [60050]
    row = outliers.iloc[0]
    assert (row.kind, row.camera, row.column) == ('bias', 'b1', 'noise_ll')
    assert row.value == 0.5 and not row.one_sided
    assert row.nsigma > 5


def test_check_masters_small_change_and_epochs():
    values = np.full(10, 0.1)
    values[3] = 0.15                    # above any scatter (none), below the smallest change of 0.1
    values[6] = 0.3
    table = _master_series(values)
    assert list(check_masters(table).epoch) == [60060]
    assert list(check_masters(table, min_change={'noise_ll': 0.01}).epoch) == [60030, 60060]
    assert len(check_masters(table, epochs=[60030])) == 0


def test_check_masters_last_epoch_one_sided():
    values = np.full(8, 0.1)
    values[-1] = 0.6
    outliers = check_masters(_master_series(values))
    assert list(outliers.epoch) == [60070]
    assert outliers.iloc[0].one_sided and np.isnan(outliers.iloc[0].after)


def _frames(n=8):
    import pandas as pd
    table = pd.DataFrame({'expnum': 1000 + np.arange(n), 'night': 60100, 'calib': 'bias', 'camera': 'b1',
                          'amp1_overscan_med': 972.0 + 0.1 * np.arange(n), 'amp1_rdnoise': 2.6,
                          'drpqual': 0, 'qaqual': 'GOOD', 'ldls': 'OFF'})
    return table


def test_check_frames():
    table = _frames()
    table.loc[2, 'amp1_overscan_med'] = 990.0   # 18 ADU off
    table.loc[4, 'amp1_overscan_med'] = 978.0   # within the smallest change of 10 ADU
    table.loc[5, 'drpqual'] = 4
    table.loc[6, 'qaqual'] = 'BAD'
    outliers = check_frames(table)
    assert sorted(zip(outliers.expnum, outliers.column)) == [
        (1002, 'amp1_overscan_med'), (1005, 'drpqual'), (1006, 'qaqual')]
    # too few frames to compare: only the flags
    assert list(check_frames(table.iloc[:3]).column) == []


def test_check_frames_twilight_factors():
    import pandas as pd
    n = 12
    table = pd.DataFrame({'expnum': 2000 + np.arange(n), 'night': 60100, 'calib': 'twilight', 'camera': 'b1',
                          'fiberflat_factor1': 1.05 + 0.001 * np.arange(n), 'drpqual': 0, 'qaqual': 'GOOD'})
    table.loc[3, 'fiberflat_factor1'] = 1.07   # 1.5% off: within the twilights' usual spread
    table.loc[7, 'fiberflat_factor1'] = 1.11   # 5% off
    outliers = check_frames(table)
    assert list(zip(outliers.expnum, outliers.column)) == [(2007, 'fiberflat_factor1')]


def test_epoch_summary():
    values = np.full(8, 0.1)
    values[3] = 0.5
    table = _master_series(values)
    summary = epoch_summary(60030, master_outliers=check_masters(table, epochs=[60030]), n_masters=1,
                            reference_epochs=sorted(table.epoch), label='qatest')
    assert summary.splitlines()[0] == 'Data quality of calibration epoch 60030 (qatest)'
    assert 'masters: 1 checked, against 7 other epochs (60000 to 60070); 1 outliers' in summary
    assert '  bias b1 noise_ll: 0.5 (before 0.1, after 0.1;' in summary
    assert 'frames: not checked' in summary


def test_qa_calib_check_cli(tmp_path):
    from click.testing import CliRunner
    from lvmdrp.cli.drp import cli
    values = np.full(8, 0.1)
    values[3] = 0.5
    path = str(tmp_path / 'masters.fits')
    write_qa_table(_master_series(values), path)
    frames = _frames()
    frames.loc[1, 'drpqual'] = 2
    frames_path = str(tmp_path / 'frames.fits')
    write_qa_table(frames, frames_path)
    out = str(tmp_path / 'summary.txt')
    result = CliRunner().invoke(cli, ['calibrations', 'qa-calib-check', '-e', '60030', '--masters-table', path,
                                      '--frames-table', frames_path, '-o', out])
    assert result.exit_code == 0, result.output
    text = open(out).read()
    assert '1 outliers' in text and 'bias b1 noise_ll: 0.5' in text
    assert 'frames: 8 checked; 1 outliers' in text
    assert '  bias b1 1001 (night 60100) drpqual: 2' in text


def test_qa_calib_check_cli_all_epochs(tmp_path):
    from click.testing import CliRunner
    from lvmdrp.cli.drp import cli
    values = np.full(8, 0.1)
    values[3] = 0.5
    values[-1] = 0.7
    path = str(tmp_path / 'masters.fits')
    write_qa_table(_master_series(values), path)
    result = CliRunner().invoke(cli, ['calibrations', 'qa-calib-check', '--masters-table', path, '--no-plots'])
    assert result.exit_code == 0, result.output
    assert not list(tmp_path.glob('*.png'))
    text = open(tmp_path / 'lvm-qa_masters-summary.txt').read()
    assert text.splitlines()[0].startswith('Data quality of the masters of 8 calibration epochs')
    assert '8 masters, 2 outliers (1 one-sided,' in text
    assert '60030        1          1          0' in text
    assert '60070        1          0          1' in text
    assert '60030: 1 outliers\n  bias b1 noise_ll: 0.5' in text


def _master_set(nepochs=8):
    """A master table with every kind and camera, a few epochs, one outlier"""
    import pandas as pd
    from lvmdrp.qa.calibrations import MASTER_CHECKS, MASTER_KINDS
    rng = np.random.default_rng(2)
    rows = []
    for kind, cols in MASTER_CHECKS.items():
        cameras = ['b1', 'b2', 'b3', 'r1', 'r2', 'r3', 'z1', 'z2', 'z3'] if MASTER_KINDS[kind] else ['b', 'r', 'z']
        for camera in cameras:
            for i in range(nepochs):
                rows.append({'epoch': 60000 + 10 * i, 'kind': kind, 'camera': camera,
                             **{c: 1.0 + 0.0001 * rng.standard_normal() for c in cols}})
    table = pd.DataFrame(rows)
    table.loc[(table.kind == 'bias') & (table.camera == 'b1') & (table.epoch == 60030), 'noise_ll'] = 5.0
    return table


def test_master_departures_and_check_masters_agree():
    from lvmdrp.qa.calibrations import master_departures, MASTER_CHECKS
    table = _master_set()
    departures = master_departures(table)
    outliers = check_masters(table)
    # one row per epoch, kind, camera and quantity
    assert len(departures) == sum(
        len(table[table.kind == k]) * len(c) for k, c in MASTER_CHECKS.items())
    assert int(departures.outlier.sum()) == len(outliers)
    row = departures[departures.outlier].iloc[0]
    assert (row.epoch, row.kind, row.camera, row.column) == (60030, 'bias', 'b1', 'noise_ll')
    assert row.score > 1 and departures.score.drop(row.name).max() <= 1


def test_plot_master_checks(tmp_path):
    from lvmdrp.qa.calibrations import plot_master_checks
    paths = plot_master_checks(_master_set(), str(tmp_path), label='qatest')
    names = sorted(os.path.basename(p) for p in paths)
    assert names == sorted(['lvm-qa_masters-values.png', 'lvm-qa_masters-map.png'] +
                           [f'lvm-qa_masters-values-{k}.png' for k in
                            ('bias', 'centroids', 'sigmas', 'wave', 'lsf', 'fiberflat_twilight')])
    assert all(os.path.getsize(p) > 10000 for p in paths)


def test_qa_calib_check_cli_figures(tmp_path):
    from click.testing import CliRunner
    from lvmdrp.cli.drp import cli
    path = str(tmp_path / 'masters.fits')
    write_qa_table(_master_set(), path)
    result = CliRunner().invoke(cli, ['calibrations', 'qa-calib-check', '--masters-table', path, '--label', 'qatest'])
    assert result.exit_code == 0, result.output
    assert len(list(tmp_path.glob('lvm-qa_masters-*.png'))) == 8
    assert open(tmp_path / 'lvm-qa_masters-summary.txt').readline().startswith(
        'Data quality of the masters of 8 calibration epochs (qatest)')


def _chosen(**pairs):
    """{calib: frames} as the build steps return them, from {calib: [(expnum, camera), ...]}"""
    import pandas as pd
    return {calib: pd.DataFrame(rows, columns=['expnum', 'camera']) for calib, rows in pairs.items()}


def test_missing_frames(build):
    from lvmdrp.qa.calibrations import missing_frames
    table = frame_qa_table(EPOCH, DRPVER, epochs=EPOCHS, redux_dir=build)
    chosen = _chosen(bias=[(1000, 'b1')], trace=[(1010, 'b1')], wave=[(1020, 'b1'), (1020, 'b2')],
                     twilight=[(1030, 'b1')])
    missing = missing_frames(table, chosen)
    # b2 of the arc has no p file, so no row
    assert missing.to_dict('records') == [{'calib': 'wave', 'expnum': 1020, 'camera': 'b2', 'reason': 'no row'}]
    chosen['wave'] = None
    assert list(missing_frames(table, chosen).reason) == ['frames not listed']


def test_frame_qa_table_unreadable_file(build):
    from lvmdrp.qa.calibrations import missing_frames
    with open(_anc(build, 60101, 'lvm-xarc-b1-00001020.fits'), 'w') as f:
        f.write('not a FITS file')
    table = frame_qa_table(EPOCH, DRPVER, epochs=EPOCHS, redux_dir=build)
    assert table.set_index('expnum').loc[1020, 'unread'] == 'x'
    missing = missing_frames(table, _chosen(wave=[(1020, 'b1')]))
    assert list(missing.reason) == ['unreadable: x']


def test_epoch_qa(build):
    from lvmdrp.qa.calibrations import epoch_qa, epoch_summary_path, frame_qa_path
    chosen = _chosen(bias=[(1000, 'b1')], trace=[(1010, 'b1')], wave=[(1020, 'b1')], twilight=[(1030, 'b1')])
    result = epoch_qa(EPOCH, DRPVER, chosen, epochs=EPOCHS, redux_dir=build)
    assert result['complete']
    assert result['frames_table'] == frame_qa_path(EPOCH, DRPVER, redux_dir=build)
    header = fits.getheader(result['frames_table'], 1)
    assert header['COMPLETE'] is True and header['NCHOSEN'] == 4 and header['NMISSING'] == 0
    assert len(Table.read(result['frames_table'])) == 4
    text = open(epoch_summary_path(EPOCH, DRPVER, redux_dir=build)).read()
    assert 'frame table complete: yes (4 frames chosen by the build, 0 missing)' in text
    assert 'masters: no master table of the version' in text
    # a chosen frame without its files: the table is incomplete, and says so
    chosen['bias'] = _chosen(bias=[(1000, 'b1'), (1001, 'b1')])['bias']
    result = epoch_qa(EPOCH, DRPVER, chosen, epochs=EPOCHS, redux_dir=build)
    assert not result['complete']
    assert fits.getheader(result['frames_table'], 1)['COMPLETE'] is False
    text = open(result['summary']).read()
    assert 'frame table complete: NO (5 frames chosen by the build, 1 missing)' in text
    assert 'missing: bias b1 1001: no row' in text


def test_epoch_qa_epoch_not_in_epochs_file(build):
    from lvmdrp.qa.calibrations import epoch_qa
    # as the build with -m and no epochs file: the epoch is its own night for every type
    result = epoch_qa(60100, DRPVER, _chosen(bias=[(1000, 'b1')]), epochs={}, redux_dir=build)
    assert result['complete']
    assert len(Table.read(result['frames_table'])) == 1


def test_reduce_longterm_sequence_writes_frame_table(build, monkeypatch):
    import lvmdrp.functions.run_calseq as rc
    chosen = _chosen(bias=[(1000, 'b1')], trace=[(1010, 'b1')], wave=[(1020, 'b1')], twilight=[(1030, 'b1')])
    for name, calib in (('create_bias', 'bias'), ('create_traces', 'trace'), ('create_wavelengths', 'wave'),
                        ('create_twilight_fiberflats', 'twilight')):
        monkeypatch.setattr(rc, name, lambda *a, calib=calib, **k: chosen[calib])
    import pathlib
    logpath = pathlib.Path(build) / f'lvm-calibrations-11111-{EPOCH}.log'
    monkeypatch.setattr(rc, 'start_logging', lambda *a, **k: logpath)
    monkeypatch.setattr(rc, 'drpver', DRPVER)
    monkeypatch.setenv('LVM_SPECTRO_REDUX', build)
    # --keep-ancillary: table written, nothing deleted
    result = rc.reduce_longterm_sequence(EPOCH, epochs=EPOCHS, link_pixelmasks=False, keep_ancillary=True)
    assert result['complete'] and os.path.isfile(result['frames_table'])
    # the PROGRESS file of the build (calib_memory) is written too
    assert os.path.isfile(logpath.with_name(logpath.stem + '-progress.txt'))
    assert os.path.isfile(_anc(build, 60100, 'lvm-pbias-b1-00001000.fits'))
    assert 'kept (--keep-ancillary)' in open(result['summary']).read()
    # default: the table is complete, so the ancillary files of the chosen frames go, except fflat and xarc
    result = rc.reduce_longterm_sequence(EPOCH, epochs=EPOCHS, link_pixelmasks=False)
    assert result['complete'] and len(Table.read(result['frames_table'])) == 4
    assert not os.path.isfile(_anc(build, 60100, 'lvm-pbias-b1-00001000.fits'))
    assert os.path.isfile(_anc(build, 60101, 'lvm-xarc-b1-00001020.fits'))
    assert 'ancillary files: 5 deleted' in result['ancillary']
    assert 'ancillary files: 5 deleted' in open(result['summary']).read()
    assert os.path.isfile(result['summary'].replace('-qa.txt', '-deleted.txt'))
    assert rc.reduce_longterm_sequence(EPOCH, epochs=EPOCHS, link_pixelmasks=False, dry_run=True) is None


def test_reduce_longterm_sequence_keeps_ancillary_if_incomplete(build, monkeypatch):
    import pathlib
    import lvmdrp.functions.run_calseq as rc
    # a chosen frame with no files: the frame table is incomplete, so nothing is deleted
    chosen = _chosen(bias=[(1000, 'b1'), (1001, 'b1')], trace=[(1010, 'b1')], wave=[(1020, 'b1')],
                     twilight=[(1030, 'b1')])
    for name, calib in (('create_bias', 'bias'), ('create_traces', 'trace'), ('create_wavelengths', 'wave'),
                        ('create_twilight_fiberflats', 'twilight')):
        monkeypatch.setattr(rc, name, lambda *a, calib=calib, **k: chosen[calib])
    logpath = pathlib.Path(build) / f'lvm-calibrations-11111-{EPOCH}.log'
    monkeypatch.setattr(rc, 'start_logging', lambda *a, **k: logpath)
    monkeypatch.setattr(rc, 'drpver', DRPVER)
    monkeypatch.setenv('LVM_SPECTRO_REDUX', build)
    result = rc.reduce_longterm_sequence(EPOCH, epochs=EPOCHS, link_pixelmasks=False)
    assert not result['complete']
    assert 'not complete' in result['ancillary']
    assert os.path.isfile(_anc(build, 60100, 'lvm-pbias-b1-00001000.fits'))


def test_delete_ancillary_files(build, tmp_path):
    from lvmdrp.qa.calibrations import delete_ancillary_files
    chosen = _chosen(bias=[(1000, 'b1')], trace=[(1010, 'b1')], wave=[(1020, 'b1')], twilight=[(1030, 'b1')])
    listing = str(tmp_path / 'deleted.txt')
    result = delete_ancillary_files(EPOCH, DRPVER, chosen, epochs=EPOCHS, redux_dir=build, list_path=listing)
    assert result['deleted'] == 5 and result['kept'] == 2 and result['bytes'] > 0
    left = sorted(os.path.basename(p) for mjd in (60100, 60101, 60102)
                  for p in glob(os.path.join(night_dir(DRPVER, mjd, build), 'ancillary', '*')))
    # kept: extracted arcs, the channel's fiber flat, and the b2 file of a frame the build did not choose
    assert left == ['lvm-fflat-b-00001030.fits', 'lvm-xarc-b1-00001020.fits', 'lvm-xarc-b2-00001020.fits']
    # files outside the ancillary folders are not touched
    assert os.path.isfile(os.path.join(night_dir(DRPVER, EPOCH, build), 'calib', 'lvm-wave-b1-00001020.fits'))
    assert len(open(listing).read().split()) == 5


def test_refresh_frame_table(build):
    from lvmdrp.qa.calibrations import frame_qa_path, refresh_frame_table
    path = frame_qa_path(EPOCH, DRPVER, redux_dir=build)
    # no saved table: made from the ancillary files and written
    table, note = refresh_frame_table(EPOCH, DRPVER, epochs=EPOCHS, redux_dir=build)
    assert len(table) == 4 and os.path.isfile(path) and note.startswith('frame table: rebuilt')
    # a saved table from the build, with its completeness keywords: rebuilt, keywords kept
    write_qa_table(table.iloc[:3], path, meta={'COMPLETE': True, 'NCHOSEN': 3, 'NMISSING': 0})
    table, note = refresh_frame_table(EPOCH, DRPVER, epochs=EPOCHS, redux_dir=build)
    assert len(table) == 4 and 'replacing the saved one (3 frames)' in note
    header = fits.getheader(path, 1)
    assert header['COMPLETE'] is True and header['NCHOSEN'] == 3 and header['REBUILT'] is True
    # ancillary files deleted in part: the rebuilt table would lack a frame, so the saved one is kept
    os.remove(_anc(build, 60100, 'lvm-pbias-b1-00001000.fits'))
    table, note = refresh_frame_table(EPOCH, DRPVER, epochs=EPOCHS, redux_dir=build)
    assert len(table) == 4 and 'KEPT' in note
    assert len(Table.read(path)) == 4
    # --no-rebuild: the saved table, whatever is on disk
    table, note = refresh_frame_table(EPOCH, DRPVER, epochs=EPOCHS, redux_dir=build, rebuild=False)
    assert len(table) == 4 and note.startswith('frame table: saved')


def test_refresh_frame_table_without_ancillary_files(build, tmp_path):
    import shutil
    from lvmdrp.qa.calibrations import frame_qa_path, refresh_frame_table
    table, _ = refresh_frame_table(EPOCH, DRPVER, epochs=EPOCHS, redux_dir=build)
    for mjd in (60100, 60101, 60102):
        shutil.rmtree(os.path.join(night_dir(DRPVER, mjd, build), 'ancillary'))
    table, note = refresh_frame_table(EPOCH, DRPVER, epochs=EPOCHS, redux_dir=build)
    assert len(table) == 4 and 'no ancillary files to rebuild it' in note
    assert len(Table.read(frame_qa_path(EPOCH, DRPVER, redux_dir=build))) == 4
    # neither files nor table
    table, note = refresh_frame_table(EPOCH, 'other', epochs=EPOCHS, redux_dir=build)
    assert table is None and note.startswith('frame table: none')


def test_qa_calib_check_cli_rebuilds_frame_table(build, tmp_path):
    from click.testing import CliRunner
    from lvmdrp.cli.drp import cli
    from lvmdrp.qa.calibrations import frame_qa_path
    import yaml
    epochs_file = str(tmp_path / 'epochs.yaml')
    with open(epochs_file, 'w') as f:
        yaml.safe_dump({'epochs': EPOCHS}, f)
    masters = str(tmp_path / 'masters.fits')
    write_qa_table(_master_series(np.full(8, 0.1)), masters)
    out = str(tmp_path / 'summary.txt')
    args = ['calibrations', 'qa-calib-check', '-e', str(EPOCH), '-d', DRPVER, '--redux-dir', build,
            '--masters-table', masters, '-o', out]
    result = CliRunner().invoke(cli, args + ['--epochs-file', epochs_file])
    assert result.exit_code == 0, result.output
    text = open(out).read()
    assert 'frame table: rebuilt from the ancillary files, 4 frames' in text
    assert 'frames: 4 checked' in text
    assert os.path.isfile(frame_qa_path(EPOCH, DRPVER, redux_dir=build))
    result = CliRunner().invoke(cli, args + ['--epochs-file', epochs_file, '--no-rebuild'])
    assert result.exit_code == 0, result.output
    assert 'frame table: saved, 4 frames' in open(out).read()


def _progress(build, epoch, *texts, dry_run=False):
    """Appends PROGRESS lines, as the build writes them, to the progress file of an epoch"""
    from lvmdrp.qa.calibrations import epoch_progress_path
    path = epoch_progress_path(epoch, DRPVER, redux_dir=build)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    label = f'long-term {epoch}' + (' (dry run)' if dry_run else '')
    with open(path, 'a') as f:
        for i, text in enumerate(texts):
            f.write(f'2026-12-06 10:{i:02d}:00 PROGRESS {label}: {text}\n')


RUN_START = ('started, 4 steps: bias, trace, wave, twilight', 'step 1/4 bias started',
             'step 1/4 bias done (1 h 02 min, peak memory 1.5 GB)', 'step 2/4 trace started')


def test_epoch_build_status(build):
    from lvmdrp.qa.calibrations import epoch_build_status
    # nothing there
    assert epoch_build_status(60300, DRPVER, redux_dir=build)['outcome'] == 'not started'
    # stopped in a step; a later dry run is ignored
    _progress(build, 60301, *RUN_START, 'step 2/4 trace FAILED after 3 h 10 min',
              'STOPPED in step trace after 4 h 12 min: ValueError: bad trace (done: bias 1 h 02 min)')
    _progress(build, 60301, 'started, 4 steps: bias, trace, wave, twilight', dry_run=True)
    status = epoch_build_status(60301, DRPVER, redux_dir=build)
    assert status['outcome'] == 'failed' and status['step'] == 'trace' and 'ValueError' in status['detail']
    assert status['last'] == '2026-12-06 10:05:00'
    # no end line: running or killed, in the step started last
    _progress(build, 60302, *RUN_START, 'trace: fitting the fibers of camera b1 (1/9)')
    status = epoch_build_status(60302, DRPVER, redux_dir=build)
    assert status['outcome'] == 'no end' and status['step'] == 'trace'
    # an earlier failed run, then a run that finished: the latest counts; no summary -> check
    _progress(build, 60301, *RUN_START, 'step 2/4 trace done (7 h, peak memory 6.6 GB)',
              'finished, all 4 steps done in 19 h 24 min (bias 1 h), peak memory 10.7 GB')
    status = epoch_build_status(60301, DRPVER, redux_dir=build)
    assert status['outcome'] == 'check' and 'no summary' in status['detail']
    # a log without a PROGRESS file
    from lvmdrp.qa.calibrations import night_dir
    os.makedirs(night_dir(DRPVER, 60303, build), exist_ok=True)
    open(os.path.join(night_dir(DRPVER, 60303, build), 'lvm-calibrations-11111-60303.log'), 'w').close()
    assert epoch_build_status(60303, DRPVER, redux_dir=build)['outcome'] == 'unknown'


def test_epoch_build_status_finished(build):
    from lvmdrp.qa.calibrations import epoch_build_status, epoch_qa
    chosen = _chosen(bias=[(1000, 'b1')], trace=[(1010, 'b1')], wave=[(1020, 'b1')], twilight=[(1030, 'b1')])
    assert epoch_qa(EPOCH, DRPVER, chosen, epochs=EPOCHS, redux_dir=build)['complete']
    _progress(build, EPOCH, *RUN_START, 'finished, all 4 steps done in 19 h 24 min, peak memory 10.7 GB')
    status = epoch_build_status(EPOCH, DRPVER, redux_dir=build)
    assert status['outcome'] == 'finished' and status['masters'] == 0
    # the same, with a frame table that is not complete: check
    chosen['bias'] = _chosen(bias=[(1000, 'b1'), (1001, 'b1')])['bias']
    assert not epoch_qa(EPOCH, DRPVER, chosen, epochs=EPOCHS, redux_dir=build)['complete']
    status = epoch_build_status(EPOCH, DRPVER, redux_dir=build)
    assert status['outcome'] == 'check' and 'not complete' in status['detail']


def test_build_status_summary():
    from lvmdrp.qa.calibrations import build_status_summary
    statuses = [{'epoch': e, 'outcome': o, 'step': '', 'detail': '', 'last': '', 'masters': 0, 'ancillary': ''}
                for e, o in ((60301, 'finished'), (60302, 'failed'), (60303, 'no end'), (60304, 'not started'),
                             (60305, 'check'))]
    text, rerun = build_status_summary(statuses, drpver=DRPVER)
    assert rerun == [60302, 60304]
    assert '1 finished, 1 check, 1 failed, 1 no end, 1 not started' in text
    assert 'give --ended' in text and 'to run again (2): 60302,60304' in text
    text, rerun = build_status_summary(statuses, ended=True)
    assert rerun == [60302, 60303, 60304]


def test_build_status_cli(build, tmp_path, monkeypatch):
    from click.testing import CliRunner
    from lvmdrp.cli.drp import cli
    monkeypatch.setenv('LVM_SPECTRO_REDUX', build)
    _progress(build, 60302, *RUN_START, 'STOPPED in step trace after 4 h: OSError: disk full')
    out = str(tmp_path / 'status.txt')
    result = CliRunner().invoke(cli, ['build-status', '-l', '60301,60302', '-d', DRPVER, '-o', out])
    assert result.exit_code == 0, result.output
    assert '-l 60301 -l 60302' in result.output and '--skip-done' in result.output
    assert open(str(tmp_path / 'status-rerun.txt')).read().split() == ['60301', '60302']
    assert 'OSError: disk full' in open(out).read()
