# encoding: utf-8
#
# test_provenance_inputs.py
#
# Tests of the record of the master calibrations and of the run in the headers of the products

import os

import numpy as np
import pytest
from astropy.io import fits
from click.testing import CliRunner

from lvmdrp.core import constants, provenance
from lvmdrp.core.constants import add_provenance
from lvmdrp.core.header import Header, add_frames_versions, combineHdr, individual_frames_table
from lvmdrp.core.image import Image, loadImage
from lvmdrp.core.rss import RSS
from lvmdrp.core.tracemask import TraceMask


@pytest.fixture
def code(monkeypatch):
    """The commits in use, which a test can change"""
    versions = {'lvmdrp': 'aaaaaaaaaaaa', 'lvmcore': 'cccccccccccc'}
    monkeypatch.setattr(constants, 'get_lvmdrp_version', lambda: versions['lvmdrp'])
    monkeypatch.setattr(constants, 'get_lvmcore_version', lambda: versions['lvmcore'])
    monkeypatch.delenv(provenance.COMMAND_VARIABLE, raising=False)
    return versions


def _master(folder, name, value=1.0, **cards):
    os.makedirs(folder, exist_ok=True)
    path = str(folder / name)
    header = fits.Header(cards)
    fits.PrimaryHDU(np.full((4, 5), value, dtype='float32'), header=header).writeto(path, overwrite=True)
    return path


def _image(path, value=1.0, header=None):
    Image(data=np.full((4, 5), value, dtype='float32'), header=header or fits.Header({'CCD': 'b1'})).writeFitsData(str(path))
    return str(path)


def test_input_names_file_and_its_code(tmp_path, code):
    path = _image(tmp_path / '60511' / 'lvm-mbias-b1.fits')
    code.update(lvmdrp='bbbbbbbbbbbb')
    header = provenance.record_input(fits.Header(), 'BIAS', 'b1', path)
    row, = provenance.read_inputs(header)
    assert (row['kind'], row['camera'], row['file']) == ('bias', 'b1', '60511/lvm-mbias-b1.fits')
    # the code of the master, not the code in use
    assert (row['lvmdrp'], row['lvmcore']) == ('aaaaaaaaaaaa', 'cccccccccccc')
    written = fits.getheader(path)
    assert row['made'] == written['DRPDATE']
    assert row['datasum'] == written['DATASUM']


def test_input_calib_folder_is_not_the_epoch(tmp_path, code):
    path = _image(tmp_path / '61277' / 'calib' / 'lvm-mwave-r2.fits')
    row, = provenance.read_inputs(provenance.record_input(fits.Header(), 'WAVE', 'r2', path))
    assert row['file'] == '61277/lvm-mwave-r2.fits'


def test_input_replaced_file_has_another_checksum(tmp_path, code):
    values = []
    for value in (1.0, 2.0):
        path = _master(tmp_path / '60511', 'lvm-mbias-b1.fits', value, COMMIT='3db685ab')
        os.utime(path, (1e9 + value, 1e9 + value))
        values.append(provenance.read_inputs(provenance.record_input(fits.Header(), 'BIAS', 'b1', path))[0])
    assert values[0]['datasum'] != values[1]['datasum']
    # an old master: its commit is in COMMIT, its date is that of the file
    assert values[0]['lvmdrp'] == '3db685ab' and values[0]['lvmcore'] == 'unknown'
    assert values[0]['made'] == '2001-09-09T01:46:41'


def test_checksum_of_an_old_master_is_that_written_now(tmp_path, code):
    data = np.arange(20, dtype='float32').reshape(4, 5)
    old = str(tmp_path / 'old.fits')
    fits.PrimaryHDU(data).writeto(old)
    new = str(tmp_path / 'new.fits')
    Image(data=data, header=fits.Header()).writeFitsData(new)
    old_row, = provenance.read_inputs(provenance.record_input(fits.Header(), 'BIAS', 'b1', old))
    assert old_row['datasum'] == fits.getheader(new)['DATASUM']


def test_checksum_inherited_from_a_raw_frame_is_not_used(tmp_path, code):
    # masters written before DRPDATE existed have the DATASUM of a raw frame
    rows = []
    for name, value in (('lvm-mcentroids-b1.fits', 1.0), ('lvm-msigmas-b1.fits', 2.0)):
        path = _master(tmp_path / '60511', name, value, DATASUM='12345')
        rows.append(provenance.read_inputs(provenance.record_input(fits.Header(), 'CENT', 'b1', path))[0])
    assert '12345' not in (rows[0]['datasum'], rows[1]['datasum'])
    assert rows[0]['datasum'] != rows[1]['datasum']


@pytest.mark.parametrize('path', [None, 'None', '/no/such/file.fits'])
def test_input_not_used(path):
    assert len(provenance.read_inputs(provenance.record_input(fits.Header(), 'DARK', 'b1', path))) == 0


def test_input_unknown_kind():
    with pytest.raises(ValueError):
        provenance.record_input(fits.Header(), 'NOPE', 'b1', None)


def test_inputs_survive_joining_and_writing(tmp_path, code):
    headers = []
    for camera in ('b1', 'b2', 'b3'):
        path = _image(tmp_path / '60511' / f'lvm-mbias-{camera}.fits')
        headers.append(Header(provenance.record_input(fits.Header({'CCD': camera}), 'BIAS', camera, path)))
    joined = combineHdr(headers)
    out = _image(tmp_path / 'joined.fits', header=joined._header)
    table = provenance.read_inputs(fits.getheader(out))
    assert list(table['camera']) == ['b1', 'b2', 'b3']
    assert list(table['file']) == [f'60511/lvm-mbias-b{i}.fits' for i in (1, 2, 3)]


def _write_image(path, header):
    Image(data=np.ones((4, 5), dtype='float32'), header=header).writeFitsData(path)


def _write_trace(path, header):
    TraceMask(data=np.ones((4, 5), dtype='float32'), header=header).writeFitsData(path)


def _write_rss(path, header):
    RSS(data=np.ones((4, 5), dtype='float32'), header=header).writeFitsData(path)


@pytest.mark.parametrize('write', [_write_image, _write_trace, _write_rss])
def test_writers_record_their_own_code(tmp_path, code, write):
    first, second = str(tmp_path / 'first.fits'), str(tmp_path / 'second.fits')
    write(first, fits.Header({'CCD': 'b1'}))
    header = fits.getheader(first)
    assert (header['LVMDRP'], header['LVMCORE']) == ('aaaaaaaaaaaa', 'cccccccccccc')
    assert 'HISTORY' not in header
    # another version of the code writes a product from the first one
    code.update(lvmdrp='bbbbbbbbbbbb', lvmcore='dddddddddddd')
    write(second, header)
    header = fits.getheader(second)
    assert (header['LVMDRP'], header['LVMCORE']) == ('bbbbbbbbbbbb', 'dddddddddddd')
    assert list(header['HISTORY']) == ['earlier steps with lvmdrp aaaaaaaaaaaa, lvmcore cccccccccccc']
    with fits.open(second) as hdus:
        assert hdus[0].verify_datasum() == 1


def test_commit_of_the_first_step_is_not_an_earlier_version(code):
    header = add_provenance(fits.Header({'COMMIT': 'aaaaaaaa', 'LVMCORE': 'cccccccccccc'}))
    assert 'HISTORY' not in header


def test_inherited_checksum_is_removed(code):
    header = add_provenance(fits.Header({'DATASUM': '1', 'CHECKSUM': 'x'}))
    assert 'DATASUM' not in header and 'CHECKSUM' not in header


def test_run_is_recorded(tmp_path, code, monkeypatch):
    provenance.set_command(['/some/where/drp', 'run', '-e', '22494'])
    header = fits.getheader(_image(tmp_path / 'a.fits'))
    assert header['DRPCMD'] == 'drp run -e 22494'
    assert header['SOFTWARE'].startswith('python 3') and f'numpy {np.__version__}' in header['SOFTWARE']
    assert header['USERCFG']
    # a very long command is cut, and characters that a header cannot hold are replaced
    provenance.set_command(['drp', 'é\n'] + ['1234567'] * 1000)
    header = fits.getheader(_image(tmp_path / 'b.fits'))
    assert header['DRPCMD'].startswith('drp ? ') and header['DRPCMD'].endswith(' ...')
    assert len(header['DRPCMD']) <= provenance.MAX_COMMAND_LENGTH


def test_user_configuration(tmp_path, monkeypatch):
    import lvmdrp
    path = tmp_path / 'lvmdrp.yaml'
    path.write_text('drpver: mine\n')
    monkeypatch.setattr(lvmdrp.config, '_CONFIG_FILE', str(path), raising=False)
    provenance.user_configuration.cache_clear()
    try:
        assert provenance.user_configuration().startswith(f'{path}, md5 ')
        monkeypatch.setattr(lvmdrp.config, '_CONFIG_FILE', None, raising=False)
        provenance.user_configuration.cache_clear()
        assert provenance.user_configuration() == 'none'
    finally:
        provenance.user_configuration.cache_clear()


def test_frames_table_has_the_code_of_each_frame(tmp_path):
    headers = [fits.Header({'EXPOSURE': 1, 'LVMDRP': 'aaaaaaaaaaaa', 'LVMCORE': 'cccccccccccc'}), fits.Header({'EXPOSURE': 2})]
    frames = individual_frames_table(headers)
    assert list(frames['LVMDRP']) == ['aaaaaaaaaaaa', 'unknown']
    del frames['LVMDRP'], frames['LVMCORE']
    path = _master(tmp_path, 'x.fits', EXPOSURE=2, LVMDRP='bbbbbbbbbbbb', LVMCORE='cccccccccccc')
    add_frames_versions(frames, [path])
    assert list(frames['LVMDRP']) == ['unknown', 'bbbbbbbbbbbb']


def test_provenance_command(tmp_path, code):
    from lvmdrp.cli.drp import provenance_cli
    for epoch in ('60511', '60524'):
        _image(tmp_path / epoch / 'lvm-mbias-b1.fits')
    code.update(lvmdrp='bbbbbbbbbbbb')
    path = _image(tmp_path / '60524' / 'lvm-mbias-b2.fits',
                  header=provenance.record_input(fits.Header(), 'MASK', 'b2', str(tmp_path / '60511' / 'lvm-mbias-b1.fits')))
    # the list of problems of an epoch is not a master
    _image(tmp_path / '60524' / 'lvm-mproblems-all.fits')
    output = str(tmp_path / 'files.csv')
    result = CliRunner().invoke(provenance_cli, [str(tmp_path), '-o', output])
    assert result.exit_code == 0, result.output
    lines = [line.split() for line in result.output.splitlines() if line.startswith('bias')]
    assert [line[1:5] for line in lines] == [['aaaaaaaaaaaa', 'cccccccccccc', '2', '2'], ['bbbbbbbbbbbb', 'cccccccccccc', '1', '1']]
    assert len(open(output).readlines()) == 4
    result = CliRunner().invoke(provenance_cli, [path])
    assert result.exit_code == 0, result.output
    assert 'lvmdrp bbbbbbbbbbbb' in result.output and '60511/lvm-mbias-b1.fits' in result.output


def test_loaded_master_can_be_recorded(tmp_path, code):
    # reading a master does not change its record
    path = _image(tmp_path / '60511' / 'lvm-mbias-b1.fits')
    before = str(provenance.record_input(fits.Header(), 'BIAS', 'b1', path)['INBIASB1'])
    loadImage(path)
    assert provenance.record_input(fits.Header(), 'BIAS', 'b1', path)['INBIASB1'] == before
