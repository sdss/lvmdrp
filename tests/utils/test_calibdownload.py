# encoding: utf-8
#
# test_calibdownload.py
#
# Tests of drp get-calibs: the calibration directory it downloads into (sdss/lvmdrp#272) and the
# comparison with Utah (sdss/lvmdrp#247). No network: sdss_access is replaced by a fake.

import os

import pytest
from click.testing import CliRunner
from sdss_access.path.path import AccessError

from lvmdrp.utils import calibdownload as cd


class FakeAccess:
    """ records what is added and what LVM_MASTER_DIR is when it is; lists `remote` files """
    def __init__(self, remote=(), serve=None, deliver=None):
        self.added, self.files, self.committed = [], [], False
        self.remote_files = list(remote)
        self.serve = dict(serve or {})
        # listed files (paths below sdsswork) that the download writes, with their contents
        self.deliver = dict(deliver or {})

    def remote(self):
        pass

    def add(self, filetype, **kwargs):
        self.added.append((filetype, kwargs, os.environ['LVM_MASTER_DIR']))

    def add_file(self, path, input_type=None):
        self.files.append(path)

    def set_stream(self):
        base = os.path.join(os.environ['SAS_BASE_DIR'], 'sdsswork')
        self.stream = type('S', (), {'source': 'rsync://fake.sdss.org/sas',
                                     'task': [{'location': f, 'destination': os.path.join(base, f)}
                                              for f in self.remote_files]})()

    def commit(self):
        self.committed = True
        for rel, text in self.deliver.items():
            dest = os.path.join(os.environ['SAS_BASE_DIR'], 'sdsswork', rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, 'w') as f:
                f.write(text)
        # 'download' the files added by path that `serve` has
        for path in self.files:
            if path in self.serve:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, 'w') as f:
                    f.write(self.serve[path])


@pytest.fixture
def sas(tmp_path, monkeypatch):
    base = tmp_path / 'sas'
    (base / 'sdsswork' / 'lvm' / 'sandbox').mkdir(parents=True)
    monkeypatch.setenv('SAS_BASE_DIR', str(base))
    monkeypatch.setenv('LVM_MASTER_DIR', str(base / 'sdsswork' / 'lvm' / 'sandbox' / 'calib'))
    # no geocoronal table unless a test names one
    import lvmdrp
    monkeypatch.setitem(lvmdrp.config, 'geocoronal_table', None)
    return base


def test_download_dir_order(sas):
    """ --calib-dir, then calib_dir in lvmdrp.yaml, then $LVM_MASTER_DIR """
    lvm = sas / 'sdsswork' / 'lvm'
    assert cd.download_dir(None, config={}) == str(lvm / 'sandbox' / 'calib')
    assert cd.download_dir(None, config={'calib_dir': 'sandbox/calib_2.0.0dev'}) == str(lvm / 'sandbox' / 'calib_2.0.0dev')
    assert cd.download_dir(str(lvm / 'sandbox' / 'calib_x'), config={'calib_dir': 'sandbox/calib_2.0.0dev'}) == \
        str(lvm / 'sandbox' / 'calib_x')


def test_download_dir_need_not_exist_but_must_be_in_sas(sas, tmp_path):
    new = str(sas / 'sdsswork' / 'lvm' / 'sandbox' / 'new')
    assert cd.download_dir(new, config={}) == new and not os.path.exists(new)
    with pytest.raises(ValueError, match='not inside'):
        cd.download_dir(str(tmp_path / 'elsewhere'), config={})


def test_add_calib_files_sets_the_directory_after_access(sas):
    """ Access() resets LVM_MASTER_DIR; every file is added with the chosen directory set """
    target = str(sas / 'sdsswork' / 'lvm' / 'sandbox' / 'calib_2.0.0dev')
    a = FakeAccess()
    cd.add_calib_files(a, target, kind='bias', mjd='60465', camera='b1')
    assert {d for _, _, d in a.added} == {target}
    kinds = [(k['kind'], k['mjd']) for _, k, _ in a.added]
    assert ('bias', '60465') in kinds and ('pix*', 'pixelmasks') in kinds
    assert sum(m == 'stellar_models' for _, m in kinds) == len(cd.STELLAR_MODELS)


def test_compare_and_remove_epochs(tmp_path):
    calib = tmp_path / 'calib'
    for d in ('60177', '60465', '60511', 'pixelmasks', 'stellar_models'):
        (calib / d).mkdir(parents=True)
    remote = cd.remote_epochs(['lvm/sandbox/calib/60465/lvm-mbias-b1.fits', 'lvm/sandbox/calib/60995/lvm-mbias-b1.fits',
                               'lvm/sandbox/calib/pixelmasks/lvm-mpixmask-b1.fits'])
    assert remote == {'60465', '60995'}
    only_here, only_remote = cd.compare_epochs(str(calib), remote)
    assert only_here == ['60177', '60511'] and only_remote == ['60995']
    removed = cd.remove_epochs(str(calib), only_here)
    assert sorted(os.path.basename(p) for p in removed) == ['60177', '60511']
    assert sorted(os.listdir(calib)) == ['60465', 'pixelmasks', 'stellar_models']
    with pytest.raises(ValueError):
        cd.remove_epochs(str(calib), ['pixelmasks'])


def _run(monkeypatch, fake, args, input=None):
    from lvmdrp.cli import drp
    def make(**kwargs):
        fake.made_with = getattr(fake, 'made_with', []) + [kwargs]
        return fake
    monkeypatch.setattr(drp, 'Access', make)
    return CliRunner().invoke(drp.cli, ['get-calibs', *args], input=input)


def test_cli_check_downloads_nothing(sas, monkeypatch):
    target = sas / 'sdsswork' / 'lvm' / 'sandbox' / 'calib_t'
    (target / '60177').mkdir(parents=True)
    fake = FakeAccess(['lvm/sandbox/calib_t/60465/lvm-mbias-b1.fits'])
    res = _run(monkeypatch, fake, ['--calib-dir', str(target), '--check'])
    assert res.exit_code == 0, res.output
    assert not fake.committed and '1 here but no longer at Utah: 60177' in res.output
    assert (target / '60177').is_dir()


def test_cli_prune_asks_first(sas, monkeypatch):
    target = sas / 'sdsswork' / 'lvm' / 'sandbox' / 'calib_t'
    (target / '60177').mkdir(parents=True)
    fake = FakeAccess(['lvm/sandbox/calib_t/60465/lvm-mbias-b1.fits'])
    res = _run(monkeypatch, fake, ['--calib-dir', str(target), '--prune'], input='n\n')
    assert res.exit_code == 0 and fake.committed and (target / '60177').is_dir()
    res = _run(monkeypatch, FakeAccess(['lvm/sandbox/calib_t/60465/lvm-mbias-b1.fits']),
               ['--calib-dir', str(target), '--prune'], input='y\n')
    assert res.exit_code == 0 and not (target / '60177').exists()


def test_cli_check_refuses_a_partial_selection(sas, monkeypatch):
    res = _run(monkeypatch, FakeAccess(), ['-m', '60465', '--check'])
    assert res.exit_code != 0 and 'compare all epochs' in res.output


def test_cli_runs_when_the_configured_directory_does_not_exist(sas, monkeypatch):
    """ the drp group stops a command when lvmdrp.yaml names a missing directory; not get-calibs """
    import lvmdrp
    monkeypatch.setitem(lvmdrp.config, 'calib_dir', 'sandbox/calib_new')
    fake = FakeAccess()
    res = _run(monkeypatch, fake, ['-m', '60465'])
    assert res.exit_code == 0, res.output
    assert fake.committed and {d for _, _, d in fake.added} == {str(sas / 'sdsswork' / 'lvm' / 'sandbox' / 'calib_new')}


def _sky_version(top, files):
    """ the contents of a sky-model version at `top` (path: text), with its SHA256SUMS as sha256sum writes it """
    import hashlib
    sums = ''.join(f'{hashlib.sha256(t.encode()).hexdigest()}  ./{rel}\n' for rel, t in files.items())
    serve = {os.path.join(top, rel): t for rel, t in files.items()}
    serve[os.path.join(top, cd.SKY_CHECKSUMS)] = sums
    return serve


def test_sky_model_version_from_config():
    steps = {'reduction_steps': {'science_reduction': {'sky_model_version': 'drp1.3.2-v3'}}}
    assert cd.sky_model_version(steps) == 'drp1.3.2-v3'
    assert cd.sky_model_version({'reduction_steps': {'science_reduction': {'sky_model_version': None}}}) is None
    # the version in the package's lvmdrp.yaml is found
    import lvmdrp
    import yaml
    with open(os.path.join(os.path.dirname(lvmdrp.__file__), 'etc', 'lvmdrp.yaml')) as f:
        package = yaml.safe_load(f)
    assert cd.sky_model_version() == package['reduction_steps']['science_reduction']['sky_model_version']
    assert cd.sky_model_version({}) is None


def test_cli_downloads_and_checks_the_sky_model(sas, monkeypatch):
    import lvmdrp
    target = sas / 'sdsswork' / 'lvm' / 'sandbox' / 'calib_t'
    monkeypatch.setitem(lvmdrp.config['reduction_steps'], 'science_reduction', {'sky_model_version': 'v9'})
    top = str(target / 'sky_models' / 'v9')
    fake = FakeAccess(serve=_sky_version(top, {'model.pt': 'w', 'data/lsf/coverage.csv': 'lsf'}))
    res = _run(monkeypatch, fake, ['--calib-dir', str(target), '-m', '60465'])
    assert res.exit_code == 0, res.output
    # the checksum list first, then exactly the files it lists
    assert fake.files == [os.path.join(top, cd.SKY_CHECKSUMS), os.path.join(top, 'data', 'lsf', 'coverage.csv'),
                          os.path.join(top, 'model.pt')]
    assert (target / 'sky_models' / 'v9' / 'model.pt').read_text() == 'w'
    assert cd.check_sky_model(top) == []


def test_cli_sky_model_checksum_mismatch_fails(sas, monkeypatch):
    import lvmdrp
    target = sas / 'sdsswork' / 'lvm' / 'sandbox' / 'calib_t'
    monkeypatch.setitem(lvmdrp.config['reduction_steps'], 'science_reduction', {'sky_model_version': 'v9'})
    top = str(target / 'sky_models' / 'v9')
    serve = _sky_version(top, {'model.pt': 'w'})
    serve[os.path.join(top, 'model.pt')] = 'corrupted'
    res = _run(monkeypatch, FakeAccess(serve=serve), ['--calib-dir', str(target)])
    assert res.exit_code != 0 and 'model.pt' in res.output


def test_cli_sky_model_skipped_or_absent(sas, monkeypatch):
    import lvmdrp
    target = sas / 'sdsswork' / 'lvm' / 'sandbox' / 'calib_t'
    monkeypatch.setitem(lvmdrp.config['reduction_steps'], 'science_reduction', {'sky_model_version': 'v9'})
    fake = FakeAccess()
    res = _run(monkeypatch, fake, ['--calib-dir', str(target), '--skip-sky-model'])
    assert res.exit_code == 0 and fake.files == []
    # not at Utah: only the checksum list is asked for, then a warning, no failure
    fake = FakeAccess()
    res = _run(monkeypatch, fake, ['--calib-dir', str(target)])
    assert res.exit_code == 0, res.output
    assert fake.files == [str(target / 'sky_models' / 'v9' / cd.SKY_CHECKSUMS)]


def test_cli_downloads_the_geocoronal_table(sas, monkeypatch):
    import lvmdrp
    target = sas / 'sdsswork' / 'lvm' / 'sandbox' / 'calib_t'
    monkeypatch.setitem(lvmdrp.config, 'geocoronal_table', 'geo-v1.fits')
    path = str(target / 'geocoronal' / 'geo-v1.fits')
    fake = FakeAccess(serve={path: 'table'})
    res = _run(monkeypatch, fake, ['--calib-dir', str(target), '--skip-sky-model'])
    assert res.exit_code == 0, res.output
    assert fake.files == [path]
    assert (target / 'geocoronal' / 'geo-v1.fits').read_text() == 'table'
    # not at Utah: a warning, no failure
    fake = FakeAccess()
    res = _run(monkeypatch, fake, ['--calib-dir', str(target / 'other'), '--skip-sky-model'])
    assert res.exit_code == 0, res.output


def test_cli_downloads_the_fluxcal_reference(sas, monkeypatch):
    import lvmdrp
    target = sas / 'sdsswork' / 'lvm' / 'sandbox' / 'calib_t'
    section = lvmdrp.config['reduction_steps']
    monkeypatch.setitem(section, 'science_reduction', {'fluxcal_reference': 'ref-v1.fits'})
    path = str(target / 'fluxcal' / 'ref-v1.fits')
    fake = FakeAccess(serve={path: 'table'})
    res = _run(monkeypatch, fake, ['--calib-dir', str(target), '--skip-sky-model'])
    assert res.exit_code == 0, res.output
    assert fake.files == [path]
    assert (target / 'fluxcal' / 'ref-v1.fits').read_text() == 'table'
    # not at Utah: an error, since drp run needs it
    class NotThere(FakeAccess):
        # sdss_access raises an error for a file that is not at Utah
        def set_stream(self):
            if self.files:
                raise AccessError('Return code 23')
            super().set_stream()

    res = _run(monkeypatch, NotThere(), ['--calib-dir', str(target / 'other'), '--skip-sky-model'])
    assert res.exit_code == 1 and 'ref-v1.fits: not downloaded from Utah' in res.output
    # no table named: none is asked for
    monkeypatch.setitem(section, 'science_reduction', {'fluxcal_reference': None})
    fake = FakeAccess()
    res = _run(monkeypatch, fake, ['--calib-dir', str(target), '--skip-sky-model'])
    assert res.exit_code == 0 and fake.files == []


def test_choose_download_dir_says_which_setting(sas):
    target = str(sas / 'sdsswork' / 'lvm' / 'sandbox' / 'calib_x')
    assert cd.choose_download_dir(target, config={}) == (target, 'given by --calib-dir')
    path, how = cd.choose_download_dir(config={'calib_dir': 'sandbox/calib_y'})
    assert path.endswith('sandbox/calib_y') and how.startswith('calib_dir in ')
    path, how = cd.choose_download_dir(config={'calib_dir': None})
    assert path.endswith('sandbox/calib') and how.startswith('$LVM_MASTER_DIR')


def test_configuration_source():
    import lvmdrp
    import yaml
    with open(os.path.join(os.path.dirname(lvmdrp.__file__), 'etc', 'lvmdrp.yaml')) as f:
        package = yaml.safe_load(f)
    assert cd.configuration_source('calib_dir', {'calib_dir': package['calib_dir']}) == 'lvmdrp.yaml'
    assert cd.configuration_source('calib_dir', {'calib_dir': 'elsewhere'}) == 'a personal configuration file'
    sky = package['reduction_steps']['science_reduction']['sky_model_version']
    steps = {'reduction_steps': {'science_reduction': {'sky_model_version': sky}}}
    assert cd.configuration_source('sky_model_version', steps, section=cd.SKY_CONFIG_SECTION) == 'lvmdrp.yaml'


def test_cli_reports_source_and_counts(sas, monkeypatch):
    target = sas / 'sdsswork' / 'lvm' / 'sandbox' / 'calib_t'
    old = target / '60465' / 'lvm-mbias-b2.fits'
    old.parent.mkdir(parents=True)
    old.write_text('here already')
    listed = ['lvm/sandbox/calib_t/60465/lvm-mbias-b1.fits', 'lvm/sandbox/calib_t/60465/lvm-mbias-b2.fits',
              'lvm/sandbox/calib_t/60511/lvm-mbias-b1.fits']
    # the last listed file never arrives (e.g. a link at Utah that cannot be followed)
    fake = FakeAccess(listed, deliver={listed[0]: 'new'})
    res = _run(monkeypatch, fake, ['--calib-dir', str(target), '--skip-sky-model'])
    assert res.exit_code == 0, res.output
    assert f'calibration directory: {target}   (given by --calib-dir)' in res.output
    assert 'downloading from:      rsync://fake.sdss.org/sas/sdsswork/lvm/sandbox/calib_t/' in res.output
    assert '3 files at Utah for this selection (2 epoch folders): 1 downloaded, 0 updated, 1 already up to date' \
        in res.output
    states = cd.compare_states(cd.file_states([str(old)]), cd.file_states([str(old)]))
    assert states['unchanged'] == [str(old)]
    assert cd.compare_states({'a': None}, {'a': None})['missing'] == ['a']


def test_make_dirs_writable(tmp_path):
    top = tmp_path / 'v9'
    (top / 'data' / 'lsf').mkdir(parents=True)
    for d in (top / 'data' / 'lsf', top / 'data', top):
        os.chmod(d, 0o555)
    try:
        assert cd.make_dirs_writable(str(top)) == 3
        assert all(os.access(d, os.W_OK) for d in (top, top / 'data', top / 'data' / 'lsf'))
        assert cd.make_dirs_writable(str(top)) == 0
    finally:
        for d in (top, top / 'data', top / 'data' / 'lsf'):
            os.chmod(d, 0o755)
    assert cd.make_dirs_writable(str(tmp_path / 'absent')) == 0


def test_cli_sky_model_one_stream_into_writable_folders(sas, monkeypatch):
    """ the sky model is downloaded by one rsync stream, into folders made writable first """
    import lvmdrp
    target = sas / 'sdsswork' / 'lvm' / 'sandbox' / 'calib_t'
    monkeypatch.setitem(lvmdrp.config['reduction_steps'], 'science_reduction', {'sky_model_version': 'v9'})
    top = target / 'sky_models' / 'v9'
    fake = FakeAccess(serve=_sky_version(str(top), {'model.pt': 'w', 'data/lsf/coverage.csv': 'lsf'}))
    (top / 'data').mkdir(parents=True)
    os.chmod(top / 'data', 0o555)
    os.chmod(top, 0o555)
    try:
        res = _run(monkeypatch, fake, ['--calib-dir', str(target), '-m', '60465'])
    finally:
        os.chmod(top, 0o755)
        os.chmod(top / 'data', 0o755)
    assert res.exit_code == 0, res.output
    assert fake.made_with == [{}, {'stream_count': 1}, {'stream_count': 1}]
    assert (top / 'model.pt').read_text() == 'w'
