# encoding: utf-8
#
# test_calibset.py
#
# Tests of building calibration sets and linking the stage-1 masters (sdss/lvmdrp#268, #272)

import os

import pytest

from lvmdrp.utils import calibset


@pytest.fixture
def source_set(tmp_path):
    """ a small calibration set: two epochs of masters, pixel masks and a Gaia cache """
    src = tmp_path / 'calib'
    for epoch in (60465, 60511):
        (src / str(epoch)).mkdir(parents=True)
        for kind in calibset.STAGE1_MASTERS:
            for cam in calibset.CAMERAS:
                (src / str(epoch) / f'lvm-m{kind}-{cam}.fits').write_text('master')
        for ch in 'brz':
            (src / str(epoch) / f'lvm-mfiberflat_twilight-{ch}.fits').write_text('old flat')
    (src / 'pixelmasks').mkdir()
    (src / 'pixelmasks' / 'lvm-mpixmask-b1.fits').write_text('mask')
    (src / 'gaia_cache').mkdir()
    (src / 'gaia_cache' / 'star.fits').write_text('xp')
    return src


def _stage1_flats(drpver, epoch):
    """ write the three stage-1 twilight flats of an epoch into the reduction tree """
    for ch in 'brz':
        path = calibset.stage1_flat(drpver, epoch, ch)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            f.write(f'new flat {epoch} {ch}')


def test_link_epoch_masters(source_set):
    n, missing = calibset.link_epoch_masters(str(source_set), 'cstest', 60465)
    assert n == len(calibset.STAGE1_MASTERS) * 9 and not missing
    out = calibset.stage1_calib_dir('cstest', 60465)
    link = os.path.join(out, 'lvm-mbias-b1.fits')
    assert os.path.islink(link) and os.readlink(link) == str(source_set / '60465' / 'lvm-mbias-b1.fits')
    # the twilight flats are what stage 1 makes: not linked
    assert not os.path.lexists(os.path.join(out, 'lvm-mfiberflat_twilight-b.fits'))
    masks = os.path.join(os.path.dirname(os.path.dirname(out)), 'pixelmasks')
    assert os.path.islink(masks)
    # again: the links are replaced, nothing breaks
    assert calibset.link_epoch_masters(str(source_set), 'cstest', 60465)[0] == n


def test_link_epoch_masters_missing_and_dry_run(source_set):
    (source_set / '60511' / 'lvm-mlsf-z3.fits').unlink()
    n, missing = calibset.link_epoch_masters(str(source_set), 'cstest2', 60511, dry_run=True)
    assert missing == [str(source_set / '60511' / 'lvm-mlsf-z3.fits')]
    assert not os.path.exists(calibset.stage1_calib_dir('cstest2', 60511))


def test_link_epoch_masters_keeps_files(source_set):
    out = calibset.stage1_calib_dir('cstest3', 60465)
    os.makedirs(out)
    with open(os.path.join(out, 'lvm-mbias-b1.fits'), 'w') as f:
        f.write('a real file')
    with pytest.raises(FileExistsError):
        calibset.link_epoch_masters(str(source_set), 'cstest3', 60465)


def test_build_calibration_set(source_set, tmp_path):
    out = tmp_path / 'calib_new'
    _stage1_flats('cstest4', 60465)
    assert calibset.stage1_epochs('cstest4') == [60465]
    res = calibset.build_calibration_set(str(out), source_dir=str(source_set), flats_from='cstest4')
    # everything linked, the new flats copied, the Gaia cache shared as one directory
    assert os.path.islink(out / '60511' / 'lvm-mbias-b1.fits')
    assert os.path.islink(out / '60511' / 'lvm-mfiberflat_twilight-b.fits')
    flat = out / '60465' / 'lvm-mfiberflat_twilight-r.fits'
    assert not os.path.islink(flat) and flat.read_text() == 'new flat 60465 r'
    assert os.path.islink(out / 'gaia_cache') and os.readlink(out / 'gaia_cache') == str(source_set / 'gaia_cache')
    assert len(res['copied']) == 3 and not res['missing']
    # the source set is not changed
    assert (source_set / '60465' / 'lvm-mfiberflat_twilight-r.fits').read_text() == 'old flat'
    assert 'cstest4' in (out / 'README.txt').read_text()
    # an update keeps the copies and adds links for new source files
    (source_set / '60511' / 'lvm-mnew-b1.fits').write_text('new')
    res = calibset.build_calibration_set(str(out), source_dir=str(source_set))
    assert res['links'] == 1 and flat.read_text() == 'new flat 60465 r'
    assert (out / 'README.txt').read_text().count('source:') == 2


def test_build_calibration_set_checks(source_set, tmp_path):
    with pytest.raises(ValueError):
        calibset.build_calibration_set(str(source_set / 'inside'), source_dir=str(source_set))
    with pytest.raises(FileNotFoundError):
        calibset.build_calibration_set(str(tmp_path / 'x'), source_dir=str(tmp_path / 'nothere'))
    out = tmp_path / 'calib_dry'
    res = calibset.build_calibration_set(str(out), source_dir=str(source_set), flats_from='cstest5',
                                         epochs=[60465], dry_run=True)
    assert res['missing'] == [60465] and not out.exists()


def test_link_calibration_tree_links_linked_directories(source_set, tmp_path):
    """ a directory that is itself a link in the source set is linked, not left out """
    from lvmdrp.functions.flatgradient import link_calibration_tree
    other = tmp_path / 'elsewhere'
    other.mkdir()
    (other / 'model.fits').write_text('m')
    os.symlink(other, source_set / 'sky_models')
    out = tmp_path / 'calib_links'
    link_calibration_tree(str(source_set), str(out))
    assert os.path.islink(out / 'sky_models') and (out / 'sky_models' / 'model.fits').read_text() == 'm'


def test_records_of_the_source_set_are_not_changed(source_set, tmp_path):
    """ a set made from a set with README.txt and MANIFEST.csv gets its own, also if it had links to them """
    middle, out = tmp_path / 'calib_middle', tmp_path / 'calib_out'
    calibset.build_calibration_set(str(middle), source_dir=str(source_set))
    (middle / 'pixelmasks' / 'README.txt').write_text('about the masks')
    calibset.write_manifest(str(middle))
    before = {n: (middle / n).read_text() for n in ('README.txt', 'MANIFEST.csv')}
    _stage1_flats('cstest15', 60465)
    calibset.build_calibration_set(str(out), source_dir=str(middle), flats_from='cstest15')
    assert not any(os.path.islink(out / n) for n in before)
    assert (out / 'README.txt').read_text().count('source:') == 1
    assert os.path.islink(out / 'pixelmasks' / 'README.txt')
    # a set of an earlier version, with links to the records of its source
    for write in (lambda: calibset.build_calibration_set(str(out), source_dir=str(middle), accept_changes=True),
                  lambda: calibset.tag_epoch_masters(str(out), 'cstest15', 60465, ('fiberflat_twilight',), accept_changes=True)):
        for n in before:
            (out / n).unlink()
            os.symlink(middle / n, out / n)
        write()
        assert not any(os.path.islink(out / n) for n in before)
        assert {n: (middle / n).read_text() for n in before} == before
    assert 'create-tag' in (out / 'README.txt').read_text()
    assert calibset.check_calibration_set(str(out)) == {'changed': [], 'missing': [], 'added': []}
    assert calibset.check_calibration_set(str(middle)) == {'changed': [], 'missing': [], 'added': []}


def test_manifest_records_the_set(source_set, tmp_path):
    out = tmp_path / 'calib_m'
    _stage1_flats('cstest6', 60465)
    calibset.build_calibration_set(str(out), source_dir=str(source_set), flats_from='cstest6', checksum=True)
    rows = calibset.read_manifest(str(out))
    link = rows[os.path.join('60511', 'lvm-mbias-b1.fits')]
    assert link['type'] == 'link' and link['target'] == os.path.realpath(source_set / '60511' / 'lvm-mbias-b1.fits')
    assert link['size'] == str(len('master')) and len(link['md5']) == 32
    assert rows[os.path.join('60465', 'lvm-mfiberflat_twilight-b.fits')]['type'] == 'file'
    # the set's own records and the Gaia cache are left out
    assert not any(p.startswith(('gaia_cache', 'README', 'MANIFEST')) for p in rows)
    assert calibset.check_calibration_set(str(out)) == {'changed': [], 'missing': [], 'added': []}


def test_check_finds_changes_underneath(source_set, tmp_path):
    out = tmp_path / 'calib_c'
    calibset.build_calibration_set(str(out), source_dir=str(source_set), checksum=True)
    # a master replaced in the source set (same size, so only the checksum or time tells)
    master = source_set / '60465' / 'lvm-mwave-r2.fits'
    master.write_text('MASTER')
    os.utime(master, (1e9, 1e9))
    (source_set / '60511' / 'lvm-mlsf-b3.fits').unlink()
    (out / '60511' / 'extra.fits').write_text('x')
    diff = calibset.check_calibration_set(str(out), checksum=True)
    assert diff['changed'] == [os.path.join('60465', 'lvm-mwave-r2.fits')]
    assert diff['missing'] == [os.path.join('60511', 'lvm-mlsf-b3.fits')]
    assert diff['added'] == [os.path.join('60511', 'extra.fits')]
    # a new build stops, unless the changes are accepted, which records the new state
    with pytest.raises(calibset.CalibrationSetChanged, match='differs from its manifest'):
        calibset.build_calibration_set(str(out), source_dir=str(source_set))
    calibset.build_calibration_set(str(out), source_dir=str(source_set), accept_changes=True)
    assert 'accepted changes' in (out / 'README.txt').read_text()
    assert not any(calibset.check_calibration_set(str(out)).values())


def test_check_without_manifest(source_set, tmp_path):
    assert calibset.check_calibration_set(str(source_set)) is None


def _reduction_masters(drpver, epoch, kinds=calibset.EPOCH_MASTERS, skip=()):
    """ write masters of an epoch into the reduction tree, as drp calibrations long-term / fiberflats -e do """
    calib = calibset.stage1_calib_dir(drpver, epoch)
    os.makedirs(calib, exist_ok=True)
    for kind in kinds:
        units = 'brz' if kind in calibset.PER_CHANNEL else calibset.CAMERAS
        for u in units:
            name = f'lvm-m{kind}-{u}.fits'
            if name not in skip:
                with open(os.path.join(calib, name), 'w') as f:
                    f.write(f'rebuilt {kind} {u}')
    return calib


def test_build_calibration_set_every_master(source_set, tmp_path):
    calib = _reduction_masters('cstest7', 60465)
    # an input linked in from a calibration set (as stage 1 does) is not a master of the reduction
    os.symlink(str(source_set / '60465' / 'lvm-mbias-b1.fits'), os.path.join(calib, 'lvm-mextra-b1.fits'))
    assert calibset.reduction_epochs('cstest7') == [60465]
    out = tmp_path / 'calib_all'
    res = calibset.build_calibration_set(str(out), source_dir=str(source_set), masters_from='cstest7')
    assert res['kinds'] == {60465: sorted(calibset.EPOCH_MASTERS)}
    assert len(res['copied']) == 7 * 9 + 3
    for name in ('lvm-mbias-b1.fits', 'lvm-mwave-z3.fits', 'lvm-mcounts-r2.fits', 'lvm-mfiberflat_twilight-b.fits'):
        copied = out / '60465' / name
        assert not os.path.islink(copied) and copied.read_text().startswith('rebuilt')
    assert not any('lvm-mextra' in p for p in res['copied'])
    # the other epoch stays links to the source set, which is unchanged
    assert os.path.islink(out / '60511' / 'lvm-mwave-z3.fits')
    assert (source_set / '60465' / 'lvm-mwave-z3.fits').read_text() == 'master'
    readme = (out / 'README.txt').read_text()
    assert 'epoch 60465: copied from cstest7: bias, centroids, counts' in readme
    assert calibset.read_manifest(str(out))[os.path.join('60465', 'lvm-mwave-z3.fits')]['type'] == 'file'


def test_build_calibration_set_some_kinds(source_set, tmp_path):
    # the reduction remade only the wavelength solutions: the rest stays linked
    _reduction_masters('cstest8', 60511, kinds=('wave', 'lsf', 'bias'))
    out = tmp_path / 'calib_wave'
    res = calibset.build_calibration_set(str(out), source_dir=str(source_set), masters_from='cstest8',
                                         kinds=['wave', 'lsf'])
    assert res['kinds'] == {60511: ['lsf', 'wave']}
    assert not os.path.islink(out / '60511' / 'lvm-mwave-b1.fits')
    assert os.path.islink(out / '60511' / 'lvm-mbias-b1.fits')       # not asked for
    assert os.path.islink(out / '60511' / 'lvm-mcentroids-b1.fits')  # not remade


def test_build_calibration_set_incomplete_masters(source_set, tmp_path):
    _reduction_masters('cstest9', 60465, kinds=('wave', 'lsf'), skip=('lvm-mlsf-z3.fits',))
    out = tmp_path / 'calib_bad'
    with pytest.raises(ValueError, match='epoch 60465: lsf 8 files'):
        calibset.build_calibration_set(str(out), source_dir=str(source_set), masters_from='cstest9')
    assert not out.exists()


def test_build_calibration_set_argument_checks(source_set, tmp_path):
    with pytest.raises(ValueError, match='not both'):
        calibset.build_calibration_set(str(tmp_path / 'a'), source_dir=str(source_set),
                                       masters_from='x', flats_from='y')
    with pytest.raises(ValueError, match='unknown kinds'):
        calibset.build_calibration_set(str(tmp_path / 'b'), source_dir=str(source_set),
                                       masters_from='x', kinds=['pixflat'])
    res = calibset.build_calibration_set(str(tmp_path / 'c'), source_dir=str(source_set),
                                         masters_from='cstest10', epochs=[60465], dry_run=True)
    assert res['missing'] == [60465]


def test_sky_models_are_part_of_the_set(source_set, tmp_path):
    """ a sky-model version (sky_models/<version>/, nested) is linked file by file, recorded in the
    manifest and checked like the masters """
    version = source_set / 'sky_models' / 'drp1.3.2-v3'
    (version / 'data' / 'lsf').mkdir(parents=True)
    (version / 'model.pt').write_text('weights')
    (version / 'MANIFEST.yaml').write_text('version: drp1.3.2-v3')
    (version / 'data' / 'lsf' / 'coverage.csv').write_text('lsf')
    out = tmp_path / 'calib_s'
    calibset.build_calibration_set(str(out), source_dir=str(source_set), checksum=True)
    rel = os.path.join('sky_models', 'drp1.3.2-v3', 'data', 'lsf', 'coverage.csv')
    assert os.path.islink(out / rel) and (out / rel).read_text() == 'lsf'
    rows = calibset.read_manifest(str(out))
    assert rows[rel]['type'] == 'link'
    assert rows[os.path.join('sky_models', 'drp1.3.2-v3', 'model.pt')]['target'] == os.path.realpath(version / 'model.pt')
    # a model changed underneath the set is found
    (version / 'model.pt').write_text('WEIGHTS')
    diff = calibset.check_calibration_set(str(out), checksum=True)
    assert diff['changed'] == [os.path.join('sky_models', 'drp1.3.2-v3', 'model.pt')]


# drp calibrations create-tag and tag-pixelflats write into the set in use (sdss/lvmdrp#327)

def _linked_set(source_set, tmp_path, checksum=False):
    """ a set of links to the source set, with its manifest, as build-calib-set makes it """
    out = tmp_path / 'calib_dev'
    calibset.build_calibration_set(str(out), source_dir=str(source_set), checksum=checksum)
    return out


def test_tag_epoch_masters_replaces_links(source_set, tmp_path):
    out = _linked_set(source_set, tmp_path)
    _reduction_masters('cstag1', 60465, kinds=calibset.TAG_MASTERS)
    res = calibset.tag_epoch_masters(str(out), 'cstag1', 60465)
    assert len(res['copied']) == 6 * 9 + 3 and res['kinds'] == sorted(calibset.TAG_MASTERS)
    assert set(res['replaced'].values()) == {'link'}
    wave = out / '60465' / 'lvm-mwave-z3.fits'
    assert not os.path.islink(wave) and wave.read_text() == 'rebuilt wave z3'
    # the set the links pointed to is not written, and the other epoch stays links
    assert (source_set / '60465' / 'lvm-mwave-z3.fits').read_text() == 'master'
    assert os.path.islink(out / '60511' / 'lvm-mwave-z3.fits')
    # recorded in README.txt, and the manifest agrees with the set afterwards
    assert 'drp calibrations create-tag' in (out / 'README.txt').read_text()
    assert 'epoch 60465: copied from cstag1: bias, centroids' in (out / 'README.txt').read_text()
    assert not any(calibset.check_calibration_set(str(out)).values())
    assert calibset.read_manifest(str(out))[os.path.join('60465', 'lvm-mwave-z3.fits')]['type'] == 'file'
    # with the list of problems of the epoch
    assert os.path.join('60465', 'lvm-mproblems-all.fits') in calibset.read_manifest(str(out))


def test_old_list_of_problems_is_removed_if_no_new_one(source_set, tmp_path, monkeypatch):
    from lvmdrp.qa import calib_problems
    (source_set / '60465' / 'lvm-mproblems-all.fits').write_text('of the old masters')
    out = _linked_set(source_set, tmp_path)
    _reduction_masters('cstag7', 60465, kinds=calibset.TAG_MASTERS)
    def fails(*args, **kwargs):
        raise OSError('no')
    monkeypatch.setattr(calib_problems, 'write_set_problems', fails)
    assert len(calibset.tag_epoch_masters(str(out), 'cstag7', 60465)['copied']) == 57
    assert not os.path.lexists(out / '60465' / 'lvm-mproblems-all.fits')
    assert (source_set / '60465' / 'lvm-mproblems-all.fits').read_text() == 'of the old masters'
    assert not any(calibset.check_calibration_set(str(out)).values())


def test_tag_epoch_masters_refuses_sandbox_calib(source_set, monkeypatch):
    monkeypatch.setattr(calibset, 'default_source_dir', lambda: str(source_set))
    _reduction_masters('cstag2', 60465, kinds=calibset.TAG_MASTERS)
    assert calibset.is_sandbox_calib(str(source_set))
    with pytest.raises(ValueError, match='into-sandbox-calib'):
        calibset.tag_epoch_masters(str(source_set), 'cstag2', 60465)
    assert (source_set / '60465' / 'lvm-mwave-z3.fits').read_text() == 'master'
    # on purpose: the files are replaced, and no manifest or README is added
    res = calibset.tag_epoch_masters(str(source_set), 'cstag2', 60465, into_sandbox_calib=True)
    assert set(res['replaced'].values()) == {'file'}
    assert (source_set / '60465' / 'lvm-mwave-z3.fits').read_text() == 'rebuilt wave z3'
    assert not (source_set / calibset.MANIFEST).exists() and not (source_set / calibset.README).exists()


def test_tag_epoch_masters_checks(source_set, tmp_path):
    out = _linked_set(source_set, tmp_path)
    with pytest.raises(FileNotFoundError):
        calibset.tag_epoch_masters(str(tmp_path / 'nothere'), 'cstag3', 60465)
    with pytest.raises(FileNotFoundError, match='no masters'):
        calibset.tag_epoch_masters(str(out), 'cstag3', 60465)
    _reduction_masters('cstag3', 60465, kinds=calibset.TAG_MASTERS, skip=('lvm-mlsf-r2.fits',))
    with pytest.raises(ValueError, match='lsf 8 files'):
        calibset.tag_epoch_masters(str(out), 'cstag3', 60465)
    assert os.path.islink(out / '60465' / 'lvm-mwave-z3.fits')
    # a dry run copies nothing
    _reduction_masters('cstag4', 60465, kinds=calibset.TAG_MASTERS)
    res = calibset.tag_epoch_masters(str(out), 'cstag4', 60465, dry_run=True)
    assert not res['copied'] and len(res['replaced']) == 57
    assert os.path.islink(out / '60465' / 'lvm-mwave-z3.fits')
    # something changed underneath the set: stop, unless accepted
    (source_set / '60511' / 'lvm-mbias-b1.fits').write_text('replaced in the source')
    with pytest.raises(calibset.CalibrationSetChanged):
        calibset.tag_epoch_masters(str(out), 'cstag4', 60465)
    res = calibset.tag_epoch_masters(str(out), 'cstag4', 60465, accept_changes=True)
    assert len(res['copied']) == 57
    assert 'accepted changes underneath the set' in (out / 'README.txt').read_text()


def test_tag_keeps_checksums_of_the_other_files(source_set, tmp_path):
    out = _linked_set(source_set, tmp_path, checksum=True)
    before = calibset.read_manifest(str(out))
    _reduction_masters('cstag5', 60465, kinds=calibset.TAG_MASTERS)
    calibset.tag_epoch_masters(str(out), 'cstag5', 60465)
    after = calibset.read_manifest(str(out))
    rel = os.path.join('60465', 'lvm-mwave-z3.fits')
    assert after[rel]['md5'] and after[rel]['md5'] != before[rel]['md5']
    other = os.path.join('60511', 'lvm-mwave-z3.fits')
    assert after[other]['md5'] == before[other]['md5']
    assert not any(calibset.check_calibration_set(str(out), checksum=True).values())


def test_tag_longterm_calibrations_uses_the_set_in_use(source_set, tmp_path, monkeypatch):
    from lvmdrp.functions import run_calseq
    out = _linked_set(source_set, tmp_path)
    _reduction_masters('cstag6', 60465, kinds=calibset.TAG_MASTERS)
    monkeypatch.setattr(run_calseq, 'drpver', 'cstag6')
    monkeypatch.setenv('LVM_MASTER_DIR', str(out))
    res = run_calseq.tag_longterm_calibrations(60465, flavors=['wave', 'lsf', 'pixmask'])
    assert res['kinds'] == ['lsf', 'wave'] and len(res['copied']) == 18
    assert not os.path.islink(out / '60465' / 'lvm-mlsf-b1.fits')
    assert os.path.islink(out / '60465' / 'lvm-mbias-b1.fits')
    with pytest.raises(ValueError, match='no kind of master'):
        run_calseq.tag_longterm_calibrations(60465, flavors='pixmask')


def test_tag_pixelflats_into_the_set_in_use(source_set, tmp_path, monkeypatch):
    from lvmdrp import path
    from lvmdrp.functions import pixelflats
    out = _linked_set(source_set, tmp_path)
    (source_set / 'pixelmasks' / 'lvm-mpixflat-b1.fits').write_text('old pixflat')
    calibset.build_calibration_set(str(out), source_dir=str(source_set))
    src = path.full('lvm_master', drpver='cstag7', tileid=11111, mjd=60200, kind='mpixflat', camera='b1')
    os.makedirs(os.path.dirname(src), exist_ok=True)
    with open(src, 'w') as f:
        f.write('new pixflat')
    monkeypatch.setenv('LVM_MASTER_DIR', str(out))
    pixelflats.tag_pixelflats(60200, version='cstag7')
    dst = out / 'pixelmasks' / 'lvm-mpixflat-b1.fits'
    assert not os.path.islink(dst) and dst.read_text() == 'new pixflat'
    assert (source_set / 'pixelmasks' / 'lvm-mpixflat-b1.fits').read_text() == 'old pixflat'
    assert 'drp calibrations tag-pixelflats' in (out / 'README.txt').read_text()
    monkeypatch.setattr(calibset, 'default_source_dir', lambda: str(source_set))
    with pytest.raises(ValueError, match='into-sandbox-calib'):
        pixelflats.tag_pixelflats(60200, version='cstag7', calib_dir=str(source_set))


def test_create_tag_cli_refuses_sandbox_calib(source_set, monkeypatch):
    from click.testing import CliRunner
    from lvmdrp.cli import drp
    monkeypatch.setattr(calibset, 'default_source_dir', lambda: str(source_set))
    _reduction_masters('cstag8', 60465, kinds=calibset.TAG_MASTERS)
    result = CliRunner().invoke(drp.cli, ['calibrations', 'create-tag', '-m', '60465',
                                          '--calib-dir', str(source_set)])
    assert result.exit_code != 0 and 'into-sandbox-calib' in result.output
    assert (source_set / '60465' / 'lvm-mwave-z3.fits').read_text() == 'master'


def test_copy_calibration_set_makes_real_files(source_set, tmp_path):
    out = _linked_set(source_set, tmp_path)
    _reduction_masters('cscopy1', 60465, kinds=calibset.TAG_MASTERS)
    calibset.tag_epoch_masters(str(out), 'cscopy1', 60465)
    release = tmp_path / 'calib_release'
    res = calibset.copy_calibration_set(str(release), source_dir=str(out), checksum=True)
    # every file a copy (the linked epoch, the pixel masks and the tagged masters), the Gaia cache shared
    for rel in ('60511/lvm-mwave-z3.fits', '60465/lvm-mwave-z3.fits', 'pixelmasks/lvm-mpixmask-b1.fits'):
        assert (release / rel).is_file() and not os.path.islink(release / rel)
    assert (release / '60465' / 'lvm-mwave-z3.fits').read_text() == 'rebuilt wave z3'
    assert os.path.islink(release / 'gaia_cache')
    assert os.path.realpath(release / 'gaia_cache') == os.path.realpath(source_set / 'gaia_cache')
    rows = calibset.read_manifest(str(release))
    assert {r['type'] for r in rows.values()} == {'file'} and all(r['md5'] for r in rows.values())
    assert res['files'] == len(rows)
    assert 'copy-calib-set' in (release / 'README.txt').read_text()
    # later changes in the sets it came from do not reach it
    (source_set / '60511' / 'lvm-mwave-z3.fits').write_text('changed')
    assert (release / '60511' / 'lvm-mwave-z3.fits').read_text() == 'master'
    assert not any(calibset.check_calibration_set(str(release), checksum=True).values())


def test_copy_calibration_set_checks(source_set, tmp_path):
    out = _linked_set(source_set, tmp_path)
    with pytest.raises(FileExistsError):
        calibset.copy_calibration_set(str(out), source_dir=str(source_set))
    with pytest.raises(ValueError, match='inside'):
        calibset.copy_calibration_set(str(out / 'release'), source_dir=str(out))
    res = calibset.copy_calibration_set(str(tmp_path / 'dry'), source_dir=str(out), dry_run=True)
    assert res['files'] > 0 and not (tmp_path / 'dry').exists()
    # a set changed underneath its manifest is not copied unless accepted
    (source_set / '60511' / 'lvm-mbias-b1.fits').write_text('replaced in the source')
    with pytest.raises(calibset.CalibrationSetChanged):
        calibset.copy_calibration_set(str(tmp_path / 'c1'), source_dir=str(out))
    calibset.copy_calibration_set(str(tmp_path / 'c2'), source_dir=str(out), accept_changes=True)
    assert 'accepted changes' in (tmp_path / 'c2' / 'README.txt').read_text()
    # a broken link stops the copy
    os.remove(source_set / '60511' / 'lvm-mbias-b2.fits')
    with pytest.raises(FileNotFoundError, match='broken'):
        calibset.copy_calibration_set(str(tmp_path / 'c3'), source_dir=str(out), accept_changes=True)


def test_epochs_that_are_links_to_directories(source_set, tmp_path):
    """ what is written into such an epoch stays in the set, and doesn't reach the set the link leads to """
    before = {p: p.read_text() for p in source_set.rglob('*') if p.is_file()}

    def linked_set(name):
        middle = tmp_path / name
        middle.mkdir()
        for epoch in ('60465', '60511'):
            os.symlink(source_set / epoch, middle / epoch)
        return middle

    # the lists of problems
    out = linked_set('calib_lists')
    assert len(calibset.write_problem_lists(str(out))) == 2
    for epoch in ('60465', '60511'):
        assert not os.path.islink(out / epoch) and (out / epoch / 'lvm-mproblems-all.fits').is_file()
        assert os.path.islink(out / epoch / 'lvm-mbias-b1.fits')
        assert (out / epoch / 'lvm-mbias-b1.fits').read_text() == 'master'
    # masters copied by create-tag, and by build-calib-set
    _stage1_flats('cstest16', 60465)
    tagged, built = linked_set('calib_tagged'), tmp_path / 'calib_built'
    calibset.tag_epoch_masters(str(tagged), 'cstest16', 60465, ('fiberflat_twilight',))
    calibset.build_calibration_set(str(built), source_dir=str(linked_set('calib_middle2')), flats_from='cstest16')
    for out in (tagged, built):
        assert (out / '60465' / 'lvm-mfiberflat_twilight-r.fits').read_text() == 'new flat 60465 r'
        assert os.path.islink(out / '60511')      # nothing was written there
    assert {p: p.read_text() for p in source_set.rglob('*') if p.is_file()} == before
