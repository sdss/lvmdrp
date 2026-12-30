"""The 'skyml-block' sky method of quick_sky_subtraction (lvmskyml, via core/xsky.py).

lvmskyml itself is not run: its product is replaced by arrays, so the tests check
how the SFrame is made from it, the fallback, and the header cards.
"""
import os

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from lvmdrp.core import xsky
from lvmdrp.functions import skyMethod
from lvmdrp.qa import quality
from lvmdrp.utils.bitmask import ExposureQuality

NFIB, NPIX = 4, 6
TELESCOPES = ['Sci', 'Sci', 'SkyE', 'SkyW']
SLIMMED = []  # the lvmskyml products slimmed (fake slim_product)


class FakeCFrame:
    def __init__(self):
        self._data = np.full((NFIB, NPIX), 10.0)
        self._error = np.full((NFIB, NPIX), 0.5)
        self._mask = np.zeros((NFIB, NPIX), dtype=bool)
        self._mask[0, 0] = True
        self._header = fits.Header({'SMJD': 60807, 'EXPOSURE': 40650, 'TILE_ID': 1051841})
        self._slitmap = Table({'fiberid': np.arange(1, NFIB + 1), 'telescope': TELESCOPES})
        self._wave = np.arange(NPIX, dtype=float)
        self._lsf = np.ones((NFIB, NPIX))
        self._fluxcal_std = self._fluxcal_sci = self._fluxcal_mod = None


class FakeSkyTable:
    def writeto(self, *args, **kwargs):
        pass


class Recorder:
    """Stands in for lvmSFrame: keeps what the SFrame would be made from."""
    made = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self._mask = kwargs['mask'].copy()
        self._error = kwargs['error']
        Recorder.made = self

    def writeFitsData(self, filename):
        pass


@pytest.fixture
def sky_step(monkeypatch, tmp_path):
    """quick_sky_subtraction with its inputs and outputs replaced."""
    cframe = FakeCFrame()
    monkeypatch.setattr(skyMethod.lvmCFrame, 'from_file', lambda *a, **k: cframe)
    monkeypatch.setattr(skyMethod, 'prep_input_simplesky_mean', lambda *a, **k: FakeSkyTable())
    monkeypatch.setattr(skyMethod.path, 'full', lambda *a, **k: str(tmp_path / 'lvm-sky.fits'))
    monkeypatch.setattr(skyMethod, 'lvmSFrame', Recorder)
    monkeypatch.setattr(skyMethod, 'run_qa', lambda *a, **k: None)
    calls = []

    def default_sky(hdu, tel, method):
        calls.append((tel, method))
        return np.full(NPIX, 3.0), np.full(NPIX, 0.1)

    monkeypatch.setattr(skyMethod, 'create_skysub_spectrum', default_sky)
    Recorder.made = None
    return cframe, calls, tmp_path


def _fake_lvmskyml(monkeypatch, tmp_path):
    sky = np.arange(NFIB * NPIX, dtype=float).reshape(NFIB, NPIX)
    sky[:, :] += 1.0
    ivar = np.full((NFIB, NPIX), 4.0)
    mask = np.zeros((NFIB, NPIX), dtype=np.uint8)
    ivar[1, 2], mask[1, 2] = 0.0, 1  # a pixel whose sky lvmskyml could not render
    product = tmp_path / 'lvmSFrame-skyml-block-00040650.fits'
    runs = []

    def run(in_cframe, out_product, data_dir, jobs=4, gaia_dir=None):
        runs.append((in_cframe, out_product, data_dir, jobs))
        return product

    monkeypatch.setattr(xsky, 'run_skyml', run)
    monkeypatch.setattr(xsky, 'model_sha256', lambda data_dir: 'ab' * 32)
    monkeypatch.setattr(xsky, 'read_skyml', lambda p: dict(flux=10.0 - sky, sky=sky, ivar=ivar, mask=mask,
                                                               skyext='drp'))
    monkeypatch.setattr(xsky, 'read_fit_quality', lambda p: {'Sci': 758.6136, 'SkyE': 22.065})
    monkeypatch.setattr(xsky, 'read_quality_cards', lambda p: {'SKYMLREL': (33554432, 'flags'), 'GAIAFB': (True, 'few')})
    SLIMMED.clear()
    monkeypatch.setattr(xsky, 'slim_product', lambda p: SLIMMED.append(p) or 14_000_000)
    return sky, runs


def test_per_telescope_method_records_method(sky_step):
    cframe, calls, _ = sky_step
    skyMethod.quick_sky_subtraction('in.fits', 'out.fits', skymethod='farlines_nearcont')
    assert {m for _, m in calls} == {'farlines_nearcont'}
    np.testing.assert_array_equal(Recorder.made.kwargs['data'], cframe._data - 3.0)
    assert cframe._header['SKYMREQ'] == 'farlines_nearcont'
    assert cframe._header['SKYMETH'] == 'farlines_nearcont'
    assert 'SKYFALLB' not in cframe._header
    assert not set(xsky.QUALITY_CARDS) & set(cframe._header)


def test_default_method_is_skyml_block(sky_step, monkeypatch):
    cframe, calls, tmp_path = sky_step
    sky, runs = _fake_lvmskyml(monkeypatch, tmp_path)
    skyMethod.quick_sky_subtraction('in.fits', 'out.fits', sky_data_dir=str(tmp_path / 'skydata'))
    assert calls == [] and len(runs) == 1
    assert cframe._header['SKYMREQ'] == cframe._header['SKYMETH'] == 'skyml-block'


LVMSKYML_CARDS = {'LVMSKYCO', 'SKYMVER', 'SKYMSHA', 'SKYMLFIL', 'SKYNOSKY', 'SKYCHI2S'} | set(xsky.QUALITY_CARDS)


def _falls_back(sky_step, reason, **kwargs):
    """ the SFrame is made with the older method, and its header says so and why """
    cframe, calls, _ = sky_step
    skyMethod.quick_sky_subtraction('in.fits', 'out.fits', **kwargs)
    assert {m for _, m in calls} == {'farlines_nearcont'}
    np.testing.assert_allclose(Recorder.made.kwargs['data'], cframe._data - 3.0)
    np.testing.assert_allclose(Recorder.made.kwargs['sky'], 3.0)
    assert cframe._header['SKYMREQ'] == 'skyml-block'
    assert cframe._header['SKYMETH'] == 'farlines_nearcont'
    assert reason in cframe._header['SKYFALLB']
    assert not LVMSKYML_CARDS & set(cframe._header)  # nothing of a sky that is not used


def test_default_falls_back_without_a_model_version(sky_step):
    _falls_back(sky_step, 'sky_model_version')


def test_config_default_matches_the_code():
    from lvmdrp import config
    settings = config['reduction_steps']['science_reduction']
    assert settings['skymethod'] == skyMethod.DEFAULT_SKY_METHOD
    assert settings['sky_model_version']


def test_skyml_takes_the_sky_of_every_fiber(sky_step, monkeypatch):
    cframe, calls, tmp_path = sky_step
    sky, runs = _fake_lvmskyml(monkeypatch, tmp_path)
    data = cframe._data.copy()
    skyMethod.quick_sky_subtraction('in.fits', 'out.fits', skymethod='skyml-block',
                                    sky_data_dir=str(tmp_path / 'skydata'), sky_jobs=2)
    assert calls == []  # the per-telescope sky is not made
    assert runs[0][1].endswith('lvmSFrame-skyml-block-00040650.fits') and runs[0][3] == 2
    assert [str(p) for p in SLIMMED] == [str(tmp_path / 'lvmSFrame-skyml-block-00040650.fits')]  # the product kept without the repeated extensions
    made = Recorder.made.kwargs
    np.testing.assert_array_equal(made['data'], data - sky)
    np.testing.assert_array_equal(made['sky'], sky)
    np.testing.assert_array_equal(made['sky_error'], 0.0)
    assert made['error'][0, 1] == pytest.approx(0.5) and made['error'][1, 2] == 0.0
    assert made['mask'][0, 0] and made['mask'][1, 2] and made['mask'].sum() == 2
    assert cframe._header['SKYMETH'] == 'skyml-block'
    assert cframe._header['SKYMVER'] == 'skydata'
    assert cframe._header['SKYMLFIL'] == 'lvmSFrame-skyml-block-00040650.fits'
    assert cframe._header['SKYMSHA'] == 'ab' * 32
    assert 'LVMSKYCO' in cframe._header and 'SKYFALLB' not in cframe._header


def test_skyml_falls_back_without_sky_data(sky_step):
    _falls_back(sky_step, 'no sky model', skymethod='skyml-block', sky_data_dir=str(sky_step[2] / 'missing'))


def test_skyml_falls_back_on_wrong_shape(sky_step, monkeypatch):
    _fake_lvmskyml(monkeypatch, sky_step[2])
    monkeypatch.setattr(xsky, 'read_skyml', lambda p: dict(sky=np.zeros((2, 2)), ivar=None, mask=None))
    _falls_back(sky_step, 'shape', skymethod='skyml-block', sky_data_dir='x')


def test_skyml_fallback_removes_the_science_airmass_copy(sky_step, monkeypatch):
    """ the CFrame copy made for lvmskyml does not stay behind when lvmskyml fails """
    tmp_path = sky_step[2]
    copy = tmp_path / skyMethod.SCIENCE_AIRMASS_DIR / 'in.fits'

    def make_copy(in_cframe, factors, out):
        copy.parent.mkdir()
        copy.write_text('copy')

    def failing(*args, **kwargs):
        assert copy.exists()
        raise xsky.XSkyError('lvmskyml failed (exit 1): no map')

    monkeypatch.setattr(skyMethod.extinction, 'science_airmass_factors', lambda *a, **k: np.ones((NFIB, NPIX)))
    monkeypatch.setattr(skyMethod, 'science_airmass_copy', make_copy)
    monkeypatch.setattr(xsky, 'model_sha256', lambda data_dir: 'ab' * 32)
    monkeypatch.setattr(xsky, 'run_skyml', failing)
    _falls_back(sky_step, 'no map', sky_data_dir=str(tmp_path))
    assert not copy.parent.exists()


def test_skyml_falls_back_when_the_last_step_fails(sky_step, monkeypatch):
    """ cards collected before the error are dropped """
    def failing(product):
        raise KeyError('RELFLAGS')

    _fake_lvmskyml(monkeypatch, sky_step[2])
    monkeypatch.setattr(xsky, 'read_quality_cards', failing)
    _falls_back(sky_step, 'RELFLAGS', sky_data_dir=str(sky_step[2]))


@pytest.mark.parametrize('flags, reason', [
    (16777248, 'lvmskyml error: the nearest sky telescope is not usable'),  # with a warning, as in 60919
    (4, 'lvmskyml error: the predicted diffuse continuum is zero'),
    (64, 'lvmskyml error: error flag 64'),
])
def test_skyml_falls_back_when_lvmskyml_reports_an_error(sky_step, monkeypatch, flags, reason):
    """ the sky is not used; lvmskyml's product is kept, slimmed """
    _fake_lvmskyml(monkeypatch, sky_step[2])
    monkeypatch.setattr(xsky, 'read_quality_cards', lambda p: {'SKYMLREL': (flags, 'flags')})
    _falls_back(sky_step, reason, sky_data_dir=str(sky_step[2]))
    assert len(SLIMMED) == 1


@pytest.mark.parametrize('cards', [{}, {'SKYMLREL': (0, '')}, {'SKYMLREL': (-1, '')}, {'SKYMLREL': (100663296, '')}])
def test_warnings_are_no_errors(cards):
    assert xsky.reported_errors(cards) == ''


def test_skyml_fallback_reason_fits_in_the_header(sky_step, monkeypatch):
    """ a long message with color codes and non-ASCII characters still gives a valid card """
    def failing(*args, **kwargs):
        raise xsky.XSkyError('lvmskyml failed (exit 1): \x1b[37m  \x1b[39;49;00mNo such file \u2192 lsf ' + 'x' * 100)

    monkeypatch.setattr(xsky, 'model_sha256', lambda data_dir: 'ab' * 32)
    monkeypatch.setattr(xsky, 'run_skyml', failing)
    _falls_back(sky_step, 'lvmskyml failed (exit 1): No such file lsf', sky_data_dir=str(sky_step[2]))
    fits.Card('SKYFALLB', sky_step[0]._header['SKYFALLB']).verify('exception')


def test_unknown_method_is_refused(sky_step):
    with pytest.raises(ValueError, match='unknown sky method'):
        skyMethod.quick_sky_subtraction('in.fits', 'out.fits', skymethod='mlsky')


def test_sky_data_dir(monkeypatch, tmp_path):
    assert xsky.sky_data_dir(path=str(tmp_path)) == tmp_path.resolve()
    monkeypatch.setenv('LVM_MASTER_DIR', str(tmp_path))
    assert xsky.sky_data_dir('drp1.3.2-v2') == tmp_path / 'sky_models' / 'drp1.3.2-v2'
    with pytest.raises(xsky.XSkyError, match='no sky_model_version'):
        xsky.sky_data_dir()


def test_run_skyml_needs_data_and_model(tmp_path):
    with pytest.raises(xsky.XSkyError, match='no lvmskyml data bundle'):
        xsky.run_skyml('in.fits', tmp_path / 'out.fits', tmp_path)
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / 'bundle_manifest.json').write_text('{}')
    with pytest.raises(xsky.XSkyError, match='no sky model'):
        xsky.run_skyml('in.fits', tmp_path / 'out.fits', tmp_path)


def _sky_model(tmp_path):
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / 'bundle_manifest.json').write_text('{}')
    (tmp_path / 'model.pt').write_text('')


def test_run_skyml_runs_the_command_line(tmp_path, monkeypatch):
    _sky_model(tmp_path)
    monkeypatch.setattr(xsky.skygaia, 'cache_fiber_stars', lambda path: 'cache')
    out = tmp_path / 'anc' / xsky.PRODUCT_NAME.format(expnum=40650)
    calls = []

    def fake_run(command, env, cwd, **kwargs):
        calls.append((command, env, cwd))
        out.write_text('product')
        return xsky.subprocess.CompletedProcess(command, 0, stdout='INFO Published\n')

    monkeypatch.setattr(xsky.subprocess, 'run', fake_run)
    assert xsky.run_skyml('in.fits', out, tmp_path, jobs=3) == out
    command, env, cwd = calls[0]
    assert env['PYTHONPATH'].split(xsky.os.pathsep)[0].endswith('lvmdrp/external/lvmskyml/src')
    assert command[1:6] == ['-m', 'lvmskyml', '--sky-model', str(tmp_path), 'single']
    assert command[command.index('--nproc') + 1] == '3'
    assert command[command.index('--output') + 1] == str(out)
    assert '--gaia-dir' not in command and cwd == out.parent

    def failing_run(command, env, cwd, **kwargs):
        assert not out.exists()  # an old product is not taken for the new one
        return xsky.subprocess.CompletedProcess(command, 1, stdout='Traceback\nValueError: bad\n')

    monkeypatch.setattr(xsky.subprocess, 'run', failing_run)
    with pytest.raises(xsky.XSkyError, match='exit 1.*ValueError: bad'):
        xsky.run_skyml('in.fits', out, tmp_path)


def test_the_copy_of_lvmskyml():
    """ the copy says where it is from, and is complete, data files and the steps for a new model included """
    from lvmdrp.core.skygaia import LVMSKYML_DIR
    source = xsky.lvmskyml_source()
    assert source['repository'].endswith('sdss/lvmskyml') and len(source['commit']) == 40
    for name in ('LICENSE', 'README.md', 'src/lvmskyml/cli.py', 'src/lvmskyml/prediction/train.py', 'src/lvmskyml/medians/data/GAIA3_G.vot',
                 'src/lvmskyml/medians/data/lco_extinction.txt'):
        assert (LVMSKYML_DIR / name).is_file()


HEADER = {'SCIAM': 1.5, 'SKYEAM': 1.0, 'SKYWAM': 2.0}


def _own_airmass_product(monkeypatch):
    """ what lvmskyml gives for a model trained on sky rows at their own airmass """
    monkeypatch.setattr(xsky.extinction, 'extinction_curve', lambda wave: np.linspace(0.5, 0.1, NPIX))
    slitmap = Table({'telescope': TELESCOPES, 'orig_ifulabel': ['a', 'b', 'c', 'd']})
    k = np.linspace(0.5, 0.1, NPIX)
    factor = np.ones((NFIB, NPIX))
    factor[2], factor[3] = 10 ** (0.4 * k * -0.5), 10 ** (0.4 * k * 0.5)
    flux, sky = np.full((NFIB, NPIX), 10.0), np.full((NFIB, NPIX), 7.0)
    skyml = dict(sky=sky * factor, flux=(flux - sky) * factor, ivar=4.0 / factor**2, skyext='own')
    return skyml, flux, sky, slitmap


def test_sky_taken_back_to_the_science_airmass(monkeypatch):
    skyml, flux, sky, slitmap = _own_airmass_product(monkeypatch)
    xsky.to_science_airmass(skyml, flux, HEADER, slitmap, np.arange(NPIX))
    np.testing.assert_allclose(skyml['sky'], sky)
    np.testing.assert_allclose(skyml['ivar'], 4.0)


def test_a_change_of_airmass_convention_is_refused(monkeypatch):
    """ lvmskyml that leaves the sky rows as they are, but says they are at their own airmass """
    skyml, flux, sky, slitmap = _own_airmass_product(monkeypatch)
    skyml.update(sky=sky, flux=flux - sky)
    with pytest.raises(xsky.XSkyError, match='SkyE rows lvmskyml used differ'):
        xsky.to_science_airmass(skyml, flux, HEADER, slitmap, np.arange(NPIX))
    skyml['skyext'] = 'other'
    with pytest.raises(xsky.XSkyError, match='unknown airmass convention'):
        xsky.to_science_airmass(skyml, flux, HEADER, slitmap, np.arange(NPIX))


def test_model_sha256_checked_against_manifest(tmp_path):
    """ the model's checksum is returned, and a model that differs from its manifest is refused """
    import hashlib
    with pytest.raises(xsky.XSkyError, match='no sky model'):
        xsky.model_sha256(tmp_path)
    (tmp_path / 'model.pt').write_bytes(b'weights')
    sha = hashlib.sha256(b'weights').hexdigest()
    assert xsky.model_sha256(tmp_path) == sha  # no manifest: only logged
    (tmp_path / 'MANIFEST.yaml').write_text(f'version: v1\nmodel:\n  path: model.pt\n  sha256: {sha}\n')
    assert xsky.model_sha256(tmp_path) == sha
    (tmp_path / 'model.pt').write_bytes(b'other weights')
    with pytest.raises(xsky.XSkyError, match='differs from the checksum'):
        xsky.model_sha256(tmp_path)


def test_skyml_falls_back_on_changed_model(sky_step, monkeypatch):
    """ a model that differs from its manifest is not used """
    sky_dir = sky_step[2] / 'skydata'
    sky_dir.mkdir()
    (sky_dir / 'model.pt').write_bytes(b'changed')
    (sky_dir / 'MANIFEST.yaml').write_text('model:\n  sha256: ' + '0' * 64 + '\n')
    monkeypatch.setattr(xsky, 'run_skyml', lambda *a, **k: pytest.fail('lvmskyml run with a changed model'))
    _falls_back(sky_step, 'model.pt differs from the checksum', skymethod='skyml-block', sky_data_dir=str(sky_dir))



def test_failure_reason_is_the_cause():
    """ the reason is the error that lvmskyml's last traceback started from, not the lines printed after it """
    dealt_with = 'Traceback (most recent call last):\n  File "a.py", line 1\nOSError: not important\nworking\n'
    chain = ('Traceback (most recent call last):\n  File "a.py", line 2, in f\n    x()\n    ^^^\n'
             '\x1b[31mFileNotFoundError\x1b[0m: No IONEX map for MJD 60881\n\n'
             'The above exception was the direct cause of the following exception:\n\n'
             'Traceback (most recent call last):\n  File "b.py", line 3, in g\n    raise\n'
             'RuntimeError: the context could not be built\n')
    after = 'network ready\ncontext features: 42\n'
    assert xsky.failure_reason(dealt_with + chain + after) == (
        'FileNotFoundError: No IONEX map for MJD 60881 [then RuntimeError: the context could not be built]')
    assert xsky.failure_reason(dealt_with + after) == 'OSError: not important'
    assert xsky.failure_reason('one\n\ntwo\n') == 'one | two'
    assert xsky.failure_reason('') == ''


def test_standard_star_fibers_get_the_science_sky():
    """ acquired standards (Spec, fibstatus 0) get the median sky of the good Science fibers;
    flagged ones and every other fiber are left as they are """
    slitmap = Table({'telescope': ['Sci', 'Sci', 'Sci', 'SkyE', 'Spec', 'Spec'],
                     'fibstatus': [0, 0, 5, 0, 0, 5]})
    sky = np.array([[1.0, 2.0], [3.0, 4.0], [100.0, 100.0], [7.0, 7.0], [0.0, 0.0], [np.nan, np.nan]])
    out = skyMethod._standard_star_sky(sky, slitmap)
    np.testing.assert_array_equal(out[4], [2.0, 3.0])
    assert np.all(np.isnan(out[5]))
    np.testing.assert_array_equal(out[:4], sky[:4])
    assert sky[4, 0] == 0.0  # the input is not changed
    # no standards, or no good Science fibers: unchanged
    np.testing.assert_array_equal(skyMethod._standard_star_sky(sky[:4], slitmap[:4]), sky[:4])


def test_skyml_sframe_has_the_standard_sky(sky_step, monkeypatch):
    cframe, calls, tmp_path = sky_step
    cframe._slitmap = Table({'fiberid': np.arange(1, NFIB + 1), 'telescope': ['Sci', 'Sci', 'SkyE', 'Spec'],
                             'fibstatus': [0, 0, 0, 0]})
    sky, runs = _fake_lvmskyml(monkeypatch, tmp_path)
    sky[3] = 0.0  # lvmskyml gives the standard no sky
    data = cframe._data.copy()
    skyMethod.quick_sky_subtraction('in.fits', 'out.fits', skymethod='skyml-block', sky_data_dir=str(tmp_path / 'skydata'))
    made = Recorder.made.kwargs
    np.testing.assert_array_equal(made['sky'][3], np.median(sky[:2], axis=0))
    np.testing.assert_array_equal(made['data'][3], data[3] - np.median(sky[:2], axis=0))


def test_summary_cards(sky_step, monkeypatch):
    cframe, calls, tmp_path = sky_step
    sky, runs = _fake_lvmskyml(monkeypatch, tmp_path)
    sky[2] = 0.0  # a fiber lvmskyml gives no sky
    skyMethod.quick_sky_subtraction('in.fits', 'out.fits', skymethod='skyml-block', sky_data_dir=str(tmp_path / 'skydata'))
    assert cframe._header['SKYCHI2S'] == 758.614 and cframe._header['SKYCHI2E'] == 22.065
    assert 'SKYCHI2W' not in cframe._header  # not solved
    assert cframe._header['SKYNOSKY'] == 1
    assert cframe._header['SKYMLREL'] == 33554432 and cframe._header['GAIAFB'] is True


def _product(path):
    """ a small lvmskyml product: the repeated extensions and two of lvmskyml's own """
    qa = fits.BinTableHDU(Table({'telescope': ['Sci', 'SkyE', 'SkyW'], 'fit_status': ['Solved', 'Solved', 'Failed'],
                                 'reduced_chi2': [758.6, 22.1, np.nan], 't_o2': [180.0, 180.0, 180.0]}), name='MED_QA')
    hdus = [fits.PrimaryHDU(header=fits.Header({'EXPOSURE': 40650}))]
    hdus += [fits.ImageHDU(np.zeros((4, 6)), name=n) for n in ('FLUX', 'IVAR', 'MASK', 'SKY', 'LSF')]
    hdus += [fits.ImageHDU(np.arange(6.0), name='WAVE'), qa, fits.ImageHDU(np.ones((3, 6)), name='MED_FLUX')]
    hdus += [fits.BinTableHDU(Table({'fiberid': [1, 2]}), name='SLITMAP')]
    fits.HDUList(hdus).writeto(path)
    return path


def test_read_fit_quality(tmp_path):
    assert xsky.read_fit_quality(_product(tmp_path / 'p.fits')) == {'Sci': 758.6, 'SkyE': 22.1}
    fits.PrimaryHDU().writeto(tmp_path / 'empty.fits')
    assert xsky.read_fit_quality(tmp_path / 'empty.fits') == {}


def test_read_quality_cards(tmp_path):
    path = tmp_path / 'p.fits'
    header = fits.Header({'SKYMLREL': 67108864, 'GAIAFB': False, 'BUBBLE': 1, 'SKYEXT': 'OWN',
                          'CTXSUBS': 'ionosphere=UQRG-2d'})
    fits.PrimaryHDU(header=header).writeto(path)
    cards = xsky.read_quality_cards(path)
    assert {k: v for k, (v, _) in cards.items()} == {'SKYMLREL': 67108864, 'GAIAFB': False, 'BUBBLE': 1,
                                                       'CTXSUBS': 'ionosphere=UQRG-2d'}
    for key, (value, comment) in cards.items():  # the whole comment fits in the 80 characters of a card
        assert fits.Card(key, value, comment).image.rstrip().endswith(comment)
    assert all(len(comment) <= 47 for comment in xsky.QUALITY_CARDS.values())


def test_slim_product_keeps_lvmskyml_own_extensions(tmp_path):
    path = _product(tmp_path / 'p.fits')
    size = xsky.slim_product(path)
    with fits.open(path) as hdul:
        assert [h.name for h in hdul] == ['PRIMARY', 'MED_QA', 'MED_FLUX']
        assert hdul[0].header['EXPOSURE'] == 40650 and hdul['MED_FLUX'].data.sum() == 18
    assert size == path.stat().st_size and not (tmp_path / 'p.fits.tmp').exists()


@pytest.fixture
def row_convention(sky_step, monkeypatch):
    """A CFrame whose rows are corrected at their own telescope's airmass (#310)."""
    cframe, calls, tmp_path = sky_step
    factor = np.array([1.0, 1.0, 0.8, 1.25])[:, None] * np.ones(NPIX)
    monkeypatch.setattr(skyMethod.extinction, 'science_airmass_factors', lambda *a, **k: factor)
    copies = []

    def copy(in_cframe, to_sci, out_cframe):
        copies.append((in_cframe, out_cframe))
        os.makedirs(os.path.dirname(out_cframe), exist_ok=True)
        open(out_cframe, 'w').close()

    monkeypatch.setattr(skyMethod, 'science_airmass_copy', copy)
    return cframe, calls, tmp_path, factor, copies


def test_row_convention_per_telescope_method(row_convention):
    cframe, calls, tmp_path, factor, copies = row_convention
    data = cframe._data.copy()
    skyMethod.quick_sky_subtraction('in.fits', 'out.fits', skymethod='farlines_nearcont')
    # the sky (3.0, at the Science airmass) is taken back to each row's own airmass
    made = Recorder.made.kwargs
    np.testing.assert_allclose(made['sky'], 3.0 / factor)
    np.testing.assert_allclose(made['data'], data - 3.0 / factor)
    np.testing.assert_allclose(made['error'], np.sqrt((0.5 * factor) ** 2 + 0.1 ** 2) / factor)
    assert copies == [('in.fits', str(tmp_path / skyMethod.SCIENCE_AIRMASS_DIR / 'in.fits'))]
    assert not (tmp_path / skyMethod.SCIENCE_AIRMASS_DIR / 'in.fits').exists()  # the copy is removed


def test_row_convention_skyml_reads_the_copy(row_convention, monkeypatch):
    cframe, calls, tmp_path, factor, copies = row_convention
    sky, runs = _fake_lvmskyml(monkeypatch, tmp_path)
    data = cframe._data.copy()
    product = dict(xsky.read_skyml(None), flux=data * factor - sky)
    monkeypatch.setattr(xsky, 'read_skyml', lambda p: product)
    skyMethod.quick_sky_subtraction('in.fits', 'out.fits', skymethod='skyml-block',
                                    sky_data_dir=str(tmp_path / 'skydata'))
    assert runs[0][0] == copies[0][1]  # lvmskyml sees every row at the Science airmass
    made = Recorder.made.kwargs
    np.testing.assert_allclose(made['sky'], sky / factor)
    np.testing.assert_allclose(made['data'], data - sky / factor)


def test_science_airmass_copy(tmp_path):
    flux = np.full((NFIB, NPIX), 2.0, dtype=np.float32)
    ivar = np.full((NFIB, NPIX), 4.0, dtype=np.float32)
    lsf = np.ones((NFIB, NPIX), dtype=np.float32)
    header = fits.Header({'EXTAMCON': 'ROW', 'SCIAM': 1.5})
    fits.HDUList([fits.PrimaryHDU(header=header), fits.ImageHDU(flux, name='FLUX'), fits.ImageHDU(ivar, name='IVAR'),
                  fits.ImageHDU(lsf, name='LSF')]).writeto(tmp_path / 'in.fits')
    factor = np.array([1.0, 1.0, 0.8, 1.25])[:, None] * np.ones(NPIX)
    skyMethod.science_airmass_copy(str(tmp_path / 'in.fits'), factor, str(tmp_path / 'sub' / 'in.fits'))
    with fits.open(tmp_path / 'sub' / 'in.fits') as hdus:
        np.testing.assert_allclose(hdus['FLUX'].data, 2.0 * factor)
        np.testing.assert_allclose(hdus['IVAR'].data, 4.0 / factor**2, rtol=1e-6)
        np.testing.assert_array_equal(hdus['LSF'].data, lsf)
        assert 'EXTAMCON' not in hdus[0].header and hdus[0].header['SCIAM'] == 1.5
        assert hdus['FLUX'].data.dtype.kind == 'f' and hdus['FLUX'].data.dtype.itemsize == 4


def test_the_removed_skyml_method_is_refused(sky_step):
    with pytest.raises(ValueError, match='unknown sky method'):
        skyMethod.quick_sky_subtraction('in.fits', 'out.fits', skymethod='skyml')


@pytest.mark.parametrize('cards, flagged, checked', [
    ({'CTXSUBS': ('ionex: IRI', 'substitutes')}, True, True),
    ({'CTXSUBS': ('none', 'substitutes')}, False, True),
    ({}, False, False),  # not reported by lvmskyml
    ({'CTXSUBS': ('ionex: IRI', 'substitutes'), 'SKYMLREL': (4, 'flags')}, False, False),  # its sky is not used
])
def test_substitutes_for_outside_data_are_flagged(sky_step, monkeypatch, cards, flagged, checked):
    cframe, calls, tmp_path = sky_step
    _fake_lvmskyml(monkeypatch, tmp_path)
    monkeypatch.setattr(xsky, 'read_quality_cards', lambda p: cards)
    skyMethod.quick_sky_subtraction('in.fits', 'out.fits', skymethod='skyml-block', sky_data_dir=str(tmp_path / 'skydata'))
    flags, checks = quality.read(cframe._header)
    assert (ExposureQuality.SKYINPUT in flags, ExposureQuality.SKYINPUT in checks) == (flagged, checked)
    assert (ExposureQuality.SKYFALLBACK in flags) == ('SKYMLREL' in cards)
