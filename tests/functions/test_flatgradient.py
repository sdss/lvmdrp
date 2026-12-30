# encoding: utf-8
"""Tests of the sky-line measurement of the large-scale flat-field error (flatgradient)."""

import os

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from lvmdrp.utils.stopped import ReductionStopped
from lvmdrp.utils.bitmask import ChannelQuality
from lvmdrp.core.rss import RSS
from lvmdrp.functions import flatgradient as fg
from lvmdrp.qa import quality

# the plane and factors put into the synthetic frames
GX, GY = 6.0, -3.0
FACTORS = np.array([1.03, 1.00, 0.97])
WAVE = np.arange(3600.0, 9800.0, 0.5)


def _positions(n, rng, radius=15.0):
    """Random fiber positions in a disk of `radius` mm."""
    r = radius * np.sqrt(rng.uniform(size=n))
    t = rng.uniform(0, 2 * np.pi, size=n)
    return r * np.cos(t), r * np.sin(t)


def _throughput(x, y, spec, gx=GX, gy=GY, factors=FACTORS):
    return factors[spec - 1] * (1 + (gx * x + gy * y) / 1000)


def _line_centers():
    centers = [c for c, _ in fg.SKYLINES.values()]
    centers += [0.5 * sum(window) for _, window, _ in fg.HELDOUT_LINES.values()]
    return centers


def _spectra(throughput, rng, noise=0.002):
    """Continuum of 1 plus Gaussian sky lines, all scaled by the throughput of each fiber."""
    spec = np.ones((throughput.size, WAVE.size))
    for c in _line_centers():
        spec += 20.0 * np.exp(-0.5 * ((WAVE - c) / 1.0) ** 2)
    spec *= throughput[:, None]
    return spec * (1 + noise * rng.standard_normal(spec.shape))


@pytest.fixture
def frame():
    """A synthetic channel-combined frame: 1200 science fibers, 60 fibers in each sky IFU."""
    rng = np.random.default_rng(42)
    nsci, nsky = 1200, 60
    xs, ys = _positions(nsci, rng)
    spec_sci = np.repeat([1, 2, 3], nsci // 3)
    spec_sky = np.tile([1, 2, 3], nsky // 3)
    xk, yk = _positions(nsky, rng, radius=1.0)
    telescope = np.array(['Sci'] * nsci + ['SkyE'] * nsky + ['SkyW'] * nsky)
    x = np.concatenate([xs, xk, xk])
    y = np.concatenate([ys, yk, yk])
    spec = np.concatenate([spec_sci, spec_sky, spec_sky])
    # the sky IFUs see the factors, but not the plane across the science IFU
    thr = np.where(telescope == 'Sci', _throughput(x, y, spec), FACTORS[spec - 1])
    flux = _spectra(thr, rng)
    # a few bright stars in the science IFU, which must be rejected
    stars = rng.choice(nsci, 15, replace=False)
    flux[stars] += 30.0
    slitmap = Table({'telescope': telescope, 'fibstatus': np.zeros(x.size, dtype=int),
                     'spectrographid': spec, 'xpmm': x, 'ypmm': y})
    return flux, slitmap


def test_line_flux_removes_continuum():
    wave = np.arange(5500.0, 5650.0, 0.5)
    area = 12.0
    flux = 3.0 + area / np.sqrt(2 * np.pi) * np.exp(-0.5 * ((wave - 5577.35) / 1.0) ** 2)
    z = fg.line_flux(flux[None, :], wave, (5573.35, 5581.35), fg.SKYLINES['b'][1])
    assert z[0] == pytest.approx(area, rel=0.01)


def test_line_flux_nan_in_window():
    wave = np.arange(5500.0, 5650.0, 0.5)
    flux = np.ones((2, wave.size))
    flux[1, np.argmin(np.abs(wave - 5577.0))] = np.nan
    z = fg.line_flux(flux, wave, (5573.35, 5581.35), fg.SKYLINES['b'][1])
    assert np.isfinite(z[0]) and np.isnan(z[1])


def test_star_mask_flags_bright_fibers():
    rng = np.random.default_rng(1)
    flux = 1 + 0.01 * rng.standard_normal((500, WAVE.size))
    flux[[3, 77, 400]] += 50.0
    mask = fg.star_mask(flux, WAVE, 'r')
    assert mask[[3, 77, 400]].all()
    assert mask.mean() < 0.1


def test_star_mask_with_throughput():
    # a strong gradient: without the throughput, the percentile cut rejects fibers by position
    rng = np.random.default_rng(2)
    x, y = _positions(1000, rng)
    thr = 1 + 30 * x / 1000
    flux = thr[:, None] * (1 + 0.005 * rng.standard_normal((1000, WAVE.size)))
    flux[[5, 50, 500]] += 50.0
    plain = fg.star_mask(flux, WAVE, 'b')
    flat = fg.star_mask(flux, WAVE, 'b', throughput=thr)
    assert plain[[5, 50, 500]].all() and flat[[5, 50, 500]].all()
    others = np.ones(1000, dtype=bool)
    others[[5, 50, 500]] = False
    # rejected non-stars: at the IFU edges without the throughput, anywhere with it
    assert np.mean(np.abs(x[plain & others])) > 10
    assert abs(np.mean(x[flat & others])) < 2


def test_fit_plane_recovers_plane_and_factors():
    rng = np.random.default_rng(2)
    x, y = _positions(1500, rng)
    spec = rng.integers(1, 4, size=1500)
    z = 50.0 * _throughput(x, y, spec) * (1 + 0.01 * rng.standard_normal(1500))
    r = fg.fit_plane(x, y, z, spec)
    assert r['gx'] == pytest.approx(GX, abs=0.1)
    assert r['gy'] == pytest.approx(GY, abs=0.1)
    assert [r['f1'], r['f2'], r['f3']] == pytest.approx(list(FACTORS / FACTORS.mean()), abs=0.002)
    assert r['rms'] == pytest.approx(1.0, abs=0.2)
    assert r['n'] > 1450


def test_fit_plane_clips_outliers():
    rng = np.random.default_rng(3)
    x, y = _positions(1500, rng)
    spec = rng.integers(1, 4, size=1500)
    z = 50.0 * _throughput(x, y, spec) * (1 + 0.01 * rng.standard_normal(1500))
    bad = rng.choice(1500, 20, replace=False)
    z[bad] *= 3.0
    r = fg.fit_plane(x, y, z, spec)
    assert r['gx'] == pytest.approx(GX, abs=0.1)
    assert r['gy'] == pytest.approx(GY, abs=0.1)
    assert r['n'] <= 1480


def test_fit_plane_too_few_fibers():
    rng = np.random.default_rng(4)
    x, y = _positions(50, rng)
    assert fg.fit_plane(x, y, np.ones(50), np.ones(50, dtype=int)) is None


def test_fit_plane_without_a_spectrograph():
    """ a masked camera leaves its factor undetermined, so there is no result """
    rng = np.random.default_rng(5)
    x, y = _positions(1500, rng)
    spec = rng.integers(1, 4, size=1500)
    z = 50.0 * _throughput(x, y, spec) * (1 + 0.01 * rng.standard_normal(1500))
    assert fg.fit_plane(x, y, z, spec) is not None
    for lost in (1, 2, 3):
        assert fg.fit_plane(x, y, np.where(spec == lost, np.nan, z), spec) is None


def test_sky_fiber_factors():
    rng = np.random.default_rng(5)
    spec = np.tile([1, 2, 3], 20)
    z = 10.0 * FACTORS[spec - 1] * (1 + 0.005 * rng.standard_normal(spec.size))
    r = fg.sky_fiber_factors(z, spec)
    assert [r['f1'], r['f2'], r['f3']] == pytest.approx(list(FACTORS / FACTORS.mean()), abs=0.005)
    assert r['n'] == spec.size
    assert fg.sky_fiber_factors(z[:9], spec[:9]) is None


def test_measure_skyline_planes(frame):
    flux, slitmap = frame
    res = fg.measure_skyline_planes(flux, WAVE, slitmap)
    for key in ('b', 'r', 'z', 'r_oh', 'z_oh'):
        assert res[key]['gx'] == pytest.approx(GX, abs=0.1), key
        assert res[key]['gy'] == pytest.approx(GY, abs=0.1), key
        assert res[key]['f1'] / res[key]['f3'] == pytest.approx(FACTORS[0] / FACTORS[2], abs=0.003)
        # the bright stars are not fitted
        assert res[key]['n'] <= 1185
    for key in ('skye_b', 'skye_r', 'skye_z', 'skyw_b', 'skyw_r', 'skyw_z'):
        assert res[key]['f1'] / res[key]['f3'] == pytest.approx(FACTORS[0] / FACTORS[2], abs=0.005)


def test_measure_skyline_planes_options(frame):
    flux, slitmap = frame
    res = fg.measure_skyline_planes(flux, WAVE, slitmap, heldout=False, sky_fibers=False)
    assert set(res) == {'b', 'r', 'z'}


def test_skyline_plane_cards(frame):
    flux, slitmap = frame
    res = fg.measure_skyline_planes(flux, WAVE, slitmap)
    res['r_oh'] = None
    cards = {kw: (value, comment) for kw, value, comment in fg.skyline_plane_cards(res)}
    assert cards['HIERARCH SKYPLANE Z GX'][0] == pytest.approx(GX, abs=0.1)
    assert cards['HIERARCH SKYPLANE SKYE B F1'][0] == pytest.approx(res['skye_b']['f1'], abs=1e-5)
    assert np.isnan(cards['HIERARCH SKYPLANE ROH GX'][0])
    assert cards['HIERARCH SKYPLANE ROH N'][0] == 0
    assert len(cards) == 5 * 7 + 6 * 4


def test_measure_cframe_writes_header(frame):
    flux, slitmap = frame
    rss = RSS(data=flux, wave=WAVE, slitmap=slitmap, header=fits.Header())
    res = fg.measure_cframe(rss)
    assert rss._header['HIERARCH SKYPLANE Z GY'] == pytest.approx(res['z']['gy'], abs=1e-5)
    assert rss._header['HIERARCH SKYPLANE ZOH N'] == res['z_oh']['n']


def test_measure_cframe_leaves_out_masked_pixels(frame):
    # cosmic rays in the 8399 window of fibers on one side of the IFU, masked: they must not count
    flux, slitmap = frame
    clean = fg.measure_skyline_planes(flux, WAVE, slitmap)['z']
    flux = flux.copy()
    mask = np.zeros(flux.shape, dtype=bool)
    sci = np.flatnonzero((np.asarray(slitmap['telescope']) == 'Sci') & (np.asarray(slitmap['xpmm']) > 5))[:60]
    pix = np.flatnonzero(np.abs(WAVE - 8399.18) < 1.0)
    flux[np.ix_(sci, pix)] += 3.0
    mask[np.ix_(sci, pix)] = True
    rss = RSS(data=flux, mask=mask, wave=WAVE, slitmap=slitmap, header=fits.Header())
    res = fg.measure_cframe(rss)
    assert res['z']['gx'] == pytest.approx(clean['gx'], abs=0.05)
    assert res['z']['n'] <= clean['n'] - 50
    # the frame itself is not changed
    assert np.isfinite(rss._data[np.ix_(sci, pix)]).all()


def test_measure_cframe_needs_1d_wave(frame):
    flux, slitmap = frame
    rss = RSS(data=flux, wave=np.tile(WAVE, (flux.shape[0], 1)), slitmap=slitmap, header=fits.Header())
    with pytest.raises(ValueError):
        fg.measure_cframe(rss)


def test_measure_cframe_failure_does_not_raise(frame):
    flux, slitmap = frame
    rss = RSS(data=flux, wave=np.tile(WAVE, (flux.shape[0], 1)), slitmap=slitmap, header=fits.Header())
    assert fg.measure_cframe(rss, raise_errors=False) is None
    assert 'HIERARCH SKYPLANE Z GX' not in rss._header


def test_skyline_plane_columns_match_cards(frame):
    flux, slitmap = frame
    res = fg.measure_skyline_planes(flux, WAVE, slitmap)
    keywords = {kw.replace('HIERARCH ', '') for kw, _, _ in fg.skyline_plane_cards(res)}
    columns = fg.skyline_plane_columns()
    assert set(columns.values()) == keywords
    assert columns['skyplane_z_gx'] == 'SKYPLANE Z GX'
    assert columns['skyplane_skyw_r_f3'] == 'SKYPLANE SKYW R F3'


# ------------------------------------------------------------------ the model of the flat-field error
EPOCHS = (60000, 60100)
# true coefficients: per epoch (constant, drift t1) and shared (focus, sinK), per component
TRUE = {'f1': {'c0': (1.0, 1.5), 't1': (0.3, -0.2), 'focus': 0.4, 'sinK': 0.2},
        'f2': {'c0': (-0.5, -1.0), 't1': (0.0, 0.1), 'focus': -0.1, 'sinK': -0.3},
        'gx': {'c0': (4.0, 6.0), 't1': (0.5, 0.3), 'focus': 1.0, 'sinK': 1.2},
        'gy': {'c0': (2.0, 3.0), 't1': (-0.4, 0.6), 'focus': -4.0, 'sinK': 0.8}}


def _true_component(comp, mjd, focus, kmir, epoch):
    i = (np.asarray(epoch) == EPOCHS[1]).astype(int)
    lo = np.where(i == 1, 60100.0, 60000.0)
    u = 2 * (mjd - lo) / 90.0 - 1
    c = TRUE[comp]
    return (np.choose(i, c['c0']) + np.choose(i, c['t1']) * u + c['focus'] * (focus - fg.FOCUS0)
            + c['sinK'] * np.sin(np.radians(kmir)))


def _drpall(n=1500, seed=7, noise=0.05):
    """A synthetic drpall table: exposures in two epochs, measured planes from the known model."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    epoch = rng.choice(EPOCHS, n)
    mjd = epoch + rng.uniform(0, 90, n)
    focus = rng.normal(35.3, 0.3, n)
    kmir = rng.uniform(-120, 120, n)
    d = {'expnum': np.arange(n), 'mjd': mjd, 'exptime': np.full(n, 900.0), 'drpqual': np.zeros(n, int),
         'sci_focpos': focus, 'sci_kmpos': kmir}
    for ch in 'brz':
        F1 = _true_component('f1', mjd, focus, kmir, epoch) + noise * rng.standard_normal(n)
        F2 = _true_component('f2', mjd, focus, kmir, epoch) + noise * rng.standard_normal(n)
        F = np.column_stack([F1, F2, -F1 - F2])
        for k in range(3):
            d[f'skyplane_{ch}_f{k + 1}'] = 1 + F[:, k] / 100
        for comp in ('gx', 'gy'):
            d[f'skyplane_{ch}_{comp}'] = _true_component(comp, mjd, focus, kmir, epoch) + noise * rng.standard_normal(n)
        d[f'skyplane_{ch}_n'] = np.full(n, 1550)
    return pd.DataFrame(d)


def test_model_design():
    mjd = np.array([60010.0, 60150.0])
    A, names = fg.model_design(mjd, np.array([35.5, 35.0]), np.array([0.0, 90.0]), np.array(EPOCHS),
                               {60000: (60000.0, 60090.0), 60100: (60100.0, 60190.0)})
    assert A.shape == (2, 2 * len(fg.EPOCH_TERMS) + len(fg.SHARED_TERMS))
    assert names[:4] == ['c0_60000', 't1_60000', 't2_60000', 't3_60000']
    assert A[0, names.index('c0_60000')] == 1 and A[0, names.index('c0_60100')] == 0
    assert A[1, names.index('focus_hinge')] == pytest.approx(0.5)
    assert A[1, names.index('sinK')] == pytest.approx(1.0)


def test_fit_flat_model_recovers_model():
    table = _drpall()
    model = fg.fit_flat_model(table, EPOCHS)
    for ch in 'brz':
        assert sum(model['nexp'][ch].values()) == len(table)
        for comp in ('f1', 'f2', 'gx', 'gy'):
            c = model['coeffs'][ch][comp]
            assert c['focus'] == pytest.approx(TRUE[comp]['focus'], abs=0.03)
            assert c['sinK'] == pytest.approx(TRUE[comp]['sinK'], abs=0.03)
            assert c['cosK'] == pytest.approx(0.0, abs=0.03)
    # the predictions match the true model (the drift ranges come from the data, not exactly 90 days)
    mjd = table['mjd'].to_numpy()
    epoch = fg.assign_epochs(mjd, EPOCHS)
    A, names = fg.model_design(mjd, table['sci_focpos'].to_numpy(), table['sci_kmpos'].to_numpy(), epoch,
                               model['ranges'])
    for comp in ('gx', 'gy', 'f1'):
        pred = A @ np.array([model['coeffs']['z'][comp][n] for n in names])
        true = _true_component(comp, mjd, table['sci_focpos'].to_numpy(), table['sci_kmpos'].to_numpy(), epoch)
        assert np.max(np.abs(pred - true)) < 0.05


def _true_shared():
    """The true shared terms of the synthetic model, as fit_flat_model takes them to hold fixed."""
    out = {}
    for ch in 'brz':
        out[ch] = {}
        for comp in fg.MODEL_COMPONENTS:
            c = TRUE.get(comp, {})
            f3 = comp == 'f3'
            out[ch][comp] = {t: 0.0 for t in fg.SHARED_TERMS}
            for t in ('focus', 'sinK'):
                out[ch][comp][t] = (-TRUE['f1'][t] - TRUE['f2'][t]) if f3 else c.get(t, 0.0)
    return out


def test_fit_flat_model_shared_fixed():
    # a few exposures per epoch: the epoch constants alone, with the shared terms held at the truth
    table = _drpall(n=120, seed=3)
    shared = _true_shared()
    model = fg.fit_flat_model(table, EPOCHS, shared=shared, epoch_terms=('c0', 't1'))
    assert model['shared_fixed']
    for ch in 'brz':
        c = model['coeffs'][ch]
        assert c['gy']['focus'] == TRUE['gy']['focus'] and c['gx']['sinK'] == TRUE['gx']['sinK']
        for i, e in enumerate(EPOCHS):
            # the drift is centred on the data range, close to 0..90 days; constant within the noise
            assert c['gx'][f'c0_{e}'] == pytest.approx(TRUE['gx']['c0'][i], abs=0.1)
            assert c['gy'][f't1_{e}'] == pytest.approx(TRUE['gy']['t1'][i], abs=0.1)
            assert c['gx'][f't2_{e}'] == 0.0 and c['gx'][f't3_{e}'] == 0.0
    # held at wrong shared terms, the constants absorb what they can't describe
    wrong = _true_shared()
    for ch in 'brz':
        wrong[ch]['gy']['focus'] = 0.0
    m2 = fg.fit_flat_model(table, EPOCHS, shared=wrong, epoch_terms=('c0',))
    assert m2['coeffs']['z']['gy']['focus'] == 0.0


def test_read_shared_terms_and_write(tmp_path):
    table = _drpall()
    model = fg.fit_flat_model(table, EPOCHS)
    files = {}
    for ch in 'brz':
        files[ch] = str(tmp_path / f'lvm-mfiberflat_gradient-{ch}.fits')
        fg.write_flat_model(model, EPOCHS[0], ch, files[ch])
    shared = fg.read_shared_terms(files)
    assert shared['z']['gy']['focus'] == pytest.approx(model['coeffs']['z']['gy']['focus'])
    assert set(shared['b']['f1']) == set(fg.SHARED_TERMS)
    m = fg.fit_flat_model(_drpall(n=200, seed=5), EPOCHS, shared=shared, epoch_terms=('c0',))
    m['shared_from'] = '/some/models'
    out = str(tmp_path / 'fixed-z.fits')
    fg.write_flat_model(m, EPOCHS[1], 'z', out)
    hdr = fits.getheader(out)
    assert hdr['SHAREDFX'] is True and hdr['SHAREDFR'] == '/some/models'
    assert fg.read_flat_model(out)['coeffs']['gy']['t1'] == 0.0


def test_find_flat_models_calibration_epochs(tmp_path, monkeypatch):
    from lvmdrp.utils import paths as lpaths
    calls = {}

    def fake(mjd, **kwargs):
        calls.update(kwargs)
        return {'fiberflat_gradient': {ch: str(tmp_path / f'lvm-mfiberflat_gradient-{ch}.fits') for ch in 'brz'}}

    monkeypatch.setattr(lpaths, 'get_calib_paths', fake)
    assert fg.find_flat_models(60516, epochs_kind='calibration') == {}
    for ch in 'brz':
        (tmp_path / f'lvm-mfiberflat_gradient-{ch}.fits').write_text('')
    assert len(fg.find_flat_models(60516, epochs_kind='calibration')) == 3
    assert 'epochs' not in calls
    with pytest.raises(ValueError):
        fg.find_flat_models(60516, epochs_kind='nightly')


def test_model_targets_add_the_correction_back():
    """What was applied to the lvmFrames is added to what is left: the error of the flats alone."""
    table = _drpall()
    expected = fg.model_targets(table, 'z')
    applied = np.arange(len(table)) % 2 == 0
    # half of the exposures corrected with 1.5, -0.5, -1.0 % and 2, -1 %/10 mm: the sky lines show the rest
    corr = dict(zip(fg.MODEL_COMPONENTS, (1.5, -0.5, -1.0, 2.0, -1.0)))
    table = table.copy()
    table['ffcorr_applied'] = np.where(applied, 1.0, 0.0)
    for comp, value in corr.items():
        table[f'ffcorr_z_{comp}'] = np.where(applied, value, -999.0)
        left = np.asarray(table[f'skyplane_z_{comp}'], dtype=float)
        rest = left / (1 + value / 100) if comp.startswith('f') else left - value
        table[f'skyplane_z_{comp}'] = np.where(applied, rest, left)
    np.testing.assert_allclose(fg.model_targets(table, 'z'), expected, atol=1e-8)


def test_select_exposures():
    table = _drpall(n=300)
    table.loc[0, 'drpqual'] = 1
    table.loc[1, 'exptime'] = 100.0
    table.loc[2, 'sci_focpos'] = -999.0
    table.loc[3, 'skyplane_z_gx'] = -999.9
    table.loc[4, 'skyplane_z_gy'] += 50.0
    table.loc[5, 'skyplane_z_n'] = 500
    keep = fg.select_exposures(table, 'z', fg.assign_epochs(table['mjd'], EPOCHS))
    assert not keep[:6].any()
    assert keep[6:].mean() > 0.97
    # flags of the flux calibration leave an exposure in; saturation, in any channel, does not
    table['drpqual'] = 1
    for ch in 'brz':
        table[f'drpqual_{ch}'] = ChannelQuality.FLUXCALFALLBACK.value
    table.loc[0, 'drpqual_r'] |= ChannelQuality.SATURATED.value
    again = fg.select_exposures(table, 'z', fg.assign_epochs(table['mjd'], EPOCHS))
    assert not again[0]
    assert (again[1:] == keep[1:]).all()


def test_fit_flat_model_too_few_exposures():
    with pytest.raises(ValueError):
        fg.fit_flat_model(_drpall(n=12), EPOCHS)


def test_write_read_evaluate(tmp_path):
    table = _drpall()
    model = fg.fit_flat_model(table, EPOCHS, channels='z')
    path = tmp_path / 'lvm-mfiberflat_gradient-z.fits'
    fg.write_flat_model(model, EPOCHS[1], 'z', str(path), drpver='test')
    m = fg.read_flat_model(str(path))
    assert m['channel'] == 'z' and m['epoch'] == EPOCHS[1]
    assert m['range'] == model['ranges'][EPOCHS[1]]
    assert fits.getheader(str(path))['DRPVER'] == 'test'
    mjd, focus, kmir = 60150.0, 35.1, 40.0
    A, names = fg.model_design(np.array([mjd]), np.array([focus]), np.array([kmir]), np.array([EPOCHS[1]]),
                               model['ranges'])
    val = fg.evaluate_flat_model(m, mjd, focus, kmir)
    for comp in fg.MODEL_COMPONENTS:
        assert val[comp] == pytest.approx(float(A[0] @ [model['coeffs']['z'][comp][n] for n in names]), abs=1e-9)
    assert val['gx'] == pytest.approx(_true_component('gx', mjd, focus, kmir, EPOCHS[1]), abs=0.05)
    # the drift is held at its end value beyond the range of the data
    hi = m['range'][1]
    assert fg.evaluate_flat_model(m, hi + 50, focus, kmir) == fg.evaluate_flat_model(m, hi, focus, kmir)


def test_create_flat_models(tmp_path):
    drpall = str(tmp_path / 'drpall-test.h5')
    _drpall().to_hdf(drpall, key='summary', format='table')
    out = tmp_path / 'models'
    paths = fg.create_flat_models(drpall, EPOCHS, drpver='test', out_dir=str(out), dry_run=True)
    assert len(paths) == 6 and not out.exists()
    paths = fg.create_flat_models(drpall, EPOCHS, drpver='test', out_dir=str(out))
    assert paths[(EPOCHS[0], 'b')] == str(out / str(EPOCHS[0]) / 'lvm-mfiberflat_gradient-b.fits')
    assert all(os.path.exists(p) for p in paths.values())
    # how each model was made is recorded in its file
    hdr = fits.getheader(paths[(EPOCHS[0], 'b')])
    assert hdr['DRPALL'] == drpall[-68:]
    assert hdr['EPTERMS'] == ','.join(fg.EPOCH_TERMS) and hdr['MINEXP'] == 300.0
    for key in ('FITDATE', 'LVMDRP', 'LVMCORE'):
        assert hdr[key]
    assert len(hdr['MODELID']) == 12
    assert fg.read_flat_model(paths[(EPOCHS[0], 'b')])['modelid'] == hdr['MODELID']


def test_model_id_tells_models_apart():
    table = _drpall()
    model = fg.fit_flat_model(table, EPOCHS, channels='bz')
    terms = list(fg.EPOCH_TERMS) + list(fg.SHARED_TERMS)
    source = [f'{t}_{EPOCHS[0]}' if t in fg.EPOCH_TERMS else t for t in terms]
    ident = fg.model_id(EPOCHS[0], 'z', terms, model['coeffs']['z'], source)
    assert ident == fg.model_id(EPOCHS[0], 'z', terms, model['coeffs']['z'], source)
    assert ident != fg.model_id(EPOCHS[0], 'b', terms, model['coeffs']['b'], source)
    refit = fg.fit_flat_model(table.iloc[5:], EPOCHS, channels='z')
    assert ident != fg.model_id(EPOCHS[0], 'z', terms, refit['coeffs']['z'], source)


def test_correction_columns_record_the_model():
    cols = fg.correction_columns()
    for prefix in ('ffcorr', 'flatgrad'):
        for ch in 'brz':
            assert cols[f'{prefix}_{ch}_file'][1] == 'str'
            assert cols[f'{prefix}_{ch}_modelid'] == (f'{prefix.upper()} {ch.upper()} MODELID', 'str')


# ------------------------------------------------------------------ applying the model to a frame
def _constant_model(channel, gx, gy, factors=FACTORS, epoch=60000):
    """A model that predicts the same factors and plane for every exposure."""
    f = 100 * (np.asarray(factors) / np.mean(factors) - 1)
    coeffs = {comp: {t: 0.0 for t in fg.EPOCH_TERMS + fg.SHARED_TERMS} for comp in fg.MODEL_COMPONENTS}
    for comp, v in zip(fg.MODEL_COMPONENTS, (f[0], f[1], f[2], gx, gy)):
        coeffs[comp]['c0'] = v
    return {'channel': channel, 'epoch': epoch, 'range': (60000.0, 60090.0), 'focus0': fg.FOCUS0,
            'coeffs': coeffs}


def _cframe(frame, header=None, gx_z=None):
    """An RSS from the synthetic frame, with the header values the correction needs.

    With `gx_z`, the science fibers redward of 7600 A get a different x slope, so b and z disagree.
    """
    flux, slitmap = frame
    flux = flux.copy()
    if gx_z is not None:
        sci = np.asarray(slitmap['telescope']) == 'Sci'
        x, y = np.asarray(slitmap['xpmm'])[sci], np.asarray(slitmap['ypmm'])[sci]
        spec = np.asarray(slitmap['spectrographid'])[sci]
        red = WAVE > 7600
        flux[np.ix_(sci, red)] *= (_throughput(x, y, spec, gx=gx_z) / _throughput(x, y, spec))[:, None]
    hdr = fits.Header({'MJD': 60050, 'TESCIFO': 35.4, 'TESCIKM': 10.0})
    if header:
        hdr.update(header)
    return RSS(data=flux, error=0.01 * flux, wave=WAVE, slitmap=slitmap, header=hdr)


def test_channel_weights():
    w = fg.channel_weights(WAVE)
    assert np.allclose(w['b'] + w['r'] + w['z'], 1.0)
    assert w['b'][WAVE < 5000].min() == 1 and w['r'][(WAVE > 6000) & (WAVE < 7000)].min() == 1
    assert w['z'][WAVE > 8000].min() == 1


def test_fiber_throughput():
    rng = np.random.default_rng(8)
    x, y = _positions(500, rng)
    spec = rng.integers(1, 4, size=500)
    k = fg.fiber_throughput(FACTORS, GX, GY, x, y, spec)
    assert np.mean(k) == pytest.approx(1.0)
    assert np.allclose(k / _throughput(x, y, spec), np.mean(_throughput(x, y, spec)) ** -1)


def test_apply_flat_models_removes_the_plane(frame):
    rss = _cframe(frame)
    sky = rss._data[np.asarray(rss._slitmap['telescope']) != 'Sci'].copy()
    models = {ch: _constant_model(ch, GX, GY) for ch in 'brz'}
    res = fg.apply_flat_models(rss, models, model_files={'z': '/x/lvm-mfiberflat_gradient-z.fits'})
    assert res['model']['z']['gx'] == pytest.approx(GX)
    after = fg.measure_skyline_planes(rss._data, WAVE, rss._slitmap, sky_fibers=False)
    for key in ('b', 'r', 'z', 'z_oh'):
        assert abs(after[key]['gx']) < 0.1 and abs(after[key]['gy']) < 0.1, key
        assert after[key]['f1'] == pytest.approx(after[key]['f3'], abs=0.002)
    # the sky fibers are not changed; the record is in the header
    assert np.array_equal(rss._data[np.asarray(rss._slitmap['telescope']) != 'Sci'], sky)
    assert rss._header['HIERARCH FLATGRAD APPLIED'] is True
    assert rss._header['HIERARCH FLATGRAD Z GX'] == pytest.approx(GX)
    assert rss._header['HIERARCH FLATGRAD Z FILE'] == 'lvm-mfiberflat_gradient-z.fits'
    assert rss._header['HIERARCH FLATGRAD DIRECT'] is False


def test_apply_flat_models_scales_the_error(frame):
    rss = _cframe(frame)
    ratio = rss._error / rss._data
    fg.apply_flat_models(rss, {ch: _constant_model(ch, GX, GY) for ch in 'brz'})
    assert np.allclose(rss._error / rss._data, ratio)


def test_apply_flat_models_only_once(frame):
    rss = _cframe(frame)
    models = {ch: _constant_model(ch, GX, GY) for ch in 'brz'}
    fg.apply_flat_models(rss, models)
    once = rss._data.copy()
    assert fg.apply_flat_models(rss, models) is None
    assert np.array_equal(rss._data, once)


def test_apply_flat_models_direct_step(frame):
    rss = _cframe(frame)
    models = {ch: _constant_model(ch, 0.5 * GX, 0.5 * GY) for ch in 'brz'}
    res = fg.apply_flat_models(rss, models, direct=True)
    assert res['direct'] and res['rmode'] == 'oh+bz'
    after = fg.measure_skyline_planes(rss._data, WAVE, rss._slitmap, sky_fibers=False)
    for key in ('b', 'r', 'z', 'z_oh'):
        assert abs(after[key]['gx']) < 0.1 and abs(after[key]['gy']) < 0.1, key
    assert rss._header['HIERARCH FLATGRAD DIRECT'] is True
    assert rss._header['HIERARCH FLATGRAD DRMODE'] == 'oh+bz'


def test_apply_flat_models_direct_guard(frame):
    # b and z disagree by 3 %/10 mm: the direct step is not applied, the model is
    rss = _cframe(frame, gx_z=GX + 3.0)
    res = fg.apply_flat_models(rss, {ch: _constant_model(ch, GX, GY) for ch in 'brz'}, direct=True)
    assert not res['direct'] and res['guard'] == pytest.approx(3.0, abs=0.2)
    assert rss._header['HIERARCH FLATGRAD APPLIED'] is True
    assert rss._header['HIERARCH FLATGRAD DIRECT'] is False


def test_apply_flat_models_not_possible(frame):
    models = {ch: _constant_model(ch, GX, GY) for ch in 'brz'}
    rss = _cframe(frame, header={'TESCIFO': -999.0})
    data = rss._data.copy()
    assert fg.apply_flat_models(rss, models) is None
    assert np.array_equal(rss._data, data)
    assert fg.apply_flat_models(_cframe(frame), {'b': models['b']}) is None


def test_correct_cframe(frame, tmp_path, monkeypatch):
    rss = _cframe(frame)
    monkeypatch.setattr(fg, 'find_flat_models', lambda *a, **k: {})
    assert fg.correct_cframe(rss, mjd=60050) is None
    assert 'HIERARCH FLATGRAD APPLIED' not in rss._header

    table = _drpall()
    model = fg.fit_flat_model(table, EPOCHS)
    files = {}
    for ch in 'brz':
        files[ch] = str(tmp_path / f'lvm-mfiberflat_gradient-{ch}.fits')
        fg.write_flat_model(model, EPOCHS[0], ch, files[ch])
    monkeypatch.setattr(fg, 'find_flat_models', lambda *a, **k: files)
    res = fg.correct_cframe(rss, mjd=60050)
    assert res is not None and rss._header['HIERARCH FLATGRAD APPLIED'] is True
    assert rss._header['HIERARCH FLATGRAD EPOCH'] == EPOCHS[0]
    for ch in 'brz':
        assert rss._header[f'HIERARCH FLATGRAD {ch.upper()} FILE'] == f'lvm-mfiberflat_gradient-{ch}.fits'
        assert rss._header[f'HIERARCH FLATGRAD {ch.upper()} MODELID'] == fits.getheader(files[ch])['MODELID']


def test_flatgrad_test_copy_names():
    from lvmdrp.main import _flatgrad_name
    assert _flatgrad_name('/a/lvmCFrame-00044604.fits') == '/a/lvmCFrame-00044604.flatgrad.fits'
    assert _flatgrad_name('/a/lvmSFrame-00044604.fits.gz') == '/a/lvmSFrame-00044604.flatgrad.fits.gz'


@pytest.fixture
def from_cframe_run(tmp_path, monkeypatch):
    """science_reduction with everything before the lvmCFrame replaced, recording what it calls"""
    import pandas as pd
    from lvmdrp import main
    calls = []
    frames = {'CFrame': str(tmp_path / 'lvmCFrame-00044604.fits'), 'SFrame': str(tmp_path / 'lvmSFrame-00044604.fits')}

    class FakeCFrame:
        def __init__(self):
            self._header = fits.Header()

        @classmethod
        def from_file(cls, path):
            calls.append(('read', path))
            return cls()

        def writeFitsData(self, path):
            calls.append(('write', path))

    metadata = pd.DataFrame({'expnum': [44604], 'tileid': [1027985], 'mjd': [61000], 'imagetyp': ['object'],
                             'qaqual': ['GOOD'], 'camera': ['b1']})
    monkeypatch.setattr(main, 'mjd_from_expnum', lambda expnum: [61000])
    monkeypatch.setattr(main, 'update_metadata', lambda mjd: None)
    monkeypatch.setattr(main, 'get_frames_metadata', lambda mjd: metadata.copy())
    monkeypatch.setattr(main, 'get_master_mjd', lambda mjd: 60990)
    monkeypatch.setattr(main, 'get_calib_paths', lambda **kw: ({}, 60990))
    monkeypatch.setattr(main.path, 'full', lambda name, **kw: frames.get(kw.get('kind'), str(tmp_path / 'other')))
    monkeypatch.setattr(main, 'lvmCFrame', FakeCFrame)
    monkeypatch.setattr(main, 'measure_cframe', lambda cframe, **kw: calls.append(('measure',)))
    monkeypatch.setattr(main, 'correct_cframe', lambda cframe, **kw: calls.append(('correct', kw['direct'])))
    monkeypatch.setattr(main, 'quick_sky_subtraction',
                        lambda in_cframe, out_sframe, **kw: calls.append(('sky', in_cframe, out_sframe)))
    monkeypatch.setattr(main, 'update_summary_file', lambda sframe, **kw: calls.append(('drpall', sframe)))
    return main, calls, frames


def test_science_reduction_from_cframe(from_cframe_run):
    main, calls, frames = from_cframe_run
    # no lvmCFrame yet: stops, nothing written
    with pytest.raises(ReductionStopped, match='no lvmCFrame'):
        main.science_reduction(44604, from_cframe=True)
    assert calls == []
    open(frames['CFrame'], 'w').close()
    # not corrected by default; written in place, then sky subtraction and drpall from it
    assert main.science_reduction(44604, from_cframe=True)
    assert not any(c[0] == 'correct' for c in calls) and ('write', frames['CFrame']) in calls
    calls.clear()
    # corrected if asked for
    assert main.science_reduction(44604, from_cframe=True, flatgrad_cframe=True)
    assert calls == [('read', frames['CFrame']), ('measure',), ('correct', True), ('write', frames['CFrame']),
                     ('sky', frames['CFrame'], frames['SFrame']), ('drpall', frames['SFrame'])]


def test_science_reduction_from_cframe_new_files_and_skip(from_cframe_run):
    main, calls, frames = from_cframe_run
    open(frames['CFrame'], 'w').close()
    # --new-cframe: corrected copies beside the originals, drpall left alone
    main.science_reduction(44604, from_cframe=True, new_cframe=True, flatgrad_cframe=True, flatgrad_direct=False)
    cnew, snew = (frames[k].replace('.fits', '.flatgrad.fits') for k in ('CFrame', 'SFrame'))
    assert calls[-3:] == [('correct', False), ('write', cnew), ('sky', cnew, snew)]
    # --skip-flatgrad: measured but not corrected
    calls.clear()
    main.science_reduction(44604, from_cframe=True, flatgrad_cframe=True, skip_flatgrad=True)
    assert ('correct', False) not in calls and ('measure',) in calls
    # alternatives refused
    calls.clear()
    assert main.science_reduction(44604, from_cframe=True, from_frame=True) is None
    assert main.science_reduction(44604, new_cframe=True) is None
    assert calls == []


@pytest.fixture
def frames_run(from_cframe_run, monkeypatch):
    """science_reduction from the lvmFrames on, each pass over the steps after them recorded"""
    main, calls, frames = from_cframe_run
    result = {'corrected': {'mode': 'direct'}}

    def _steps(skip_waveres=False, skip_fluxcal=False, **kw):
        calls.append(('steps',))
        return None if skip_fluxcal else main.lvmCFrame()

    def _correct(frame_paths, cframe_path=None, header=None, **kw):
        calls.append(('frames', 'header' if header is not None else 'file', kw['direct']))
        return result['corrected']

    monkeypatch.setattr(main, '_frames_to_cframe', _steps)
    monkeypatch.setattr(main, 'correct_frames', _correct)
    monkeypatch.setattr(main, 'record_no_correction', lambda rss, **kw: calls.append(('not corrected',)))
    return main, calls, frames, result


def test_science_reduction_corrects_in_one_run(frames_run, monkeypatch):
    main, calls, frames, result = frames_run
    end = [('write', frames['CFrame']), ('sky', frames['CFrame'], frames['SFrame']), ('drpall', frames['SFrame'])]
    start = dict(skip_2d=True, skip_1d=True, skip_wavecal=True)
    # measured in a first lvmCFrame that is not written, then the steps again
    assert main.science_reduction(44604, **start)
    assert calls == [('steps',), ('frames', 'header', True), ('steps',)] + end
    # from the existing lvmFrames: measured before, one pass
    calls.clear()
    assert main.science_reduction(44604, from_frame=True)
    assert calls == [('frames', 'file', True), ('steps',)] + end
    # not corrected: the flag is set after the channels are joined, and counts in the grade of the lvmCFrame
    calls.clear()
    result['corrected'] = None
    monkeypatch.setattr(main, 'record_no_correction',
                        lambda rss, **kw: quality.record(rss._header, 'FLATNONE', True, 'r'))
    written = []
    monkeypatch.setattr(main.lvmCFrame, 'writeFitsData', lambda self, path: written.append(self._header.copy()))
    assert main.science_reduction(44604, **start)
    assert [written[0][k] for k in ('DRPGRADE', 'DRPGRDR', 'DRPGRWHY')] == ['PROBLEMATIC', 'PROBLEMATIC', 'FLATNONE']


def test_science_reduction_without_correction_steps(frames_run):
    main, calls, frames, result = frames_run
    end = [('write', frames['CFrame']), ('sky', frames['CFrame'], frames['SFrame']), ('drpall', frames['SFrame'])]
    start = dict(skip_2d=True, skip_1d=True, skip_wavecal=True)
    for option in ('skip_flatgrad', 'skip_waveres'):
        calls.clear()
        assert main.science_reduction(44604, **start, **{option: True})
        assert calls == [('steps',)] + end
    # the lvmCFrame instead of the lvmFrames, never both
    calls.clear()
    assert main.science_reduction(44604, **start, flatgrad_cframe=True)
    assert calls == [('steps',), ('correct', True)] + end


def test_science_reduction_goes_on_uncorrected(frames_run):
    main, calls, frames, result = frames_run
    result['corrected'] = None
    assert main.science_reduction(44604, skip_2d=True, skip_1d=True, skip_wavecal=True)
    assert calls[:4] == [('steps',), ('frames', 'header', True), ('not corrected',), ('write', frames['CFrame'])]
    assert calls[-1] == ('drpall', frames['SFrame'])
    calls.clear()
    assert main.science_reduction(44604, from_frame=True) and calls[-1] == ('drpall', frames['SFrame'])


# ------------------------------------------------------------------ correcting the lvmFrames
def _coeffs(gx=GX, gy=GY, factors=FACTORS):
    f = 100 * (np.asarray(factors) / np.mean(factors) - 1)
    return {'f1': f[0], 'f2': f[1], 'f3': f[2], 'gx': gx, 'gy': gy}


def _measured_header(frame_rss, extra=None):
    """The lvmCFrame header of a frame: its sky-line planes (SKYPLANE keywords), MJD, focus, K-mirror."""
    res = fg.measure_skyline_planes(frame_rss._data, WAVE, frame_rss._slitmap)
    hdr = fits.Header({'MJD': 60050, 'TESCIFO': 35.4, 'TESCIKM': 10.0})
    for kw, value, comment in fg.skyline_plane_cards(res):
        hdr[kw] = (value, comment)
    hdr.update(extra or {})
    return hdr


def test_frame_correction(frame):
    _, slitmap = frame
    c = fg.frame_correction(slitmap, _coeffs())
    sci = np.asarray(slitmap['telescope']) == 'Sci'
    spec = np.asarray(slitmap['spectrographid'])
    f = FACTORS / FACTORS.mean()
    # the factors on every fiber, the plane (mean 1) only on the science fibers
    assert np.allclose(c[~sci], f[spec[~sci] - 1])
    plane = c[sci] / f[spec[sci] - 1]
    assert np.mean(plane) == pytest.approx(1.0)
    x, y = np.asarray(slitmap['xpmm'])[sci], np.asarray(slitmap['ypmm'])[sci]
    expected = 1 + (GX * x + GY * y) / 1000
    assert np.allclose(plane, expected / expected.mean())


def test_apply_frame_correction_replaces_and_removes(frame):
    rss = _cframe(frame)
    rss._superflat = np.full_like(rss._data, 2.0)
    data0, raw = rss._data.copy(), rss._data * rss._superflat
    fg.apply_frame_correction(rss, 'b', _coeffs(1.0, 2.0), source='direct', info={'RMODE': ('bz', 'r mode')})
    assert rss._header['HIERARCH FFCORR APPLIED'] is True
    assert rss._header['HIERARCH FFCORR B GX'] == pytest.approx(1.0)
    assert rss._header['HIERARCH FFCORR SOURCE'] == 'direct'
    assert rss._header['HIERARCH FFCORR RMODE'] == 'bz'
    assert fg.read_frame_correction(rss._header, 'b')['gy'] == pytest.approx(2.0)
    # a second correction replaces the first: the same as applying it to the original frame
    fg.apply_frame_correction(rss, 'b', _coeffs())
    expected = data0 / fg.frame_correction(rss._slitmap, _coeffs())[:, None]
    assert np.allclose(rss._data, expected, rtol=1e-5)
    # the superflat stays the flat applied: data x superflat unchanged
    assert np.allclose(rss._data * rss._superflat, raw, rtol=1e-5)
    # removing it returns the original frame
    fg.apply_frame_correction(rss, 'b', None)
    assert np.allclose(rss._data, data0, rtol=1e-5)
    assert rss._header['HIERARCH FFCORR APPLIED'] is False
    assert fg.read_frame_correction(rss._header, 'b') is None
    assert 'HIERARCH FFCORR B GX' not in rss._header


def test_frame_coefficients_direct_without_model(frame):
    hdr = _measured_header(_cframe(frame))
    res = fg.frame_coefficients(hdr, direct=True)
    assert res['mode'] == 'direct' and res['rmode'] == 'oh+bz' and res['model'] is None
    true = _coeffs()
    for ch in 'brz':
        for k in true:
            assert res['coeffs'][ch][k] == pytest.approx(true[k], abs=0.05), (ch, k)
    # without the direct step and without a model, nothing to apply
    assert fg.frame_coefficients(hdr, direct=False) is None
    assert fg.frame_coefficients(fits.Header({'MJD': 60050}), direct=True) is None


def test_frame_coefficients_with_model(frame):
    hdr = _measured_header(_cframe(frame))
    models = {ch: _constant_model(ch, 0.5 * GX, 0.5 * GY) for ch in 'brz'}
    res = fg.frame_coefficients(hdr, models=models, direct=True)
    assert res['mode'] == 'direct' and res['rmode'] == 'oh+bz'
    assert res['model']['z']['gx'] == pytest.approx(0.5 * GX)
    for ch in 'brz':
        assert res['coeffs'][ch]['gx'] == pytest.approx(GX, abs=0.05)
        assert res['coeffs'][ch]['f1'] == pytest.approx(_coeffs()['f1'], abs=0.05)
    # the model alone
    res = fg.frame_coefficients(hdr, models=models, direct=False)
    assert res['mode'] == 'model' and res['coeffs']['r']['gx'] == pytest.approx(0.5 * GX)
    # b and z differ by 3 %/10 mm: recorded, but well measured, so still used
    res = fg.frame_coefficients(_measured_header(_cframe(frame, gx_z=GX + 3.0)), models=models, direct=True)
    assert res['mode'] == 'direct' and res['guard'] == pytest.approx(3.0, abs=0.2)
    assert res['coeffs']['b']['gx'] == pytest.approx(GX, abs=0.05)
    assert res['coeffs']['z']['gx'] == pytest.approx(GX + 3.0, abs=0.1)


def test_frame_coefficients_r_factors_are_its_own(frame):
    """The factors of r differ from those of b and z, and the model is wrong: r still gets its own."""
    models = {ch: _constant_model(ch, 0.5 * GX, 0.5 * GY) for ch in 'brz'}
    own, line = np.array([0.964, 1.013, 1.023]), np.array([0.970, 1.010, 1.020])
    extra = {f'HIERARCH SKYPLANE ROH F{k + 1}': own[k] for k in range(3)}
    extra.update({f'HIERARCH SKYPLANE R F{k + 1}': line[k] for k in range(3)})
    hdr = _measured_header(_cframe(frame), extra)
    b = _coeffs()
    for mod in (models, None):
        res = fg.frame_coefficients(hdr, models=mod)
        for k in ('f1', 'f2', 'f3'):
            assert res['coeffs']['r'][k] == pytest.approx(_coeffs(factors=own)[k], abs=1e-6)
            assert res['coeffs']['b'][k] == pytest.approx(b[k], abs=0.05)
        assert res['coeffs']['r']['gx'] == pytest.approx(GX, abs=0.05)
    # r OH too noisy: 6364; both too noisy: not its own
    hdr['HIERARCH SKYPLANE ROH RMS'] = 1e4
    res = fg.frame_coefficients(hdr, models=models)
    assert res['coeffs']['r']['f1'] == pytest.approx(_coeffs(factors=line)['f1'], abs=1e-6)
    hdr['HIERARCH SKYPLANE R RMS'] = 1e4
    res = fg.frame_coefficients(hdr, models=models)
    assert res['mode'] == 'direct' and abs(res['coeffs']['r']['f1'] - _coeffs(factors=line)['f1']) > 0.1


def test_frame_coefficients_needs_well_measured_lines(frame):
    """Too much scatter between the fibers, or too few fibers: the model, or nothing without one."""
    models = {ch: _constant_model(ch, 0.5 * GX, 0.5 * GY) for ch in 'brz'}
    good = _measured_header(_cframe(frame))
    n = good['HIERARCH SKYPLANE Z N']
    rms = fg.MAX_TILT_ERROR * np.sqrt(n / 2) * fg.FIBER_POSITION_RMS / 10    # gives the largest error allowed
    noisy = _measured_header(_cframe(frame), {'HIERARCH SKYPLANE Z RMS': 1.2 * rms})
    fine = _measured_header(_cframe(frame), {'HIERARCH SKYPLANE Z RMS': 0.8 * rms})
    assert fg.frame_coefficients(fine, models=models)['mode'] == 'direct'
    for hdr, few in ((noisy, 0), (good, n + 1)):
        res = fg.frame_coefficients(hdr, models=models, min_fibers=few)
        assert res['mode'] == 'model' and res['coeffs']['b']['gx'] == pytest.approx(0.5 * GX)
        assert fg.frame_coefficients(hdr, min_fibers=few) is None


def test_frame_correction_end_to_end_and_rerun(frame):
    """Measure, correct every fiber, measure again: nothing left; a rerun gives the same frame."""
    rss = _cframe(frame)
    res = fg.frame_coefficients(_measured_header(rss), direct=True)
    # one RSS stands in for the three channels: correct it with the b coefficients
    fg.apply_frame_correction(rss, 'b', res['coeffs']['b'], source=res['mode'])
    once = rss._data.copy()
    after = fg.measure_skyline_planes(rss._data, WAVE, rss._slitmap)
    for key in ('b', 'z', 'z_oh'):
        assert abs(after[key]['gx']) < 0.1 and abs(after[key]['gy']) < 0.1, key
        assert after[key]['f1'] == pytest.approx(after[key]['f3'], abs=0.002)
    # the sky fibers got the factors too
    for ifu in ('skye_b', 'skyw_z'):
        assert after[ifu]['f1'] == pytest.approx(after[ifu]['f3'], abs=0.003), ifu
    # a rerun: the remeasured residual combined with the correction in the frame gives the same total
    previous = {'b': fg.read_frame_correction(rss._header, 'b')}
    res2 = fg.frame_coefficients(_measured_header(rss), previous=previous, direct=True)
    for k in ('f1', 'f2', 'f3', 'gx', 'gy'):
        assert res2['coeffs']['b'][k] == pytest.approx(res['coeffs']['b'][k], abs=0.02), k
    fg.apply_frame_correction(rss, 'b', res2['coeffs']['b'])
    assert np.allclose(rss._data, once, rtol=2e-4)


def test_correct_frames(frame, tmp_path, monkeypatch):
    """correct_frames reads the lvmCFrame header and the lvmFrames, corrects and writes them."""
    rss = _cframe(frame)
    cframe_path = str(tmp_path / 'lvmCFrame-00000001.fits')
    fits.PrimaryHDU(header=_measured_header(rss)).writeto(cframe_path)
    paths = {ch: str(tmp_path / f'lvmFrame-{ch}-00000001.fits') for ch in 'brz'}
    for p in paths.values():
        fits.PrimaryHDU(header=fits.Header({'MJD': 60050, 'TESCIFO': 35.4, 'TESCIKM': 10.0})).writeto(p)
    written = {}

    class _Frame:
        def __init__(self):
            self._data, self._error = rss._data.copy(), rss._error.copy()
            self._slitmap, self._header, self._superflat = rss._slitmap, fits.Header(), None

        def setHdrValue(self, kw, value, comment):
            self._header[kw] = (value, comment)

        def writeFitsData(self, out):
            written[out] = self

    from lvmdrp.core import rss as rssmod
    monkeypatch.setattr(rssmod.lvmFrame, 'from_file', staticmethod(lambda p: _Frame()))
    monkeypatch.setattr(fg, 'find_flat_models', lambda *a, **k: {})
    res = fg.correct_frames(paths, cframe_path, mjd=60050, direct=True)
    assert res['mode'] == 'direct' and sorted(written) == sorted(paths.values())
    zf = written[paths['z']]
    assert zf._header['HIERARCH FFCORR APPLIED'] is True and zf._header['HIERARCH FFCORR EPOCH'] == -1
    assert zf._header['HIERARCH FFCORR Z GX'] == pytest.approx(GX, abs=0.05)
    # with a model, each lvmFrame records the model file and its identifier
    model = fg.fit_flat_model(_drpall(), EPOCHS)
    files = {}
    for ch in 'brz':
        files[ch] = str(tmp_path / f'lvm-mfiberflat_gradient-{ch}.fits')
        fg.write_flat_model(model, EPOCHS[0], ch, files[ch])
    monkeypatch.setattr(fg, 'find_flat_models', lambda *a, **k: files)
    written.clear()
    assert fg.correct_frames(paths, cframe_path, mjd=60050, direct=False) is not None
    for ch in 'brz':
        hdr = written[paths[ch]]._header
        assert hdr[f'HIERARCH FFCORR {ch.upper()} FILE'] == f'lvm-mfiberflat_gradient-{ch}.fits'
        assert hdr[f'HIERARCH FFCORR {ch.upper()} MODELID'] == fits.getheader(files[ch])['MODELID']
    # no sky-line planes, or no lvmCFrame: the model is used
    bare = str(tmp_path / 'bare.fits')
    fits.PrimaryHDU(header=fits.Header({'MJD': 60050, 'TESCIFO': 35.4, 'TESCIKM': 10.0})).writeto(bare)
    for source in ({'cframe_path': bare}, {'cframe_path': str(tmp_path / 'none.fits')}, {'header': fits.getheader(bare)}):
        assert fg.correct_frames(paths, mjd=60050, **source)['mode'] == 'model', source
    # no model either: the frames keep their flux and say that they were not corrected
    monkeypatch.setattr(fg, 'find_flat_models', lambda *a, **k: {})
    for source, direct, reason in ((cframe_path, False, 'no model, sky lines not used'),
                                   (bare, True, 'no usable sky lines, no model')):
        written.clear()
        assert fg.correct_frames(paths, source, mjd=60050, direct=direct) is None
        assert sorted(written) == sorted(paths.values())
        zf = written[paths['z']]
        assert zf._header['HIERARCH FFCORR APPLIED'] is False and zf._header['HIERARCH FFCORR SOURCE'] == 'none'
        assert zf._header['HIERARCH FFCORR REASON'] == reason
        np.testing.assert_array_equal(zf._data, rss._data)
    # corrected later: the reason goes; a frame with a correction is not marked as uncorrected
    fg.apply_frame_correction(zf, 'z', _coeffs(), source='direct')
    assert 'HIERARCH FFCORR REASON' not in zf._header and zf._header['HIERARCH FFCORR SOURCE'] == 'direct'
    assert not fg.record_no_correction(zf) and zf._header['HIERARCH FFCORR APPLIED'] is True


def test_correct_cframe_not_after_the_frames(frame):
    """An exposure whose lvmFrames were corrected is not corrected a second time in the lvmCFrame."""
    rss = _cframe(frame)
    rss.setHdrValue('HIERARCH FFCORR APPLIED', True)
    before = rss._data.copy()
    assert fg.correct_cframe(rss, mjd=60050) is None
    np.testing.assert_array_equal(rss._data, before)


# ------------------------------------------------------------------ calibration sets
def _write_flat(path, frame):
    flux, slitmap = frame
    flat = np.ones_like(flux)
    RSS(data=flat, error=0.01 * flat, wave=WAVE, slitmap=slitmap, header=fits.Header({'CCD': 'z1'})).writeFitsData(str(path))


def test_link_calibration_tree(frame, tmp_path):
    src = tmp_path / 'calib' / '60100'
    src.mkdir(parents=True)
    _write_flat(src / 'lvm-mfiberflat_twilight-z.fits', frame)
    (src / 'lvm-mbias-z1.fits').write_text('bias')
    assert fg.link_calibration_tree(str(tmp_path / 'calib'), str(tmp_path / 'new')) == 2
    for name in ('lvm-mfiberflat_twilight-z.fits', 'lvm-mbias-z1.fits'):
        dst = tmp_path / 'new' / '60100' / name
        assert dst.is_symlink() and os.readlink(dst) == str(src / name)
    # existing entries are left as they are
    assert fg.link_calibration_tree(str(tmp_path / 'calib'), str(tmp_path / 'new')) == 0
    with pytest.raises(ValueError):
        fg.link_calibration_tree(str(tmp_path / 'calib'), str(tmp_path / 'calib' / 'inside'))
