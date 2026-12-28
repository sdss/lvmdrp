# encoding: utf-8

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from lvmdrp.core import geocoronal
from lvmdrp.core import geocoronal_build as gb


def test_half_night():
    assert gb.half_night('2024-03-01T23:10:00') == 1
    assert gb.half_night('2024-03-02T04:29:00') == 1
    assert gb.half_night('2024-03-02T04:31:00') == 2
    assert gb.half_night('2024-03-02T09:00:00') == 2


def test_table_file_name():
    import datetime
    assert gb.table_file_name('1.4.0-alpha', datetime.date(2026, 12, 19)) == \
        'lvm-geocoronal-drp1.4.0-alpha-261219.fits'


def _line_spectrum(flux_r, cont=1e-16, noise=0.0, seed=0):
    wave = np.arange(6500.0, 6620.0, 0.5)
    sigma = 0.6
    area = flux_r * geocoronal.RAYLEIGH_CGS * gb.FIBER_AREA
    amp = area / (np.sqrt(2 * np.pi) * sigma)
    spec = cont + amp * np.exp(-0.5 * ((wave - 6562.8) / sigma) ** 2)
    rng = np.random.default_rng(seed)
    err = np.full_like(wave, max(noise, 1e-20))
    spec = spec + rng.normal(0, noise, wave.size) if noise else spec
    return wave, spec, 1 / err ** 2


def test_fit_line_recovers_flux():
    wave, spec, ivar = _line_spectrum(8.0, noise=2e-18)
    flux, err, mean, sigma = gb.fit_line(wave, spec, ivar)
    assert flux == pytest.approx(8.0, rel=0.02)
    assert 0 < err < 0.5
    assert mean == pytest.approx(6562.8, abs=0.05)
    assert sigma == pytest.approx(0.6, rel=0.05)


def test_fit_line_too_few_pixels():
    wave = np.array([6400.0, 6401.0, 6402.0])
    assert np.all(np.isnan(gb.fit_line(wave, np.ones(3), np.ones(3))))


def _cframe(path, row_convention, sciam=1.2, skyeam=1.6, skywam=1.1):
    wave, spec, ivar = _line_spectrum(8.0)
    tel = ['Sci', 'SkyE', 'SkyE', 'SkyW', 'SkyW']
    target = ['science', 'SKY', 'SKY', 'SKY', 'SKY']
    slit = Table(dict(targettype=target, telescope=tel, fibstatus=[0, 0, 0, 0, 1]))
    hdr = fits.Header()
    hdr['SCIAM'], hdr['SKYEAM'], hdr['SKYWAM'] = sciam, skyeam, skywam
    if row_convention:
        hdr['EXTAMCON'] = 'ROW'
    flux = np.tile(spec, (5, 1))
    flux[4] *= 100  # a bad fiber, left out by fibstatus
    hdus = fits.HDUList([fits.PrimaryHDU(header=hdr), fits.ImageHDU(flux, name='FLUX'),
                         fits.ImageHDU(np.tile(ivar, (5, 1)), name='IVAR'),
                         fits.ImageHDU(np.zeros((5, wave.size), 'uint8'), name='MASK'),
                         fits.ImageHDU(wave, name='WAVE'), fits.BinTableHDU(slit, name='SLITMAP')])
    hdus.writeto(path)
    return wave, spec


def test_sky_spectrum_airmass_convention(tmp_path):
    from lvmdrp.core.extinction import extinction_curve

    wave, spec = _cframe(tmp_path / 'row.fits', row_convention=True)
    _, own, _, nfib = gb.sky_spectrum(str(tmp_path / 'row.fits'), 'SkyE')
    assert nfib == 2
    np.testing.assert_allclose(own, spec)

    _cframe(tmp_path / 'sci.fits', row_convention=False)
    _, moved, _, _ = gb.sky_spectrum(str(tmp_path / 'sci.fits'), 'SkyE')
    np.testing.assert_allclose(moved, spec * 10 ** (0.4 * extinction_curve(wave) * (1.6 - 1.2)))
    _, skyw, _, nfib = gb.sky_spectrum(str(tmp_path / 'sci.fits'), 'SkyW')
    assert nfib == 1
    np.testing.assert_allclose(skyw, spec * 10 ** (0.4 * extinction_curve(wave) * (1.1 - 1.2)))


def _fields():
    return Table(dict(name=['WHAM_A', 'WHAM_B'], **{'ra[deg]': [10.0, 200.0], 'dec[deg]': [-30.0, -60.0]}))


def test_select_exposures():
    drpall = Table(dict(
        expnum=[1, 2, 3, 4], mjd=[60200, 60200, 60201, 61300], tileid=[1, 1, 1, 1],
        exptime=[900.0, 900.0, 600.0, 900.0], obstime=['2023-09-07T01:00:00'] * 4,
        skye_ra=[10.5, 10.2, 10.0, 10.0], skye_dec=[-30.0, -30.1, -30.0, -30.0],
        skyw_ra=[100.0, 200.3, 200.0, 200.0], skyw_dec=[0.0, -60.2, -60.0, -60.0],
        skye_amass=[1.1] * 4, skyw_amass=[1.3] * 4, sci_amass=[1.2] * 4, moon_alt=[-10.0] * 4))
    jobs = gb.select_exposures(drpall, _fields(), 60177, 61229)
    got = [(j['EXPNUM'], j['TEL'], j['FIELD']) for j in jobs]
    # exposure 3 is 600 s, exposure 4 after the last night; exposure 1's SkyW is far from any field
    assert got == [(1, 'skye', 'WHAM_A'), (2, 'skye', 'WHAM_A'), (2, 'skyw', 'WHAM_B')]
    assert jobs[0]['HALF'] == 1 and jobs[0]['path'] == ''
    assert jobs[2]['X'] == 1.3


def _measurements(h0=1800.0, n=1.5, alpha=0.5, nights=range(60200, 60240), per_half=10, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for sjd in nights:
        r0 = 10 + 2 * np.sin(sjd / 5)
        rbg = 1.5 + 0.2 * np.cos(sjd / 3)
        for half in (1, 2):
            h = np.sort(rng.uniform(200, 20000, per_half))
            x = rng.uniform(1.0, 2.0, per_half)
            f = gb.geocoronal.model_c1(h, x, r0, rbg, h0, n, alpha) * (1 + rng.normal(0, 0.01, per_half))
            for hh, xx, ff in zip(h, x, f):
                rows.append(dict(EXPNUM=len(rows), SJD=sjd, HALF=half, OBSTIME='', TEL='skye', FIELD='WHAM_A',
                                 SEP=0.1, RA=0.0, DEC=0.0, H=hh, X=xx, SCI_X=1.2, MOON_ALT=-10.0, FLUX=ff,
                                 ERR=0.05, MEAN=6562.8, SIGMA=0.6, CONT=1e-16, CONTOK=True, LINEOK=True,
                                 NFIB=10, NOTE=''))
    return gb.measurement_table(rows)


def test_usable():
    meas = _measurements(nights=[60200])
    meas['ERR'][0] = 1.5
    meas['MOON_ALT'][1] = 5.0
    meas['LINEOK'][2] = False
    ok = gb.usable(meas)
    assert not ok[:3].any() and ok[3:].all()


def test_fit_table_recovers_model():
    meas = _measurements()
    res = gb.fit_table(meas, 60195, 60245)
    h0, n, alpha = res['constants']
    assert h0 == pytest.approx(1800, rel=0.05)
    assert n == pytest.approx(1.5, rel=0.05)
    assert alpha == pytest.approx(0.5, abs=0.02)
    rows = res['rows']
    assert len(rows) == 2 * 51
    own = rows['FLAG'] == geocoronal.FLAG_OWN
    assert own.sum() == 80 and np.all(rows['SJD'][own] >= 60200) and np.all(rows['SJD'][own] < 60240)
    assert np.all(rows['FLAG'][~own] == geocoronal.FLAG_NEARBY)
    assert np.all(np.isfinite(rows['R0'])) and np.all(np.isfinite(rows['RBG']))
    # the first rows have no own values and take the nearest fitted nights, all later
    assert rows['SOURCE'][0].endswith('incl. later')
    i = np.where((rows['SJD'] == 60210) & (rows['HALF'] == 1))[0][0]
    assert rows['R0'][i] == pytest.approx(10 + 2 * np.sin(60210 / 5), rel=0.03)
    err = res['err_fraction']
    assert 0 < err[3] <= err[2] and err[3] <= err[1]


def test_fit_table_needs_measurements():
    with pytest.raises(ValueError):
        gb.fit_table(_measurements(nights=[60200]), 61000, 61010)
    # all in one 30-night block: no error for the global values
    with pytest.raises(ValueError):
        gb.fit_table(_measurements(nights=range(60200, 60205)), 60200, 60205)


def test_write_and_read_table(tmp_path):
    # nights in two 30-night blocks, for the error of the global values
    meas = _measurements(nights=range(60205, 60215))
    res = gb.fit_table(meas, 60200, 60216)
    path = str(tmp_path / 'geocoronal' / 'lvm-geocoronal-drptest-261219.fits')
    gb.write_table(path, res, 'test', 60200, 60216, built='2026-12-19')
    table = geocoronal.GeocoronalTable.from_file(path)
    assert table.model == 'C1'
    assert table.h0 == pytest.approx(res['constants'][0], rel=1e-6)
    assert table.err_fraction == {f: res['err_fraction'][f] for f in (1, 2, 3)}
    hdr = fits.getheader(path)
    assert hdr['DRPVER'] == 'test' and hdr['SJDLAST'] == 60216 and hdr['BUILT'] == '2026-12-19'
    assert 'LVMDRP' in hdr and 'CALIBDIR' in hdr
    # an exposure in a fitted half-night gets its own values, one after the last night the global ones
    r0, rbg, flag = table.values(60207.0)
    assert flag == geocoronal.FLAG_OWN
    assert table.values(60300.0)[2] == geocoronal.FLAG_GLOBAL

    # refitting the table's own measurements gives the same rows; the first file is kept as .old.fits
    again = gb.fit_table(gb.read_measurements(path), 60200, 60216)
    np.testing.assert_allclose(again['rows']['R0'], res['rows']['R0'], rtol=1e-9)
    gb.write_table(path, again, 'test', 60200, 60216)
    assert (tmp_path / 'geocoronal' / 'lvm-geocoronal-drptest-261219.old.fits').exists()


def test_build_from_measurements(tmp_path):
    mfile = str(tmp_path / 'meas.fits')
    _measurements(nights=range(60205, 60215)).write(mfile)
    path = gb.build('test', first_mjd=60200, last_mjd=60212, measurements_file=mfile,
                    output_name='geo.fits', calib_dir=str(tmp_path / 'calib'))
    assert path == str(tmp_path / 'calib' / 'geocoronal' / 'geo.fits')
    assert len(fits.getdata(path, 'HALFNIGHTS')) == 26
    # CALIBDIR names the directory written into, not the calibration directory in use
    assert fits.getheader(path)['CALIBDIR'] == str(tmp_path / 'calib')


def test_wham_fields_in_package():
    fields = gb.read_wham_fields(gb.wham_fields_path())
    assert len(fields) == 14
    assert {'name', 'ra[deg]', 'dec[deg]'} <= set(fields.colnames)
    assert all(n.startswith('WHAM_') for n in fields['name'])
