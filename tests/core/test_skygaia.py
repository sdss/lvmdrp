# encoding: utf-8
#
# Tests for the Gaia stars in every fiber, fetched for lvmskyml's sky subtraction

import gzip

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from lvmdrp.core import fluxcal, skygaia, xsky


@pytest.fixture(autouse=True)
def no_waits(monkeypatch):
    monkeypatch.setattr(fluxcal, 'GAIA_RETRY_WAITS', (0, 0))
    monkeypatch.setattr(fluxcal, '_gaia_down', {})


@pytest.fixture
def slitmap():
    """ three fibers around RA = 0, a sky fiber, two standard fibers of which one is not used """
    return Table({'fiberid': [1, 2, 3, 4, 5, 6],
                  'telescope': ['Sci', 'Sci', 'Sci', 'SkyE', 'Spec', 'Spec'],
                  'ra': [359.95, 0.05, np.nan, 40.0, 100.0, 0.0],
                  'dec': [-60.0, -60.0, np.nan, 10.0, -20.0, 0.0]})


def _stars(ra, dec, mag=None):
    n = len(ra)
    return Table({'source_id': np.arange(1, n + 1), 'ra': np.array(ra, float), 'dec': np.array(dec, float),
                  'phot_g_mean_mag': np.full(n, 15.0) if mag is None else mag,
                  'phot_g_mean_flux_over_error': np.full(n, 100.0)})


def test_fiber_circles(slitmap):
    circles = skygaia.fiber_circles(slitmap)
    assert len(circles) == 3  # Sci, SkyE and the one standard star; nothing for (0, 0)
    ra, dec, radius = circles[0]
    assert min(ra, 360 - ra) < 1e-6 and dec == pytest.approx(-60, abs=1e-3)
    assert 0.025 < radius < 0.04


def test_match_fibers(slitmap):
    inside, outside = 17.0 / 3600, 18.5 / 3600
    stars = _stars([40.0, 40.0, 0.05], [10.0 + inside, 10.0 + outside, -60.0], np.array([15.0, 15.0, np.nan]))
    matched = skygaia.match_fibers(stars, slitmap, 77)
    assert sorted(zip(matched['fiberid'], matched['source_id'])) == [(2, 3), (4, 1)]
    assert set(matched['expnum']) == {77}
    # a star without a magnitude is kept: lvmskyml does not use its fiber
    assert np.isnan(matched['phot_g_mean_mag'][matched['fiberid'] == 2]).all()
    assert len(skygaia.match_fibers(stars[:0], slitmap, 77)) == 0


def test_quarter_covers_the_circle():
    rng = np.random.default_rng(0)
    center = skygaia.SkyCoord(30.0, -70.0, unit='deg')
    points = center.directional_offset_by(rng.uniform(0, 360, 5000) * skygaia.u.deg,
                                          0.3 * np.sqrt(rng.uniform(0, 1, 5000)) * skygaia.u.deg)
    covered = np.zeros(5000, bool)
    for ra, dec, radius in skygaia._quarter((30.0, -70.0, 0.3)):
        covered |= points.separation(skygaia.SkyCoord(ra, dec, unit='deg')).deg <= radius
    assert covered.all()


def test_mast_divides_a_circle_that_is_too_full(monkeypatch):
    monkeypatch.setattr(skygaia, 'MAST_MAX_ROWS', 3)
    asked = []

    class Service:
        def __init__(self, *args, **kwargs):
            pass

        def run_sync(self, query, maxrec):
            asked.append(query)
            table = _stars([10, 11, 12], [0, 0, 0]) if len(asked) == 1 else _stars([10, 11], [0, 0])
            return type('Result', (), {'to_table': lambda self: table})()
    monkeypatch.setattr(skygaia.vo.dal, 'TAPService', Service)
    stars = skygaia.stars_from_mast([(10.0, 0.0, 0.3)])
    assert len(asked) == 8
    assert stars['source_id'].tolist() == [1, 2]  # each star once


def test_routes_in_turn(monkeypatch, slitmap):
    asked = []

    def down(name):
        def query(*args):
            asked.append(name)
            raise ConnectionError('HTTP 503')
        return query
    monkeypatch.setattr(skygaia, 'stars_from_mast', down('mast'))
    monkeypatch.setattr(skygaia, 'stars_from_job', down('job'))
    monkeypatch.setattr(skygaia, 'stars_from_bulk', lambda circles: _stars([40.0], [10.0]))
    stars, route = skygaia.fetch_stars(slitmap, 77)
    assert route == 'ESA bulk' and stars['fiberid'].tolist() == [4]
    assert asked == ['mast'] * 3 + ['job'] * 6

    monkeypatch.setattr(skygaia, 'stars_from_bulk', down('bulk'))
    with pytest.raises(fluxcal.GaiaUnavailable, match='MAST.*ESA async.*AIP.*ESA bulk'):
        skygaia.fetch_stars(slitmap, 78)


def test_bulk_pixels_a_field_that_touches_one_with_its_edge():
    """ exposure 4789: the cone search of astropy_healpix leaves out pixel 533004, which has stars in fibers """
    assert 533004 in skygaia.bulk_pixels([(2.3236386728, -74.3725856439, 0.0498243703)])


def test_stars_from_bulk(monkeypatch, tmp_path):
    circle = (40.0, 10.0, 0.01)
    pixels = skygaia.bulk_pixels([circle])
    first = int(pixels[0])
    ids = [(first - 1) * 2**43 + 5, first * 2**43 + 1, first * 2**43 + 2, (int(pixels[-1]) + 1) * 2**43]
    name = f'GaiaSource_{first - 1:06d}-{int(pixels[-1]) + 1:06d}.csv.gz'
    text = '# a comment\nsolution_id,designation,source_id,ra,dec,phot_g_mean_flux_over_error,phot_g_mean_mag\n'
    text += ''.join(f'1,"Gaia DR3 {i}",{i},40.0,10.0,{snr},{mag}\n'
                    for i, snr, mag in zip(ids, (1, 2, 'null', 4), (11, 12, 'null', 14)))
    (tmp_path / name).write_bytes(gzip.compress(text.encode()))
    (tmp_path / '_MD5SUM.txt').write_text(f'0123  {name}\n')
    stars = skygaia.stars_from_bulk([circle], url=tmp_path.as_uri() + '/')
    assert stars['source_id'].tolist() == ids[1:3]
    assert stars['phot_g_mean_mag'][0] == 12 and np.isnan(stars['phot_g_mean_mag'][1])


def test_bulk_file_cut_short(tmp_path):
    text = 'source_id,ra,dec,phot_g_mean_mag,phot_g_mean_flux_over_error\n' + ''.join(
        f'{i},{i / 7},{i / 11},15,10\n' for i in range(5000))
    file = tmp_path / 'cut.csv.gz'
    file.write_bytes(gzip.compress(text.encode())[:-2000])
    with pytest.raises(RuntimeError, match='ended early'):
        skygaia._read_bulk_file(file.as_uri(), {0, 1})


def test_lvmskyml_reads_the_file(monkeypatch, tmp_path, slitmap):
    skyml_gaia = pytest.importorskip('lvmskyml.medians.gaia')
    monkeypatch.setenv('LVM_GAIA_CACHE_DIR', str(tmp_path / 'cache'))
    calls = []
    monkeypatch.setattr(skygaia, 'fetch_stars', lambda slit, expnum: (
        calls.append(expnum), (skygaia.match_fibers(_stars([40.0], [10.0]), slit, expnum), 'ESA bulk'))[1])
    frame = tmp_path / 'lvmCFrame-00000077.fits'
    fits.HDUList([fits.PrimaryHDU(header=fits.Header({'EXPOSURE': 77})),
                  fits.BinTableHDU(slitmap, name='SLITMAP')]).writeto(frame)
    assert skygaia.cache_fiber_stars(frame) == 'ESA bulk'
    assert skyml_gaia.cached_sources(frame)['fiberid'].tolist() == [4]
    assert skygaia.cache_fiber_stars(frame) == 'cache' and calls == [77]


def test_no_route_fails_the_sky_step(monkeypatch, tmp_path):
    (tmp_path / 'data').mkdir()
    (tmp_path / 'data' / 'bundle_manifest.json').write_text('{}')
    (tmp_path / 'model.pt').write_text('')
    monkeypatch.setattr(xsky.importlib.util, 'find_spec', lambda name: object())

    def unavailable(path):
        raise fluxcal.GaiaUnavailable('no Gaia route answered', service='MAST, AIP')
    monkeypatch.setattr(xsky.skygaia, 'cache_fiber_stars', unavailable)
    monkeypatch.setattr(xsky.subprocess, 'run', lambda *a, **k: pytest.fail('lvmskyml was run'))
    with pytest.raises(xsky.XSkyError, match='reduce this exposure again later'):
        xsky.run_skyml('in.fits', tmp_path / 'out.fits', tmp_path)


def test_field_kept_in_advance(monkeypatch, tmp_path):
    """ the sky step takes the stars in the fibers from the field file, and asks no service """
    skyml_gaia = pytest.importorskip('lvmskyml.medians.gaia')
    monkeypatch.setenv('LVM_GAIA_CACHE_DIR', str(tmp_path / 'cache'))
    slit = Table({'fiberid': [1, 2], 'telescope': ['Sci', 'SkyE'], 'ra': [10.0, 40.0], 'dec': [-60.0, 10.0]})
    frame = tmp_path / 'lvmCFrame-00000077.fits'
    fits.HDUList([fits.PrimaryHDU(header=fits.Header({'EXPOSURE': 77})),
                  fits.BinTableHDU(slit, name='SLITMAP')]).writeto(frame)
    circles = [skygaia.field_circle('Sci', 10.0, -60.0), skygaia.field_circle('SkyE', 40.0, 10.0)]
    skygaia.write_field(77, circles, _stars([40.0, 40.03], [10.0, 10.0]), 'MAST')
    monkeypatch.setattr(skygaia, 'fetch_circles', lambda *a: pytest.fail('a service was asked'))
    assert skygaia.cache_fiber_stars(frame) == 'field file'
    assert skyml_gaia.cached_sources(frame)['source_id'].tolist() == [1]


def test_field_that_does_not_cover_the_fibers(monkeypatch, tmp_path, slitmap):
    pytest.importorskip('lvmskyml.medians.gaia')
    monkeypatch.setenv('LVM_GAIA_CACHE_DIR', str(tmp_path))
    frame = tmp_path / 'lvmCFrame-00000077.fits'
    fits.HDUList([fits.PrimaryHDU(header=fits.Header({'EXPOSURE': 77})),
                  fits.BinTableHDU(slitmap, name='SLITMAP')]).writeto(frame)
    skygaia.write_field(77, [skygaia.field_circle('SkyE', 40.0, 10.0)], _stars([40.0], [10.0]), 'MAST')
    monkeypatch.setattr(skygaia, 'fetch_circles', lambda circles, what: (_stars([40.0], [10.0]), 'AIP'))
    assert skygaia.cache_fiber_stars(frame) == 'AIP'


def test_field_covered():
    circle = skygaia.field_circle('Sci', 10.0, -60.0)
    dithered = skygaia.field_circle('Sci', 10.0, -60.0 + 22 / 3600)
    assert skygaia.field_covered(dithered, [circle]) == circle
    assert skygaia.field_covered(skygaia.field_circle('Sci', 10.0, -59.97), [circle]) is None
    assert skygaia.field_covered(skygaia.field_circle('SkyE', 10.0, -60.1), [circle]) == circle


def test_damaged_field_file(tmp_path):
    assert skygaia.read_field(5, tmp_path) == (None, None)
    skygaia.field_file(5, tmp_path).write_text('not FITS')
    assert skygaia.read_field(5, tmp_path) == (None, None)
