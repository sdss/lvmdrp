# encoding: utf-8
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time

from lvmdrp.core import geocoronal as G

H0, N, ALPHA = 1840.0, 1.5, 0.5
SJD = 60500


def write_table(path, drop_header=None, drop_column=None):
    """A table with the two half-nights of SJD 60500: the first with its own values, the
    second with values from nearby nights."""
    hdr = fits.Header()
    for k, v in dict(MODEL='C1', H0=H0, N=N, ALPHA=ALPHA, R0GLOB=10.0, RBGGLOB=1.5,
                     ERRF1=0.127, ERRF2=0.077, ERRF3=0.040).items():
        if k != drop_header:
            hdr[k] = v
    split = 4.5 / 24
    cols = dict(SJD=[SJD, SJD], HALF=[1, 2], T_START=[SJD - 0.5, SJD + split], T_END=[SJD + split, SJD + 0.5],
                R0=[8.0, 12.0], RBG=[1.2, 1.8], FLAG=[3, 2])
    if drop_column:
        cols.pop(drop_column)
    fits.HDUList([fits.PrimaryHDU(header=hdr),
                  fits.BinTableHDU(Table(cols), name=G.ROWS_EXTENSION)]).writeto(path)
    return str(path)


@pytest.fixture
def table(tmp_path):
    return G.GeocoronalTable.from_file(write_table(tmp_path / 'geo.fits'))


def iso(mjd):
    return Time(mjd, format='mjd', scale='utc').isot


def test_model_c1():
    assert G.model_c1(0.0, 1.0, 8.0, 1.2, H0, N, ALPHA) == pytest.approx(9.2)
    expected = 2.0 ** ALPHA * (8.0 * (1 + 1840.0 / H0) ** (-N) + 1.2)
    assert G.model_c1(1840.0, 2.0, 8.0, 1.2, H0, N, ALPHA) == pytest.approx(expected)
    # a shadow height below 0 is taken as 0
    assert G.model_c1(-50.0, 1.0, 8.0, 1.2, H0, N, ALPHA) == pytest.approx(9.2)


def test_row_lookup(table):
    split = SJD + 4.5 / 24
    assert table.row(SJD - 0.5) == 0          # the start is inside
    assert table.row(split - 1e-6) == 0
    assert table.row(split) == 1              # the end is outside, the next row starts
    assert table.row(SJD + 0.5) is None
    assert table.row(SJD - 0.6) is None
    assert table.values(SJD) == (8.0, 1.2, 3)
    assert table.values(SJD + 0.3) == (12.0, 1.8, 2)
    # outside the table: the global values, flag 1
    assert table.values(SJD + 10) == (10.0, 1.5, 1)


def test_estimate(table):
    hs = {'SCI': 1000.0, 'SKYE': 500.0, 'SKYW': 20000.0}
    xs = {'SCI': 1.3, 'SKYE': 1.1, 'SKYW': 1.6}
    est = G.estimate(table, iso(SJD), hs, xs)
    for tel in G.TELESCOPES:
        best = G.model_c1(hs[tel], xs[tel], 8.0, 1.2, H0, N, ALPHA)
        assert est[tel]['best'] == pytest.approx(best)
        assert est[tel]['flag'] == 3
        assert est[tel]['err'] == pytest.approx(0.040 * best)
        assert est[tel]['glob'] == pytest.approx(G.model_c1(hs[tel], xs[tel], 10.0, 1.5, H0, N, ALPHA))
    # after the table: flag 1, with its error
    est = G.estimate(table, iso(SJD + 10), hs, xs)
    assert est['SCI']['flag'] == 1
    assert est['SCI']['best'] == pytest.approx(est['SCI']['glob'])
    assert est['SCI']['err'] == pytest.approx(0.127 * est['SCI']['best'])


@pytest.mark.parametrize('h, x', [(np.nan, 1.2), (-999, 1.2), (500.0, None), (500.0, 0.5), (500.0, 'x')])
def test_estimate_invalid(table, h, x):
    est = G.estimate(table, iso(SJD), {'SCI': h}, {'SCI': x})
    assert est['SCI'] == dict(best=G.MISSING, flag=G.FLAG_NONE, err=G.MISSING, glob=G.MISSING)
    # the other telescopes have no values given at all
    assert est['SKYE']['flag'] == G.FLAG_NONE


def test_header_cards(table):
    cards = G.header_cards(table, iso(SJD), {'SCI': 1234.5678, 'SKYE': 500.0, 'SKYW': 20000.0},
                           {'SCI': 1.876543, 'SKYE': 1.1, 'SKYW': 1.6})
    assert len(cards) == 14
    assert cards['HIERARCH SKY GEO_MODEL'][0] == 'C1'
    assert cards['HIERARCH SKY GEO_TABLE'][0] == 'geo.fits'
    assert cards['HIERARCH SKY SCI_GEO_FLAG'][0] == 3
    # every card fits in 80 characters without its comment being cut
    hdr = fits.Header()
    for key, (value, comment) in cards.items():
        hdr[key] = (value, comment)
    for card in hdr.cards:
        assert len(card.image) == 80
        assert card.comment in card.image
    # the values are rounded to 3 decimals
    assert cards['HIERARCH SKY SCI_GEO_BEST'][0] == round(cards['HIERARCH SKY SCI_GEO_BEST'][0], 3)
    # the comments give 1 R as Halpha line flux in one fiber, the units of the spectra
    assert G.RAYLEIGH_FIBER == pytest.approx(5.540e-15, rel=1e-3)
    assert cards['HIERARCH SKY SCI_GEO_BEST'][1] == 'Ha best [R=5.540e-15 erg/s/cm2/fiber]'
    # without an estimate (-999) the cards fit too
    none = G.header_cards(table, iso(SJD), {'SCI': -999.0, 'SKYE': None, 'SKYW': 500.0},
                          {'SCI': 1.2, 'SKYE': 1.1, 'SKYW': 0.5})
    assert none['HIERARCH SKY SKYW_GEO_FLAG'][0] == G.FLAG_NONE
    hdr = fits.Header()
    for key, (value, comment) in none.items():
        hdr[key] = (value, comment)
    for card in hdr.cards:
        assert len(card.image) == 80 and card.comment in card.image


@pytest.mark.parametrize('drop', [dict(drop_header='ALPHA'), dict(drop_column='RBG')])
def test_table_incomplete(tmp_path, drop):
    with pytest.raises(ValueError):
        G.GeocoronalTable.from_file(write_table(tmp_path / 'bad.fits', **drop))


def test_sky_header_cards(tmp_path, monkeypatch):
    calib = tmp_path / 'calib'
    (calib / G.TABLE_DIR).mkdir(parents=True)
    write_table(calib / G.TABLE_DIR / 'geo.fits')
    monkeypatch.setattr(G, 'table_name', lambda config=None: 'geo.fits')
    monkeypatch.setattr(G, 'table_path', lambda name, calib_dir=None: str(calib / G.TABLE_DIR / name))
    G._load.cache_clear()
    header = fits.Header(dict(OBSTIME=iso(SJD), SCIAM=1.3, SKYEAM=1.1, SKYWAM=1.6))
    cards = G.sky_header_cards(header, {'SCI': 1000.0, 'SKYE': 500.0, 'SKYW': 20000.0})
    assert cards['HIERARCH SKY SKYW_GEO_BEST'][0] == round(G.model_c1(20000.0, 1.6, 8.0, 1.2, H0, N, ALPHA), 3)
    # a missing table: no cards
    monkeypatch.setattr(G, 'table_name', lambda config=None: 'none.fits')
    assert G.sky_header_cards(header, {'SCI': 1000.0}) == {}
    # none configured: no cards
    monkeypatch.setattr(G, 'table_name', lambda config=None: None)
    assert G.sky_header_cards(header, {'SCI': 1000.0}) == {}
    G._load.cache_clear()


def test_table_name():
    assert G.table_name({'geocoronal_table': 'geo.fits'}) == 'geo.fits'
    assert G.table_name({'geocoronal_table': None}) is None
    assert G.table_name({}) is None
    # the configuration of the package names a table, at the top level (not among the options
    # passed to the science reduction)
    from lvmdrp import config
    assert G.table_name(config) == config['geocoronal_table']
    assert 'geocoronal_table' not in config['reduction_steps']['science_reduction']


def test_geocoronal_columns():
    cols = G.geocoronal_columns()
    assert len(cols) == 14
    assert cols['skye_geo_best'] == ('SKY SKYE_GEO_BEST', 'float64')
    assert cols['geo_table'] == ('SKY GEO_TABLE', 'str')


def test_select_exposures_unknown_position():
    """ an exposure that stopped has a row in the drpall, but no positions """
    from astropy.table import Table
    from lvmdrp.core import geocoronal_build as gb
    drpall = Table({'expnum': [1, 2], 'mjd': [60300, 60300], 'tileid': [11111, 11111], 'exptime': [gb.EXPTIME] * 2,
                    'obstime': ['2023-12-22T03:00:00.000', '-999'], 'sci_amass': [1.1, -999.], 'moon_alt': [-20., -999.],
                    **{f'{t}_{k}': [v, -999.] for t in gb.SKY_TELESCOPES for k, v in (('ra', 30.), ('dec', -20.), ('amass', 1.2))}})
    fields = Table({'name': ['A'], 'ra[deg]': [30.], 'dec[deg]': [-20.]})
    assert {j['EXPNUM'] for j in gb.select_exposures(drpall, fields, 60000, 61000)} == {1}
