# encoding: utf-8
#
# Tests for the sky telescopes' fallback position and the sky field names from the observed positions

import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from lvmdrp.core.astrometry import (group_position_keywords, label_position_keywords, name_sky_fields, read_sky_fields,
                                    set_telescope_astrometry, telescope_center)
from lvmdrp.core.image import Image
from lvmdrp.main import read_fibermap

# a small list of sky fields: name, RA, Dec
FIELDS = [('grid001', 10.0, -30.0), ('grid002', 20.0, -30.0), ('WHAM_south_04', 351.578, -15.7287), ('grid003', 359.9, -40.0)]


def _fields():
    names = np.array([f[0] for f in FIELDS])
    return names, SkyCoord([f[1] for f in FIELDS], [f[2] for f in FIELDS], unit='deg')


def _guider_header(ra, dec):
    """ a solved guider-coadd header whose pixel (2500, 1000) is at (ra, dec) """
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crpix = [2501, 1001]
    w.wcs.crval = [ra, dec]
    w.wcs.cd = np.array([[1, 0], [0, -1]]) / 3600
    header = w.to_header()
    header['SOLVED'] = True
    return header


def _frame(cards):
    return Image(data=np.zeros((2, 2)), header=fits.Header(cards), slitmap=read_fibermap(as_table=True))


# --- the fallback: guider, then reported position (sky telescopes only), then commanded position

def test_sky_fallback_to_reported_position():
    header = fits.Header({'POSKYERA': 20.0, 'POSKYEDE': -30.0, 'POSKYEPA': 7.0, 'TESKYERA': 10.001, 'TESKYEDE': -30.002})
    assert telescope_center('SkyE', None, header) == (10.001, -30.002, 7.0, 'TES position')


@pytest.mark.parametrize('cards', [{}, {'TESKYWRA': -999.0, 'TESKYWDE': -999.0}, {'TESKYWRA': 0.0, 'TESKYWDE': 0.0},
                                   {'TESKYWRA': 'nan', 'TESKYWDE': 5.0}])
def test_sky_fallback_to_commanded_without_reported(cards):
    header = fits.Header({'POSKYWRA': 20.0, 'POSKYWDE': -30.0, 'POSKYWPA': 3.0, **cards})
    assert telescope_center('SkyW', None, header) == (20.0, -30.0, 3.0, 'CMD position')


def test_sci_keeps_commanded_fallback():
    header = fits.Header({'POSCIRA': 150.0, 'POSCIDE': -30.0, 'POSCIPA': 0.0, 'TESCIRA': 151.0, 'TESCIDE': -31.0})
    assert telescope_center('Sci', None, header)[3] == 'CMD position'


def test_guider_before_reported_position():
    header = fits.Header({'TESKYERA': 10.5, 'TESKYEDE': -30.5})
    ra, dec, _, source = telescope_center('SkyE', _guider_header(10.0, -30.0), header)
    assert source == 'GDR coadd' and ra == pytest.approx(10.0) and dec == pytest.approx(-30.0)


def test_set_telescope_astrometry_records_reported_position():
    img = _frame({'POSKYERA': 20.0, 'POSKYEDE': -30.0, 'POSKYEPA': 7.0, 'TESKYERA': 10.0, 'TESKYEDE': -30.0})
    set_telescope_astrometry('SkyE', None, img)
    hdr = img.getHeader()
    assert (hdr['SKYERA'], hdr['SKYEDEC'], hdr['SKYEPA'], hdr['SKYEASRC']) == (10.0, -30.0, 7.0, 'TES position')
    assert hdr.comments['SKYERA'] == 'SkyE adopted RA [deg]'
    assert hdr.comments['SKYEPA'] == 'SkyE adopted PA [deg]'
    assert hdr.comments['SKYEASRC'] == 'SkyE adopted source: reported position'


# --- the names

def _named(cards):
    img = _frame(cards)
    outcomes = name_sky_fields(img, sky_fields=_fields())
    return img.getHeader(), outcomes


def test_names_swapped_by_the_header_are_corrected():
    """ the header names the two fields the wrong way round; the guided positions decide """
    hdr, outcomes = _named({'SKYERA': 10.0003, 'SKYEDEC': -30.0002, 'SKYEASRC': 'GDR coadd', 'SKYENAME': 'grid002',
                            'SKYWRA': 20.0, 'SKYWDEC': -30.0, 'SKYWASRC': 'GDR coadd', 'SKYWNAME': 'grid001'})
    assert (hdr['SKYENAME'], hdr['SKYWNAME']) == ('grid001', 'grid002')
    assert (hdr['SKYECNAM'], hdr['SKYWCNAM']) == ('grid002', 'grid001')
    assert outcomes == {'SkyE': 'corrected', 'SkyW': 'corrected'}
    assert hdr['SKYENCHK'] == 'corrected'


def test_half_matched_and_confirmed():
    hdr, outcomes = _named({'SKYERA': 10.0, 'SKYEDEC': -30.0, 'SKYEASRC': 'GDR coadd', 'SKYENAME': 'grid001',
                            'SKYWRA': 351.578, 'SKYWDEC': -15.7287, 'SKYWASRC': 'GDR coadd', 'SKYWNAME': 'grid001'})
    assert (hdr['SKYENAME'], hdr['SKYWNAME']) == ('grid001', 'WHAM_south_04')
    assert outcomes == {'SkyE': 'confirmed', 'SkyW': 'corrected'}


def test_reported_position_is_named_and_commanded_is_not():
    hdr, outcomes = _named({'SKYERA': 20.05, 'SKYEDEC': -30.05, 'SKYEASRC': 'TES position', 'SKYENAME': 'grid001',
                            'SKYWRA': 10.0, 'SKYWDEC': -30.0, 'SKYWASRC': 'CMD position', 'SKYWNAME': 'grid002'})
    assert (hdr['SKYENAME'], hdr['SKYWNAME']) == ('grid002', 'grid002')
    assert outcomes == {'SkyE': 'corrected', 'SkyW': 'unchecked'}


def test_unmatched_keeps_the_name():
    """ further than 0.25 deg from every field, and across RA 0 within it """
    hdr, outcomes = _named({'SKYERA': 10.4, 'SKYEDEC': -30.0, 'SKYEASRC': 'GDR coadd', 'SKYENAME': 'grid001',
                            'SKYWRA': 0.05, 'SKYWDEC': -40.0, 'SKYWASRC': 'GDR coadd', 'SKYWNAME': 'grid001'})
    assert hdr['SKYENAME'] == 'grid001' and outcomes['SkyE'] == 'unmatched'
    assert hdr['SKYWNAME'] == 'grid003' and outcomes['SkyW'] == 'corrected'


def test_without_a_field_list_names_are_kept(tmp_path, monkeypatch):
    monkeypatch.setenv('LVMCORE_DIR', str(tmp_path))
    img = _frame({'SKYERA': 20.0, 'SKYEDEC': -30.0, 'SKYEASRC': 'GDR coadd', 'SKYENAME': 'grid001',
                  'SKYWRA': 10.0, 'SKYWDEC': -30.0, 'SKYWASRC': 'GDR coadd', 'SKYWNAME': 'grid002'})
    with pytest.warns(UserWarning, match='no list of sky fields'):
        outcomes = name_sky_fields(img)
    hdr = img.getHeader()
    assert (hdr['SKYENAME'], hdr['SKYWNAME']) == ('grid001', 'grid002')
    assert set(outcomes.values()) == {'unchecked'}


def test_read_sky_fields(tmp_path):
    path = tmp_path / 'sky_fields.txt'
    path.write_text('# a list\n# name ra dec\n' + ''.join(f'{n}  {ra}  {dec}\n' for n, ra, dec in FIELDS))
    names, positions = read_sky_fields(str(path))
    assert list(names) == [f[0] for f in FIELDS]
    assert positions[2].ra.deg == pytest.approx(351.578) and positions[2].dec.deg == pytest.approx(-15.7287)
    assert read_sky_fields(str(tmp_path / 'missing.txt')) is None


# --- the comments on the commanded, reported and adopted positions

def test_commanded_and_reported_positions_get_comments():
    img = _frame({'POSCIRA': 82.957216, 'POSCIDE': -68.985249, 'POSCIPA': 356.7876,
                  'POSKYERA': 70.8595, 'POSKYEDE': -56.128, 'POSKYEPA': 0.0})
    img.setHdrValue('TESCIRA', 82.935461, 'Sci telescope reported RA [deg]')
    label_position_keywords(img)
    hdr = img.getHeader()
    assert hdr['POSCIRA'] == 82.957216 and hdr['POSKYEDE'] == -56.128 and hdr['TESCIRA'] == 82.935461
    assert hdr.comments['POSCIRA'] == 'Sci commanded RA [deg]'
    assert hdr.comments['POSKYEDE'] == 'SkyE commanded Dec [deg]'
    assert hdr.comments['POSKYEPA'] == 'SkyE commanded PA [deg]'
    assert hdr.comments['TESCIRA'] == 'Sci reported RA [deg], by the telescope'
    assert 'POSKYWRA' not in hdr
    assert all(len(card.image) == 80 for card in hdr.cards)


# --- the order of the position keywords

def test_position_keywords_grouped():
    cards = [('TESCIRA', 82.94, 'Sci telescope reported RA [deg]'), ('TESCIDE', -68.98, 'Sci telescope reported Dec [deg]'),
             ('TESCIAM', 1.3, 'Sci telescope airmass'),
             ('TESKYERA', 90.13, 'SkyE telescope reported RA [deg]'), ('TESKYEDE', -69.98, 'SkyE telescope reported Dec [deg]'),
             ('POSCIRA', 82.96, ''), ('POSCIDE', -68.99, ''), ('POSCIPA', 356.8, ''),
             ('POSKYERA', 70.86, ''), ('POSKYEDE', -56.13, ''), ('POSKYEPA', 0.0, ''), ('SKYENAME', 'WHAM_south_08', ''),
             ('EXPTIME', 900.0, 'exposure time')]
    img = Image(data=np.zeros((2, 2)), header=fits.Header(cards), slitmap=read_fibermap(as_table=True))
    for key, value in (('SCIRA', 82.957), ('SCIDEC', -68.985), ('SCIPA', -3.3), ('SCIASRC', 'GDR coadd'),
                       ('SKYERA', 90.14), ('SKYEDEC', -69.97), ('SKYEPA', 1.5), ('SKYEASRC', 'GDR coadd')):
        img.setHdrValue(key, value, 'adopted')
    name_sky_fields(img, sky_fields=(np.array(['grid132']), SkyCoord([90.1395], [-69.9652], unit='deg')))
    label_position_keywords(img)
    group_position_keywords(img)
    hdr = img.getHeader()
    assert list(hdr.keys()) == ['POSCIRA', 'POSCIDE', 'POSCIPA', 'TESCIRA', 'TESCIDE', 'SCIRA', 'SCIDEC', 'SCIPA', 'SCIASRC',
                                'TESCIAM',
                                'POSKYERA', 'POSKYEDE', 'POSKYEPA', 'SKYECNAM', 'TESKYERA', 'TESKYEDE',
                                'SKYERA', 'SKYEDEC', 'SKYEPA', 'SKYEASRC', 'SKYENAME', 'SKYENCHK',
                                'EXPTIME', 'SKYWCNAM', 'SKYWNAME', 'SKYWNCHK', 'COMMENT']
    assert hdr['SKYECNAM'] == 'WHAM_south_08' and hdr.comments['SKYECNAM'] == 'SkyE commanded field name'
    assert hdr['SKYENAME'] == 'grid132' and hdr.comments['POSCIRA'] == 'Sci commanded RA [deg]'
    assert hdr.comments['TESCIRA'] == 'Sci reported RA [deg], by the telescope' and hdr['SCIASRC'] == 'GDR coadd'


def test_all_position_comments_fit_on_the_card():
    """ the longest values and comments, for every telescope and every source """
    img = _frame({f'{po}{q}': -68.98524865023077 for po in ('POSCI', 'POSKYE', 'POSKYW') for q in ('RA', 'DE', 'PA')})
    for label in ('SCI', 'SKYE', 'SKYW'):
        img.setHdrValue(f'TE{label}RA', -68.976862, '')
        img.setHdrValue(f'TE{label}DE', -68.976862, '')
    label_position_keywords(img)
    for source in ('GDR coadd', 'TES position', 'CMD position'):
        for telescope in ('Sci', 'SkyE', 'SkyW'):
            img.setHdrValue(f'{telescope.upper()}RA', -68.98523871575932, f'{telescope} adopted RA [deg]')
            img.setHdrValue(f'{telescope.upper()}ASRC', source, f'{telescope} adopted source: commanded position')
    name_sky_fields(img, sky_fields=_fields())
    hdr = img.getHeader()
    for card in hdr.cards:
        assert len(card.image) == 80 and card.comment in card.image, card.image
