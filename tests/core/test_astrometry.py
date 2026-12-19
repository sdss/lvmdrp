# encoding: utf-8
#
# Tests for the IFU-centre position shared by the run and ``drp cache-sci-xp``

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from lvmdrp.core.astrometry import set_fibers_astrometry, set_telescope_astrometry, telescope_center
from lvmdrp.core.constants import FIDUCIAL_PLATESCALE
from lvmdrp.core.image import Image
from lvmdrp.main import read_fibermap


def _guider_header(ra, dec, pa=0.0):
    """ a solved guider-coadd header whose pixel (2500, 1000) is at (ra, dec) """
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crpix = [2501, 1001]  # 1-based, so pixel (2500, 1000) 0-based
    w.wcs.crval = [ra, dec]
    scale = 1.0 / 3600
    pa_rad = np.deg2rad(pa)
    w.wcs.cd = scale * np.array([[np.cos(pa_rad), -np.sin(pa_rad)], [-np.sin(pa_rad), -np.cos(pa_rad)]])
    header = w.to_header()
    header['SOLVED'] = True
    return header


def test_telescope_center_commanded():
    header = fits.Header({'POSCIRA': 150.25, 'POSCIDE': -30.5, 'POSCIPA': 12.0, 'TESCIRA': 1.0, 'TESCIDE': 2.0})
    assert telescope_center('Sci', None, header) == (150.25, -30.5, 12.0, 'CMD position')


@pytest.mark.parametrize('cards', [{}, {'POSCIRA': -999.0, 'POSCIDE': -999.0, 'POSCIPA': 5.0}])
def test_telescope_center_no_position(cards):
    assert telescope_center('Sci', None, fits.Header(cards)) == (0.0, 0.0, 0.0, 'CMD position')


def test_telescope_center_guider_wins():
    header = fits.Header({'POSCIRA': 150.0, 'POSCIDE': -30.0, 'POSCIPA': 0.0})
    ra, dec, _, source = telescope_center('Sci', _guider_header(150.01, -30.02), header)
    assert source == 'GDR coadd'
    assert ra == pytest.approx(150.01, abs=1e-9)
    assert dec == pytest.approx(-30.02, abs=1e-9)


@pytest.mark.parametrize('guider', [None, _guider_header(83.8, -5.4, pa=20.0)])
def test_fibre_975_at_the_centre(guider):
    """ the run's fibre 975 (used to select the field stars) is the position telescope_center gives """
    slitmap = read_fibermap(as_table=True)
    header = fits.Header({'POSCIRA': 83.81, 'POSCIDE': -5.39, 'POSCIPA': 20.0})
    img = Image(data=np.zeros((2, 2)), header=header.copy(), slitmap=slitmap)
    set_telescope_astrometry('Sci', guider, img)
    set_fibers_astrometry(img, 'Sci', platescale=FIDUCIAL_PLATESCALE)

    ra, dec, _, _ = telescope_center('Sci', guider, header)
    fib = img.getSlitmap()[img.getSlitmap()['fiberid'] == 975]
    assert fib['xpmm'][0] == 0 and fib['ypmm'][0] == 0
    assert fib['ra'].value[0] == pytest.approx(ra, abs=1e-9)
    assert fib['dec'].value[0] == pytest.approx(dec, abs=1e-9)
