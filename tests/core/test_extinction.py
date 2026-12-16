# encoding: utf-8
"""Tests for the extinction of each row at its own telescope's airmass (lvmdrp.core.extinction)."""

import numpy as np
import pytest
from astropy import units as u
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time

from lvmdrp.core import extinction
from lvmdrp.core.constants import LVM_ELEVATION, LVM_LAT, LVM_LON

K = 0.2  # a flat extinction curve, mag per airmass
WAVE = np.linspace(3600.0, 9800.0, 5)
SLITMAP = Table({'telescope': ['Sci', 'Sci', 'SkyE', 'SkyW', 'Spec', 'Spec'],
                 'orig_ifulabel': ['S1-1', 'S1-2', 'A1-1', 'B1-1', 'P1-1', 'P1-2']})


def _header(**cards):
    header = fits.Header({'SCIAM': 1.3, 'SKYEAM': 1.1, 'SKYWAM': 1.6, 'FLUXCAL': 'STD',
                          'STD1FIB': 'P1-1', 'STD1AM': 1.4, 'STD2FIB': 'P1-2',
                          extinction.CONVENTION_KEY: extinction.CONVENTION_ROW})
    header.update(cards)
    return header


@pytest.fixture
def flat_curve(monkeypatch):
    monkeypatch.setattr(extinction, 'extinction_curve', lambda wave: np.full(len(wave), K))


def test_row_airmasses():
    secz = extinction.row_airmasses(_header(), SLITMAP)
    # the standard without an airmass card (STD2) keeps the Science airmass
    np.testing.assert_allclose(secz, [1.3, 1.3, 1.1, 1.6, 1.4, 1.3])


def test_row_airmasses_from_given_standards():
    secz = extinction.row_airmasses(_header(), SLITMAP, standards={2: 1.25})
    np.testing.assert_allclose(secz[4:], [1.3, 1.25])


@pytest.mark.parametrize('value', [None, 0.5, -999.0])
def test_unusable_sky_airmass_falls_back_to_science(value):
    header = _header(SKYEAM=value) if value is not None else _header()
    if value is None:
        del header['SKYEAM']
    secz = extinction.row_airmasses(header, SLITMAP)
    assert secz[2] == pytest.approx(1.3)


def test_standard_airmasses():
    header = _header(STD1ACQ=True, STD1RA=60.0, STD1DE=-30.0, STD1T0='2024-01-08T03:00:00',
                     STD2ACQ=False, STD2RA=61.0, STD2DE=-31.0, STD2T0='2024-01-08T03:00:00',
                     STD3ACQ=True, STD3FIB='P9-9', STD3RA=62.0, STD3DE=-32.0, STD3T0='2024-01-08T03:00:00')
    airmasses = extinction.standard_airmasses(header, SLITMAP)
    # STD2 was not acquired; STD3's fiber is not in the slit map
    assert list(airmasses) == [1]
    lco = EarthLocation(lat=LVM_LAT, lon=LVM_LON, height=LVM_ELEVATION * u.m)
    expected = SkyCoord(60.0, -30.0, unit='deg').transform_to(
        AltAz(obstime=Time('2024-01-08T03:00:00'), location=lco)).secz.value
    assert airmasses[1] == pytest.approx(expected)


def test_no_factor_without_the_convention(flat_curve):
    header = _header()
    del header[extinction.CONVENTION_KEY]
    assert extinction.science_airmass_factors(header, SLITMAP, WAVE) is None
    assert extinction.science_airmass_factors(_header(FLUXCAL='NONE'), SLITMAP, WAVE) is None


def test_science_airmass_factors(flat_curve):
    factor = extinction.science_airmass_factors(_header(), SLITMAP, WAVE)
    secz = np.array([1.3, 1.3, 1.1, 1.6, 1.4, 1.3])
    np.testing.assert_allclose(factor, np.repeat(10 ** (0.4 * K * (1.3 - secz))[:, None], len(WAVE), axis=1))
    np.testing.assert_array_equal(factor[0], 1.0)


def test_science_airmass_factors_mod(flat_curve, monkeypatch):
    def transmissions(wave, lsf, header, airmasses, telluric_corrector=None):
        return {float(a): np.exp(-0.1 * float(a)) * np.ones(len(wave)) for a in set(airmasses)}

    monkeypatch.setattr(extinction, 'telluric_transmissions', transmissions)
    factor = extinction.science_airmass_factors(_header(FLUXCAL='MOD'), SLITMAP, WAVE, lsf=np.ones(len(WAVE)))
    secz = np.array([1.3, 1.3, 1.1, 1.6, 1.4, 1.3])
    expected = 10 ** (0.4 * K * (1.3 - secz)) * np.exp(-0.1 * secz) / np.exp(-0.1 * 1.3)
    np.testing.assert_allclose(factor[:, 0], expected)
    with pytest.raises(ValueError):
        extinction.science_airmass_factors(_header(FLUXCAL='MOD'), SLITMAP, WAVE)
