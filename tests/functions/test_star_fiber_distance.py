# encoding: utf-8
"""Tests of the star-to-fiber distance used by the science-field flux calibration."""

import numpy as np
import pytest
from lvmdrp.functions.fluxCalMethod import star_fiber_distance

ARCSEC = 1 / 3600


@pytest.mark.parametrize('dec', [0.0, -30.0, -45.0, -60.0, -70.0, -85.0])
def test_east_west_offset_is_on_the_sky(dec):
    """A star 10 arcsec east of a fiber centre is 10 arcsec away at every declination."""
    fiber_ra = 120.0
    star_ra = fiber_ra + 10 * ARCSEC / np.cos(np.radians(dec))
    d = star_fiber_distance(star_ra, dec, [fiber_ra], [dec])
    assert d[0] / ARCSEC == pytest.approx(10.0, abs=1e-3)


def test_north_south_offset_unchanged():
    d = star_fiber_distance(200.0, -70.0 + 12 * ARCSEC, [200.0], [-70.0])
    assert d[0] / ARCSEC == pytest.approx(12.0, abs=1e-3)


def test_across_ra_zero():
    """A star and a fiber on opposite sides of RA 0 are close, not about 360 degrees apart."""
    dec = -40.0
    step = 5 * ARCSEC / np.cos(np.radians(dec))
    d = star_fiber_distance(360.0 - step, dec, [step], [dec])
    assert d[0] / ARCSEC == pytest.approx(10.0, abs=1e-3)


def haversine(ra1, dec1, ra2, dec2):
    """Great-circle distance in degrees, written out independently of astropy."""
    ra1, dec1, ra2, dec2 = (np.radians(np.asarray(x, dtype=float)) for x in (ra1, dec1, ra2, dec2))
    a = np.sin((dec2 - dec1) / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(a)))


def test_matches_haversine_and_keeps_stars_within_16_arcsec():
    """Against the haversine formula; at Dec -70 the old formula lost a star the new one keeps."""
    rng = np.random.default_rng(317)
    fiber_ra = rng.uniform(0, 360, 50)
    fiber_dec = rng.uniform(-89, 30, 50)
    star_ra, star_dec = 150.0, -70.0
    d = star_fiber_distance(star_ra, star_dec, fiber_ra, fiber_dec)
    expected = haversine(star_ra, star_dec, fiber_ra, fiber_dec)
    np.testing.assert_allclose(d, expected, rtol=0, atol=1e-9)

    # 10 arcsec east of a fiber at Dec -70: inside the 16 arcsec radius
    r_spaxel = 16 * ARCSEC
    fra, fdec = 150.0, -70.0
    sra = fra + 10 * ARCSEC / np.cos(np.radians(fdec))
    old = np.sqrt((sra - fra) ** 2 + (fdec - fdec) ** 2)
    assert old > r_spaxel
    assert star_fiber_distance(sra, fdec, [fra], [fdec])[0] < r_spaxel
