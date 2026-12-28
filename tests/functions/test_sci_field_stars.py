# encoding: utf-8
"""Tests of the field-star selection and the local background of the science-field flux calibration."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.table import Table

from lvmdrp.core.fluxcal import GaiaXPSpectra
from lvmdrp.functions import fluxCalMethod
from lvmdrp.functions.fluxCalMethod import choose_field_stars, local_background, select_field_stars

ARCSEC = 1 / 3600
PITCH = 37.1


def offset(ra, dec, east, north):
    """RA, Dec of a point east, north arcsec from (ra, dec), as on the sky."""
    return ra + east * ARCSEC / np.cos(np.radians(dec)), dec + north * ARCSEC


def hex_fibers(ra0, dec0, rings=2):
    """Fiber centers on a hexagonal grid of PITCH arcsec around (ra0, dec0), center first."""
    pos = []
    for q in range(-rings, rings + 1):
        for r in range(-rings, rings + 1):
            if abs(q + r) > rings:
                continue
            x = PITCH * (q + r / 2)
            y = PITCH * r * np.sqrt(3) / 2
            pos.append((np.hypot(x, y), x, y))
    pos.sort()
    ra, dec = zip(*[offset(ra0, dec0, x, y) for _, x, y in pos])
    return np.array(ra), np.array(dec), np.array([p[0] for p in pos])


def stars(rows):
    """Star list as fetch_field_stars returns it; rows of (ra, dec, G, has_xp)."""
    ra, dec, g, xp = zip(*rows)
    return pd.DataFrame({'source_id': np.arange(1, len(rows) + 1), 'ra': ra, 'dec': dec,
                         'phot_g_mean_mag': g, 'bp_rp': 1.0, 'has_xp_continuous': xp})


RA0, DEC0 = 80.0, -70.0
FRA, FDEC, FDIST = hex_fibers(RA0, DEC0)


def test_keeps_a_star_on_a_fiber_and_drops_the_others():
    """Kept: XP, bright enough, within 16". Dropped: no XP, too faint, between fibers."""
    s = stars([(*offset(FRA[0], FDEC[0], 10, 0), 12.0, True),     # 10" east of a fiber at Dec -70: kept
               (*offset(FRA[1], FDEC[1], 0, 3), 12.5, False),     # no XP spectrum
               (*offset(FRA[2], FDEC[2], 0, 3), 14.2, True),      # fainter than the limit
               (*offset(FRA[3], FDEC[3], 0, 18.55), 12.0, True)])  # half way between two fibers
    kept = select_field_stars(s, FRA, FDEC, lim_mag=14.0, n_max=15)
    assert list(kept.source_id) == [1]
    assert kept.fiber[0] == 0
    assert kept.fiber_dist[0] == pytest.approx(10.0, abs=1e-3)


@pytest.mark.parametrize('dmag, kept', [(1.0, False), (2.4, False), (2.6, True), (4.0, True)])
def test_a_second_star_in_the_fiber_spoils_it_if_bright_enough(dmag, kept):
    """A star with 10 % or more of the flux (within 2.5 mag) in the same fiber spoils the candidate."""
    s = stars([(*offset(FRA[0], FDEC[0], 2, 0), 12.0, True),
               (*offset(FRA[0], FDEC[0], -12, 5), 12.0 + dmag, False)])
    out = select_field_stars(s, FRA, FDEC, lim_mag=14.0, n_max=15)
    assert (1 in set(out.source_id)) is kept


def test_two_candidates_in_one_fiber_are_both_dropped():
    s = stars([(*offset(FRA[4], FDEC[4], 3, 0), 12.0, True),
               (*offset(FRA[4], FDEC[4], -8, 0), 12.5, True),
               (*offset(FRA[5], FDEC[5], 0, 0), 13.0, True)])
    assert list(select_field_stars(s, FRA, FDEC, lim_mag=14.0, n_max=15).source_id) == [3]


def test_brightest_n_first_and_index_from_zero():
    s = stars([(FRA[k], FDEC[k], g, True) for k, g in zip(range(1, 7), [13.0, 11.0, 12.5, 10.0, 13.5, 12.0])])
    out = select_field_stars(s, FRA, FDEC, lim_mag=14.0, n_max=3)
    assert list(out.phot_g_mean_mag) == [10.0, 11.0, 12.0]
    assert list(out.index) == [0, 1, 2]
    assert list(out.fiber) == [4, 2, 6]


def test_no_candidates():
    s = stars([(*offset(FRA[0], FDEC[0], 0, 0), 15.0, True)])
    out = select_field_stars(s, FRA, FDEC, lim_mag=14.0, n_max=15)
    assert len(out) == 0
    assert {'fiber', 'fiber_dist'} <= set(out.columns)


def frame(values, nwave=20):
    """A stand-in for the RSS: fiber i holds the constant values[i]; nothing masked."""
    data = np.repeat(np.asarray(values, dtype=float)[:, None], nwave, axis=1)
    return SimpleNamespace(_data=data, _mask=np.zeros_like(data, dtype=bool))


def live_fibers():
    return Table({'fiberid': np.arange(1, len(FRA) + 1), 'ra': FRA, 'dec': FDEC})


def test_local_background_is_the_median_of_the_ring():
    """The star's own fiber (100) is left out; the background is the median of its six neighbors."""
    values = np.full(len(FRA), 50.0)
    values[0] = 100.0
    ring = np.where((FDIST > 1) & (FDIST < 1.2 * PITCH))[0]
    assert ring.size == 6
    values[ring] = [1, 2, 3, 4, 5, 6]
    bg, n = local_background(frame(values), 0, live_fibers(), stars([(RA0, DEC0, 12.0, True)]), 12.0)
    assert n == 6
    np.testing.assert_allclose(bg, 3.5)


def test_fibers_with_a_bright_star_are_left_out():
    values = np.full(len(FRA), 50.0)
    ring = np.where((FDIST > 1) & (FDIST < 1.2 * PITCH))[0]
    values[ring] = [1, 2, 3, 4, 5, 60]
    s = stars([(RA0, DEC0, 12.0, True),
               (*offset(FRA[ring[5]], FDEC[ring[5]], 4, 0), 13.0, False),   # 1 mag fainter: leaves its fiber out
               (*offset(FRA[ring[0]], FDEC[ring[0]], 4, 0), 15.0, False)])  # 3 mag fainter: its fiber is kept
    bg, n = local_background(frame(values), 0, live_fibers(), s, 12.0)
    assert n == 5
    np.testing.assert_allclose(bg, 3.0)


def test_next_ring_when_too_few_fibers_are_left():
    """With only two neighbors live, the second ring is added."""
    ring = np.where((FDIST > 1) & (FDIST < 1.2 * PITCH))[0]
    keep = np.ones(len(FRA), dtype=bool)
    keep[ring[2:]] = False
    live = live_fibers()[keep]
    values = np.full(len(FRA), 7.0)
    values[0] = 100.0
    bg, n = local_background(frame(values), 0, live, stars([(RA0, DEC0, 12.0, True)]), 12.0)
    second = np.sum(keep & (FDIST > 1) & (FDIST < 2.2 * PITCH))
    assert n == second > 2
    np.testing.assert_allclose(bg, 7.0)


def test_masked_pixels_are_ignored():
    values = np.full(len(FRA), 5.0)
    rss = frame(values)
    ring = np.where((FDIST > 1) & (FDIST < 1.2 * PITCH))[0]
    rss._data[ring[0], 3] = 1e6
    rss._mask[ring[0], 3] = True
    bg, _ = local_background(rss, 0, live_fibers(), stars([(RA0, DEC0, 12.0, True)]), 12.0)
    np.testing.assert_allclose(bg, 5.0)


def test_star_fiber_not_live():
    bg, n = local_background(frame(np.ones(len(FRA))), 0, live_fibers()[1:], stars([(RA0, DEC0, 12.0, True)]), 12.0)
    assert bg is None and n == 0


def test_fetch_field_stars_reads_the_cache(tmp_path):
    """A cached list is read without asking Gaia; the XP flag becomes a boolean, column names lower case."""
    t = Table({'SOURCE_ID': [1, 2], 'RA': [10.0, 10.1], 'DEC': [-30.0, -30.1], 'PHOT_G_MEAN_MAG': [12.0, 15.5],
               'BP_RP': [0.8, 1.2], 'HAS_XP_CONTINUOUS': ['True', 'False']})
    t.write(tmp_path / '123_field_G16.5.ecsv', format='ascii.ecsv')
    s = GaiaXPSpectra(cache_dir=tmp_path).fetch_field_stars(123, 10.0, -30.0, lim_mag=16.5)
    assert list(s.columns) == ['source_id', 'ra', 'dec', 'phot_g_mean_mag', 'bp_rp', 'has_xp_continuous']
    assert s.has_xp_continuous.dtype == bool
    assert list(s.has_xp_continuous) == [True, False]


def test_choose_field_stars_uses_live_fibers_and_keeps_the_list(tmp_path):
    """Fibers that are dead or not in the science IFU have no star; the list chosen is written for drp gaia-cache."""
    s = stars([(FRA[k], FDEC[k], g, True) for k, g in ((0, 12.0), (1, 11.0), (2, 13.0), (3, 13.5))])
    Table.from_pandas(s).write(tmp_path / '7_field_G16.5.ecsv', format='ascii.ecsv')
    slitmap = live_fibers()
    slitmap['fiberid'] += 100
    slitmap['targettype'] = ['science'] * len(FRA)
    slitmap['fibstatus'] = 0
    slitmap['fibstatus'][1] = 1
    slitmap['targettype'][2] = 'SKY'
    field, chosen = choose_field_stars(7, RA0, DEC0, slitmap, cache_dir=str(tmp_path))
    assert len(field) == 4
    assert list(chosen.source_id) == [1, 4] and list(chosen.fiberid) == [101, 104]
    assert list(Table.read(tmp_path / '7_sci_stars.ecsv', format='ascii.ecsv')['source_id']) == [1, 4]


def test_choose_field_stars_none(tmp_path):
    Table.from_pandas(stars([(RA0, DEC0, 15.5, True)])).write(tmp_path / '7_field_G16.5.ecsv', format='ascii.ecsv')
    slitmap = live_fibers()
    slitmap['targettype'], slitmap['fibstatus'] = ['science'] * len(FRA), 0
    assert len(choose_field_stars(7, RA0, DEC0, slitmap, cache_dir=str(tmp_path))[1]) == 0
    assert len(Table.read(tmp_path / '7_sci_stars.ecsv', format='ascii.ecsv')) == 0


@pytest.mark.parametrize('position', [{'SCIRA': 0.0, 'SCIDEC': 0.0}, {}])
def test_science_sensitivity_without_a_position(monkeypatch, position):
    """Without a position of the science telescope no field star is looked for or measured."""
    def not_called(*args, **kwargs):
        raise AssertionError('looked for field stars without a position')

    monkeypatch.setattr(fluxCalMethod, 'choose_field_stars', not_called)
    slitmap = Table({'fiberid': [975], 'ra': [0.0] * u.deg, 'dec': [0.0] * u.deg})
    header = {'EXPOSURE': 7355, 'EXPTIME': 10.0, 'CCD': 'b', 'SCIAM': 1.0, **position}
    comments = []
    rss = SimpleNamespace(_data=np.ones((1, 5)), _wave=np.arange(5.0), _header=header, _slitmap=slitmap,
                          add_header_comment=comments.append)
    res = Table({'SCI1SEN': np.full(5, np.nan)})
    _, out = fluxCalMethod.science_sensitivity(rss, res, None, './')
    assert np.isnan(out['SCI1SEN']).all()
    assert len(comments) == 1
