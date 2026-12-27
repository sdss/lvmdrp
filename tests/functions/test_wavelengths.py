# encoding: utf-8
#
# tests of the wavelength and LSF calibration from arc lines measured in each exposure

import numpy as np
from astropy.io import fits

import lvmdrp.functions.rssMethod as rm
from lvmdrp.core.rss import lvmArc, _read_pixwav_map
from lvmdrp.core.tracemask import TraceMask


def test_combine_arc_lines_removes_offsets():
    """ shifts between exposures are removed before combining, keeping the median zero point """
    rng = np.random.default_rng(0)
    narcs, nfibers, nlines = 3, 6, 10
    truth = np.linspace(50, 950, nlines)[None].repeat(nfibers, 0)
    shifts = np.array([0.0, 0.4, -0.2])
    cent = truth[None] + shifts[:, None, None] + rng.normal(0, 0.005, (narcs, nfibers, nlines))
    masked = np.zeros(cent.shape, dtype=bool)
    masked[1, :, :4] = True          # lines missing in the shifted exposure
    masked[:, 5] = True              # a dead fiber
    flux, fwhm = np.full(cent.shape, 1e4), np.full(cent.shape, 2.5)

    _, cent_c, fwhm_c, masked_c, offsets = rm._combine_arc_lines(flux, cent, fwhm, masked)

    np.testing.assert_allclose(cent_c[:5], truth[:5] + np.median(shifts), atol=0.02)
    np.testing.assert_allclose(offsets[:, :5] - offsets[:, :5].mean(axis=0), (shifts - shifts.mean())[:, None].repeat(5, 1), atol=0.02)
    assert masked_c[5].all() and not masked_c[:5].any()
    np.testing.assert_allclose(fwhm_c[:5], 2.5)



def _arc_lines(narcs=12, nfibers=8, nlines=6, seed=1):
    """ line measurements of identical arcs: truth plus a little noise, all lines measured """
    rng = np.random.default_rng(seed)
    truth = np.linspace(50, 950, nlines)[None].repeat(nfibers, 0)
    cent = truth[None] + rng.normal(0, 0.005, (narcs, nfibers, nlines))
    masked = np.zeros(cent.shape, dtype=bool)
    return np.full(cent.shape, 1e4), cent, np.full(cent.shape, 2.5), masked, truth


def test_combine_arc_lines_drops_line_seen_in_one_arc():
    """ a fiber keeps a line only if measured in at least half of the arcs able to measure it """
    flux, cent, fwhm, masked, truth = _arc_lines()
    masked[:, :5, 5] = True              # the reddest line is measured in all arcs in fibers 5-7 only ...
    masked[3, 2, 5] = False              # ... and one arc finds it in fiber 2, off by 3 pixels
    cent[3, 2, 5] = truth[2, 5] + 3.0
    masked[:, 4, 1] = True               # fiber 4 measured line 1 in only 5 of the 12 arcs
    masked[:5, 4, 1] = False
    masked[:, 6, 2] = True               # fiber 6 measured line 2 in 6 of the 12 arcs: kept
    masked[:6, 6, 2] = False

    _, cent_c, _, masked_c, _ = rm._combine_arc_lines(flux, cent, fwhm, masked)

    assert masked_c[2, 5] and masked_c[4, 1] and not masked_c[6, 2]
    assert masked_c[:5, 5].all() and not masked_c[5:, 5].any()
    good = ~masked_c
    np.testing.assert_allclose(cent_c[good], truth[good], atol=0.02)

    # without the rule (the earlier behaviour) the single wrong measurement is kept
    _, cent_old, _, masked_old, _ = rm._combine_arc_lines(flux, cent, fwhm, masked, min_fraction=0)
    assert not masked_old[2, 5] and abs(cent_old[2, 5] - truth[2, 5] - 3.0) < 0.1


def test_combine_arc_lines_bad_arc_keeps_zero_point():
    """ one arc with few, wrong lines, or shifted as a whole, does not move the zero point """
    # as arc 18609 in 60446 b3: in some fibers only a few lines, far off; none in the others
    flux, cent, fwhm, masked, truth = _arc_lines(narcs=6, nlines=20)
    masked[5] = True
    masked[5, :3, :3] = False
    cent[5, :3, :3] += 60.0
    _, cent_c, _, masked_c, _ = rm._combine_arc_lines(flux, cent, fwhm, masked)
    assert not masked_c.any()
    np.testing.assert_allclose(cent_c, truth, atol=0.02)

    # as arc 18609 in the other cameras: all lines, displaced together
    flux, cent, fwhm, masked, truth = _arc_lines(narcs=6, nlines=20)
    cent[5] += 1.5
    _, cent_c, _, _, _ = rm._combine_arc_lines(flux, cent, fwhm, masked)
    np.testing.assert_allclose(cent_c, truth, atol=0.02)


def test_combine_arc_lines_zero_point_needs_lines():
    """ arcs with fewer than min_lines lines in a fiber count in its zero point only if no arc has more """
    # two arcs measured all lines; the three others two lines each, all different, off by a pixel
    flux, cent, fwhm, masked, truth = _arc_lines(narcs=5)
    masked[2:] = True
    for iarc, first in zip((2, 3, 4), (0, 2, 4)):
        masked[iarc, :, first:first + 2] = False
        cent[iarc] += 1.0
    _, cent_c, _, _, _ = rm._combine_arc_lines(flux, cent, fwhm, masked, min_fraction=0)
    np.testing.assert_allclose(cent_c, truth, atol=0.02)
    # counting them all, they outvote the good arcs
    _, cent_c, _, _, _ = rm._combine_arc_lines(flux, cent, fwhm, masked, min_fraction=0, min_lines=1)
    np.testing.assert_allclose(cent_c, truth + 1.0, atol=0.02)

    # no arc has three lines: all of them count
    flux, cent, fwhm, masked, truth = _arc_lines(narcs=3, nlines=2)
    cent += 1.0
    _, cent_c, _, masked_c, _ = rm._combine_arc_lines(flux, cent, fwhm, masked)
    assert not masked_c.any()
    np.testing.assert_allclose(cent_c, truth + 1.0, atol=0.02)


def test_combine_arc_lines_counts_only_arcs_able():
    """ a line from a lamp that was on in only 4 of the 12 arcs is kept where measured in 2 of them """
    flux, cent, fwhm, masked, truth = _arc_lines()
    masked[4:, :, 3] = True              # lamp of line 3 on in arcs 0-3 only
    masked[1:4, 0, 3] = True             # fiber 0: measured in 1 of the 4
    masked[2:4, 1, 3] = True             # fiber 1: measured in 2 of the 4

    _, _, _, masked_c, _ = rm._combine_arc_lines(flux, cent, fwhm, masked)

    assert masked_c[0, 3] and not masked_c[1, 3] and not masked_c[2:, 3].any()


def test_combine_arc_lines_single_arc_unchanged():
    """ with one arc every measured line is kept """
    flux, cent, fwhm, masked, truth = _arc_lines(narcs=1)
    masked[0, 3, 2] = True
    _, cent_c, _, masked_c, _ = rm._combine_arc_lines(flux, cent, fwhm, masked)
    assert masked_c.sum() == 1 and masked_c[3, 2]
    np.testing.assert_allclose(cent_c[~masked_c], truth[~masked_c], atol=0.02)

def test_exposed_std_from_header(make_arc):
    """ the exposed standard fiber is taken from CALIBFIB """
    arc = make_arc(lit_std=2)
    exposed, nonexposed = rm._get_exposed_std_rss(arc, return_nonexposed=True)
    assert list(exposed) == [make_arc.std[2]]
    assert sorted(nonexposed) == sorted(set(make_arc.std) - {make_arc.std[2]})


def test_exposed_std_from_data(make_arc):
    """ without CALIBFIB, each standard fiber is tested on its own (not all at once) """
    arc = make_arc(lit_std=1)
    del arc._header["CALIBFIB"]
    exposed, nonexposed = rm._get_exposed_std_rss(arc, return_nonexposed=True)
    assert list(exposed) == [make_arc.std[1]]
    assert len(nonexposed) == len(make_arc.std) - 1


def test_mask_unlit_std_fibers(make_arc):
    """ unlit standard fibers are masked so they don't bias combinations """
    arc = rm._mask_unlit_std_fibers(make_arc(lit_std=0))
    for k, fiber in enumerate(make_arc.std):
        assert arc._mask[fiber].all() == (k != 0)
        assert np.isnan(arc._data[fiber]).all() == (k != 0)


def test_select_lamps_lines():
    """ given lines are kept for the lamps that were on, and lines in no lamp map are always kept """
    camera = "z1"
    _, _, _, argon, _ = _read_pixwav_map("argon", camera)
    _, _, _, neon, _ = _read_pixwav_map("neon", camera)
    neon_only = np.setdiff1d(np.round(neon, 3), np.round(argon, 3))
    neon_only = neon_only[~np.isclose(neon_only[:, None], np.concatenate([_read_pixwav_map(lamp, camera)[3]
                                      for lamp in ("hgne", "xenon")])[None], atol=0.1).any(axis=1)][:3]
    unknown = np.array([20001.0])
    waves = np.concatenate([argon[:3], neon_only, unknown])
    pixels = np.arange(waves.size, dtype=float)

    _, selected, _ = rm._select_lamps_lines(pixels, waves, np.ones(waves.size, bool), {"argon"}, camera)

    assert set(np.round(argon[:3], 3)) <= set(np.round(selected, 3))
    assert not set(np.round(neon_only, 3)) & set(np.round(selected, 3))
    assert 20001.0 in selected


def test_measure_arc_lines_product(measured_arcs, make_arc):
    """ each exposure gets an lvmArc with its line measurements, backgrounds and fitting parameters """
    lvmarc = lvmArc.from_file(measured_arcs.larcs[1])
    waves, cent, fwhm, flux, mask = lvmarc.get_lines()
    np.testing.assert_allclose(waves, make_arc.waves, atol=1e-3)
    sci = [fiber for fiber in range(make_arc.nfibers) if fiber not in make_arc.std]
    assert not mask[sci].any()
    np.testing.assert_allclose(np.median(cent[sci], axis=0), make_arc.pixels + 1.0, atol=0.05)
    np.testing.assert_allclose(np.median(fwhm[sci]), make_arc.fwhm, rtol=0.03)
    # the lit standard fiber is measured, the others are rejected
    assert not mask[make_arc.std[1]].any() and mask[make_arc.std[0]].all()
    assert np.isfinite(lvmarc.get_line_table("LINE_BKG")[sci]).all()
    header = lvmarc._header
    assert header["b1 WAVE APERTURE"] == 12 and header["b1 WAVE REFFIB"] == 30
    assert lvmarc._wave_trace is not None


def test_fit_wavelength_solution(measured_arcs, make_arc, tmp_path):
    """ the master solution combines the lines of both exposures without the broadening of their shift """
    xarcs, larcs, kws = measured_arcs.xarcs, measured_arcs.larcs, measured_arcs.kws
    out_wave, out_lsf = str(tmp_path / "lvm-mwave-b1.fits"), str(tmp_path / "lvm-mlsf-b1.fits")
    rm.fit_wavelength_solution(in_arcs=larcs, out_wave=out_wave, out_lsf=out_lsf, ref_fiber=30,
                               poly_disp=kws["poly_disp"], poly_fwhm=kws["poly_fwhm"])

    wave, lsf = TraceMask.from_file(out_wave), TraceMask.from_file(out_lsf)
    header = fits.getheader(out_wave)
    assert header["NFRAMES"] == 2 and "b1 WAVE DISP RMS MEDIAN" in header
    assert not any(key.startswith("b1 WAVE CC") or key.startswith("PIPE") for key in header)
    assert list(wave.getIndividualFrames()["EXPNUM"]) == [1, 2]
    # the night's SJD, not the MJD of exposures taken before the rollover
    assert list(wave.getIndividualFrames()["MJD"]) == [61000, 61000]

    sci = [fiber for fiber in range(make_arc.nfibers) if fiber not in make_arc.std]
    pix = np.arange(make_arc.npix)
    # zero point at the mean of the exposures (half a pixel); the synthetic arcs have wave = 20000 + 0.5 x + 2e-5 x^2
    x = pix - 0.5
    true_wave = 20000.0 + 0.5 * x + 2e-5 * x**2
    np.testing.assert_allclose(np.median(wave._data[sci], axis=0)[40:-40], true_wave[40:-40], atol=0.01)
    true_lsf = make_arc.fwhm * (0.5 + 4e-5 * x)
    np.testing.assert_allclose(np.median(lsf._data[sci], axis=0)[40:-40], true_lsf[40:-40], rtol=0.03)

    # the arcs summed in pixels give a broader LSF, from the shift between them
    sum_wave, sum_lsf = str(tmp_path / "sum-mwave.fits"), str(tmp_path / "sum-mlsf.fits")
    rm.determine_wavelength_solution(in_arcs=xarcs, out_wave=sum_wave, out_lsf=sum_lsf, arcs_combination="pixels", **kws)
    broadening = np.median(TraceMask.from_file(sum_lsf)._data[sci]) / np.median(lsf._data[sci]) - 1
    assert broadening > 0.03


def _fake_lvmarcs(make_arc, shifts, lost=(), exptimes=None, nlines=20):
    """ lvmArcs with given shifts (pixel); the arcs in `lost` measured only the first three lines, in half of the fibers """
    rng = np.random.default_rng(3)
    waves, truth = np.linspace(3600, 5700, nlines), np.linspace(50, 950, nlines)
    lvmarcs = []
    for iarc, shift in enumerate(shifts):
        arc = make_arc(expnum=iarc + 1)
        if exptimes is not None:
            arc._header["EXPTIME"] = exptimes[iarc]
        shape = (arc._fibers, nlines)
        masked = np.zeros(shape, dtype=bool)
        if iarc in lost:
            masked[:, 3:] = True
            masked[::2] = True
        lvmarcs.append(rm._make_lvmarc(arc, waves, truth + shift + rng.normal(0, 0.01, shape), np.full(shape, 2.5),
                                       np.full(shape, 1e4), masked, bkg=np.zeros(shape)))
    return lvmarcs


def test_check_arcs(make_arc):
    """ arcs with few lines or a large shift are rejected, small shifts are accepted """
    rejected, fractions, shifts = rm._check_arcs(_fake_lvmarcs(make_arc, [0.1, -0.1, 0.0, 0.3, 0.0, 0.0]))
    assert not rejected.any()
    np.testing.assert_allclose(fractions, 1.0)
    np.testing.assert_allclose(shifts, [0.1, -0.1, 0.0, 0.3, 0.0, 0.0], atol=0.02)

    rejected, _, _ = rm._check_arcs(_fake_lvmarcs(make_arc, [0.1, -0.1, 0.0, 1.5, 0.0, 0.0]))
    assert list(np.flatnonzero(rejected)) == [3]

    rejected, fractions, _ = rm._check_arcs(_fake_lvmarcs(make_arc, [0.0] * 6, lost=[5]))
    assert list(np.flatnonzero(rejected)) == [5] and fractions[5] < 0.1


def test_check_arcs_keeps_when_not_clear(make_arc):
    """ nothing is rejected with too few arcs, when many disagree, or for fewer lines at another exposure time """
    assert not rm._check_arcs(_fake_lvmarcs(make_arc, [0.0, 3.0]))[0].any()
    assert not rm._check_arcs(_fake_lvmarcs(make_arc, [0.0, 0.0, 0.0, 3.0, 3.0, 3.0]))[0].any()
    rejected, fractions, _ = rm._check_arcs(_fake_lvmarcs(make_arc, [0.0] * 6, lost=[4, 5], exptimes=[50.0] * 4 + [10.0] * 2))
    assert not rejected.any() and np.isnan(fractions[4:]).all()


def test_find_warm_arcs(make_arc):
    """ an arc taken with a warm detector is found; arcs without a temperature are not judged """
    lvmarcs = _fake_lvmarcs(make_arc, [0.0] * 4)
    for lvmarc, temperature in zip(lvmarcs, [-107.0, 23.0, None, "unknown"]):
        if temperature is not None:
            lvmarc._header["CCDTEMP1"] = temperature
    np.testing.assert_array_equal(rm._find_warm_arcs(lvmarcs), [False, True, False, False])
    assert rm._find_warm_arcs(lvmarcs[:2]).tolist() == [False, True]
    assert not rm._find_warm_arcs(lvmarcs[1:2]).any()    # nothing is left if all are warm


def _slit_lines(nfibers=72, nlines=17):
    """ combined line positions curved along the slit, two blocks of fibers with a jump between them """
    rng = np.random.default_rng(5)
    fiber = np.arange(nfibers)[:, None]
    blocks = np.repeat(["B1", "B2"], nfibers // 2)
    waves = np.linspace(3600, 5900, nlines)
    truth = (waves - 3560) / 0.55 + 1e-3 * (fiber - 30.0) ** 2 + 3.0 * (blocks == "B2")[:, None]
    cent = truth + rng.normal(0, 0.01, truth.shape)
    return waves, np.full(cent.shape, 1e4), cent, np.full(cent.shape, 2.5), np.zeros(cent.shape, dtype=bool), blocks, truth


def test_correct_lines_from_neighbors():
    """ a line off against its neighbors is replaced, a missing one is filled in, good ones are not touched """
    waves, flux, cent, fwhm, masked, blocks, truth = _slit_lines()
    cent[20, 0] += 0.6                   # first line off
    cent[36, 5] -= 0.6                   # first fiber of the second block
    masked[50, 0] = True                 # missing in one fiber
    masked[60, :] = True                 # a dead fiber
    masked[:, 9] = True                  # a line measured in no fiber
    cent[10] += 0.4                      # the whole fiber shifted is not an error
    before = cent.copy()

    flux_c, cent_c, fwhm_c, masked_c, replaced, filled, dropped = rm._correct_lines_from_neighbors(waves, flux, cent, fwhm, masked, blocks)

    assert [tuple(k) for k in np.argwhere(replaced)] == [(20, 0), (36, 5)]
    assert [tuple(k) for k in np.argwhere(filled)] == [(50, 0)]
    for i, j in ((20, 0), (36, 5), (50, 0)):
        assert abs(cent_c[i, j] - truth[i, j]) < 0.05 and not masked_c[i, j] and fwhm_c[i, j] == 2.5
    other = ~(replaced | filled)
    np.testing.assert_array_equal(cent_c[other], before[other])
    np.testing.assert_array_equal(cent, before)
    assert masked_c[60].all() and masked_c[:, 9].all()
    assert not dropped.any()


def test_correct_lines_drops_lone_line():
    """ a line measured in one fiber and in none of its neighbors is dropped, also next to a dead fiber """
    waves, flux, cent, fwhm, masked, blocks, _ = _slit_lines()
    masked[8:30, 7] = True               # the line falls on bad columns in these fibers ...
    masked[20, 7] = False                # ... with one false detection, 2 pixels off
    cent[20, 7] += 2.0
    masked[21, :] = True                 # a dead fiber beside it
    _, _, _, masked_c, replaced, filled, dropped = rm._correct_lines_from_neighbors(waves, flux, cent, fwhm, masked, blocks)
    assert [tuple(k) for k in np.argwhere(dropped)] == [(20, 7)]
    assert masked_c[12:26, 7].all() and not masked_c[:8, 7].any() and not masked_c[30:, 7].any()
    assert not replaced.any() and not filled[12:26, 7].any()


def test_correct_lines_wrong_neighbors():
    """ a good fiber is not spoiled when its neighbors are the wrong ones """
    waves, flux, cent, fwhm, masked, blocks, _ = _slit_lines()
    cent[12:20, 6] += 7.0
    cent[16, 6] -= 7.0
    masked[14, 6] = True
    _, cent_c, _, _, replaced, filled, _ = rm._correct_lines_from_neighbors(waves, flux, cent, fwhm, masked, blocks)
    assert not replaced[16, 6] and not filled[14, 6]
    assert cent_c[16, 6] == cent[16, 6]


def test_fit_records_rejected_arcs(make_arc, tmp_path):
    """ the arcs left out are missing from FRAMES and listed in the header of both masters """
    out_wave, out_lsf = str(tmp_path / "lvm-mwave-b1.fits"), str(tmp_path / "lvm-mlsf-b1.fits")
    rm._fit_from_lvmarcs(_fake_lvmarcs(make_arc, [0.0, 0.0, 2.0, 0.0]), out_wave, out_lsf, ref_fiber=30, poly_disp=3, poly_fwhm=1)
    for path in (out_wave, out_lsf):
        header = fits.getheader(path)
        assert header["NFRAMES"] == 3 and header["b1 WAVE NREJECT"] == 1 and header["b1 WAVE REJECT"] == "3"
        assert header["b1 WAVE NREPLACE"] == 0 and "b1 WAVE NFILL" in header and header["b1 WAVE NDROP"] == 0
        assert list(TraceMask.from_file(path).getIndividualFrames()["EXPNUM"]) == [1, 2, 4]


def test_fit_leaves_out_warm_arc(make_arc, tmp_path):
    """ a warm arc is left out also with too few arcs to compare them, and is listed in the header """
    out_wave, out_lsf = str(tmp_path / "lvm-mwave-b1.fits"), str(tmp_path / "lvm-mlsf-b1.fits")
    lvmarcs = _fake_lvmarcs(make_arc, [0.0, 3.0])
    lvmarcs[0]._header["CCDTEMP1"], lvmarcs[1]._header["CCDTEMP1"] = -107.0, 23.0
    rm._fit_from_lvmarcs(lvmarcs, out_wave, out_lsf, ref_fiber=30, poly_disp=3, poly_fwhm=1)
    header = fits.getheader(out_wave)
    assert header["NFRAMES"] == 1 and header["b1 WAVE NREJECT"] == 1 and header["b1 WAVE REJECT"] == "2"


def test_measure_arc_lines_cc_guess(make_arc, tmp_path):
    """ the cross-correlation searches around the given stretch and shift only """
    xarc, larc = str(tmp_path / "lvm-xarc-b1-00000003.fits"), str(tmp_path / "lvmArc-b1-00000003.fits")
    make_arc(expnum=3, shift=12.0).writeFitsData(xarc)
    rm.measure_arc_lines(in_arc=xarc, out_arc=larc, pixel=make_arc.pixels, ref_lines=make_arc.waves,
                         use_line=np.ones(make_arc.pixels.size, bool), ref_fiber=30, poly_disp=3, poly_fwhm=2,
                         cc_guess=(1.0, 11.0), cc_max_shift=2, cc_max_stretch=0.001)

    header = fits.getheader(larc)
    assert abs(header["b1 WAVE CC STRETCH"] - 1.0) <= 0.001
    assert 9.0 <= header["b1 WAVE CC SHIFT"] <= 13.0
    _, cent, _, _, mask = lvmArc.from_file(larc).get_lines()
    sci = [fiber for fiber in range(make_arc.nfibers) if fiber not in make_arc.std]
    assert not mask[sci].any()
    np.testing.assert_allclose(np.median(cent[sci], axis=0), make_arc.pixels + 12.0, atol=0.05)


def test_get_reference_lines_no_duplicates():
    """ lines in the maps of two lamps are kept once when the maps are joined """
    _, pixel, ref_lines, use_line = rm._get_reference_lines({"neon", "hgne", "argon"}, "r2")
    assert np.unique(np.round(ref_lines, 3)).size == ref_lines.size == pixel.size == use_line.size
