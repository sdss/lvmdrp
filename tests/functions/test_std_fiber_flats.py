import numpy as np
from astropy.io import fits
from astropy.table import Table

from lvmdrp.core.rss import RSS
from lvmdrp.functions.imageMethod import _exposed_std_fibers, extract_spectra
from lvmdrp.functions.run_twilights import _removed_gradient_cards, _unlit_std_fibers


def std_header(imagetyp, calibfib=None):
    """ header with two standards, the first acquired """
    hdr = fits.Header({"IMAGETYP": imagetyp, "STD1ACQ": True, "STD1FIB": "P1-2",
                       "STD2ACQ": False, "STD2FIB": "P1-3"})
    if calibfib is not None:
        hdr["CALIBFIB"] = calibfib
    return hdr


def test_exposed_std_fibers_science():
    """ in a science exposure only the acquired standards are exposed, whatever CALIBFIB says """
    assert list(_exposed_std_fibers(std_header("object"))) == ["P1-2"]
    assert list(_exposed_std_fibers(std_header("object", calibfib="P1-5"))) == ["P1-2"]


def test_exposed_std_fibers_flat():
    """ in a flat the fiber named by CALIBFIB is exposed too """
    assert list(_exposed_std_fibers(std_header("flat", calibfib="P1-5"))) == ["P1-2", "P1-5"]
    assert list(_exposed_std_fibers(std_header("flat"))) == ["P1-2"]


def test_exposed_std_fibers_no_keywords():
    """ without STDnACQ keywords no standard fiber is masked """
    assert _exposed_std_fibers(fits.Header({"IMAGETYP": "flat", "CALIBFIB": "P1-5"})) is None


def test_unlit_std_fibers():
    """ a named standard fiber far below its science neighbors is found as not lit """
    nfibers, std = 60, (5, 20, 35, 50)
    telescope = np.array(["Sci"] * nfibers, dtype="<U4")
    telescope[list(std)] = "Spec"
    slitmap = Table({"fiberid": np.arange(1, nfibers + 1), "spectrographid": np.ones(nfibers, dtype=int),
                     "telescope": telescope, "fibstatus": np.zeros(nfibers, dtype=int),
                     "orig_ifulabel": [f"P1-{std.index(i) + 1}" if i in std else f"S1-{i + 1}" for i in range(nfibers)]})
    data = np.ones((nfibers, 100), dtype=np.float32)
    data[20] = 1.08   # lit, a little above its neighbors
    data[35] = 0.02   # named, but not lit
    data[50] = np.nan  # no data
    fflat = RSS(data=data, error=np.full_like(data, 0.01), mask=~np.isfinite(data), slitmap=slitmap,
                header=fits.Header({"CCD": "r1"}))
    named = np.zeros(nfibers, dtype=bool)
    named[[20, 35, 50]] = True
    unlit = _unlit_std_fibers(fflat, named, expnum=1)
    assert list(np.where(unlit)[0]) == [35, 50]


def three_telescopes(npix=20):
    """ a flat of one, with science, sky and standard fibers in three spectrographs """
    nfibers = 30
    rng = np.random.default_rng(1)
    telescope = np.array(["Sci"] * nfibers, dtype="<U4")
    telescope[[0, 10, 20]] = "Spec"
    telescope[[5, 15]] = "SkyE"
    telescope[[9, 25]] = "SkyW"
    slitmap = Table({"fiberid": np.arange(1, nfibers + 1), "spectrographid": np.repeat([1, 2, 3], nfibers // 3),
                     "telescope": telescope, "xpmm": rng.uniform(-7, 7, nfibers), "ypmm": rng.uniform(-7, 7, nfibers)})
    data = np.ones((nfibers, npix), dtype=np.float32)
    return RSS(data=data, error=0.01 * data, mask=np.zeros(data.shape, dtype=bool), slitmap=slitmap,
               wave=np.linspace(6000, 7000, npix), header=fits.Header({"CCD": "r"}))


def test_remove_ifu_gradient_science_only():
    """ the gradient is removed from the science fibers only, the factors from all fibers """
    rss = three_telescopes()
    coeffs, factors = [0.5, 0.002, 0.003, 0.0], np.array([1.05, 0.95, 1.00])
    x, y = rss._slitmap["xpmm"].data, rss._slitmap["ypmm"].data
    sci = np.asarray(rss._slitmap["telescope"] == "Sci")
    gradient = coeffs[0] + coeffs[1] * y + coeffs[2] * x
    expected = np.repeat(factors, 10) / np.repeat(factors, 10).mean()
    expected[sci] *= gradient[sci] / gradient[sci].mean()

    corrected = rss.remove_ifu_gradient(coeffs=coeffs, factors=factors, groupby="spec")
    assert np.allclose(corrected._data, 1 / expected[:, None], rtol=1e-6)
    # without factors the other telescopes are left as they are
    corrected = rss.remove_ifu_gradient(coeffs=coeffs)
    assert np.allclose(corrected._data[~sci], 1, rtol=1e-6)
    assert np.ptp(corrected._data[sci][:, 0]) > 0.01


def test_removed_gradient_cards():
    """ the master records the gradient in %/10 mm, the factors in %, and the conditions of the twilights """
    fflats = []
    for gx, km, temp in ((5.0, -135.0, 10.0), (6.0, -135.0, -999.0), (7.0, -134.0, 12.0)):
        fflat = three_telescopes()
        sci = np.asarray(fflat._slitmap["telescope"] == "Sci")
        x, y = fflat._slitmap["xpmm"].data[sci], fflat._slitmap["ypmm"].data[sci]
        # a plane with a mean of 0.5 over the science fibers and a gradient of (gx, 3) %/10 mm
        cy, cx = 0.5 * 3.0 / 1000, 0.5 * gx / 1000
        coeffs = [0.5 - cy * y.mean() - cx * x.mean(), cy, cx, 0.0]
        for i, c in enumerate(coeffs):
            fflat.setHdrValue(f"HIERARCH r FIBERFLAT GCOEFF{i+1}", c)
        for i, f in enumerate((1.05, 0.95, 1.00)):
            fflat.setHdrValue(f"HIERARCH r FIBERFLAT FACTOR{i+1}", f)
        fflat.setHdrValue("TESCIKM", km)
        fflat.setHdrValue("TEMPSCI", temp)
        fflats.append(fflat)
    cards = {key: value for key, value, _ in _removed_gradient_cards(fflats, "r")}
    assert cards["r TWIREM NEXP"] == 3
    assert np.isclose(cards["r TWIREM GX"], 6.0, atol=1e-3)
    assert np.isclose(cards["r TWIREM GXSD"], np.std([5, 6, 7]), atol=1e-3)
    assert np.isclose(cards["r TWIREM GY"], 3.0, atol=1e-3)
    assert [cards[f"r TWIREM F{i}"] for i in (1, 2, 3)] == [5.0, -5.0, 0.0]
    assert cards["r TWIREM KMIRROR"] == -135.0
    assert cards["r TWIREM TEMPSCI"] == 11.0   # -999 left out
    assert "r TWIREM FOCUS" not in cards


def test_extract_spectra_skips_missing_input(tmp_path):
    """ a missing input image skips the extraction instead of stopping the reduction """
    out_rss = tmp_path / "lvm-xobject-b1-00000001.fits"
    extract_spectra(in_image=str(tmp_path / "missing.fits"), out_rss=str(out_rss), in_trace=str(tmp_path / "trace.fits"))
    assert not out_rss.exists()
