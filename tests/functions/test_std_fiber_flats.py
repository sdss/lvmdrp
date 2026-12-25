import numpy as np
from astropy.io import fits
from astropy.table import Table

from lvmdrp.core.rss import RSS
from lvmdrp.functions.imageMethod import _exposed_std_fibers
from lvmdrp.functions.run_twilights import _unlit_std_fibers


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
    """ a named standard fiber far below its science neighbours is found as not lit """
    nfibers, std = 60, (5, 20, 35, 50)
    telescope = np.array(["Sci"] * nfibers, dtype="<U4")
    telescope[list(std)] = "Spec"
    slitmap = Table({"fiberid": np.arange(1, nfibers + 1), "spectrographid": np.ones(nfibers, dtype=int),
                     "telescope": telescope, "fibstatus": np.zeros(nfibers, dtype=int),
                     "orig_ifulabel": [f"P1-{std.index(i) + 1}" if i in std else f"S1-{i + 1}" for i in range(nfibers)]})
    data = np.ones((nfibers, 100), dtype=np.float32)
    data[20] = 1.08   # lit, a little above its neighbours
    data[35] = 0.02   # named, but not lit
    data[50] = np.nan  # no data
    fflat = RSS(data=data, error=np.full_like(data, 0.01), mask=~np.isfinite(data), slitmap=slitmap,
                header=fits.Header({"CCD": "r1"}))
    named = np.zeros(nfibers, dtype=bool)
    named[[20, 35, 50]] = True
    unlit = _unlit_std_fibers(fflat, named, expnum=1)
    assert list(np.where(unlit)[0]) == [35, 50]
