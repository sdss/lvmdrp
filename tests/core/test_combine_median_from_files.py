# encoding: utf-8
#
# test_combine_median_from_files.py
#
# Tests of combine_median_from_files (the master bias combined a strip of rows at a time)

import numpy as np
import pytest
from astropy.io import fits

from lvmdrp.core.image import Image, combineImages, combine_median_from_files, loadImage
from lvmdrp.functions.imageMethod import create_master_frame


def _write_frames(tmp_path, imagetyp, nimg=7, shape=(53, 41), with_error=True, seed=1):
    """ Writes `nimg` synthetic frames with masks, NaNs and different levels; returns their paths """
    rng = np.random.default_rng(seed)
    paths = []
    for i in range(nimg):
        data = (1000 + 50 * i + rng.normal(0, 5, shape)).astype("float32")
        data[rng.random(shape) < 0.01] = np.nan
        mask = rng.random(shape) < 0.05
        mask[3, 5] = True                       # a pixel masked in every frame
        error = (np.sqrt(np.abs(data)) + 1).astype("float32") if with_error else None
        header = fits.Header()
        header["IMAGETYP"] = imagetyp
        header["EXPOSURE"] = 1000 + i
        header["TILEID"] = 11111
        header["SMJD"] = 60477
        header["SPEC"] = "sp1"
        header["CCD"] = "b1"
        header["EXPTIME"] = 0.0
        if imagetyp == "flat":
            header["LDLS"] = "ON" if i == 0 else "OFF"
            header["QUARTZ"] = "ON" if i == 1 else "OFF"
        path = tmp_path / f"lvm-p{imagetyp}-b1-{1000 + i:08d}.fits"
        Image(data=data, error=error, mask=mask, header=header).writeFitsData(str(path))
        paths.append(str(path))
    return paths


def _assert_identical(new, ref):
    np.testing.assert_array_equal(new._data, ref._data)
    np.testing.assert_array_equal(new._error, ref._error)
    np.testing.assert_array_equal(new._mask, ref._mask)
    for key in ("ISMASTER", "NFRAMES", "STATCOMB", "IMAGETYP", "LDLS", "QUARTZ"):
        assert new._header.get(key) == ref._header.get(key)
    assert list(new._individual_frames["EXPNUM"]) == list(ref._individual_frames["EXPNUM"])


@pytest.mark.parametrize("imagetyp, pct", [("bias", 50), ("flat", 75)])
@pytest.mark.parametrize("max_memory", [1e-4, 1.0])
def test_identical_to_combineImages(tmp_path, imagetyp, pct, max_memory):
    """ The strip median gives bit for bit what combineImages gives, with one strip or many """
    paths = _write_frames(tmp_path, imagetyp)
    ref = combineImages([loadImage(p) for p in paths], method="median", normalize=True, normalize_percentile=pct)
    new = combine_median_from_files(paths, normalize=True, normalize_percentile=pct, max_memory=max_memory)
    _assert_identical(new, ref)


def test_without_normalisation(tmp_path):
    paths = _write_frames(tmp_path, "bias", seed=2)
    ref = combineImages([loadImage(p) for p in paths], method="median", normalize=False)
    new = combine_median_from_files(paths, normalize=False, max_memory=1e-4)
    _assert_identical(new, ref)


def test_master_bias_file(tmp_path):
    """ create_master_frame writes the same master bias as combineImages of the loaded frames """
    paths = _write_frames(tmp_path, "bias", nimg=9, seed=3)
    out = tmp_path / "lvm-mbias-b1.fits"
    org_imgs, _ = create_master_frame(in_images=paths, out_image=str(out), batch_size=200, max_memory=1e-4)
    assert org_imgs is None

    ref = combineImages([loadImage(p) for p in paths], method="median", normalize=True, normalize_percentile=50)
    ref_path = tmp_path / "ref.fits"
    ref.writeFitsData(str(ref_path))
    with fits.open(out) as new_hdu, fits.open(ref_path) as ref_hdu:
        assert [h.name for h in new_hdu] == [h.name for h in ref_hdu]
        for h_new, h_ref in zip(new_hdu, ref_hdu):
            if h_new.is_image:
                np.testing.assert_array_equal(h_new.data, h_ref.data)
            else:
                assert h_new.data.tolist() == h_ref.data.tolist()
