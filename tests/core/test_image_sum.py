# encoding: utf-8
"""ImageSum must give the same result as combineImages(method='sum', ...), bit for bit."""

from copy import deepcopy

import numpy as np
import pytest
from astropy.io import fits

from lvmdrp.core.image import Image, ImageSum, combineImages


def _images(n, imagetyp='flat', with_error=True, with_mask=True, seed=0):
    rng = np.random.default_rng(seed)
    images = []
    for i in range(n):
        data = rng.normal(100.0, 30.0, size=(20, 24)).astype('float32')
        data[rng.random(data.shape) < 0.05] = np.nan
        error = np.abs(rng.normal(5.0, 1.0, size=data.shape)).astype('float32') if with_error else None
        if error is not None:
            error[rng.random(data.shape) < 0.02] = np.nan
        mask = rng.random(data.shape) < 0.1 if with_mask else None
        if mask is not None:
            mask[:2, :2] = True  # masked in every image
        header = fits.Header({'IMAGETYP': imagetyp, 'EXPOSURE': 1000 + i, 'MJD': 60100, 'SMJD': 60100,
                              'TILEID': 11111, 'SPEC': 'sp1', 'CCD': 'b1', 'EXPTIME': 10.0,
                              'LDLS': 'ON' if i == 0 else 'OFF', 'QUARTZ': 'ON' if i == n - 1 else 'OFF'})
        images.append(Image(data=data, error=error, mask=mask, header=header))
    return images


def _assert_same(new, old):
    assert np.array_equal(new._data, old._data, equal_nan=True)
    assert np.array_equal(new._error, old._error, equal_nan=True)
    assert np.array_equal(new._mask, old._mask)
    assert new._data.dtype == old._data.dtype
    assert dict(new._header) == dict(old._header)
    assert new._individual_frames.as_array().tolist() == old._individual_frames.as_array().tolist()


@pytest.mark.parametrize('n', [1, 3, 12])
@pytest.mark.parametrize('imagetyp, with_error, with_mask', [
    ('flat', True, True),
    ('flat', True, False),
    ('flat', False, True),
    ('bias', True, True),
    ('arc', True, True),
])
def test_image_sum_matches_combine_images(n, imagetyp, with_error, with_mask):
    images = _images(n, imagetyp=imagetyp, with_error=with_error, with_mask=with_mask)
    old = combineImages(images=deepcopy(images), method='sum', normalize=False, background_subtract=False,
                        replace_with_nan=False)
    total = ImageSum()
    for image in deepcopy(images):
        total.add(image)
    assert len(total) == n
    _assert_same(total.result(), old)


def test_image_sum_shared_header():
    """Block models share the header of the exposure; the result must be the same as combineImages"""
    images = _images(4)
    for image in images[1:]:
        image._header = images[0]._header
    old_images = deepcopy(images)
    old = combineImages(images=old_images, method='sum', normalize=False, background_subtract=False,
                        replace_with_nan=False)
    total = ImageSum()
    for image in images:
        total.add(image)
    _assert_same(total.result(), old)


def test_image_sum_empty():
    with pytest.raises(ValueError):
        ImageSum().result()
