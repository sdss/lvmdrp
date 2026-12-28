# encoding: utf-8
#
# test_fiber_shifts.py
#
# Tests of the shift of the fiber traces measured per fiber block at extraction (_fix_fiber_thermal_shifts)

import numpy as np
import pytest
from astropy.table import Table

from lvmdrp.core import image as image_module
from lvmdrp.core.constants import LVM_BLOCKSIZE, LVM_NBLOCKS
from lvmdrp.core.image import Image
from lvmdrp.core.tracemask import TraceMask
from lvmdrp.functions.imageMethod import _fix_fiber_thermal_shifts

COLUMNS = [1600, 2000, 2400]
NCOLS = 2600
CAMERA_SHIFT = 0.3


@pytest.fixture(scope='module')
def centroids():
    """ fibers 6 pixels apart in a block, 18 pixels between blocks """
    pitch = np.full(LVM_NBLOCKS * LVM_BLOCKSIZE, 6.0)
    pitch[::LVM_BLOCKSIZE] = 18.0
    return 30 + np.cumsum(pitch)


def _frame(centers):
    y = np.arange(4200)[:, None]
    profile = np.zeros((4200, 1))
    for c in centers:
        profile += 1e4 * np.exp(-0.5 * ((y - c) / 1.1) ** 2)
    return np.repeat(profile, NCOLS, axis=1).astype('float32')


def _shifts(centroids, block_shifts):
    """ the shifts applied to the traces of a frame whose blocks are shifted by `block_shifts` """
    frame = Image(data=_frame(centroids + np.repeat(block_shifts, LVM_BLOCKSIZE)))
    frame.setHeader({'SMJD': 60000, 'EXPOSURE': 1, 'CCD': 'b2'})
    traces = TraceMask(data=np.repeat(centroids[:, None], NCOLS, axis=1).astype('float32'))
    traces.setHeader({'CCD': 'b2', 'SPEC': 'sp2'})
    traces.setSlitmap(Table({'spectrographid': np.full(len(centroids), 2),
                             'blockid': np.repeat([f'B{i + 1}' for i in range(LVM_NBLOCKS)], LVM_BLOCKSIZE),
                             'ypix_b': centroids.astype('float32')}))
    fixed = _fix_fiber_thermal_shifts(frame, traces, fiber_model=_frame(centroids), columns=COLUMNS,
                                      column_width=5, shift_range=[-3, 3], per_block=True)[0]
    return (fixed._data[:, 2000] - centroids).reshape(LVM_NBLOCKS, LVM_BLOCKSIZE)


def test_block_keeps_its_own_shift(centroids):
    # beyond 0.5 pixels from the reference traces, on both sides
    expected = np.full(LVM_NBLOCKS, CAMERA_SHIFT)
    expected[6], expected[11] = 0.75, -0.6
    applied = _shifts(centroids, expected)
    assert np.allclose(applied, expected[:, None], atol=0.05)


def test_block_matched_one_fiber_off_is_measured_again(centroids, monkeypatch):
    # a wrong first guess for block 7 leaves only the neighboring fiber in the range of the search
    calls = []

    def guess(*args, **kwargs):
        calls.append(1)
        return -4 + 2 if len(calls) == 7 else 0

    monkeypatch.setattr(image_module, '_align_fiber_blocks', guess)
    expected = np.full(LVM_NBLOCKS, CAMERA_SHIFT)
    expected[6] = 0.95
    applied = _shifts(centroids, expected)
    assert len(calls) == LVM_NBLOCKS
    assert np.allclose(applied, expected[:, None], atol=0.05)


def test_block_far_from_the_camera_takes_the_camera_shift(centroids):
    expected = np.full(LVM_NBLOCKS, CAMERA_SHIFT)
    shifts = expected.copy()
    shifts[4] = 2.4
    applied = _shifts(centroids, shifts)
    assert np.allclose(applied, expected[:, None], atol=0.05)


def test_block_measured_in_few_columns_takes_the_camera_shift(centroids, monkeypatch):
    # a faint block: one column within the limit but wrong, one far off, one not measured
    measure = Image.measure_fiber_shifts

    def noisy(self, ref_image, trace_cent, **kwargs):
        shifts, matches = measure(self, ref_image, trace_cent, **kwargs)
        if abs(trace_cent._data[0, 0] - centroids[4 * LVM_BLOCKSIZE]) < 1:
            shifts = np.array([CAMERA_SHIFT + 0.8, CAMERA_SHIFT - 2.5, np.nan])
        return shifts, matches

    monkeypatch.setattr(Image, 'measure_fiber_shifts', noisy)
    expected = np.full(LVM_NBLOCKS, CAMERA_SHIFT)
    applied = _shifts(centroids, expected)
    assert np.allclose(applied, expected[:, None], atol=0.05)
