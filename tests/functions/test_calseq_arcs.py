# encoding: utf-8

import numpy as np
import pandas as pd

from lvmdrp.core.constants import CAMERAS
from lvmdrp.functions.run_calseq import _has_reference_lines, check_arc_set


def _arc(**lamps):
    return {"expnum": 3465, "neon": False, "hgne": False, "argon": False, "xenon": False, **lamps}


def test_has_reference_lines_single_lamp_arcs():
    # 60177: one lamp per arc; there is a xenon-only map for r1 but not for b1 or r2
    assert not _has_reference_lines(_arc(xenon=True), "b1", pixwav={})
    assert not _has_reference_lines(_arc(xenon=True), "r2", pixwav={})
    assert _has_reference_lines(_arc(xenon=True), "r1", pixwav={})
    assert _has_reference_lines(_arc(argon=True), "b1", pixwav={})


def test_has_reference_lines_with_given_table():
    # lines given for the camera: kept when a lamp of the arc has no map of its own
    table = np.array([[100.0, 8006.157, 1], [200.0, 8014.786, 1]])
    assert _has_reference_lines(_arc(xenon=True), "z2", pixwav={"z2": table})


def _arc_frames(nexp=12, cameras=CAMERAS, **lamps):
    on = {"neon": True, "hgne": True, "argon": True, "xenon": True, **lamps}
    return pd.DataFrame([{"expnum": 100 + i, "camera": camera, **on} for i in range(nexp) for camera in cameras])


def test_check_arc_set_complete():
    assert check_arc_set(_arc_frames(), nexpected=12) == []


def test_check_arc_set_reports_lamps_cameras_and_count():
    frames = _arc_frames(nexp=2, xenon=False)
    frames = frames.loc[~((frames.expnum == 101) & (frames.camera == "z3"))]
    problems = check_arc_set(frames, nexpected=12)
    assert problems[0] == "2 arc exposures, 12 expected"
    assert "arc 100 has lamps neon, hgne, argon on, not xenon" in problems
    assert "arc 101 has no camera z3" in problems
    assert len(problems) == 4
