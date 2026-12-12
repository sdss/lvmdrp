# encoding: utf-8
#
# @Author: Alfredo Mejía-Narváez
# @Date: Feb 1, 2024
# @Filename: run_calseq.py
# @License: BSD 3-Clause
# @Copyright: SDSS-V LVM

# * learn the current calibration sequence:
#   - bias/dark
#   - pixel flat
#   - fiber flat and twilights
#   - arcs
# * calibrate sequence:
#   - bias/dark/pixflat (2D)
#   - traces (centroids and widths)
#   - fiber flat (1D)
#   - illumination corrections
#   - wavelength fitting
# * produce QA plots
# * write calibration files
#   - master bias/dark/pixflat
#   - master pixelmask
#   - master traces
#   - master fiberflat (with illumination corrections)
#

import os
import pathlib
import yaml
import warnings
import numpy as np
import bottleneck as bn
import pandas as pd
from itertools import product
from tqdm import tqdm
from pprint import pformat
from copy import deepcopy as copy
from datetime import datetime
from shutil import copy2, copytree
from astropy.io import fits
from astropy.stats import biweight_location
from typing import Union, List, Dict
from collections.abc import Callable
from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt

from lvmdrp import log, path, __version__ as drpver
from lvmdrp.utils import metadata as md
from lvmdrp.utils import hdrfix, parse_list
from lvmdrp.utils.convert import tileid_grp
from lvmdrp.utils.paths import get_calib_paths, group_calib_paths, get_master_mjd
from lvmdrp.utils import pixshifts
from lvmdrp.utils import progress
from lvmdrp.core.plot import save_fig, slit
from lvmdrp.core.constants import (
    LVM_NFIBERS,
    LVM_NCOLS,
    LVM_NBLOCKS,
    CAMERAS,
    SPEC_CHANNELS,
    CON_LAMPS,
    ARC_LAMPS,
    LVM_REFERENCE_COLUMN,
    STD_FIBER_LABELS,
    CALIBRATION_TYPES,
    CALIBRATION_PRODUCTS,
    CALIBRATION_NEEDS,
    SKYLINES_FIBERFLAT,
    CONTINUUM_FIBERFLAT,
    get_masters_dir,
    PIXELSHIFTS_PATH)
from lvmdrp.core.tracemask import TraceMask
from lvmdrp.core.header import metadata_frames_table, write_frames_extension
from lvmdrp.core.image import loadImage, ImageSum
from lvmdrp.core.rss import RSS
from lvmdrp.core.fit_profile import gaussians, IFUGradient

from lvmdrp.functions import imageMethod as image_tasks
from lvmdrp.functions import rssMethod as rss_tasks
from lvmdrp.core import sky
from lvmdrp.main import start_logging, get_config_options, read_fibermap, reduce_2d, reduce_1d
from lvmdrp.functions.run_twilights import (
    fit_fiberflat, combine_twilight_sequence,
    do_ffactor_correction, undo_ffactor_correction)


SLITMAP = read_fibermap(as_table=True)
MASTER_CON_LAMPS = {"b": "ldls", "r": "ldls", "z": "quartz"}
# calibrations produced by the nightly sequence, to track the instrument and the long-term calibrations
NIGHTLY_CALIBRATION_TYPES = {"bias", "trace", "wave", "dome"}
# the order in which reduce_longterm_sequence runs the calibration steps
LONGTERM_STEPS = ("bias", "trace", "wave", "dome", "twilight")
MASK_BANDS = {
    "b": [(3910, 4000), (4260, 4330)],
    "r": [(6840,6960)],
    "z": [(7570, 7700)]
}
FIBER_MEASURING_CONFIG = {
        "counts": {"mode": "lsq", "method": "dogbox", "loss": "linear", "xtol": 1e-3, "ftol": 1e-3},
        "centroids": {"mode": "lsq", "method": "dogbox", "loss": "linear", "xtol": 1e-3, "ftol": 1e-3},
        "sigmas": {"mode": "lsq", "method": "dogbox", "loss": "linear", "xtol": 1e-3, "ftol": 1e-3}}
FIBER_SMOOTHING_CONFIG = {
    "counts": ("spline", {"smoothing": None, "use_weights": True, "nsigmas": np.inf, "min_samples_frac": 0.7}),
    "centroids": ("polynomial", {"deg": 5, "nsigmas": np.inf, "min_samples_frac": 0.7}),
    "sigmas": ("polynomial", {"deg": 8, "nsigmas": np.inf, "min_samples_frac": 0.7})}


lvmcore_dir = pathlib.Path(os.getenv("LVMCORE_DIR", "."))
FFACTOR_EPOCHS_PATH = lvmcore_dir / "calibrations" / "fiberflat-factor-epochs.yaml"

CALIBRATION_EPOCHS_PATH = lvmcore_dir / "calibrations" / "calibration-epochs.yaml"

EPOCHS_FILE_PATH = {
        "ffactor": FFACTOR_EPOCHS_PATH,
        "calibration": CALIBRATION_EPOCHS_PATH
    }


def _extract_ffactors(header):
    columns = ["obstime", "smjd", "tile_id", "exposure", "scira", "scidec"]
    columns += sorted(header["*gcoeff?"].keys())
    columns += sorted(header["*factor?"].keys())

    metadata_row = {k.replace(" ", "_").lower(): header.get(k) for k in columns}
    metadata_sky = sky.sky_pars_header(header)
    metadata_sky = {k.split()[-1].lower().replace("sci_", ""): v[0] for k, v in metadata_sky.items() if "SKYE_" not in k and "SKYW_" not in k}
    metadata_row.update(metadata_sky)

    return metadata_row


def _read_ffactors(drpver, channel):
    frame_paths: list[str] = sorted(path.expand("lvm_frame", drpver=drpver, tileid="*", mjd="*", expnum="????????", kind=f"Frame-{channel}"))

    metadata = []
    for p in tqdm(frame_paths, desc=f"extracting factors for {drpver = } | {channel = }", ascii=True, unit="exposure"):
        hdr = fits.getheader(p)

        metadata.append(_extract_ffactors(hdr))
    return pd.DataFrame(metadata)


def measure_fiberflat_factors(mjd, drpver, channel, expnums=None, sky_cwaves=SKYLINES_FIBERFLAT, cont_cwaves=CONTINUUM_FIBERFLAT, dwave=20.0,
                              fiber_radius=0.01, oversampling_factor=100, quantiles=(5.0, 97.0),
                              groupby="spec", coadd_method="fit", norm_stat=lambda x: biweight_location(x, ignore_nan=True),
                              fit_gradient=False, label=None, write_table=False, table_dir=None, overwrite=False,
                              use_untagged_cals=False, version_cals=None, display_plots=False, dry_run=False):
    """Measure fiberflat correction factors from science or twilight exposures.

    The function inspects wavelength-calibrated frame products, estimates
    skyline-based flatfield factors for each exposure using the current master
    twilight fiberflat, and stores the fitted correction coefficients and
    factors in a table for later use in master fiberflat corrections.

    Parameters
    ----------
    mjd : int
        MJD of the exposures to analyze.
    drpver : str
        DRP version tag used to locate input products.
    channel : str
        Spectrograph channel to process, one of ``"b"``, ``"r"``, or ``"z"``.
    expnums : sequence of int, optional
        Restrict the analysis to a specific set of exposure numbers.
    sky_cwaves : dict, optional
        Central wavelengths for skyline-based measurements per channel.
    cont_cwaves : dict, optional
        Central wavelengths for continuum regions used during factor fitting.
    dwave : float, optional
        Wavelength window width used for the measurement.
    fiber_radius : float, optional
        Fiber radius used by the skyline flatfield measurement.
    oversampling_factor : int, optional
        Oversampling factor used in the measurement.
    quantiles : tuple of float, optional
        Quantiles used for robust normalization in the fitting process.
    groupby : str, optional
        Fiber grouping used when fitting the correction factors.
    coadd_method : str, optional
        Coaddition method used during the skyline flatfield measurement.
    norm_stat : callable, optional
        Robust statistic used to normalize the measured factors.
    fit_gradient : bool, optional
        Whether to fit an IFU gradient component in addition to the factors.
    label : str, optional
        Label used to name the output table.
    write_table : bool, optional
        Whether to save the fitted factors to a CSV table.
    table_dir : str, optional
        Directory where the output table should be written.
    overwrite : bool, optional
        Whether to overwrite an existing output table.
    use_untagged_cals : bool, optional
        Whether to use the long-term calibration master fiberflat for the
        requested MJD.
    version_cals : str, optional
        Calibration version tag to use when locating master fiberflats.
    display_plots : bool, optional
        Whether to display diagnostic plots produced during the measurement.
    dry_run : bool, optional
        Whether to print the planned inputs and skip the computation.

    Returns
    -------
    pandas.DataFrame or None
        A table of fitted fiberflat factors and gradient coefficients for the
        analyzed exposures, or ``None`` if no valid frames were found.
    """

    if channel not in "brz":
        log.error(f"Invalid value for `channel`: {channel}. Expected one of 'brz'")

    if use_untagged_cals and version_cals is None:
        log.error(f"Invalid value for `version_cals`: {version_cals}. Expected a long-term calibration version tag, .e.g, '1.2.2dev'")
        return

    if mjd is None:
        log.error("no MJD given, nothing to do")
        return
    # define label if not given
    label = label or "".join(filter(str.isalnum, norm_stat.__name__))

    # define paths
    name = f"ffactors-{drpver}-{mjd}-{channel}-{label}"
    table_dir = table_dir or "./"
    os.makedirs(table_dir, exist_ok=True)
    table_path = os.path.join(table_dir, f"{name}.csv")
    if not overwrite and os.path.exists(table_path):
        return pd.read_csv(table_path)

    # grab all relevant DRP products: before/ after fiber flat fielding
    wframe_paths = path.expand("lvm_anc", drpver=drpver, tileid="*", mjd=mjd, expnum="????????", imagetype="object", kind="w", camera=channel)
    if expnums is not None:
        wframe_paths = filter(lambda s: int(os.path.basename(s).split(".")[0].split("-")[-1]) in expnums, wframe_paths)
    wframe_paths = sorted(wframe_paths, key=lambda s: int(os.path.basename(s).split(".")[0].split("-")[-1]))

    if len(wframe_paths) == 0:
        log.error(f"zero paths matched given {drpver = }, {mjd = }, {channel = }; nothing to do")
        return

    log.info(f"going to estimate flat field factors for {len(wframe_paths)} frames, {mjd = }, channel = {channel}")

    # grab master fiber flat fields
    if use_untagged_cals:
        cals_mjd = get_master_mjd(mjd)
    else:
        cals_mjd = mjd
    mflat_paths = get_calib_paths(mjd=cals_mjd, from_sandbox=not use_untagged_cals, version=version_cals)["fiberflat_twilight"]
    if dry_run:
        log.info("using calibrations:")
        for channel in mflat_paths:
            log.info(f"  {channel = }: {mflat_paths[channel]}")
        log.info(f"output table at {table_path}")
        return

    # measure/fit flat-field factors using given normalization statistic
    metadata = []
    for wframe_path in wframe_paths:
        rss = RSS.from_file(wframe_path)

        if "ON" in [rss._header[lamp] for lamp in ARC_LAMPS + CON_LAMPS]:
            metadata.append(_extract_ffactors(rss._header))
            continue

        expnum = rss._header["EXPOSURE"]
        sky_cwave = sky_cwaves[channel]
        cont_cwave = cont_cwaves[channel]
        mflat = RSS.from_file(mflat_paths[channel])

        fig = plt.figure(figsize=(14,3*2))
        try:
            fig.suptitle(f"Fiber flatfield correction for {expnum = } {channel = } around sky line @ {sky_cwave:.2f} Angstroms", fontsize="xx-large")
            gs_gra = GridSpec(2, 5, hspace=0.01, wspace=0.01, left=0.07, right=0.99, figure=fig)
            gs_cor = GridSpec(2, 5, hspace=0.5, wspace=0.01, left=0.07, right=0.99, figure=fig)
            axs = [fig.add_subplot(gs_gra[0, j]) for j in range(5)]
            x, y, skyline_slit, coeffs, factor, _ = rss.measure_skyline_flatfield(
                mflat=mflat,
                sky_cwave=sky_cwave,
                cont_cwave=cont_cwave,
                dwave=dwave,
                fiber_radius=fiber_radius,
                oversampling_factor=oversampling_factor,
                coadd_method=coadd_method,
                norm_method=norm_stat,
                quantiles=quantiles,
                guess_coeffs=[1,0,0,0],
                fixed_coeffs=[3] if fit_gradient else [0, 1, 2, 3],
                groupby=groupby, axs=axs, labels=True)

            log.info("applying flatfield correction")
            fiber_groups = mflat._get_fiber_groups(by="spec")
            flatfield_corr = IFUGradient.ifu_factors(factor, fiber_groups)
            mflat *= flatfield_corr[:, None]
            rss /= mflat
            skyline_slit /= flatfield_corr

            ax_cor = fig.add_subplot(gs_cor[-1, :])
            ax_cor.set_title(f"Flatfielded skyline @ {sky_cwave:.2f}+/-{dwave:.2f} Angstroms", loc="left")
            ax_cor.set_xlabel("Fiber ID", fontsize="large")
            ax_cor.set_ylabel("Normalized counts", fontsize="large")
            ax_cor.set_ylim(0.92, 1.08)
            slit(x=rss._slitmap["fiberid"].data, y=skyline_slit, data=rss._data, ax=ax_cor)
            save_fig(fig, product_path=wframe_path, figure_path="qa", label="fiberflat_correction", to_display=display_plots)

            rss.setHdrValue(f"HIERARCH {channel} FIBERFLAT CWAVE", sky_cwave, "norm. wavelength [Angstrom]")
            rss.setHdrValue(f"HIERARCH {channel} FIBERFLAT DWAVE", dwave, "norm. window width [Angstrom]")
            rss.setHdrValue(f"HIERARCH {channel} FIBERFLAT COADD", coadd_method, "coadding method")
            rss.setHdrValue(f"HIERARCH {channel} FIBERFLAT SKYCORR", True, "fiberflat skyline-corrected?")
            rss.setHdrValue(f"HIERARCH {channel} FIBERFLAT GROUPBY", groupby, "fiber grouping")
            for i, f in enumerate(factor):
                rss.setHdrValue(f"HIERARCH {channel} FIBERFLAT FACTOR{i+1}", np.round(f, 5), f"fiberflat factor {groupby}{i+1}")
            for i, c in enumerate(coeffs):
                rss.setHdrValue(f"HIERARCH {channel} FIBERFLAT GCOEFF{i+1}", np.round(c, 5), f"IFU gradient coeff #{i+1}")

            # extract flat field factors and additional information
            metadata.append(_extract_ffactors(rss._header))
        finally:
            plt.close(fig)

    metadata = pd.DataFrame(metadata)
    metadata.sort_values("exposure", inplace=True)
    if write_table:
        log.info(f"saving output table at {table_path}")
        metadata.to_csv(table_path, index=False)

    return metadata


def _reject_pixelshifted(frames, pixelshifts_path=PIXELSHIFTS_PATH):
    # NOTE: bypassing this function since all exposures in pixelshifts_path are already flagged in header fixes (see PR #9 in lvmcore)
    return frames

    pixelshifts = pd.read_parquet(pixelshifts_path)

    # filter pixelshifts by exposure numbers in frames
    expnums = frames.expnum.unique()
    selection = pixelshifts.exp_no.isin(expnums)
    pixelshifts = pixelshifts.loc[selection]

    log.info(f"removing {len(pixelshifts)} exposures affected by pixel shifts: {pixelshifts.exp_no.values}")

    return frames.query("expnum not in @pixelshifts.exp_no")
    # return frames.query("expnum not in @pixelshifts.exp_no and spec not in @pixelshifts.spec")


def refresh_pixelshifts_file(mjd, drpver=drpver, pixelshifts_path=PIXELSHIFTS_PATH, dry_run=False):
    if not os.path.exists(pixelshifts_path):
        log.error(f"pixel shifts file not found: {pixelshifts_path}")
        return

    pixelshifts = pd.read_parquet(pixelshifts_path)
    npixelshifts = len(pixelshifts)

    paths = path.expand("lvm_anc", drpver=drpver, tileid=11111, mjd=mjd, kind="e", imagetype="*", expnum="????????", camera="*")
    if len(paths) == 0:
        log.info(f"no pixel shifts detected for {mjd = } with DRP '{drpver}'")
        return

    params = []
    log.info(f"found {len(paths) // 3} spectrograph frames with shifted pixels")
    for p in paths:
        parts = p.replace(os.environ["LVM_SPECTRO_REDUX"]+"/", "").replace(".fits", "").split("/")
        image_params = parts[-1].split("-")
        params.append({"MJD": int(parts[3]), "exp_no": int(image_params[-1]), "spec": f"sp{image_params[2][-1]}", "exp_type": image_params[1][1:]})

    new_pixelshifts = pd.DataFrame(params).drop_duplicates(subset=["MJD", "exp_no", "spec"], ignore_index=True)
    records = new_pixelshifts.to_string(index=None).split("\n")
    for record in records:
        log.info(f"   {record}")

    pixelshifts = pd.concat((pixelshifts, new_pixelshifts), axis="index", ignore_index=True)
    pixelshifts.drop_duplicates(subset=["MJD", "exp_no", "spec"], ignore_index=True, inplace=True)
    pixelshifts.sort_values("MJD", inplace=True)
    pixelshifts.reset_index(drop=True, inplace=True)

    nadded = len(pixelshifts) - npixelshifts

    log.info(f"added {nadded} pixel shift detections to {pixelshifts_path}")
    if not dry_run:
        pixelshifts.to_parquet(pixelshifts_path)


def _get_standards_ring(ring):
    if ring == "primary":
        standards_sequence = (label for label in STD_FIBER_LABELS if label.startswith("P1"))
    elif ring == "secondary":
        standards_sequence = (label for label in STD_FIBER_LABELS if label.startswith("P2"))
    else:
        standards_sequence = STD_FIBER_LABELS.copy()
    return sorted(standards_sequence, key=lambda s: int(s.split("-")[1]))


def get_standards_sequence(frames, camera, ring="primary"):

    slitmap = SLITMAP.copy()
    slitmap = slitmap[slitmap["spectrographid"] == int(camera[1])]

    # all standards
    standards = set(slitmap[slitmap["telescope"] == "Spec"]["orig_ifulabel"])
    # targeted standards in all spectrographs (i.e., all standards in a given ring or both rings)
    standards_ring = set(_get_standards_ring(ring=ring))
    # selection of standards present in the current camera spectrograph
    standards_selection = standards.intersection(standards_ring) # noqa: F841

    return frames.query("camera == @camera and calibfib in @standards_selection")


def choose_sequence(frames, calibration, ref_mjd=None, kind="longterm", ring="primary"):
    """Chooses the right calibration frame sequence depending on the calibration type and length

    Parameters
    ----------
    frames : pd.DataFrame
        Data frame containing the calibrations metadata
    calibration : str
        Calibration type, either 'bias', 'trace', 'wave', 'dome' or 'twilight'
    ref_mjd : int, optional
        Reference MJD around which a sequence will be chosen, by default None
    kind : str, optional
        Calibration sequence length, either 'nightly' (short), 'longterm' (long), by default "longterm" or None
    ring : str, optional
        Standard fibers ring to select, either 'primary', 'secondary', 'both'. By default 'primary'

    Returns
    -------
    pd.DataFrame
        Data frame containing the selection of individual exposures

    Raises
    ------
    ValueError
        `ring` has the incorrect value ('primary', 'secondary' or 'both')
    ValueError
        `calibration` has the incorrect value ('bias', 'trace', 'wave', 'dome' or 'twilight')
    ValueError
        `kind` has the incorrect value ('nightly', 'longterm')
    """

    # TODO: merge per camera iterator output (get_standards_sequence)
    # TODO: implement possibility to give a selection of exposure numbers

    if ring not in {"primary", "secondary", "both"}:
        raise ValueError(f"Invalid value for `ring`: {ring}. Expected either 'primary', 'secondary' or 'both'")
    if not isinstance(calibration, str) or calibration not in CALIBRATION_TYPES:
        raise ValueError(f"Invalid value for `calibration`: {calibration}. Expected one of {','.join(CALIBRATION_TYPES)}")
    if kind is not None and (not isinstance(kind, str) or kind not in {"nightly", "longterm"}):
        raise ValueError(f"Invalid value for `kind`: {kind}. Expected either 'longterm' or 'nightly'")

    # skip sequence selection if
    if kind is None:
        return frames, frames.expnum.unique()

    nstandards = 12 if ring in {"primary", "secondary"} else 24
    EXPECTED_SEQUENCE_LENGTH = {
        "bias": 7,
        "trace": 2 if kind == "nightly" else nstandards,
        "dome": 2 if kind == "nightly" else nstandards,
        "wave": 2 if kind == "nightly" else nstandards,
        "twilight": nstandards}

    # reject frames affected by shifted/missing pixels (NOTE: this is being bypassed)
    chosen_frames = _reject_pixelshifted(frames)

    if kind == "nightly" and calibration != "twilight":
        chosen_expnums = np.sort(chosen_frames.expnum.unique())[:EXPECTED_SEQUENCE_LENGTH[calibration]]
        chosen_frames = chosen_frames.loc[chosen_frames.expnum.isin(chosen_expnums)]
        return chosen_frames, chosen_expnums

    if calibration == "bias":
        return chosen_frames, chosen_frames.expnum.unique()

    # select frames with requested standard fibers
    standards_sequence = _get_standards_ring(ring=ring) # noqa: F841
    chosen_frames.query("calibfib in @standards_sequence", inplace=True)

    # select exposures around a given reference or just the first ocurrence of each standard fiber without sorting
    if ref_mjd is not None:
        chosen_frames["diff"] = (chosen_frames.mjd - ref_mjd).abs()
        chosen_expnums = chosen_frames.sort_values(by=["diff", "expnum"]).groupby("calibfib").first().drop(columns=["diff"]).expnum.unique()
    else:
        chosen_expnums = chosen_frames.groupby("calibfib").first().reset_index().sort_values("calibfib").expnum.unique()

    chosen_frames.query("expnum in @chosen_expnums", inplace=True)
    return chosen_frames.reset_index(drop=True), chosen_expnums


def get_sequence_iterator(frames, camera):
    """Returns standards sequence dictionary with exposed fiber and block IDs

    Parameters
    ----------
    expnums : list
        List of exposure numbers in the sequence
    camera : str
        Camera name (e.g. "b1")

    Returns
    -------
    dict
        Dictionary with the exposed standard fiber IDs for each exposure in the sequence
    """

    slitmap = SLITMAP.copy()
    slitmap = slitmap[slitmap["spectrographid"] == int(camera[1])]
    spec_select = slitmap["telescope"] == "Spec"
    ids_std = slitmap[spec_select]["orig_ifulabel"]

    exposed_stds, block_idxs = {}, np.arange(LVM_NBLOCKS).tolist()
    for _, frame in frames.iterrows():
        # get block ID for exposed standard fiber
        fiber_par = slitmap[slitmap["orig_ifulabel"] == frame.calibfib]
        if len(fiber_par) == 0:
            continue
        block_idx = int(fiber_par["blockid"][0][1:])-1
        if block_idx in block_idxs:
            block_idxs.remove(block_idx)

        exposed_stds[frame.expnum] = (frame.calibfib, [block_idx])

    # handle case of no standard fiber exposed: the first exposure fits all blocks
    if len(exposed_stds) == 0:
        exposed_stds[frames.expnum.iloc[0]] = (None, [])

    # add missing blocks for first exposure
    if len(block_idxs) > 0:
        expnum = list(exposed_stds.keys())[0]
        exposed_stds[expnum] = (exposed_stds[expnum][0], sorted(exposed_stds[expnum][1]+block_idxs))

    # list unexposed standard fibers
    unexposed_stds = [fiber for fiber in ids_std if fiber not in list(zip(*exposed_stds.values()))[0]]

    return exposed_stds, unexposed_stds


def get_fibers_signal(mjd, camera, expnum, imagetyp="flat"):
    img_path = path.full("lvm_anc", drpver=drpver, tileid=11111, mjd=mjd, expnum=expnum, camera=camera, imagetype=imagetyp, kind="d")
    img = loadImage(img_path)

    img._data = np.nan_to_num(img._data, posinf=0, neginf=0)
    img._error = np.nan_to_num(img._error, nan=np.inf, neginf=np.inf)

    fiberpos = img.match_reference_column()
    fiberpos = fiberpos.round().astype(int)
    data = img._data[fiberpos]
    error = img._error[fiberpos]

    snr = data / error

    log.info(f"average signal = {np.nanmean(data)}")
    log.info(f"average SNR = {np.nanmean(snr)}")
    log.info(f"standard deviation SNR = {np.nanstd(snr)}")

    return fiberpos, img


def get_exposed_standards(expnums, camera, ref_column=LVM_REFERENCE_COLUMN, ncolumns=100, trust_header=True, axs={}):
    """Determine standard fiber exposed on dome flats for a given calibration epoch

    Parameters
    ----------
    expnums : list[int]
        list of exposure numbers
    camera : str
        camera e.g., b1, r3
    ref_column : int, optional
        reference column used to locate fiber centroids, by default LVM_REFERENCE_COLUMN
    ncolumns : int, optional
        number of columns combined around `ref_column`, by default 100
    trust_header : bool, optional
        whether to trust CALIBFIB header

    Returns
    -------
    pd.DataFrame
        dataframe containing the analysed dome flats
    dict[(int,int), str]
        dictionary mapping MJD, exposure number to exposed standard fiber

    Raises
    ------
    ValueError
        if the value of camera does not match LVM's
    """
    if camera not in CAMERAS:
        raise ValueError(f"Invalid value for `camera`: {camera}. Expected one of {', '.join(CAMERAS)}")

    dframe_paths = [path.expand("lvm_anc", drpver=drpver, tileid=11111, mjd="*", kind="d", imagetype="*", camera=camera, expnum=expnum) for expnum in expnums]
    dframe_paths = [dframe_path[0] for dframe_path in dframe_paths if dframe_path != []]
    if len(dframe_paths) == 0:
        log.error(f"no detrended frames found for {camera = }, {expnums = }, skipping exposed standard detection")
        return {expnum: (None, np.inf) for expnum in expnums}

    NIMAGES = 10
    log.info(f"combining a maximum of {NIMAGES} exposures: {expnums[:NIMAGES]}")
    images = [image_tasks.loadImage(dframe_path) for dframe_path in dframe_paths[:NIMAGES]]
    cimage = image_tasks.combineImages(images, normalize=False, background_subtract=False)
    log.info(f"correcting reference fiber positions @ {ref_column} +/- {ncolumns//2} columns")
    fiber_pos, profile, mhat, bhat = cimage.match_reference_column(ref_column, width=ncolumns, return_all=True)
    log.info(f"stretch factor: {mhat:.3f}, shift: {bhat:.3f}")

    axs = axs or {}
    if "profile" in axs:
        axs["profile"].set_title(f"Exposed standard fibers for expnums = {expnums.min()} - {expnums.max()} | {camera = }", fontsize="x-large")
        axs["profile"].vlines(fiber_pos.round().astype("int"), 0, np.nanmax(profile._data), lw=1, color="tab:red")
        axs["profile"].step(profile._pixels, profile._data, where="mid", lw=1, color="0.2")

    log.info(f"detecting exposed standard fibers for {camera = }:")
    exposed_stds = {}
    axs_exposed = axs.get("exposed", [None] * len(dframe_paths))
    for i, dframe_path in enumerate(dframe_paths):
        if not os.path.isfile(dframe_path):
            continue
        dframe = image_tasks.loadImage(dframe_path)
        camera = dframe._header["CCD"]
        expnum = dframe._header["EXPOSURE"]

        # skip exposed standard identification if header keyword exists
        exposed_std = dframe._header.get("CALIBFIB")
        if exposed_std is not None and exposed_std in dframe._slitmap["orig_ifulabel"] and trust_header:
            log.info(f"    camera exposure {expnum}, skipping and using header value: {exposed_std.__str__():<5s}")
            exposed_stds[expnum] = (exposed_std, np.inf)
            continue

        # NOTE: test the possibility to match the fiber positions for each image
        # log.info(f"correcting reference fiber positions @ {ref_column}")
        # fiber_pos, profile, mhat, bhat = dframe.match_reference_column(ref_column, width=ncolumns, return_all=True)
        # log.info(f"stretch factor: {mhat:.3f}, shift: {bhat:.3f}")
        # _, ax_profile = plt.subplots(figsize=(15,5), layout="tight")
        # ax_profile.vlines(fiber_pos.round().astype("int"), 0, np.nanmax(profile._data), lw=1, color="tab:red")
        # ax_profile.step(profile._pixels, profile._data, where="mid", lw=1, color="0.2")
        # NOTE: test the possibility to measure the fiber positions to have a better estimate of the peak SNR

        try:
            exposed_std, snr, fiber_pos, _, _ = dframe.get_exposed_std(ref_column=ref_column, width=ncolumns, nsigmas=50, fiber_pos=fiber_pos, trust_errors=True, ax=axs_exposed[i])
            exposed_pos = fiber_pos[dframe._filter_slitmap()["orig_ifulabel"].data == exposed_std]
            log.info(f"    camera exposure {expnum}, found exposed standard fiber: {exposed_std.__str__():<5s}")
        except Exception as e:
            log.error(f"while analysing frame at {dframe_path}: {e}")
            exposed_stds[expnum] = (exposed_std, np.inf)
            continue

        exposed_stds[expnum] = (exposed_std, snr[exposed_pos][0] if exposed_std is not None else None)

    return exposed_stds


def create_calibfib_hdrfix(mjd, calibration, ref_column=LVM_REFERENCE_COLUMN, ncolumns=500, trust_header=True, skip_done=True, display_plots=False):
    """Creates header fixes for CALIBFIB when it is missing in dome/twilight flats and arcs frames

    NOTE: The implementation of CALIBFIB became live Nov 22nd, 2023

    Parameters
    ----------
    mjd : int
        MJD of the night to analyse
    calibration : str
        Type of calibration to analyse, either 'trace', 'wave' or 'twilight'
    ref_column : int, optional
        Reference column used approximate fiber centroids, by default LVM_REFERENCE_COLUMN
    ncolumns : int, optional
        Number of columns to combine around reference column, by default 500
    skip_done : bool, optional
        If frames are already detrended this step is skipped, by default True
    display_plots : bool, optional
        Display plots to screen, by default False
    """
    def choose_stds(exposed_stds):
        df = pd.DataFrame.from_dict(exposed_stds)
        fibers = df.map(lambda x: x[0] if hasattr(x, "__getitem__") else np.nan)
        snrs = df.map(lambda x: x[1] if hasattr(x, "__getitem__") else np.nan)
        chosen_stds = {expnum: fibers.loc[expnum, camera] if not pd.isnull(camera) else None for expnum, camera in snrs.idxmax(axis="columns").items()}
        return chosen_stds

    log.info(f"going to create CALIBFIB header fixes for '{calibration}' calibrations on {mjd = }")
    frames = pd.concat([md.get_calibrations_metadata(mjds=mjd, calibration=calibration, camera=camera) for camera in CAMERAS], ignore_index=True)
    if frames.empty:
        log.error(f"no calibration frames found for calibration = '{calibration}' | {mjd = }, skipping CALIBFIB header fix creation")
        return
    if trust_header:
        frames = frames.loc[~frames.calibfib.isin(STD_FIBER_LABELS)]
    if frames.empty:
        log.info(f"all frames for calibration = '{calibration}' | {mjd = }, skipping CALIBFIB header fix creation")
        return

    expnums = frames.expnum.unique()
    calibs = get_calib_paths(mjd=mjd, flavors=CALIBRATION_NEEDS[calibration], from_sandbox=True)
    reduce_2d(mjds=mjd, calibrations=calibs, expnums=expnums, cameras=CAMERAS, add_astro=False, reject_cr=False, sub_straylight=False, skip_done=skip_done)

    exposed_stds = {}
    for camera in CAMERAS:
        ncols = 3
        nrows = np.ceil(len(expnums) / ncols).astype("int")
        fig = plt.figure(figsize=(15,1+4*nrows))
        gs = GridSpec(nrows+1, ncols)
        ax_profile = fig.add_subplot(gs[0, :])

        axs = []
        for i, j in product(range(nrows), range(ncols)):
            if not axs:
                ax = fig.add_subplot(gs[i+1, j])
            else:
                ax = fig.add_subplot(gs[i+1, j], sharex=axs[0], sharey=axs[0])
            ax.label_outer()
            axs.append(ax)

        stds = get_exposed_standards(expnums=expnums, camera=camera, ref_column=ref_column, ncolumns=ncolumns, axs={"profile": ax_profile, "exposed": axs})
        exposed_stds[camera] = stds

        fig.tight_layout()
        fig.align_xlabels(axs)
        fig.align_ylabels(axs)
        save_fig(fig,
                 product_path=path.full("lvm_anc", drpver=drpver, tileid=11111,
                                         mjd=mjd, camera=camera, expnum=0,
                                         kind="d", imagetype=calibration),
                 to_display=display_plots,
                 figure_path="qa",
                 label="exposed_std_fiber")

    expnum_std = choose_stds(exposed_stds=exposed_stds)
    log.info(f"going to write header fixes for CALIBFIB on {len(expnum_std.keys())} exposures")
    for expnum, std in expnum_std.items():
        hdrfix.write_hdrfix_file(mjd=mjd, fileroot=f"sdR-*-*-{expnum:>08d}", keyword="CALIBFIB", value=std)


def create_imagetyp_hdrfix(mjd, calibration):
    IMAGETYPES_MAPPING = {"bias": "bias", "trace": "flat", "wave": "arc", "twilight": "flat", "dome": "flat"}
    imagetyp = IMAGETYPES_MAPPING[calibration]

    frames = md.get_calibrations_metadata(mjds=mjd, calibration=calibration)
    frames.query("imagetyp != @imagetyp", inplace=True)
    expnums = frames.expnum.unique()
    nexpnums = len(expnums)
    if nexpnums == 0:
        log.info(f"no need to apply header fixes for {calibration = }, IMAGETYP = '{imagetyp}', on MJD = {mjd}")
        return
    log.info(f"going to write header fixes for {calibration = }, IMAGETYP = '{imagetyp}', on {nexpnums} exposures")
    for expnum in expnums:
        hdrfix.write_hdrfix_file(mjd=mjd, fileroot=f"sdR-*-*-{expnum:>08d}", keyword="IMAGETYP", value=IMAGETYPES_MAPPING[calibration])


def create_qaqual_bad_hdrfix(mjd, expnums):

    frames = [md.get_calibrations_metadata(mjds=mjd, expnums=expnums, calibration=calibration) for calibration in CALIBRATION_TYPES]
    frames = pd.concat(frames, ignore_index=True)
    expnums = frames.expnum.unique()
    nexpnums = len(expnums)
    if nexpnums == 0:
        log.info(f"no need to apply header fixes QAQUAL = 'BAD' on MJD = {mjd}")
        return
    log.info(f"going to write header fixes QAQUAL = 'BAD' on {nexpnums} exposures")
    for expnum in expnums:
        hdrfix.write_hdrfix_file(mjd=mjd, fileroot=f"sdR-*-*-{expnum:>08d}", keyword="QAQUAL", value="BAD")


def create_lamps_on_hdrfix(mjd, lamps_on, expnum):
    """Creates header fixes for lamps status in calibration frames

    Parameters
    ----------
    mjd : int
        MJD of the night to analyse
    lamps_on : list_like
        A list of valid (case-insensitive) lamp names, for which status will be set to 'ON'. Lamps not listed will be set to 'OFF'
    expnum : int
        Exposure number to create header fix for

    Raises
    ------
    ValueError
        If all values in `lamps_on` are invalid names of lamps
    """

    lamps_all = CON_LAMPS + ARC_LAMPS
    lamps_status = dict.fromkeys(lamps_all, "OFF")
    lamps_ = set(lamps_all).intersection(map(str.upper, lamps_on))
    if not lamps_:
        raise ValueError(f"Invalid value(s) in `lamps_on`: {lamps_on}. Expected a subset of {lamps_all}")
    lamps_status.update(dict.fromkeys(lamps_, "ON"))

    frames = md.get_frames_metadata(mjd=mjd).query("expnum == @expnum")
    if frames.empty:
        log.info(f"no frames found for MJD = {mjd}, {expnum = }")
        return
    log.info(f"going to write header fixes for lamps status on MJD = {mjd}, {expnum = }: {lamps_on = }")

    for lamp, status in lamps_status.items():
        hdrfix.write_hdrfix_file(mjd=mjd, fileroot=f"sdR-*-*-{expnum:>08d}", keyword=lamp, value=status)


def update_fflat_epochs(ffactor_epoch_path=None, calibration_epoch_path=None, n_nights=None, max_mjd=62000):
    """Update the fiber flat factor epoch definitions from calibration epochs.

    Parameters
    ----------
    ffactor_epoch_path : pathlib.Path or None, optional
        Path to the fiber flat factor epochs YAML file. If None, the default
        path from ``EPOCHS_FILE_PATH["ffactor"]`` is used.
    calibration_epoch_path : pathlib.Path or None, optional
        Path to the calibration epochs YAML file. If None, the default path
        from ``EPOCHS_FILE_PATH["calibration"]`` is used.
    n_nights : int or None, optional
        Maximum number of nights that should be included in each fiber-flat
        factor epoch. If provided, intervals between the selected calibration
        boundaries are split into chunks of at most this size.
    max_mjd : int, optional
        Maximum MJD to include when building the factor epochs.

    Returns
    -------
    None
        The function writes or updates the YAML file in place.

    Notes
    -----
    The function derives the relevant MJD epochs from the earliest science
    period, the survey-start trigger, and any instrument intervention events.
    Existing fiber flat factor epochs are preserved when the target file already
    exists.
    """

    calibration_epoch_path = calibration_epoch_path or EPOCHS_FILE_PATH["calibration"]
    ffactor_epoch_path = ffactor_epoch_path or EPOCHS_FILE_PATH["ffactor"]

    if n_nights is not None and (not isinstance(n_nights, (int, np.integer)) or n_nights < 1):
        raise ValueError(f"`n_nights` must be a positive integer; got {n_nights!r}")
    n_nights = 999 if n_nights is None else n_nights

    calibration_epochs = load_epochs_file(epochs_kind="calibration", epochs_path=calibration_epoch_path, verbose=False)

    # locate early science start
    mjd_early = list(calibration_epochs.keys())[:1]
    # locate survey start
    mjd_start = [mjd for mjd, epoch in calibration_epochs.items() if epoch["trigger"] == "Survey start"]
    # locate instrument intervention epochs
    intervention_epochs = {mjd: epoch for mjd, epoch in calibration_epochs.items() if epoch["trigger"] == "Instrument intervention"}
    mjd_interventions = list(intervention_epochs.keys())
    # combine all relevant MJDs
    mjds = sorted(set(mjd_early + mjd_start + mjd_interventions + [max_mjd]))

    # define empty ffactor epochs
    schema = {
        "name": "epochs",
        "dtype": "dict[int, dict]",
        "description": "Dictionary mapping fiber flat factors to exposure numbers used to generate those factors, epochs are divided by 'Instrument intervention' event.",
        "keyschmas": [
            {"name": "flavors", "dtype": "dict[int, int|str]", "description": "Dictionary mapping frame flavors, either 'science' or 'twilight' to a list of MJDs to source from."},
            {"name": "trigger", "dtype": "str | null", "description": "Reason for which these factors were measured, see calibration epochs `trigger`."},
            {"name": "comment", "dtype": "str | null", "description": "Optional comment providing more context about the factors measurements."}
        ]
    }
    epochs = {}
    for i, mjd in enumerate(mjds[:-1]):
        mjd_end = min(mjd + n_nights, mjds[i + 1]) - 1
        epochs[mjd] = {
            "flavors": {
                "science": f"{mjd}-{mjd_end}",
                "twilight": f"{mjd}-{mjd_end}"
            },
            "trigger": calibration_epochs.get(mjd, {}).get("trigger"),
            "comment": None
        }

    # create new ffactor epochs file
    if not ffactor_epoch_path.exists():
        with open(ffactor_epoch_path, 'w+') as f:
            f.write(yaml.safe_dump({"schema": schema, "epochs": epochs}, sort_keys=False, indent=2))
        return

    # update existing ffactor epochs file using information in calibration epochs file
    ffactor_epochs = load_epochs_file(epochs_kind="ffactor", verbose=False)
    epochs.update(ffactor_epochs)
    with open(ffactor_epoch_path, 'w+') as f:
        f.write(yaml.safe_dump({"schema": schema, "epochs": epochs}, sort_keys=False, indent=2))


def load_epochs_file(epochs_kind, epochs_path=None, filter_by_mjds=None, verbose=True):
    """Load epoch definitions from a YAML file.

    Parameters
    ----------
    epochs_kind : str
        Kind of epoch file to load. Supported values are typically
        ``"calibration"`` and ``"ffactor"``.
    epochs_path : str or pathlib.Path, optional
        Explicit path to the YAML file. If omitted, the default path is chosen
        from ``EPOCHS_FILE_PATH[epochs_kind]``.
    filter_by_mjds : int, tuple, list, set, numpy.ndarray, optional
        One or more MJDs to keep from the loaded epoch mapping.
    verbose : bool, optional
        If True, log the loaded and filtered epoch information.

    Returns
    -------
    dict or None
        The epoch mapping loaded from the YAML file, or ``None`` if the file is
        missing.
    """

    if filter_by_mjds is not None and not isinstance(filter_by_mjds, (tuple, list, set, np.ndarray)):
        filter_by_mjds = [filter_by_mjds]

    epochs_path = epochs_path or EPOCHS_FILE_PATH[epochs_kind]
    if not os.path.exists(epochs_path):
        log.error(f"calibration epochs file not found: {epochs_path}")
        return

    with open(epochs_path) as f:
        epochs = yaml.safe_load(f)["epochs"]

    if verbose:
        log.info(f"found {len(epochs)} calibration epochs:")
        for mjd in epochs:
            log.info(f"  {mjd}: {epochs[mjd]}")

    if filter_by_mjds is not None:
        epochs = {mjd: epochs[mjd] for mjd in filter_by_mjds if mjd in epochs}
        if len(epochs) == 0:
            log.error(f"epoch(s) {filter_by_mjds} not found in calibration epochs file: '{epochs_path}'")
            return epochs
        if verbose:
            log.info(f"after filtering by MJD = {filter_by_mjds}, {len(epochs)} remaining epoch(s):")
            for mjd in epochs:
                log.info(f"  {mjd}: {epochs[mjd]}")
    return epochs


def get_epoch(mjd, epochs, epochs_kind, error_on_missing_mjd=True):
    """Retrieve the source MJDs associated with a given epoch.

    Parameters
    ----------
    mjd : int
        Modified Julian Date identifying the epoch of interest.
    epochs : dict
        Mapping of MJDs to epoch metadata loaded from an epochs YAML file.
    epochs_kind : str
        Kind of epochs being queried. Supported values include ``"calibration"``
        and ``"ffactor"``.
    error_on_missing_mjd : bool, optional
        If True, raise a ``KeyError`` when the requested MJD is absent. If
        False, an empty mapping is returned for missing entries.

    Returns
    -------
    dict
        Dictionary mapping each flavor to the corresponding source MJD(s).
    """

    _FLAVORS = {
        "calibration": CALIBRATION_TYPES,
        "ffactor": ["science", "twilight"]
    }

    try:
        epoch = epochs[mjd] if error_on_missing_mjd else epochs.get(mjd, {})
    except KeyError:
        raise KeyError(f"Invalid {epochs_kind} epoch `mjd`: {mjd}. Expected one of {list(epochs.keys())}")

    flavors = epoch.get("flavors")
    if flavors is None:
        return {flavor: parse_list(mjd) for flavor in _FLAVORS[epochs_kind]}

    calibs_mjds = {flavor: parse_list(source_mjd) for flavor, source_mjd in flavors.items()}
    return calibs_mjds


def _link_pixelmasks():
    """Creates a symbolic link of fiducial pixel flats and masks to current version directory"""
    tileid = 11111
    tilegrp = tileid_grp(tileid)
    pixelmasks_version_path = os.path.join(os.getenv('LVM_SPECTRO_REDUX'), f"{drpver}/{tilegrp}/{tileid}/pixelmasks")
    if os.path.isdir(pixelmasks_version_path):
        log.info(f"link to pixel flats and masks already exists, {pixelmasks_version_path}")
        return

    pixelmasks_path = os.path.join(get_masters_dir(), "pixelmasks")
    log.info(f"linking pixel flats and masks to {pixelmasks_version_path}")
    os.symlink(src=pixelmasks_path,
                dst=pixelmasks_version_path,
                target_is_directory=True)


def _get_crosstalk(cent, fwhm, ifiber, jcolumn, ypixels=None, nfibers=1):
    """Calculates the crosstalk between a reference fiber and its neighboring fibers

    This assumes the fibers have a Gaussian profile and that they can be
    treated as vectors, where the cross-talk is calculated as the scalar
    projection of fibers `ifiber-1` and `ifiber+1`.

    Parameters
    ----------
    cent : TraceMask
        TraceMask object containing the centroid positions of the fibers.
    fwhm : TraceMask
        TraceMask object containing the FWHM values of the fibers.
    ifiber : int
        Index of the reference fiber for which to compute crosstalk.
    jcolumn : int
        Column index (typically along the dispersion axis) at which to evaluate the crosstalk.
    ypixels : array-like, optional
        Array of pixel positions along the spatial axis. If None, defaults to np.arange(0, 4080).
    nfibers : int, optional
        Number of neighboring fibers on each side to include in the crosstalk calculation. Default is 1.

    Returns
    -------
    crosstalk : np.ndarray
        Array of crosstalk values (in percent) from each neighboring fiber to the reference fiber.

    Notes
    -----
    The crosstalk is computed as the projection of the neighboring fiber profiles onto the normalized
    reference fiber profile at the specified column. The result is expressed as a percentage.
    """
    if ypixels is None:
        ypixels = np.arange(0, 4080)

    ref_cent = cent._data[[ifiber], jcolumn]
    ref_width = fwhm._data[[ifiber], jcolumn] / 2.354
    ref_amp = np.asarray([1.0])
    ref_fiber = gaussians([ref_amp, ref_cent, ref_width], ypixels)

    nei_ifibers = [ifiber - i for i in range(nfibers, 0, -1)] + [ifiber + i for i in range(1, nfibers + 1)]
    nei_cents = cent._data[nei_ifibers, jcolumn]
    nei_widths = fwhm._data[nei_ifibers, jcolumn] / 2.354
    nei_amps = np.ones_like(nei_ifibers)

    nei_fibers = gaussians([nei_amps, nei_cents, nei_widths], ypixels)

    ref_unit = ref_fiber / np.sqrt(np.dot(ref_fiber, ref_fiber))
    crosstalk = np.dot(nei_fibers, ref_unit) * 100

    return crosstalk


def _log_dry_run(frames, calibs=None, settings=None, caller=None, show_calibrations=False):
    if frames.empty:
        log.error("empty list of frames")
        return
    lamps = list(map(lambda s: s.lower(), CON_LAMPS + ARC_LAMPS))
    df = frames.copy()
    df["lamps"] = df.filter(items=lamps).apply(lambda r: ','.join(r.index[r.values].tolist()) or None, axis="columns")
    df.sort_values(["lamps", "expnum"], inplace=True)
    df.sort_values("calibfib", key=lambda s: s.str.split("-").str[-1].astype(int, errors="ignore"), inplace=True)
    df = df.filter(["mjd", "tileid", "expnum", "imagetyp", "qaqual", "calibfib", "lamps"]).drop_duplicates()
    records = df.to_string(index=None).split("\n")
    if caller is not None:
        log.info(f"dry run of '{caller}' with {len(df)} exposures:")
    for record in records:
        log.info(f"   {record}")
    if show_calibrations and calibs is not None:
        log.info("with calibrations:")
        for r in pformat(calibs).split("\n"):
            log.info(r)


def check_arc_set(frames, nexpected=None):
    """Reports an incomplete set of arcs in the log and in the PROGRESS file

    A complete set has every arc lamp on in every exposure (neon, HgNe, argon,
    xenon), all nine cameras in every exposure and, if given, the expected number
    of exposures (12 for a long-term epoch: one per standard fiber). Each problem
    is logged as a warning starting with 'INCOMPLETE ARC SET' and noted in the
    PROGRESS file.

    Parameters
    ----------
    frames : pd.DataFrame
        Metadata of the chosen arc frames, one row per exposure and camera
    nexpected : int, optional
        Expected number of arc exposures, by default None (not checked)

    Returns
    -------
    list[str]
        The problems found, empty for a complete set
    """
    lamps = [lamp.lower() for lamp in ARC_LAMPS]
    problems = []
    exposures = frames.groupby("expnum")
    if nexpected is not None and exposures.ngroups < nexpected:
        problems.append(f"{exposures.ngroups} arc exposures, {nexpected} expected")
    for expnum, arcs in exposures:
        off = [lamp for lamp in lamps if not arcs[lamp].all()]
        if off:
            on = [lamp for lamp in lamps if lamp not in off]
            problems.append(f"arc {expnum} has lamps {', '.join(on) or 'none'} on, "
                            f"not {', '.join(off)}")
        missing = sorted(set(CAMERAS) - set(arcs.camera))
        if missing:
            problems.append(f"arc {expnum} has no camera {', '.join(missing)}")
    for problem in problems:
        log.warning(f"INCOMPLETE ARC SET: {problem}")
        progress.note(f"WARNING incomplete arc set: {problem}")
    return problems


def _has_reference_lines(arc, camera, pixwav):
    """True if the camera has reference lines for the lamps that were on in the arc

    The lines are chosen as in the arc-line measurement: from the given table of the
    camera (``pixwav``), restricted to the lamps of the arc, or else from the
    pixel-to-wavelength maps of those lamps. A camera may have no map for a single
    lamp: on MJD 60177 each arc has one lamp on, and there is no xenon-only map for
    b1, b2, b3, r2 and r3.

    Parameters
    ----------
    arc : dict
        Metadata of the arc, with one boolean column per arc lamp (lower case)
    camera : str
        Camera name (e.g., b1)
    pixwav : dict
        Given tables of pixel, wavelength and line selection, by camera

    Returns
    -------
    bool
        Whether there is at least one reference line
    """
    lamps = {lamp.lower() for lamp in ARC_LAMPS if arc.get(lamp.lower())}
    if camera in pixwav:
        table = pixwav[camera]
        _, ref_lines, _ = rss_tasks._select_lamps_lines(table[:, 0], table[:, 1], table[:, 2].astype(bool),
                                                        lamps, camera)
    else:
        _, _, ref_lines, _ = rss_tasks._get_reference_lines(lamps, camera)
    return len(ref_lines) > 0


# largest change of the cross-correlation stretch and shift (pixels) of an arc of MJD 60177
# from those of the summed arcs: the arcs differ only by small thermal shifts
ARC_60177_MAX_STRETCH = 0.001
ARC_60177_MAX_SHIFT = 5


def _create_wavelengths_60177(skip_done=True, remeasure_arcs=False, dry_run=False):
    """Reduce arc sequence for MJD = 60177"""
    pixwav = {"z1": np.asarray([
    [88.57, 7488.8712, 1],
    [111.79, 7503.8690, 1],
    [128.59, 7514.6520, 1],
    [161.43, 7535.7741, 0],
    [237.58, 7584.6800, 1],
    [454.78, 7724.6233, 0],
    [840.33, 7967.3400, 1],
    [902.66, 8006.1570, 0],
    [916.05, 8014.7860, 0],
    [1109.70, 8136.4054, 1],
    [1222.22, 8206.3400, 0],
    [1262.80, 8231.6350, 0],
    [1372.72, 8300.3258, 0],
    [1478.12, 8365.7466, 1],
    [1497.42, 8377.6080, 0],
    [1573.44, 8424.6400, 1],
    [1688.33, 8495.3598, 0],
    [1768.50, 8544.6958, 1],
    [1844.78, 8591.2584, 0],
    [1915.81, 8634.6470, 0],
    [2029.76, 8704.1116, 0],
    [2087.89, 8739.3900, 0],
    [2220.99, 8819.4110, 0],
    [2369.50, 8908.7300, 1],
    [2387.51, 8919.5006, 1],
    [2406.58, 8930.8300, 1],
    [2600.14, 9045.4500, 0],
    [2775.63, 9148.6716, 1],
    [2866.74, 9201.7591, 0],
    [2994.24, 9275.5196, 1],
    [3164.63, 9373.3078, 0],
    [3256.41, 9425.3788, 1],
    [3364.76, 9486.6818, 0],
    [3473.13, 9547.4049, 1],
    [3671.55, 9657.7860, 1],
    [3721.46, 9685.3200, 1],
    [3781.02, 9718.1600, 1],
    [3902.11, 9784.5030, 1],
    [3930.05, 9799.7000, 0]]),
    "z2": np.asarray([
    [91.50, 7488.8712, 1],
    [114.69, 7503.8690, 1],
    [131.48, 7514.6520, 1],
    [164.29, 7535.7741, 0],
    [240.36, 7584.6800, 1],
    [457.35, 7724.6233, 0],
    [842.51, 7967.3400, 1],
    [904.78, 8006.1570, 0],
    [918.15, 8014.7860, 0],
    [1111.61, 8136.4054, 1],
    [1224.01, 8206.3400, 0],
    [1264.56, 8231.6350, 0],
    [1374.37, 8300.3258, 0],
    [1479.65, 8365.7466, 1],
    [1498.94, 8377.6080, 0],
    [1574.89, 8424.6400, 1],
    [1689.66, 8495.3598, 0],
    [1769.74, 8544.6958, 1],
    [1845.95, 8591.2584, 0],
    [1916.91, 8634.6470, 0],
    [2030.75, 8704.1116, 0],
    [2088.82, 8739.3900, 0],
    [2221.79, 8819.4110, 0],
    [2370.14, 8908.7300, 1],
    [2388.14, 8919.5006, 1],
    [2407.19, 8930.8300, 1],
    [2600.55, 9045.4500, 0],
    [2775.87, 9148.6716, 1],
    [2866.89, 9201.7591, 0],
    [2994.25, 9275.5196, 1],
    [3164.48, 9373.3078, 0],
    [3256.16, 9425.3788, 1],
    [3364.41, 9486.6818, 0],
    [3472.66, 9547.4049, 1],
    [3670.89, 9657.7860, 1],
    [3720.75, 9685.3200, 1],
    [3780.25, 9718.1600, 1],
    [3901.22, 9784.5030, 1],
    [3929.13, 9799.7000, 0]]),
    "z3": np.asarray([
    [68.74, 7488.8712, 1],
    [92.02, 7503.8690, 1],
    [108.87, 7514.6520, 1],
    [141.79, 7535.7741, 0],
    [218.13, 7584.6800, 1],
    [435.89, 7724.6233, 0],
    [822.42, 7967.3400, 1],
    [884.91, 8006.1570, 0],
    [898.33, 8014.7860, 0],
    [1092.48, 8136.4054, 1],
    [1205.28, 8206.3400, 0],
    [1245.97, 8231.6350, 0],
    [1356.17, 8300.3258, 0],
    [1461.83, 8365.7466, 1],
    [1481.18, 8377.6080, 0],
    [1557.40, 8424.6400, 1],
    [1672.58, 8495.3598, 0],
    [1752.95, 8544.6958, 1],
    [1829.43, 8591.2584, 0],
    [1900.64, 8634.6470, 0],
    [2014.88, 8704.1116, 0],
    [2073.16, 8739.3900, 0],
    [2206.60, 8819.4110, 0],
    [2355.48, 8908.7300, 1],
    [2373.54, 8919.5006, 1],
    [2392.66, 8930.8300, 1],
    [2586.71, 9045.4500, 0],
    [2762.65, 9148.6716, 1],
    [2853.99, 9201.7591, 0],
    [2981.81, 9275.5196, 1],
    [3152.64, 9373.3078, 0],
    [3244.65, 9425.3788, 1],
    [3353.28, 9486.6818, 0],
    [3461.92, 9547.4049, 1],
    [3660.85, 9657.7860, 1],
    [3710.89, 9685.3200, 1],
    [3770.60, 9718.1600, 1],
    [3892.00, 9784.5030, 1],
    [3920.01, 9799.7000, 0]])}

    mjd = 60177
    expnums = range(3453, 3466+1)

    frames = md.get_calibrations_metadata(mjds=mjd, calibration="wave", expnums=expnums)

    # define master paths for target frames
    calibs = get_calib_paths(mjd, version=drpver, flavors=CALIBRATION_NEEDS["wave"], from_sandbox=False)

    if dry_run:
        _log_dry_run(frames, calibs=calibs, settings=None, caller=_create_wavelengths_60177.__name__)
        return

    reduce_2d(mjd, calibrations=calibs, expnums=expnums, assume_imagetyp="arc", reject_cr=False,
              add_astro=False, sub_straylight=False, skip_done=skip_done)

    # extract individual arcs, accounting for fiber thermal shifts in each exposure
    lamps = [lamp.lower() for lamp in ARC_LAMPS]
    frames = frames.loc[frames[lamps].any(axis=1)]
    check_arc_set(frames)
    xarc_paths = {camera: [] for camera in np.sort(frames.camera.unique())}
    for arc in frames.to_dict("records"):
        camera = arc["camera"]
        darc_path = path.full("lvm_anc", drpver=drpver, kind="d", imagetype="arc", **arc)
        xarc_paths[camera].append(path.full("lvm_anc", drpver=drpver, kind="x", imagetype="arc", **arc))
        if skip_done and os.path.isfile(xarc_paths[camera][-1]):
            log.info(f"skipping extracted arc {xarc_paths[camera][-1]}, file already exists")
            continue
        image_tasks.extract_spectra(in_image=darc_path, out_rss=xarc_paths[camera][-1],
                                    in_trace=calibs["centroids"][camera],
                                    in_sigma=calibs["sigmas"][camera],
                                    in_model=calibs["model"][camera])

    for camera in xarc_paths:
        arcs = frames.loc[frames.camera == camera]
        pixels = pixwav[camera][:, 0] if camera in pixwav else []
        waves = pixwav[camera][:, 1] if camera in pixwav else []
        use_lines = pixwav[camera][:, 2].astype(bool) if camera in pixwav else []

        # arcs whose lamps have reference lines in this camera
        use_arcs = []
        for arc, xarc_path in zip(arcs.to_dict("records"), xarc_paths[camera]):
            if not _has_reference_lines(arc, camera, pixwav):
                log.warning(f"INCOMPLETE ARC SET: no reference lines in camera {camera} for the lamps of "
                            f"arc {arc['expnum']}, skipping it")
                progress.note(f"WARNING incomplete arc set: arc {arc['expnum']} skipped in camera {camera}")
                continue
            use_arcs.append((arc, xarc_path))
        if not use_arcs:
            raise ValueError(f"no arc with reference lines in camera {camera}: no wavelength solution")

        # each arc has one lamp on, too few lines to find the stretch and shift of the reference
        # lines by cross-correlation: find them in the sum of the arcs, which has all the lamps
        sum_expnum = f"{min(arc['expnum'] for arc, _ in use_arcs):>08}_{max(arc['expnum'] for arc, _ in use_arcs):>08}"
        xsum_path = path.full("lvm_anc", drpver=drpver, kind="x", imagetype="arc", tileid=11111, mjd=mjd, camera=camera, expnum=sum_expnum)
        lsum_path = path.full("lvm_anc", drpver=drpver, kind="l", imagetype="arc", tileid=11111, mjd=mjd, camera=camera, expnum=sum_expnum)
        if skip_done and not remeasure_arcs and os.path.isfile(lsum_path):
            log.info(f"skipping arc lines measurements {lsum_path}, file already exists")
        else:
            # the sum is measured with all the lines of the table: the lines selected for the fit
            # are too few for the cross-correlation to find the right shift in the z cameras
            sum_use_lines = np.ones_like(use_lines) if len(use_lines) else use_lines
            rss_tasks.combine_rsss(in_rsss=[xarc_path for _, xarc_path in use_arcs], out_rss=xsum_path, method="sum")
            rss_tasks.measure_arc_lines(in_arc=xsum_path, out_arc=lsum_path,
                                        pixel=pixels, ref_lines=waves, use_line=sum_use_lines,
                                        flux_range=[800, np.inf], cent_range=[-1.5, 1.5], fwhm_range=[2.0, 4.5])
        sum_header = fits.getheader(lsum_path)
        cc_guess = (sum_header[f"{camera} WAVE CC STRETCH"], sum_header[f"{camera} WAVE CC SHIFT"])
        log.info(f"cross-correlation of the summed arcs in camera {camera}: stretch {cc_guess[0]:.6f}, shift {cc_guess[1]:.2f} pixels")

        # measure lines and fit individual wavelength/LSF solutions in each arc, searching only
        # small changes of the stretch and shift found in the sum (thermal shifts between arcs)
        larc_paths = []
        for arc, xarc_path in use_arcs:
            larc_paths.append(path.full("lvm_frame", drpver=drpver, tileid=arc["tileid"], mjd=arc["mjd"], expnum=arc["expnum"], kind=f"Arc-{camera}"))
            if skip_done and not remeasure_arcs and os.path.isfile(larc_paths[-1]):
                log.info(f"skipping arc lines measurements {larc_paths[-1]}, file already exists")
                continue
            rss_tasks.measure_arc_lines(in_arc=xarc_path, out_arc=larc_paths[-1],
                                        pixel=pixels, ref_lines=waves, use_line=use_lines,
                                        cc_guess=cc_guess, cc_max_stretch=ARC_60177_MAX_STRETCH, cc_max_shift=ARC_60177_MAX_SHIFT,
                                        flux_range=[800, np.inf], cent_range=[-1.5, 1.5], fwhm_range=[2.0, 4.5])

        # combine line measurements of all arcs into master wavelength/LSF solutions
        mwave_path = path.full("lvm_master", drpver=drpver, tileid=11111, mjd=mjd, camera=camera, kind="mwave")
        mlsf_path = path.full("lvm_master", drpver=drpver, tileid=11111, mjd=mjd, camera=camera, kind="mlsf")
        rss_tasks.fit_wavelength_solution(in_arcs=larc_paths, out_wave=mwave_path, out_lsf=mlsf_path, flux_range=[800, np.inf])

    for channel in "brz":
        mwave_paths = [path.full("lvm_master", drpver=drpver, tileid=11111, mjd=mjd, camera=f"{channel}{spec+1}", kind="mwave") for spec in range(3)]
        mlsf_paths = [path.full("lvm_master", drpver=drpver, tileid=11111, mjd=mjd, camera=f"{channel}{spec+1}", kind="mlsf") for spec in range(3)]

        # rectify individual arcs
        for arc in frames.drop_duplicates(subset=["expnum"]).to_dict("records"):
            xarc_paths_ = sorted(path.expand("lvm_anc", drpver=drpver, kind="x", imagetype="arc", **{**arc, "camera": f"{channel}[123]"}))
            xarc_path = path.full("lvm_anc", drpver=drpver, kind="x", imagetype="arc", **{**arc, "camera": channel})
            harc_path = path.full("lvm_anc", drpver=drpver, kind="h", imagetype="arc", **{**arc, "camera": channel})
            # rectified with the master solutions, so redone when the arc lines are measured again
            if skip_done and not remeasure_arcs and os.path.isfile(harc_path):
                log.info(f"skipping rectified arc {harc_path}, file already exists")
                continue

            # stack spectragraphs
            rss_tasks.stack_spectrographs(in_rsss=xarc_paths_, out_rss=xarc_path)
            # apply wavelength solution to arcs and rectify
            rss_tasks.create_pixel_table(in_rss=xarc_path, out_rss=harc_path, in_waves=mwave_paths, in_lsfs=mlsf_paths)
            rss_tasks.resample_wavelength(in_rss=harc_path, out_rss=harc_path, method="linear", wave_range=SPEC_CHANNELS[channel], wave_disp=0.5)


def tag_longterm_calibrations(mjd, version, flavors=None, dry_run=False):
    """Copies long-term calibrations from stagging path to sandbox

    Parameters
    ----------
    mjd : int
        MJD for the source calibrations to copy from
    version: str
        Creates a tagged calib directory 'calib_`version`' in addition to the currently used 'calib'
    flavors : str, optional
        Types of calibration (e.g., wave, bias), by default None (all calibrations)
    dry_run : bool, optional
        Logs useful information abaut the current setup without actually tagging, by default False
    """

    # TODO: clean all MJD directories from the calib

    # handle possible acceptable flavors
    if isinstance(flavors, (list, tuple, set, np.ndarray)):
        flavors = set(flavors)
    elif isinstance(flavors, str) and flavors in flavors:
        flavors = {flavors}
    elif flavors is None:
        flavors = CALIBRATION_PRODUCTS.difference({"pixmask", "pixflat", "trace_guess", "amp", "fiberflat_dome"})
    else:
        raise ValueError(f"kind must be one of {flavors}")

    # define paths in sandbox for current and tagged versions of the calibrations
    current_calib = os.path.join(os.environ["LVM_SANDBOX"], "calib", f"{mjd}")
    tagged_calib = os.path.join(os.environ["LVM_SANDBOX"], f"calib_{version}", f"{mjd}")
    if os.path.exists(tagged_calib):
        log.error(f"tagged calibrations for {version = } for epoch {mjd} already exist: {tagged_calib}, skipping tag creation")
        return

    # filter out non-needed calibrations
    flavors = set(flavors).difference({"pixmask", "pixflat", "trace_guess", "amp", "fiberflat_dome"})

    log.info(f"selected calibrations flavors: {flavors}")
    for flavor in flavors:
        src_paths = sorted(path.expand("lvm_master", drpver=drpver, tileid=11111, mjd=mjd, kind=f"m{flavor}", camera="*"))
        if not src_paths:
            log.error(f"no paths found for {flavor = }")
            continue

        for src_path in src_paths:
            camera = os.path.basename(src_path).split(".")[0].split("-")[-1]
            dst_path = path.full("lvm_calib", mjd=mjd, kind=flavor, camera=camera)

            dst_exists = os.path.isfile(dst_path)
            if dry_run:
                src_mtime = datetime.fromtimestamp(os.path.getmtime(src_path))
                dst_mtime = datetime.fromtimestamp(os.path.getmtime(dst_path)) if dst_exists else None
                log.info(f"source/destination for {flavor = }, {camera = }:")
                log.info(f"   {src_mtime.strftime('%a %d %b %Y, %I:%M:%S%p')} {src_path}")
                log.info(f"   {dst_mtime.strftime('%a %d %b %Y, %I:%M:%S%p') if dst_exists else None} {dst_path}")
                if dst_mtime is None:
                    log.info("   - source will create a new path on destination")
                elif src_mtime > dst_mtime:
                    log.info("   > source is newer than destination")
                elif src_mtime < dst_mtime:
                    log.warning("   < source is older than destination")
                continue
            try:
                os.makedirs(os.path.dirname(dst_path), exist_ok=True)
                copy2(src_path, dst_path)
                log.info(f"copied {src_path} into {dst_path}")
            except PermissionError as e:
                log.error(f"error while copying {src_path}: {e}")

    # create tagged directory
    log.info(f"creating a tagged calibration directory calib_{version}/{mjd}")

    log.info(f"source      : {current_calib}")
    log.info(f"destination : {tagged_calib}")
    if dry_run:
        return

    try:
        copytree(current_calib, tagged_calib)
    except FileNotFoundError:
        log.error(f"{current_calib} does not exist, skipping creation of tagged epoch {mjd}")
    except FileExistsError:
        log.warning(f"{tagged_calib} already exist, skipping creation of tagged epoch {mjd}")
        return
    except Exception as e:
        log.error(f"while creating tagged calibrations: {e}")


def messup_frame(mjd, expnum, spec="1", shifts=[1500, 2000, 3500], shift_size=-2, undo_messup=False):
    """ Mess up a frame by shifting the data by a given amount along given rows

    Parameters
    ----------
    mjd : int
        the MJD of the frame
    expnum : int
        the exposure number of the frame
    spec : str
        the spectrograph number
    shifts : list
        the rows to shift
    shift_size : int
        the amount to shift the data by
    undo_messup : bool
        whether to undo the mess up of the frame

    Returns
    -------
    list
        the messed up frames
    """
    specid = f"sp{spec}"
    frames = md.get_frames_metadata(mjd)
    frames.query("expnum == @expnum and spec == @specid", inplace=True)
    log.info(f"messing up frames for spectrograph = {specid}")

    rframe_paths = sorted(path.expand("lvm_raw", hemi="s", camspec=f"?{spec}", mjd=mjd, expnum=expnum))
    rframe_ori_paths = [rframe_path.replace(".fits.gz", "_good.fits.gz") for rframe_path in rframe_paths]
    original_exists = all([os.path.exists(rframe_ori_path) for rframe_ori_path in rframe_ori_paths])
    if undo_messup and original_exists:
        log.info(f"undoing mess up of frames {','.join(rframe_paths)}")
        [copy2(rframe_ori_path, rframe_path) for rframe_ori_path, rframe_path in zip(rframe_ori_paths, rframe_paths)]
        [os.remove(rframe_ori_path) for rframe_ori_path in rframe_ori_paths]
        return
    elif undo_messup:
        log.info(f"cannot undo mess up of frames {','.join(rframe_paths)} because original frames do not exist")
        return

    log.info(f"messing up frames {','.join(rframe_paths)} with {shifts = } and {shift_size = } pixels")
    if not original_exists:
        [copy2(rframe_path, rframe_ori_path) for rframe_path, rframe_ori_path in zip(rframe_paths, rframe_ori_paths)]

    messed_up_frames = []
    for rframe_path, rframe_ori_path in zip(rframe_paths, rframe_ori_paths):
        rframe = loadImage(rframe_ori_path)

        messup_frame = copy(rframe)
        for shift in shifts:
            messup_frame._data[shift:] = np.roll(messup_frame._data[shift:], shift_size, axis=1)

        log.info(f"saving messed up frame to {rframe_path}")
        messup_frame.writeFitsData(rframe_path)

        messed_up_frames.append(messup_frame)

    return messed_up_frames


def fix_raw_pixel_shifts(mjd, expnums=None, ref_expnums=None, specs="123", imagetyps=None,
                         max_shift=10, flat_spikes=11, threshold_spikes=np.inf, shift_rows=None,
                         interactive=False, display_plots=False):
    """Attempts to fix pixel shifts in a list of raw frames

    Given an MJD and (optionally) exposure numbers, fix the pixel shifts in a
    list of 2D frames. This routine will store the fixed frames in the
    corresponding calibration directory in the `use_longterm_cals` or by default `mjd`.

    Parameters:
    ----------
    mjd : float
        MJD to reduce
    expnums : list
        List of exposure numbers to look for pixel shifts
    ref_expnums : list
        List of reference exposure numbers to use as reference for good frames, by default None
    use_longterm_cals : bool
        Whether to use long-term calibration frames or not, defaults to True
    specs : str
        Spectrograph channels
    imagetyps : list
        List of image types to analyse, by default None (any image type)
    max_shift : int
        Maximum shift in pixels, by default 10
    flat_spikes : int
        Number of flat spikes, by default 11
    threshold_spikes : float
        Threshold for spikes, by default np.inf
    shift_rows : dict
        Rows to shift, by default None
    interactive : bool
        Interactive mode when report and measured shifts are different, by default False
    display_plots : bool
        Display plots, by default False
    """

    if shift_rows is None:
        shift_rows = {}
    elif not isinstance(shift_rows, dict):
        raise ValueError("shift_rows must be a dictionary with keys (spec, expnum) and values a list of rows to shift")
    # load QC shifts reports
    shifts_qc = pixshifts.load_qc_shifts(mjd)
    # load final reported shifts if exist
    shifts = pixshifts.load_shifts(mjd=mjd)

    # get target frames & reference frames metadata
    frames = md.get_frames_metadata(mjd).sort_values(by=["spec", "expnum"])
    ref_frames = pixshifts._clean_reference(frames.copy(), shifts_qc)
    if imagetyps is not None:
        frames.query("imagetyp in @imagetyps", inplace=True)
        ref_frames.query("imagetyp in @imagetyps", inplace=True)
    if expnums is not None:
        frames.query("expnum in @expnums", inplace=True)
    if ref_expnums is not None:
        ref_frames.query("expnum in @ref_expnums", inplace=True)
    if specs is not None:
        specs = [f"sp{s}" for s in specs]
        frames.query("spec in @specs", inplace=True)
        ref_frames.query("spec in @specs", inplace=True)

    ref_imagetyps = set(ref_frames.imagetyp)
    imagetyps = set(frames.imagetyp)
    if not imagetyps.issubset(ref_imagetyps):
        warnings.warn(f"the following image types are not present in the reference frames: {imagetyps - ref_imagetyps}")

    for _, frame in frames.iterrows():
        # find suitable reference frame for current frame
        ref_expnum = pixshifts._get_reference_expnum(frame, ref_frames)
        if ref_expnum is None:
            warnings.warn(f"missing reference frame for {frame.expnum = } of {frame.imagetyp = }")
            continue
        elif ref_expnum == frame.expnum:
            warnings.warn(f"chosen reference exposure is the same as the target exposure: {frame.expnum} = {ref_expnum}")
            continue

        xframe_path = path.full("lvm_raw", hemi="s", camspec=frame.camera, mjd=frame.mjd, expnum=frame.expnum)
        rframe_path = path.full("lvm_raw", hemi="s", camspec=frame.camera, mjd=mjd, expnum=ref_expnum)

        if not os.path.isfile(rframe_path):
            log.warning(f"skipping {rframe_path = }, file not found")
            continue

        shift_profile, source, _, _ = pixshifts.detect_shifts(in_image=xframe_path,
                                                              ref_image=rframe_path, report=shifts_qc.get((frame.spec[-1], frame.expnum)),
                                                              flat_spikes=flat_spikes, threshold_spikes=threshold_spikes,
                                                              max_shift=max_shift, shift_rows=shift_rows.get((frame.spec[-1], frame.expnum)),
                                                              interactive=interactive, display_plots=display_plots)

        if (shift_profile != 0).any():
            rows = pixshifts.compress_shifts(shift_profile, as_dict=True)
            shifts = pixshifts.set_shifted(shifts=shifts, expnum=frame.expnum, camera=frame.camera, imagetype=frame.imagetyp, rows=rows, source=source)

            # update reference table by removing affected frame
            ref_frames = ref_frames.loc[(ref_frames.expnum != frame.expnum) & (ref_frames.camera != frame.camera)]

            # flag affected exposure with QAQUAL='BAD'
            hdrfix.write_hdrfix_file(mjd=mjd, fileroot=f"sdR-*-*-{frame.expnum:>08d}", keyword="QAQUAL", value="BAD")


def validate_calibration_epochs(mjd=None, calibrations=CALIBRATION_TYPES, epochs_path=CALIBRATION_EPOCHS_PATH, ring="primary"):
    def _report_standards(sequence, nstandards, label=None):
        label = f" for {label}" if label is not None else ""
        stds = sorted(sequence.calibfib.unique().tolist(), key=lambda s: int(s.split("-")[-1]))
        nstds = len(stds)
        if nstds != nstandards:
            log.error(f"{nstds} exposed standards{label}: {', '.join(stds)}")
        elif nstds == nstandards:
            log.info(f"{nstds} exposed standards{label}: {', '.join(stds)}")


    epochs = load_epochs_file(epochs_kind="calibration", epochs_path=epochs_path, verbose=False)
    if mjd is not None and mjd not in epochs:
        log.error(f"no calibrations epoch found for {mjd} in file {epochs_path}")
        return

    if not isinstance(calibrations, (tuple, list, set)):
        calibrations = [calibrations]

    epoch_mjds = [mjd] if mjd is not None else list(epochs.keys())

    nstandards = 12 if ring in {"primary", "secondary"} else 24

    for mjd in epoch_mjds:
        log.info(f"validating {calibrations = } for epoch = {mjd}")
        epoch = get_epoch(mjd=mjd, epochs=epochs, epochs_kind="calibration", error_on_missing_mjd=True)
        for calibration in calibrations:
            source_mjds = epoch.get(calibration, [])
            log.info(f"MJDs for {calibration = }: {', '.join(map(str, source_mjds))}")

            frames = md.get_calibrations_metadata(mjds=source_mjds, calibration=calibration)
            if calibration == "trace":
                sequence_ldls, _ = choose_sequence(frames.loc[frames.ldls], calibration=calibration, ref_mjd=mjd, ring=ring)
                sequence_qrtz, _ = choose_sequence(frames.loc[frames.quartz], calibration=calibration, ref_mjd=mjd, ring=ring)
                sequence = pd.concat((sequence_ldls, sequence_qrtz), ignore_index=True)
            else:
                sequence, _ = choose_sequence(frames, calibration=calibration, ref_mjd=mjd, ring=ring)
            _log_dry_run(sequence)

            log.info(f"unique MJDs = {', '.join(sequence.mjd.unique().astype(str))}")
            if calibration == "trace":
                _report_standards(sequence_ldls, nstandards, label="ldls")
                _report_standards(sequence_qrtz, nstandards, label="quartz")
            elif calibration in {"wave", "dome", "twilight"}:
                _report_standards(sequence, nstandards)


def check_epochs_completeness(mjd=None, version=drpver, calibrations=CALIBRATION_TYPES, epochs_path=CALIBRATION_EPOCHS_PATH):
    epochs = load_epochs_file(epochs_kind="calibration", epochs_path=epochs_path, verbose=False)
    if mjd is not None and mjd not in epochs:
        log.error(f"no calibrations epoch found for {mjd} in file {epochs_path}")
        return

    expected = pd.Series(index=CALIBRATION_PRODUCTS, data=9)
    expected[["fiberflat_dome", "fiberflat_twilight"]] = 3

    if not isinstance(calibrations, (tuple, list, set)):
        calibrations = [calibrations]

    epoch_mjds = [mjd] if mjd is not None else list(epochs.keys())

    for mjd in epoch_mjds:
        calibs = get_calib_paths(mjd=mjd, version=version, from_sandbox=False)

        df = pd.DataFrame.from_dict(calibs).sort_index(axis=1)
        df = df.map(lambda s: "DONE" if os.path.exists(s) else "MISSING", na_action="ignore")
        df = df.fillna("--")
        totality = ((df=="DONE").sum(axis="index") / expected * 100).round(1).astype("str")
        df.loc["% total"] = totality.values

        records = df.to_string().split("\n")
        log.info(f"completeness for epoch {mjd}:")
        for record in records:
            log.info(f"   {record}")


def create_bias(mjd, epochs=None, skip_done=True, dry_run=False):
    """Reduce a sequence of bias frames to produce master frames for each camera

    Given a set of MJDs and (optionally) exposure numbers, reduce the
    bias frames.

    Parameters:
    ----------
    mjd : int
        MJD to reduce
    skip_done : bool
        Skip pipeline steps that have already been done
    dry_run : bool, optional
        Logs useful information abaut the current setup without actually reducing, by default False
    """
    epoch = get_epoch(mjd=mjd, epochs=epochs or {}, epochs_kind="calibration", error_on_missing_mjd=False)
    mjds = epoch["bias"]

    frames = md.get_calibrations_metadata(mjds=mjds, calibration="bias")
    if frames.empty:
        log.error("no bias frames found, skipping production of bias frames")
        return

    # define master paths for target frames
    calibs = get_calib_paths(mjd=mjd, version=drpver, flavors=CALIBRATION_NEEDS["bias"], from_sandbox=False)

    if dry_run:
        _log_dry_run(frames, calibs=calibs, settings=None, caller=create_bias.__name__)
        return frames

    # preprocess and detrend frames
    progress.note(f"preprocessing {frames.expnum.nunique()} exposures")
    reduce_2d(mjds=mjds, calibrations=calibs, expnums=frames.expnum.unique(), assume_imagetyp="bias", reject_cr=False, add_astro=False, sub_straylight=False, skip_done=skip_done)

    # reduce each image type
    frames_analog = frames.groupby(["camera"])

    for icam, camera in enumerate(frames_analog.groups, start=1):
        analogs = frames_analog.get_group((camera,))
        progress.note(f"combining camera {camera} ({icam}/{len(frames_analog.groups)})")

        # combine into master frame
        kwargs = get_config_options('reduction_steps.create_master_frame', "bias")
        log.info(f'custom configuration parameters for create_master_frame: {repr(kwargs)}')
        mframe_path = path.full("lvm_master", drpver=drpver, tileid=11111, mjd=mjd, kind="mbias", camera=camera)

        os.makedirs(os.path.dirname(mframe_path), exist_ok=True)
        pframe_paths = [path.full("lvm_anc", drpver=drpver, kind="p", imagetype="bias", **frame) for frame in analogs.to_dict("records")]
        image_tasks.create_master_frame(in_images=pframe_paths, out_image=mframe_path, batch_size=200, master_mjd=mjd, **kwargs)
    return frames


def _fit_fiber_model(frames, camera, mjd, kind="longterm", cent_guess_ncolumns=140, trace_full_ncolumns=40, skip_done=True):
    """Fit the fiber model (counts, centroids and sigmas) of a camera from a sequence of dome flats

    Each exposure in `frames` fits the fiber blocks of its exposed standard
    fiber (see :func:`get_sequence_iterator`), and the first exposure the
    remaining blocks. The fitted parameters, model and model/exposure ratio
    are written as master calibrations of `mjd`, with the 'm' (long-term) or
    'n' (nightly) prefix.

    Parameters
    ----------
    frames : pd.DataFrame
        Metadata of the detrended dome flat frames of `camera`
    camera : str
        Camera name (e.g. "b1")
    mjd : int
        MJD of the master calibrations
    kind : str, optional
        Kind of master calibrations, 'longterm' or 'nightly', by default 'longterm'
    cent_guess_ncolumns : int, optional
        Number of columns to guess the fiber parameters, by default 140
    trace_full_ncolumns : int, optional
        Number of columns to fit the fiber parameters, by default 40
    skip_done : bool, optional
        Skip pipeline steps that have already been done, by default True
    """
    prefix = "m" if kind == "longterm" else "n"

    # select fibers in current spectrograph
    fibermap = SLITMAP[SLITMAP["spectrographid"] == int(camera[1])]
    # initialize fiber traces
    columns = np.linspace(5, 4080, trace_full_ncolumns, dtype="int")
    fibers_params = {
        "counts": TraceMask.create_empty(data_dim=(LVM_NFIBERS, LVM_NCOLS), slitmap=SLITMAP, samples_columns=columns),
        "centroids": TraceMask.create_empty(data_dim=(LVM_NFIBERS, LVM_NCOLS), slitmap=SLITMAP, samples_columns=columns),
        "sigmas": TraceMask.create_empty(data_dim=(LVM_NFIBERS, LVM_NCOLS), slitmap=SLITMAP, samples_columns=columns)
    }

    model_sum, traced_headers = ImageSum(), []
    exposed_stds, unexposed_stds = get_sequence_iterator(frames, camera)
    for expnum, (std_fiberid, block_idxs) in exposed_stds.items():
        frame = frames.query("expnum == @expnum").squeeze()

        # first fibers fitting (guess using pure Gaussian profiles) using first exposure in sequence
        dflat_path = path.full("lvm_anc", drpver=drpver, tileid=11111, mjd=frame.mjd, kind="d", imagetype="flat", camera=camera, expnum=expnum)
        counts_guess_path = path.full("lvm_anc", drpver=drpver, tileid=11111, mjd=frame.mjd, kind="d", imagetype="counts_guess", camera=camera, expnum=expnum)
        centroids_guess_path = path.full("lvm_anc", drpver=drpver, tileid=11111, mjd=frame.mjd, kind="d", imagetype="centroids_guess", camera=camera, expnum=expnum)
        sigmas_guess_path = path.full("lvm_anc", drpver=drpver, tileid=11111, mjd=frame.mjd, kind="d", imagetype="sigmas_guess", camera=camera, expnum=expnum)
        guess_paths = {
            "counts": counts_guess_path,
            "centroids": centroids_guess_path,
            "sigmas": sigmas_guess_path
        }
        guess_paths_exist = [os.path.isfile(guess_path) for guess_path in guess_paths.values()]
        if skip_done and all(guess_paths_exist):
            for guess_path in guess_paths.values():
                log.info(f"skipping {guess_path}, file already exist")
        else:
            log.info(f"going to trace all fibers in {camera}")
            image_tasks.guess_fibers_params(in_image=dflat_path, out_fiber_guess=guess_paths,
                                            coadd=20, counts_range=[0.0, np.inf], centroids_range=[-2.0, +2.0], fwhms_range=[2.0, 3.5],
                                            ncolumns=cent_guess_ncolumns)
        # define paths
        lflat_path = path.full("lvm_anc", drpver=drpver, tileid=11111, mjd=frame.mjd, kind="l", imagetype="flat", camera=camera, expnum=expnum)
        dstray_path = path.full("lvm_anc", drpver=drpver, tileid=11111, mjd=frame.mjd, kind="d", imagetype="stray", camera=camera, expnum=expnum)

        # subtract stray light only if imagetyp is flat
        if skip_done and os.path.isfile(lflat_path):
            log.info(f"skipping {lflat_path}, file already exist")
        else:
            image_tasks.subtract_straylight(in_image=dflat_path, out_image=lflat_path, out_stray=dstray_path,
                                            in_cent_trace=guess_paths["centroids"])

        log.info(f"going to trace std fiber {std_fiberid} in {camera} within {block_idxs = }")
        fitted_params, img, model, _ = image_tasks.fit_fibers_params(in_image=lflat_path, in_fiber_guess=guess_paths, coadd=20,
                                                                        ncolumns=trace_full_ncolumns, iblocks=block_idxs,
                                                                        measuring_conf=FIBER_MEASURING_CONFIG, smoothing_conf=FIBER_SMOOTHING_CONFIG)

        # update master traces
        log.info(f"{camera = }, {expnum = }, {std_fiberid = }")
        for name in fitted_params:
            fibers_params[name].setHeader(img._header)

            fibers_param = fibers_params[name]
            fitted_param = fitted_params[name]
            for iblock in block_idxs:
                fibers_param.set_block(iblock=iblock, from_instance=fitted_param.get_block(iblock))

        # add the blocks model to the running sum
        model_sum.add(model)
        traced_headers.append(img._header.copy())
        del model

    for name, fibers_param in fibers_params.items():
        fibers_param.setHeader(img._header)
        # masking bad fibers
        bad_fibers = fibermap["fibstatus"] == 1
        fibers_param._mask[bad_fibers] = True
        # masking untraced standard fibers (two cases: 1. not set for tracing and 2. flagged during tracing)
        untraced_fibers = np.isin(fibermap["orig_ifulabel"].value, unexposed_stds)
        fibers_param._mask[untraced_fibers] = True
        # interpolate master traces in missing fibers
        fibers_param.interpolate_data(axis="Y", reset_mask=True)
        # list the traced exposures in the FRAMES extension
        fibers_param.setIndividualFrames(traced_headers)

        fibers_param.writeFitsData(path.full("lvm_master", drpver=drpver, tileid=11111, mjd=mjd, camera=camera, kind=f"{prefix}{name}"))

    # store final model and ratio
    model = model_sum.result()
    model.writeFitsData(path.full("lvm_master", drpver=drpver, tileid=11111, mjd=mjd, camera=camera, kind=f"{prefix}model"))
    (model / img).writeFitsData(path.full("lvm_master", drpver=drpver, tileid=11111, mjd=mjd, camera=camera, kind=f"{prefix}ratio"))


def create_nightly_traces(mjd, cameras=CAMERAS,
                          cent_guess_ncolumns=140, trace_full_ncolumns=40,
                          skip_done=True, dry_run=False):
    """Create the nightly fiber model from the nightly dome flats

    Fits the fiber model (counts, centroids and sigmas) of each camera as
    :func:`create_traces` does for the long-term sequence, using the nightly
    dome flats of the camera lamp (LDLS for b and r, quartz for z; see
    :func:`choose_dome_sequence`). The fiber blocks of each standard fiber
    exposed in the nightly flats are fitted from its exposure and the rest
    from the first exposure. The products are written as ncounts, ncentroids,
    nsigmas, nmodel and nratio in the calibration directory of `mjd`.

    Parameters
    ----------
    mjd : int
        MJD to reduce.
    cameras : list or tuple, optional
        Cameras to create the fiber model for, by default all
    cent_guess_ncolumns : int, optional
        Number of columns to guess the fiber parameters, by default 140.
    trace_full_ncolumns : int, optional
        Number of columns to fit the fiber parameters, by default 40.
    skip_done : bool, optional
        Skip pipeline steps that have already been done, by default True.
    dry_run : bool, optional
        If True, only logs the steps that would be performed, by default False.
    """
    frames = md.get_calibrations_metadata(mjds=mjd, calibration="trace")
    if not frames.empty:
        frames = choose_dome_sequence(frames, channels="".join(sorted({camera[0] for camera in cameras})), kind="nightly")
        frames = frames.loc[frames.camera.isin(cameras)]
    if frames.empty:
        log.error("no dome flat frames found, skipping production of fiber traces")
        return

    # define master paths for target frames
    calibs = get_calib_paths(mjd=mjd, version=drpver, flavors=CALIBRATION_NEEDS["trace"], from_sandbox=False)

    if dry_run:
        _log_dry_run(frames, calibs=calibs, settings=None, caller=create_nightly_traces.__name__)
        return

    # run 2D reduction on flats: preprocessing, detrending
    reduce_2d(mjd, calibrations=calibs, expnums=sorted(frames.expnum.unique()), cameras=sorted(frames.camera.unique()),
              reject_cr=False, add_astro=False, sub_straylight=False, skip_done=skip_done)

    for camera, camera_frames in frames.groupby("camera"):
        _fit_fiber_model(camera_frames.sort_values("expnum"), camera=camera, mjd=mjd, kind="nightly",
                         cent_guess_ncolumns=cent_guess_ncolumns, trace_full_ncolumns=trace_full_ncolumns,
                         skip_done=skip_done)


def create_traces(mjd, epochs=None, cameras=CAMERAS, ring="primary",
                  cent_guess_ncolumns=140,
                  trace_full_ncolumns=40,
                  skip_done=True, dry_run=False):
    """Create traces from master dome flats

    Given a set of MJDs and (optionally) exposure numbers, create traces from
    the master dome flats. This routine will store the master traces in the
    corresponding calibration directory in the `masters_mjd` or by default in
    the smallest MJD in `mjds`.

    If the corresponding master dome flats do not exist, they will be created
    first. Otherwise they will be read from disk.

    Parameters:
    ----------
    mjd : int
        MJD to reduce
    cameras : list or tuple, optional
        List of cameras (e.g., b2, z3) to create traces for
    fit_poly : bool, optional
        Fit polynomials to traces, by default True
    poly_deg_amp : int, optional
        Degree of the polynomial to fit to the amplitude, by default 5
    poly_deg_cent : int, optional
        Degree of the polynomial to fit to the centroids, by default 4
    poly_deg_width : int, optional
        Degree of the polynomial to fit to the widths, by default 5
    skip_done : bool, optional
        Skip pipeline steps that have already been done, by default True
    """

    epoch = get_epoch(mjd=mjd, epochs=epochs or {}, epochs_kind="calibration", error_on_missing_mjd=False)
    mjds = epoch["trace"]

    frames = md.get_calibrations_metadata(mjds=mjds, calibration="trace")
    camera_frames = {}
    for camera in cameras:
        lamp = MASTER_CON_LAMPS[camera[0]]
        frames_lamp = frames.loc[frames[lamp]]
        frames_lamp, _ = choose_sequence(frames=frames_lamp, calibration="trace", kind="longterm", ring=ring)
        camera_frames[camera] = get_standards_sequence(frames_lamp, camera=camera, ring=ring)

    frames = pd.concat([sequence for sequence in camera_frames.values()])
    expnums = sorted(frames.expnum.unique())

    if frames.empty:
        log.error("no dome flat frames found, skipping production of fiber traces")
        return

    # define master paths for target frames
    calibs = get_calib_paths(mjd=mjd, version=drpver, flavors=CALIBRATION_NEEDS["trace"], from_sandbox=False)

    if dry_run:
        _log_dry_run(frames, calibs=calibs, settings=None, caller=create_traces.__name__)
        return frames

    # run 2D reduction on flats: preprocessing, detrending
    progress.note(f"detrending {len(expnums)} exposures")
    reduce_2d(mjds, calibrations=calibs, expnums=expnums, cameras=cameras, reject_cr=False,
              add_astro=False, sub_straylight=False, skip_done=skip_done)

    # fit the fiber model of each camera with the exposures that have its standard fibers exposed
    for icam, camera in enumerate(cameras, start=1):
        progress.note(f"fitting the fibers of camera {camera} ({icam}/{len(cameras)})")
        _fit_fiber_model(camera_frames[camera], camera=camera, mjd=mjd, kind="longterm",
                         cent_guess_ncolumns=cent_guess_ncolumns, trace_full_ncolumns=trace_full_ncolumns,
                         skip_done=skip_done)
    return frames


def _fit_exposure_fiberflats(frames: pd.DataFrame, channel: str, mjd: int, calibs: dict, product: str,
                             ref_kind: Union[int, Callable[[np.ndarray, int], np.ndarray]] = bn.nanmedian,
                             groupby: str = "spec", guess_coeffs: List[int] = [1,0,0,0], fixed_coeffs: List[int] = [3],
                             cnorm: float = SKYLINES_FIBERFLAT["b"], dwave: float = 20.0, smoothing: float = 0.07,
                             interpolate_invalid: bool = True, skip_done: bool = False,
                             display_plots: bool = False) -> tuple[List[str], List[str], List[str]]:
    """Fit the fiber flat of each exposure of a twilight or dome flat sequence in one channel

    For each exposure, extracts the spectrographs of `channel` from the
    straylight-subtracted frames, stacks them, calibrates them in wavelength and
    LSF, rectifies them and fits the fiber flat with :func:`fit_fiberflat`. The
    per-exposure flat (``lvm-fflat-{channel}-{expnum}``) keeps the IFU gradient
    and spectrograph factors that were removed from the exposure in its
    FIBERFLAT GCOEFF and FACTOR keywords.

    Parameters
    ----------
    frames : pd.DataFrame
        Metadata of the camera frames of the sequence
    channel : str
        Spectrograph channel to process
    mjd : int
        MJD of the calibration epoch, used to name the lvmFlat products
    calibs : dict
        Calibration paths per camera, with at least centroids, sigmas, model, wave and lsf
    product : str
        Kind of the lvmFlat products, either 'TFlat' or 'DFlat'
    ref_kind : int or callable, optional
        Reference fiber selection method or index, by default nanmedian
    groupby : str, optional
        Fiber grouping of the factors, by default 'spec'
    guess_coeffs : list[int], optional
        Initial guess of the IFU gradient coefficients, by default [1,0,0,0]
    fixed_coeffs : list[int], optional
        Indices of the gradient coefficients to fix, by default [3]
    cnorm : float, optional
        Central wavelength of the window where the gradient and factors are measured
    dwave : float, optional
        Width of that window, by default 20 Angstrom
    smoothing : float, optional
        Smoothing of the fiber flat, by default 0.07
    interpolate_invalid : bool, optional
        Interpolate over invalid pixels, by default True
    skip_done : bool, optional
        Skip files that already exist, by default False
    display_plots : bool, optional
        Display diagnostic plots, by default False

    Returns
    -------
    xflat_paths : list[str]
        Paths of the stacked extracted exposures
    fflat_paths : list[str]
        Paths of the per-exposure fiber flats
    lvmflat_paths : list[str]
        Paths of the lvmFlat products to create when combining
    """
    frames = frames.loc[frames.camera.str.startswith(channel)]
    waves, lsfs = group_calib_paths(calibs["wave"])[channel], group_calib_paths(calibs["lsf"])[channel]

    # extract 1D spectra for each frame
    for flat in frames.to_dict("records"):
        camera = flat["camera"]
        lflat_path = path.full("lvm_anc", drpver=drpver, kind="l", imagetype=flat["imagetyp"], **flat)
        xflat_path = path.full("lvm_anc", drpver=drpver, kind="x", imagetype=flat["imagetyp"], **flat)

        if skip_done and os.path.isfile(xflat_path):
            log.info(f"skipping {xflat_path}, file already exist")
        else:
            image_tasks.extract_spectra(in_image=lflat_path, out_rss=xflat_path,
                                        in_trace=calibs["centroids"][camera],
                                        in_sigma=calibs["sigmas"][camera],
                                        in_model=calibs["model"][camera])

    xflat_paths, fflat_paths, lvmflat_paths = [], [], []
    for expnum, exposure in frames.groupby("expnum"):
        flat = exposure.iloc[0]

        xflat_cams = sorted(path.expand("lvm_anc", drpver=drpver, kind="x", imagetype=flat.imagetyp, tileid=11111, mjd=flat.mjd, camera=f"{channel}?", expnum=expnum))
        fflat_flatfielded_path = path.full("lvm_anc", drpver=drpver, kind="flatfielded_",
                               imagetype=flat.imagetyp, tileid=11111, mjd=flat.mjd,
                               camera=channel, expnum=expnum)
        fflat_path = path.full("lvm_anc", drpver=drpver, kind="f", imagetype="flat", tileid=11111, mjd=flat.mjd, camera=channel, expnum=expnum)
        xflat_path = path.full("lvm_anc", drpver=drpver, kind="x", imagetype=flat.imagetyp, tileid=11111, mjd=flat.mjd, camera=channel, expnum=expnum)
        wflat_path = path.full("lvm_anc", drpver=drpver, kind="w", imagetype=flat.imagetyp, tileid=11111, mjd=flat.mjd, camera=channel, expnum=expnum)
        hflat_path = path.full("lvm_anc", drpver=drpver, kind="h", imagetype=flat.imagetyp, tileid=11111, mjd=flat.mjd, camera=channel, expnum=expnum)
        xflat_paths.append(xflat_path)
        fflat_paths.append(fflat_path)
        lvmflat_paths.append(path.full("lvm_frame", mjd=mjd, tileid=11111, drpver=drpver, expnum=expnum, kind=f'{product}-{channel}'))

        if skip_done and os.path.isfile(hflat_path):
            log.info(f"skipping {hflat_path}, file already exist")
        else:
            # spectrograph stack xflats
            rss_tasks.stack_spectrographs(in_rsss=xflat_cams, out_rss=xflat_path)

            # calibrate in wavelength
            rss_tasks.create_pixel_table(in_rss=xflat_path, out_rss=wflat_path, in_waves=waves, in_lsfs=lsfs)

            # match LSF in all fibers
            rss_tasks.match_resolution(in_rss=wflat_path, out_rss=wflat_path, target_fwhm=4.5)

            # rectify in wavelength
            rss_tasks.resample_wavelength(in_rss=wflat_path, out_rss=hflat_path, wave_disp=0.5, wave_range=SPEC_CHANNELS[channel])

        # fit fiber throughput
        fit_fiberflat(in_rss=hflat_path, out_flat=fflat_path, out_rss=fflat_flatfielded_path,
                      ref_kind=ref_kind, groupby=groupby, guess_coeffs=guess_coeffs, fixed_coeffs=fixed_coeffs,
                      norm_cwave=cnorm, norm_dwave=dwave, smoothing=smoothing, interpolate_invalid=interpolate_invalid,
                      display_plots=display_plots)

    return xflat_paths, fflat_paths, lvmflat_paths


def _combine_fiberflat_sequence(channel: str, calibs: dict, xflat_paths: List[str], fflat_paths: List[str],
                                lvmflat_paths: List[str], mflat_path: str, frames: pd.DataFrame = None) -> None:
    """Combine the per-exposure fiber flats of a channel into a master fiber flat and write the lvmFlat products

    With `frames` (the metadata of the camera frames of the sequence), the frames of the
    channel are listed in the FRAMES extension of the master flat.
    """
    calibs_grp = {flavor: group_calib_paths(calibs[flavor]) for flavor in ("centroids", "sigmas", "wave", "lsf")}
    combine_twilight_sequence(
        in_twilights=xflat_paths,
        in_fflats=fflat_paths, out_mflat=mflat_path, out_lvmflats=lvmflat_paths,
        in_cents=calibs_grp["centroids"][channel], in_widths=calibs_grp["sigmas"][channel],
        in_waves=calibs_grp["wave"][channel], in_lsfs=calibs_grp["lsf"][channel])
    if frames is not None:
        write_frames_extension(mflat_path, metadata_frames_table(frames.loc[frames.camera.str.startswith(channel)]))


def choose_dome_sequence(frames: pd.DataFrame, channels: str = "brz", kind: str = "longterm", ring: str = "primary") -> pd.DataFrame:
    """Choose the dome flat exposures of each channel

    Each channel is flat-fielded with the exposures of its lamp (see
    ``MASTER_CON_LAMPS``): LDLS for b and r, quartz for z. A long-term
    sequence has one exposure per standard fiber of the `ring`, as for the
    fiber traces; a nightly one the first two exposures of each lamp.

    Parameters
    ----------
    frames : pd.DataFrame
        Metadata of the dome flat camera frames
    channels : str, optional
        Channels to choose exposures for, by default 'brz'
    kind : str or None, optional
        Sequence length, 'longterm' or 'nightly'. None keeps all the exposures of each lamp. By default 'longterm'
    ring : str, optional
        Standard fibers ring of a long-term sequence, by default 'primary'

    Returns
    -------
    pd.DataFrame
        Metadata of the camera frames of the chosen exposures, only for the cameras of the matching channel
    """
    sequences = []
    for channel in channels:
        lamp = MASTER_CON_LAMPS[channel]
        frames_lamp = frames.loc[frames[lamp] & frames.camera.str.startswith(channel)]
        if frames_lamp.empty:
            log.warning(f"no {lamp} dome flats found for {channel = }")
            continue
        if kind == "nightly":
            first = np.sort(frames_lamp.expnum.unique())[:2]
            frames_lamp = frames_lamp.loc[frames_lamp.expnum.isin(first)]
        elif kind is not None:
            frames_lamp, _ = choose_sequence(frames_lamp, calibration="dome", kind=kind, ring=ring)
        sequences.append(frames_lamp)
    if not sequences:
        return frames.iloc[:0]
    return pd.concat(sequences, ignore_index=True)


def create_dome_fiberflats(mjd: int, epochs: dict[int, dict] = None, cals_mjd: int = None, channels: str = "brz",
                           kind: str = "longterm", ring: str = "primary",
                           ref_kind: Union[int, Callable[[np.ndarray, int], np.ndarray]] = bn.nanmedian,
                           groupby: str = "spec", guess_coeffs: List[int] = [1,0,0,0], fixed_coeffs: List[int] = [3],
                           cnorms: Dict[str, float] = SKYLINES_FIBERFLAT, dwave: float = 20.0,
                           smoothing: float = 0.07,
                           interpolate_invalid: bool = True,
                           skip_sequence_selection: bool = False,
                           skip_combination: bool = False,
                           skip_done: bool = False,
                           display_plots: bool = False,
                           dry_run: bool = False) -> None:
    """Reduce a sequence of dome flat exposures and produce master dome fiberflats for each channel.

    Follows the twilight fiber flat procedure (see
    :func:`create_twilight_fiberflats`) on the dome flats of each channel lamp
    (LDLS for b and r, quartz for z; see :func:`choose_dome_sequence`): for
    each exposure, the IFU gradient and the spectrograph factors are measured
    at `cnorms` and removed before fitting its fiber flat, and kept in the
    FIBERFLAT GCOEFF and FACTOR keywords of the per-exposure flat
    (``lvm-fflat-{channel}-{expnum}``, see ``drp calibrations qa-domes``).
    The per-exposure flats are then combined into the master dome fiberflat
    and an lvmDFlat product is written for each exposure.

    Parameters
    ----------
    mjd : int
        MJD of the calibration epoch to reduce.
    epochs : dict, optional
        Calibration epochs; the dome flats are taken from the 'dome' MJDs of the `mjd` epoch. By default `mjd` only.
    cals_mjd : int, optional
        MJD of the calibrations to use, by default `mjd`.
    channels : str, optional
        Channels to process, by default 'brz'.
    kind : str, optional
        Kind of sequence and master fiberflat, 'longterm' (mfiberflat_dome) or 'nightly' (nfiberflat_dome), by default 'longterm'.
    ring : str, optional
        Standard fibers ring of a long-term sequence, by default 'primary'.
    ref_kind : int or callable, optional
        Reference fiber selection method or index. Defaults to nanmedian.
    groupby : str, optional
        Grouping of the spectrograph factors. Defaults to "spec".
    guess_coeffs : list[int], optional
        Initial guess for the IFU gradient coefficients. Defaults to [1,0,0,0].
    fixed_coeffs : list[int], optional
        Indices of the gradient coefficients to fix. Defaults to [3].
    cnorms : dict, optional
        Central wavelength per channel of the window where the gradient and factors are measured. Defaults to
        SKYLINES_FIBERFLAT, as for the twilights, so that both kinds of flats are measured at the same wavelengths.
    dwave : float, optional
        Width of that window. Defaults to 20.0.
    smoothing : float, optional
        Smoothing parameter for fiberflat fitting. Defaults to 0.07.
    interpolate_invalid : bool, optional
        Interpolate over invalid/masked fibers. Defaults to True.
    skip_sequence_selection : bool, optional
        Use all the dome flats of each lamp instead of choosing a sequence. Defaults to False.
    skip_combination : bool, optional
        Only make the per-exposure flats, without combining them. Defaults to False.
    skip_done : bool, optional
        Skip files that already exist. Defaults to False.
    display_plots : bool, optional
        Display diagnostic plots. Defaults to False.
    dry_run : bool, optional
        Logs useful information abaut the current setup without actually reducing, by default False
    """

    _channels = set(channels)
    if not _channels.issubset(set("brz")):
        raise ValueError(f"Invalid value in `channels`: {channels}. Expected a subset of 'brz'")
    if kind not in {"longterm", "nightly"}:
        raise ValueError(f"Invalid value for `kind`: {kind}. Expected either 'longterm' or 'nightly'")

    epoch = get_epoch(mjd=mjd, epochs=epochs or {}, epochs_kind="calibration", error_on_missing_mjd=False)
    mjds = epoch["dome"]

    frames = md.get_calibrations_metadata(mjds=mjds, calibration="dome")
    if not frames.empty:
        frames = choose_dome_sequence(frames, channels=sorted(_channels), kind=None if skip_sequence_selection else kind, ring=ring)
    if frames.empty:
        log.error("no dome flat frames found, skipping production of dome fiberflats")
        return

    # define master paths for target frames
    calibs = get_calib_paths(mjd=cals_mjd or mjd, version=drpver, flavors=CALIBRATION_NEEDS["dome"], nightly=kind == "nightly", from_sandbox=False)

    if dry_run:
        _log_dry_run(frames, calibs=calibs, settings=None, caller=create_dome_fiberflats.__name__)
        return frames

    for channel, sequence in frames.groupby(frames.camera.str[0]):
        # 2D reduction of the dome flats of this channel only
        reduce_2d(mjds=sorted(int(m) for m in sequence.mjd.unique()), calibrations=calibs,
                  expnums=sorted(sequence.expnum.unique()), cameras=sorted(sequence.camera.unique()),
                  reject_cr=False, add_astro=False, sub_straylight=True, skip_done=skip_done)

        xflat_paths, fflat_paths, lvmflat_paths = _fit_exposure_fiberflats(
            sequence, channel=channel, mjd=mjd, calibs=calibs, product="DFlat",
            ref_kind=ref_kind, groupby=groupby, guess_coeffs=guess_coeffs, fixed_coeffs=fixed_coeffs,
            cnorm=cnorms[channel], dwave=dwave, smoothing=smoothing, interpolate_invalid=interpolate_invalid,
            skip_done=skip_done, display_plots=display_plots)

        # skip creation of master fiberflats
        if skip_combination:
            log.info(f"skipping creation of master dome fiberflat for {channel = }")
            continue

        # combine individual fiberflats into master fiberflat
        mflat_path = path.full("lvm_master", drpver=drpver, tileid=11111, mjd=mjd,
                               kind="mfiberflat_dome" if kind == "longterm" else "nfiberflat_dome", camera=channel)
        _combine_fiberflat_sequence(channel, calibs, xflat_paths, fflat_paths, lvmflat_paths, mflat_path, frames=sequence)
    return frames


def create_twilight_fiberflats(mjd: int, epochs: dict[int, dict] = None, cals_mjd: int = None, channels: str = "brz",
                      ref_kind: Union[int, Callable[[np.ndarray, int], np.ndarray]] = bn.nanmedian,
                      groupby: str = "spec", guess_coeffs: List[int] = [1,0,0,0], fixed_coeffs: List[int] = [3],
                      cnorms: Dict[str, float] = SKYLINES_FIBERFLAT, dwave: float = 20.0,
                      smoothing: float = 0.07,
                      interpolate_invalid: bool = True,
                      skip_sequence_selection: bool = False,
                      skip_combination: bool = False,
                      skip_done: bool = False,
                      display_plots: bool = False,
                      dry_run: bool = False) -> None:
    """Reduce a sequence of twilight exposures and produce master twilight fiberflats for each channel.

    This function processes a set of twilight flat exposures for the specified MJD and exposure numbers,
    extracting 1D spectra, calibrating wavelength and LSF, rectifying, and fitting fiber throughput.
    The resulting master fiberflats are interpolated to handle masked fibers and saved to disk.
    Optionally, diagnostic plots can be displayed.

    Parameters
    ----------
    mjd : int
        MJD to reduce.
    expnums : list[int], optional
        List of twilight exposure numbers to process. If None, all available are used.
    ref_kind : int or callable, optional
        Reference fiber selection method or index. Defaults to nanmedian.
    groupby : str, optional
        Grouping for normalization (e.g., "spec"). Defaults to "spec".
    guess_coeffs : list[int], optional
        Initial guess for polynomial coefficients in gradient fitting. Defaults to [1,0,0,0].
    fixed_coeffs : list[int], optional
        Indices of coefficients to fix during fitting. Defaults to [3].
    cnorms : dict, optional
        Dictionary of normalization wavelengths per channel. Defaults to SKYLINES_FIBERFLAT.
    dwave : float, optional
        Width of the wavelength window for normalization. Defaults to 20.0.
    smoothing : float, optional
        Smoothing parameter for fiberflat fitting. Defaults to 0.0.
    interpolate_invalid : bool, optional
        Interpolate over invalid/masked fibers. Defaults to True.
    skip_done : bool, optional
        Skip files that already exist. Defaults to False.
    display_plots : bool, optional
        Display diagnostic plots. Defaults to False.
    dry_run : bool, optional
        Logs useful information abaut the current setup without actually reducing, by default False
    """

    _channels = set(channels)
    if not _channels.issubset(set("brz")):
        raise ValueError(f"Invalid value in `channels`: {channels}. Expected a subset of 'brz'")

    epoch = get_epoch(mjd=mjd, epochs=epochs or {}, epochs_kind="calibration", error_on_missing_mjd=False)
    mjds = epoch["twilight"]

    frames = md.get_calibrations_metadata(mjds=mjds, calibration="twilight")
    frames, expnums = choose_sequence(frames, calibration="twilight", kind=None if skip_sequence_selection else "longterm")
    if frames.empty:
        log.error("no twilight frames found, skipping production of twilight fiberflats")
        return

    # define master paths for target frames
    calibs = get_calib_paths(mjd=cals_mjd or mjd, version=drpver, flavors=CALIBRATION_NEEDS["twilight"], from_sandbox=False)

    if dry_run:
        _log_dry_run(frames, calibs=calibs, settings=None, caller=create_twilight_fiberflats.__name__)
        return frames

    # 2D reduction of twilight sequence
    progress.note(f"detrending {len(expnums)} exposures")
    reduce_2d(mjds=mjds, calibrations=calibs, expnums=expnums,
              reject_cr=True, add_astro=False, sub_straylight=True,
              skip_done=skip_done, **{"lam_x": 0.1, "lam_y": 100})

    for ichan, channel in enumerate(sorted(_channels), start=1):
        if not frames.camera.str.startswith(channel).any():
            log.error(f"no twilight frames found for {channel = }, skipping")
            progress.note(f"no twilight frames for channel {channel}")
            continue
        progress.note(f"extracting and fitting the flats of channel {channel} ({ichan}/{len(_channels)})")

        # extract, rectify and fit the fiber flat of each exposure
        xtwi_paths, fflat_paths, lvmflat_paths = _fit_exposure_fiberflats(
            frames, channel=channel, mjd=mjd, calibs=calibs, product="TFlat",
            ref_kind=ref_kind, groupby=groupby, guess_coeffs=guess_coeffs, fixed_coeffs=fixed_coeffs,
            cnorm=cnorms[channel], dwave=dwave, smoothing=smoothing, interpolate_invalid=interpolate_invalid,
            skip_done=skip_done, display_plots=display_plots)

        # skip creation of master fiberflats
        if skip_combination:
            log.info(f"skipping creation of master fiberflat for {channel = }")
            continue

        # combine individual fiberflats into master fiberflat
        mflat_path = path.full("lvm_master", drpver=drpver, tileid=11111, mjd=mjd, kind="mfiberflat_twilight", camera=channel)
        _combine_fiberflat_sequence(channel, calibs, xtwi_paths, fflat_paths, lvmflat_paths, mflat_path, frames=frames)
    return frames


def create_fiberflats_corrections(
    mjd: int,
    channel: str,
    ffactor_epochs: Dict[int, Dict[str, List[int]]],
    calibration_epochs: Dict[int, Dict[str, List[int]]],
    sky_cwaves: Dict[str, float] = SKYLINES_FIBERFLAT,
    cont_cwaves: Dict[str, float] = CONTINUUM_FIBERFLAT,
    dwave: float = 10.0,
    fiber_radius: float = 1.0,
    oversampling_factor: int = 100,
    quantiles: tuple[float, float] = (5.0, 97.0),
    groupby: str = "spec",
    coadd_method: str = "fit",
    norm_stat: Callable[[np.ndarray], float] = lambda x: biweight_location(x, ignore_nan=True),
    fit_gradient: bool = True,
    use_science: bool = True,
    skip_done: bool = False,
    undo_correction: bool = False,
    display_plots: bool = True,
    dry_run: bool = False,
) -> None:
    """Create and apply fiberflat correction factors to master twilight flats.

    The routine determines the relevant ffactor epoch, removes any existing
    corrections from the affected master fiberflats when requested, reduces the
    required science or twilight exposures to the wavelength-calibrated stage,
    measures robust correction factors, and writes the corrected master
    fiberflats back to disk.

    Parameters
    ----------
    mjd : int
        Reference MJD for the calibration epoch to correct.
    channel : str
        Spectrograph channel to process.
    ffactor_epochs : dict
        Definitions of the ffactor epochs and the associated science/twilight
        MJDs.
    calibration_epochs : dict
        Calibration epoch definitions that should receive the correction.
    sky_cwaves : dict, optional
        Central wavelengths for the skyline-based correction per channel.
    cont_cwaves : dict, optional
        Central wavelengths for the continuum-based correction per channel.
    dwave : float, optional
        Wavelength window width used when measuring the correction factors.
    fiber_radius : float, optional
        Fiber radius used in the 2D extraction and fitting steps.
    oversampling_factor : int, optional
        Oversampling factor used for the correction measurement.
    quantiles : tuple of float, optional
        Quantiles used for robust normalization during factor fitting.
    groupby : str, optional
        Fiber grouping used by the correction model.
    coadd_method : str, optional
        Coaddition method used when fitting the factors.
    norm_stat : callable, optional
        Robust statistic used to combine the measured factors.
    fit_gradient : bool, optional
        Whether to fit an IFU gradient component in addition to the factors.
    use_science : bool, optional
        Whether to derive the factors from science exposures instead of twilight
        exposures.
    skip_done : bool, optional
        Whether to skip processing steps that have already been completed.
    undo_correction : bool, optional
        Whether to remove existing corrections without recomputing them.
    display_plots : bool, optional
        Whether to display diagnostic plots during factor measurement.
    dry_run : bool, optional
        Whether to log the planned actions without performing the reduction.

    Returns
    -------
    None
        The function writes corrected master fiberflats to disk.
    """

    if not use_science:
        raise NotImplementedError("Twilight fiber flat corrections are not implemented yet")

    # determine the source MJDs for the `mjd` ffactor epoch
    ffactor_epoch = get_epoch(mjd=mjd, epochs=ffactor_epochs, epochs_kind="ffactor", error_on_missing_mjd=True)
    science_mjds = ffactor_epoch.get("science")
    twilight_mjds = ffactor_epoch.get("twilight")

    # determine the range of calibration epochs to be corrected
    mjds = list(ffactor_epochs.keys())
    i = mjds.index(mjd)
    calibration_mjds = list(filter(lambda m: mjds[i] <= m < mjds[i+1] if i+1 < len(mjds) else mjds[i] <= m, calibration_epochs.keys()))
    mflat_paths = {mjd_cal: get_calib_paths(mjd=mjd_cal, version=drpver, from_sandbox=False, only_existing=True).get("fiberflat_twilight", {}).get(channel) for mjd_cal in calibration_mjds}

    # determine exposures to be used for factors fitting
    source_mjds = science_mjds if use_science else twilight_mjds
    expnums = []
    for mjd in source_mjds:
        if use_science:
            expnums.extend(md.get_frames_metadata(mjd).query("tileid != 11111 and qaqual != 'BAD'").expnum.unique())
        else:
            expnums.extend(md.get_calibrations_metadata(mjds=mjd, calibration="twilight").expnum.unique())

    if dry_run:
        log.info(f"going to create fiber flat factors for channel {channel} using {'science' if use_science else 'twilight'} exposures from mjds: {source_mjds}")
        log.info(f"selected {len(expnums)} exposures: {expnums}")
        log.info(f"corrected {len(calibration_mjds)} calibration epochs: {calibration_mjds}")
        return

    # undo correction
    for mjd in calibration_mjds:
        mflat_path = mflat_paths.get(mjd)
        if mflat_path is None:
            warnings.warn(f"master fiber flat for epoch {mjd = } and {channel = } not found, skipping")
            continue

        undo_ffactor_correction(in_mflat=mflat_path, write_output=True)

    if undo_correction:
        return

    # perform 2D, 1D reductions, down to wavelength calibrated products
    for mjd in source_mjds:
        # use the calibration epoch that covers this source MJD
        calibs = get_calib_paths(mjd=mjd, version=drpver, flavors=CALIBRATION_NEEDS["twilight"], epochs=calibration_epochs, from_sandbox=False)

        # reduce science/twilight exposures down to wavelength calibration step
        # TODO: make sure to reduce only camera exposures matching given channel
        reduce_2d(mjds=mjd, calibrations=calibs, expnums=expnums, add_astro=use_science, sub_straylight=True, skip_done=skip_done)
        reduce_1d(mjd=mjd, calibrations=calibs, expnums=expnums, sub_straylight=True, skip_done=skip_done)

    ffactors = []
    for mjd in source_mjds:
        ffactors.append(measure_fiberflat_factors(mjd=mjd, drpver=drpver, channel=channel, expnums=expnums,
                        sky_cwaves=sky_cwaves, cont_cwaves=cont_cwaves, dwave=dwave,
                        fiber_radius=fiber_radius, oversampling_factor=oversampling_factor,
                        quantiles=quantiles, groupby=groupby, coadd_method=coadd_method,
                        norm_stat=norm_stat, fit_gradient=fit_gradient, write_table=False,
                        use_untagged_cals=True, version_cals=drpver, display_plots=display_plots))

    ffactors = pd.concat(ffactors, ignore_index=True)
    factor = ffactors.filter(like="factor").sort_index(axis="columns").apply(lambda x: biweight_location(x, ignore_nan=True), axis="index").values
    coeffs = ffactors.filter(like="gcoeff").sort_index(axis="columns").apply(lambda x: biweight_location(x, ignore_nan=True), axis="index").values

    for mjd in calibration_mjds:
        mflat_path = mflat_paths.get(mjd)
        if mflat_path is None:
            warnings.warn(f"master fiber flat for epoch {mjd = } and {channel = } not found, skipping correction")
            continue

        do_ffactor_correction(in_mflat=mflat_path, coeffs=coeffs, factor=factor, sky_cwave=sky_cwaves[channel], dwave=dwave, coadd_method=coadd_method, write_output=True)


def create_illumination_corrections(mjd, use_longterm_cals=True, expnums=None):
    """Create illumination corrections from master dome and twilight flats

    Given a set of MJDs and (optionally) exposure numbers, create illumination
    corrections from the master dome and twilight flats. This routine will
    store the master illumination corrections in the corresponding calibration
    directory in the `masters_mjd` or by default in the smallest MJD in `mjds`.

    If the corresponding master dome and twilight flats do not exist, they
    will be created first. Otherwise they will be read from disk.

    Parameters:
    ----------
    mjd : int
        MJD to reduce
    use_longterm_cals : bool
        Whether to use long-term calibration frames or not, defaults to True
    expnums : list
        List of exposure numbers to reduce
    """
    # read master fiber flats (dome and twilight)
    # calculate ratio twilight/dome
    raise NotImplementedError("create_illumination_corrections")


def get_arc_sequence(mjd, epochs=None, kind="longterm"):
    """Returns the arc exposures used to create the wavelength calibrations of an epoch

    Parameters
    ----------
    mjd : int
        MJD of the calibration epoch
    epochs : dict, optional
        Calibration epochs as returned by `load_epochs_file`. If None, the arcs are taken from `mjd` alone
    kind : str, optional
        Calibration sequence length, either 'nightly' or 'longterm', by default 'longterm'

    Returns
    -------
    mjds : list[int]
        MJDs from which the arcs are sourced
    frames : pd.DataFrame
        Metadata of the chosen arc frames, one row per exposure and camera
    expnums : array_like
        Chosen exposure numbers
    """
    epoch = get_epoch(mjd=mjd, epochs=epochs or {}, epochs_kind="calibration", error_on_missing_mjd=False)
    mjds = epoch["wave"]

    frames = md.get_calibrations_metadata(mjds=mjds, calibration="wave")
    frames, expnums = choose_sequence(frames, calibration="wave", kind=kind)
    return mjds, frames, expnums


def extract_arcs(arcs, calibs, skip_done=True):
    """Extracts individual detrended arc exposures of a camera

    Parameters
    ----------
    arcs : pd.DataFrame
        Metadata of the arc frames of a single camera
    calibs : dict
        Calibration paths, including 'centroids', 'sigmas' and 'model'
    skip_done : bool, optional
        Skip arcs already extracted, by default True

    Returns
    -------
    list[str]
        Paths to the extracted arcs, in the same order as `arcs`
    """
    xarc_paths = []
    for arc in arcs.to_dict("records"):
        camera = arc["camera"]
        darc_path = path.full("lvm_anc", drpver=drpver, kind="d", imagetype="arc", **arc)
        xarc_paths.append(path.full("lvm_anc", drpver=drpver, kind="x", imagetype="arc", **arc))
        if skip_done and os.path.isfile(xarc_paths[-1]):
            log.info(f"skipping extracted arc {xarc_paths[-1]}, file already exists")
            continue
        image_tasks.extract_spectra(in_image=darc_path, out_rss=xarc_paths[-1],
                                    in_trace=calibs["centroids"][camera],
                                    in_sigma=calibs["sigmas"][camera],
                                    in_model=calibs["model"][camera])
    return xarc_paths


def create_wavelengths(mjd, epochs=None, kind="longterm", skip_done=True, remeasure_arcs=False, dry_run=False):
    """Reduces an arc sequence to create master wavelength solutions

    Given a set of MJDs and (optionally) exposure numbers, create wavelength
    solutions from the master arcs. This routine will store the master
    wavelength solutions in the corresponding calibration directory in the
    `masters_mjd` or by default in the smallest MJD in `mjds`.

    If the corresponding master arcs do not exist, they will be created first.
    Otherwise they will be read from disk.

    Parameters
    ----------
    mjd : int
        MJD to reduce
    kind : str, optional
        Kind of calibration frames to produce, by default 'longterm'
    skip_done : bool
        Skip pipeline steps that have already been done
    remeasure_arcs : bool, optional
        Measure the arc lines again, refit the wavelength/LSF solutions and rectify the arcs again even
        with `skip_done`; the detrended and extracted arcs are still reused, by default False
    dry_run : bool, optional
        Logs useful information abaut the current setup without actually reducing, by default False
    """
    # run wavelength calibration for special MJDs
    if mjd == 60177:
        log.info(f"running dedicated script to create wavelength calibrations for MJD = {mjd}")
        _create_wavelengths_60177(skip_done=skip_done, remeasure_arcs=remeasure_arcs, dry_run=dry_run)
        return

    mjds, frames, expnums = get_arc_sequence(mjd=mjd, epochs=epochs, kind=kind)
    if frames.empty:
        log.error("no arc frames found, skipping production of wavelength calibrations")
        return
    check_arc_set(frames, nexpected=12 if kind == "longterm" else 2)

    # define master paths for target frames
    calibs = get_calib_paths(mjd=mjd, version=drpver, flavors=CALIBRATION_NEEDS["wave"], nightly=kind == "nightly", from_sandbox=False)

    if dry_run:
        _log_dry_run(frames, calibs=calibs, settings=None, caller=create_wavelengths.__name__)
        return frames

    progress.note(f"detrending {len(expnums)} exposures")
    reduce_2d(mjds, calibrations=calibs, expnums=expnums, assume_imagetyp="arc", reject_cr=False,
              add_astro=False, sub_straylight=False, skip_done=skip_done)

    arc_analogs = frames.groupby(["camera",])
    for icam, camera in enumerate(arc_analogs.groups, start=1):
        arcs = arc_analogs.get_group((camera,))
        progress.note(f"extracting, measuring and fitting the arcs of camera {camera} ({icam}/{len(arc_analogs.groups)})")

        # define product paths
        if kind == "longterm":
            mwave_path = path.full("lvm_master", drpver=drpver, tileid=11111, mjd=mjd, camera=camera, kind="mwave")
            mlsf_path = path.full("lvm_master", drpver=drpver, tileid=11111, mjd=mjd, camera=camera, kind="mlsf")
        else:
            mwave_path = path.full("lvm_master", drpver=drpver, tileid=11111, mjd=mjd, camera=camera, kind="nwave")
            mlsf_path = path.full("lvm_master", drpver=drpver, tileid=11111, mjd=mjd, camera=camera, kind="nlsf")

        # extract individual arcs, accounting for fiber thermal shifts in each exposure
        xarc_paths = extract_arcs(arcs, calibs=calibs, skip_done=skip_done)

        # TODO: maybe subtract stray light?

        # measure lines and fit individual wavelength/LSF solutions in each arc
        larc_paths = []
        for arc, xarc_path in zip(arcs.to_dict("records"), xarc_paths):
            if not _has_reference_lines(arc, camera, pixwav={}):
                log.warning(f"INCOMPLETE ARC SET: no reference lines in camera {camera} for the lamps of "
                            f"arc {arc['expnum']}, skipping it")
                progress.note(f"WARNING incomplete arc set: arc {arc['expnum']} skipped in camera {camera}")
                continue
            larc_paths.append(path.full("lvm_frame", drpver=drpver, tileid=arc["tileid"], mjd=arc["mjd"], expnum=arc["expnum"], kind=f"Arc-{camera}"))
            if skip_done and not remeasure_arcs and os.path.isfile(larc_paths[-1]):
                log.info(f"skipping arc lines measurements {larc_paths[-1]}, file already exists")
                continue
            rss_tasks.measure_arc_lines(in_arc=xarc_path, out_arc=larc_paths[-1])
        if not larc_paths:
            raise ValueError(f"no arc with reference lines in camera {camera}: no wavelength solution")

        # combine line measurements of all arcs into master wavelength/LSF solutions
        rss_tasks.fit_wavelength_solution(in_arcs=larc_paths, out_wave=mwave_path, out_lsf=mlsf_path)

    for channel in "brz":
        progress.note(f"rectifying the arcs of channel {channel}")
        if kind == "longterm":
            mwave_paths = sorted(path.expand("lvm_master", drpver=drpver, tileid=11111, mjd=mjd, camera=f"{channel}?", kind="mwave"))
            mlsf_paths = sorted(path.expand("lvm_master", drpver=drpver, tileid=11111, mjd=mjd, camera=f"{channel}?", kind="mlsf"))
        else:
            mwave_paths = sorted(path.expand("lvm_master", drpver=drpver, tileid=11111, mjd=mjd, camera=f"{channel}?", kind="nwave"))
            mlsf_paths = sorted(path.expand("lvm_master", drpver=drpver, tileid=11111, mjd=mjd, camera=f"{channel}?", kind="nlsf"))

        # rectify individual arcs
        for arc in frames.drop_duplicates(subset=["expnum"]).to_dict("records"):
            xarc_paths = sorted(path.expand("lvm_anc", drpver=drpver, kind="x", imagetype="arc", **{**arc, "camera": f"{channel}[123]"}))
            xarc_path = path.full("lvm_anc", drpver=drpver, kind="x", imagetype="arc", **{**arc, "camera": channel})
            harc_path = path.full("lvm_anc", drpver=drpver, kind="h", imagetype="arc", **{**arc, "camera": channel})
            # rectified with the master solutions, so redone when the arc lines are measured again
            if skip_done and not remeasure_arcs and os.path.isfile(harc_path):
                log.info(f"skipping rectified arc {harc_path}, file already exists")
                continue

            # stack spectragraphs
            rss_tasks.stack_spectrographs(in_rsss=xarc_paths, out_rss=xarc_path)
            # apply wavelength solution to arcs and rectify
            rss_tasks.create_pixel_table(in_rss=xarc_path, out_rss=harc_path, in_waves=mwave_paths, in_lsfs=mlsf_paths)
            rss_tasks.resample_wavelength(in_rss=harc_path, out_rss=harc_path, method="linear", wave_range=SPEC_CHANNELS[channel], wave_disp=0.5)
    return frames


def detrend_calibrations(mjd, calibration, dry_run=False, skip_done=True):
    frames = md.get_calibrations_metadata(mjds=mjd, calibration=calibration)
    frames = frames.loc[~frames.calibfib.isin(STD_FIBER_LABELS)]
    if frames.empty:
        log.error(f"no frames for '{calibration}' found, skipping detrending")
        return

    # define master paths for target frames
    calibs = get_calib_paths(mjd=mjd, flavors=CALIBRATION_NEEDS[calibration], from_sandbox=True)

    if dry_run:
        _log_dry_run(frames, calibs=calibs, settings=None, caller=detrend_calibrations.__name__)
        return

    # preprocess and detrend frames
    reduce_2d(mjds=mjd, calibrations=calibs, expnums=frames.expnum.unique(), reject_cr=False, add_astro=False, sub_straylight=False, skip_done=skip_done)


def reduce_nightly_sequence(mjd, only_cals=NIGHTLY_CALIBRATION_TYPES, cent_guess_ncolumns=140, trace_full_ncolumns=40,
                            skip_done=True, link_pixelmasks=True, remeasure_arcs=False, dry_run=False):
    """Reduces the nightly calibration sequence:

    The nightly calibration sequence consists of the following exposures:
        * 7 - 9 bias
        * 2 dome flat (LDLS and quartz)
        * 2 arc (10s and 50s exposures)

    This routine will create *nightly* (not long-term) master calibrations
    at $LVM_SPECTRO_REDUX/{drpver}/0011XX/11111/{mjd}/calib: bias, fiber
    model (ncounts, ncentroids, nsigmas, nmodel), wavelength and LSF (nwave,
    nlsf) and dome fiberflats (nfiberflat_dome). These are analogs of the
    long-term calibrations meant to track the instrument health and the
    staleness of the long-term calibrations, not to reduce science frames.

    Parameters:
    ----------
    mjd : int
        MJD to reduce
    only_cals : list, tuple or set
        Only produce this calibrations, by default {'bias', 'trace', 'wave', 'dome'}
    cent_guess_ncolumns : int, optional
        Number of columns to guess the fiber parameters, by default 140
    trace_full_ncolumns : int, optional
        Number of columns to fit the fiber parameters, by default 40
    skip_done : bool
        Skip pipeline steps that have already been done
    link_pixelmasks : bool, optional
        Create a symbolic link of current version of pixel mask and pixel flats to current version, by default True
    remeasure_arcs : bool, optional
        Measure the arc lines again, refit the wavelength/LSF solutions and rectify the arcs again even
        with `skip_done`; the detrended and extracted arcs are still reused, by default False
    dry_run : bool, optional
        Logs useful information abaut the current setup without actually reducing, by default False
    """
    if mjd is None:
        log.error(f"nothing to reduce, MJD = {mjd}")
        return

    # start logging to file
    start_logging(mjd, tileid=11111, for_calibrations=True)

    # create symbolic link to pixel flats and masks
    if link_pixelmasks:
        _link_pixelmasks()

    if not set(only_cals).issubset(NIGHTLY_CALIBRATION_TYPES):
        raise ValueError(f"some chosen image types in 'only_cals' are not valid: {set(only_cals).difference(NIGHTLY_CALIBRATION_TYPES)}")
    log.info(f"going to produce nightly calibrations: {only_cals}")

    if "bias" in only_cals:
        create_bias(mjd=mjd, skip_done=skip_done, dry_run=dry_run)

    if "trace" in only_cals:
        create_nightly_traces(mjd=mjd,
                              cent_guess_ncolumns=cent_guess_ncolumns,
                              trace_full_ncolumns=trace_full_ncolumns,
                              skip_done=skip_done, dry_run=dry_run)

    if "wave" in only_cals:
        create_wavelengths(mjd=mjd, kind="nightly", skip_done=skip_done,
                           remeasure_arcs=remeasure_arcs, dry_run=dry_run)

    if "dome" in only_cals:
        create_dome_fiberflats(mjd=mjd, kind="nightly", skip_done=skip_done, dry_run=dry_run)


# more nights than this for one calibration type of an epoch is taken as an error of the epochs file
MAX_EPOCH_NIGHTS = 40


def longterm_frame_selection(mjd, epochs=None, only_cals=CALIBRATION_TYPES - {"dome"},
                             max_nights=MAX_EPOCH_NIGHTS):
    """Frames the long-term build of an epoch would choose, without reducing anything.

    Each step of the build is run as a dry run (``dry_run=True``), so the selection is exactly
    that of the build. A calibration type whose nights in the epochs file exceed `max_nights`
    (e.g. a range mistyped as ``61277-612780``) is not selected, and is reported instead.

    Parameters
    ----------
    mjd : int
        MJD of the calibration epoch
    epochs : dict, optional
        epoch definitions; an epoch not in them has its own MJD as the night of every type
    only_cals : set, optional
        calibration types, by default those of the build ({'bias', 'trace', 'wave', 'twilight'})
    max_nights : int, optional
        largest number of nights accepted for one calibration type

    Returns
    -------
    tuple[pandas.DataFrame, list[dict]]
        the frames chosen, one row per exposure and camera, with ``epoch``, ``calib`` and the
        metadata columns; and the problems found, one dict per calibration type
        (``epoch``, ``calib``, ``problem``)
    """
    epochs = epochs or {}
    nights = get_epoch(mjd=mjd, epochs=epochs, epochs_kind="calibration", error_on_missing_mjd=False)
    steps = {
        "bias": lambda: create_bias(mjd=mjd, epochs=epochs, dry_run=True),
        "trace": lambda: create_traces(mjd=mjd, epochs=epochs, dry_run=True),
        "wave": lambda: create_wavelengths(mjd=mjd, epochs=epochs, dry_run=True),
        "dome": lambda: create_dome_fiberflats(mjd=mjd, epochs=epochs, cals_mjd=mjd, kind="longterm", dry_run=True),
        "twilight": lambda: create_twilight_fiberflats(mjd=mjd, epochs=epochs, cals_mjd=mjd, dry_run=True),
    }
    chosen, problems = [], []
    for calib in [c for c in LONGTERM_STEPS if c in only_cals]:
        calib_nights = nights.get(calib, [])
        if len(calib_nights) > max_nights:
            spec = epochs.get(mjd, {}).get("flavors", {}).get(calib, "")
            problems.append({"epoch": mjd, "calib": calib,
                             "problem": f"{len(calib_nights)} nights in the epochs file ('{spec}'), not selected"})
            continue
        try:
            frames = steps[calib]()
        except Exception as e:
            problems.append({"epoch": mjd, "calib": calib, "problem": f"selection failed: {e}"})
            continue
        if frames is None or len(frames) == 0:
            what = "frames not listed by the step" if calib == "wave" and mjd == 60177 else "no frames found"
            problems.append({"epoch": mjd, "calib": calib, "problem": what})
            continue
        frames = frames.copy()
        frames.insert(0, "calib", calib)
        frames.insert(0, "epoch", mjd)
        chosen.append(frames)
    table = pd.concat(chosen, ignore_index=True) if chosen else pd.DataFrame(columns=["epoch", "calib"])
    return table, problems


def frame_selection_summary(table, problems, low_fraction=0.5):
    """Text summary of the frames chosen per epoch (:func:`longterm_frame_selection`).

    One line per epoch: for each calibration type, the number of exposures (and, if not all nine,
    the number of cameras); then the epochs to look at: a problem of the selection, fewer than
    nine cameras, or fewer exposures than `low_fraction` times the median of that type over the
    epochs.

    Parameters
    ----------
    table : pandas.DataFrame
        frames chosen, with ``epoch``, ``calib``, ``expnum``, ``camera`` and ``mjd``
    problems : list[dict]
        problems of the selection
    low_fraction : float, optional
        an epoch with fewer exposures than this fraction of the median is flagged

    Returns
    -------
    str
        the summary
    """
    calibs = [c for c in LONGTERM_STEPS if (len(table) and c in set(table.calib)) or any(p["calib"] == c for p in problems)]
    epochs = sorted(({int(e) for e in table.epoch} if len(table) else set()) | {p["epoch"] for p in problems})
    counts = {}
    for (epoch, calib), group in (table.groupby(["epoch", "calib"]) if len(table) else []):
        counts[(int(epoch), calib)] = (group.expnum.nunique(), group.camera.nunique(), group.mjd.nunique())
    medians = {c: np.median([counts[k][0] for k in counts if k[1] == c]) for c in calibs
               if any(k[1] == c for k in counts)}
    flags = {}
    for p in problems:
        flags.setdefault(p["epoch"], []).append(f"{p['calib']}: {p['problem']}")
    for (epoch, calib), (nexp, ncam, _) in sorted(counts.items()):
        if ncam < len(CAMERAS):
            flags.setdefault(epoch, []).append(f"{calib}: {ncam} cameras of {len(CAMERAS)}")
        if calib in medians and nexp < low_fraction * medians[calib]:
            flags.setdefault(epoch, []).append(f"{calib}: {nexp} exposures, median of the epochs {medians[calib]:g}")

    title = f"Frames chosen by the long-term build, {len(epochs)} epochs (dry run)"
    lines = [title, "=" * len(title), "",
             "exposures per calibration type (cameras in brackets when not all nine); * = see below", "",
             "epoch   " + "".join(f"{c:>12s}" for c in calibs)]
    for epoch in epochs:
        cells = []
        for calib in calibs:
            if (epoch, calib) in counts:
                nexp, ncam, _ = counts[(epoch, calib)]
                cells.append(f"{nexp}" + (f" ({ncam})" if ncam < len(CAMERAS) else ""))
            else:
                cells.append("-")
        lines.append(f"{epoch:<8d}" + "".join(f"{c:>12s}" for c in cells) + ("  *" if epoch in flags else ""))
    lines += ["", f"epochs to look at: {len(flags)}"]
    for epoch in sorted(flags):
        lines.append(f"  {epoch}: " + "; ".join(flags[epoch]))
    return "\n".join(lines) + "\n"


def reduce_longterm_sequence(mjd, epochs=None, only_cals=CALIBRATION_TYPES - {"dome"},
                             cent_guess_ncolumns=140, trace_full_ncolumns=40,
                             skip_sequence_selection=False,
                             skip_combination=False,
                             skip_done=True,
                             link_pixelmasks=True, remeasure_arcs=False,
                             keep_ancillary=False, dry_run=False):
    """Reduces the long-term calibration sequence:

    The long-term calibration sequence consists of the following exposures:
        * 7 - 9 bias
        * 24 dome flat (12: LDLS and 12: quartz)
        * 24 arc (12: 10s and 12: 50s exposures)
        * ~12 - 24 twilight (~half exposures at dawn and twilight)

    This routine will create *long-term* master calibrations
    at $LVM_SANDBOX/calib/{mjd}

    Parameters:
    ----------
    mjd : int
        MJD to reduce
    epochs : dict[int, dict[str,dict]] | None, optional
        A dictionary with specifications of the calibration epoch, by default None
    only_cals : list, tuple or set
        Only produce this calibrations, by default {'bias', 'trace', 'wave', 'twilight'}. Dome fiberflats
        ('dome') are only needed for testing, science reductions use the twilight fiberflats
    cent_guess_ncolumns : int, optional
        Number of columns to guess the fiber parameters, by default 140
    trace_full_ncolumns : int, optional
        Number of columns to fit the fiber parameters, by default 40
    skip_sequence_selection : bool, optional
        Skip calibration sequence selection, by default False
    skip_combination : bool, optional
        Skip combination of calibrations into final master frames, by default False
    skip_done : bool, optional
        Skip pipeline steps that have already been done
    remeasure_arcs : bool, optional
        Measure the arc lines again, refit the wavelength/LSF solutions and rectify the arcs again even
        with `skip_done`; the detrended and extracted arcs are still reused, by default False
    link_pixelmasks : bool, optional
        Create a symbolic link of current version of pixel mask and pixel flats to current version, by default True
    keep_ancillary : bool, optional
        Keep all the ancillary files of the build, by default False: they are deleted once the frame
        table is complete, except the per-exposure fiber flats and the extracted arcs
    dry_run : bool, optional
        Logs useful information abaut the current setup without actually reducing, by default False

    At the end of the build, the quality values of every calibration frame are collected into the
    frame table of the epoch, the frames and masters are checked, and a summary is written beside
    the log (:func:`lvmdrp.qa.calibrations.epoch_qa`). The table records whether it holds every frame
    the build chose (``COMPLETE``). Only then are the ancillary files of the chosen frames deleted
    (:func:`lvmdrp.qa.calibrations.delete_ancillary_files`), unless `keep_ancillary`; if the table is
    incomplete or could not be written, nothing is deleted.

    Returns
    -------
    dict or None
        result of :func:`lvmdrp.qa.calibrations.epoch_qa`, or None for a dry run or if it failed
    """
    if mjd is None:
        log.error(f"nothing to reduce, MJD = {mjd}")
        return

    # start logging to file
    logpath = start_logging(mjd, tileid=11111, for_calibrations=True)

    # create symbolic link to pixel flats and masks
    if link_pixelmasks:
        _link_pixelmasks()

    if not set(only_cals).issubset(CALIBRATION_TYPES):
        raise ValueError(f"some chosen image types in 'only_cals' are not valid: {only_cals.difference(CALIBRATION_TYPES)}")
    log.info(f"going to produce long-term calibrations: {only_cals}")

    # PROGRESS lines in the log and in a small file next to it: the step, its stages, the end
    steps = [name for name in LONGTERM_STEPS if name in only_cals]
    progress_path = logpath.with_name(logpath.stem + "-progress.txt")
    # frames chosen by each step, to check that the frame table holds them all
    chosen = {}
    with progress.Progress("long-term", mjd, steps, path=progress_path, dry_run=dry_run) as run:
        if "bias" in only_cals:
            with run.step("bias"):
                chosen["bias"] = create_bias(mjd=mjd, epochs=epochs, skip_done=skip_done, dry_run=dry_run)

        if "trace" in only_cals:
            with run.step("trace"):
                chosen["trace"] = create_traces(
                    mjd=mjd,
                    epochs=epochs,
                    cent_guess_ncolumns=cent_guess_ncolumns,
                    trace_full_ncolumns=trace_full_ncolumns,
                    skip_done=skip_done,
                    dry_run=dry_run)

        if "wave" in only_cals:
            with run.step("wave"):
                chosen["wave"] = create_wavelengths(mjd=mjd, epochs=epochs, skip_done=skip_done,
                                                    remeasure_arcs=remeasure_arcs, dry_run=dry_run)

        if "dome" in only_cals:
            with run.step("dome"):
                chosen["dome"] = create_dome_fiberflats(
                    mjd=mjd,
                    epochs=epochs,
                    cals_mjd=mjd,
                    kind="longterm",
                    skip_sequence_selection=skip_sequence_selection,
                    skip_combination=skip_combination,
                    skip_done=skip_done,
                    dry_run=dry_run)

        if "twilight" in only_cals:
            with run.step("twilight"):
                chosen["twilight"] = create_twilight_fiberflats(
                    mjd=mjd,
                    epochs=epochs,
                    cals_mjd=mjd,
                    skip_sequence_selection=skip_sequence_selection,
                    skip_combination=skip_combination,
                    skip_done=skip_done,
                    dry_run=dry_run)

    if dry_run:
        return None

    # quality values of the frames, saved before any ancillary file can be deleted
    from lvmdrp.qa.calibrations import delete_ancillary_files, epoch_qa
    try:
        result = epoch_qa(mjd, drpver, chosen, epochs=epochs or {})
    except Exception as e:
        log.error(f"data quality of epoch {mjd} failed, the frame table may be missing or incomplete: {e}; "
                  "no ancillary file deleted")
        return None

    # the ancillary files, deleted only once the frame table holds every frame the build chose
    if keep_ancillary:
        note = "ancillary files: kept (--keep-ancillary)"
    elif not result["complete"]:
        note = "ancillary files: kept, the frame table is not complete"
        log.warning(f"epoch {mjd}: {note}")
    else:
        try:
            deleted = delete_ancillary_files(mjd, drpver, chosen, epochs=epochs or {},
                                             list_path=result["summary"].replace("-qa.txt", "-deleted.txt"))
            note = (f"ancillary files: {deleted['deleted']} deleted ({deleted['bytes'] / 1024**3:.1f} GB, listed in "
                    f"{os.path.basename(result['summary']).replace('-qa.txt', '-deleted.txt')}), "
                    f"{deleted['kept']} kept (fiber flats, extracted arcs)")
        except Exception as e:
            note = f"ancillary files: deletion failed ({e}); some may be left"
            log.error(f"epoch {mjd}: {note}")
    with open(result["summary"], "a") as f:
        f.write(f"\n{note}\n")
    result["ancillary"] = note
    return result


