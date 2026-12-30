#!/usr/bin/env python
# encoding: utf-8

from __future__ import annotations

import multiprocessing
import os
import warnings
from copy import deepcopy as copy
from multiprocessing import Pool
from matplotlib.gridspec import GridSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

import numpy
import bottleneck as bn
from astropy.table import Table
from astropy.io import fits as pyfits
from astropy.visualization import simple_norm
from scipy import interpolate, integrate
from scipy import signal
from tqdm import tqdm

from typing import List, Tuple, Dict

from lvmdrp.core import fit_profile as fp

from lvmdrp import log, DRP_COMMIT, __version__ as DRPVER
from lvmdrp.core.constants import LVM_REFERENCE_COLUMN, LVM_NFIBERS, LVM_NBLOCKS, LVM_BLOCKSIZE
from lvmdrp.utils.decorators import skip_on_missing_input_path, drop_missing_input_paths
from lvmdrp.qa import quality
from lvmdrp.core.fiberrows import _read_fiber_ypix
from lvmdrp.core.image import (
    Image,
    ImageSum,
    _parse_ccd_section,
    _model_overscan,
    combineImages,
    combine_median_from_files,
    glueImages,
    loadImage,
)
from lvmdrp.core.plot import plt, create_subplots, create_straylight_axes, plot_detrend, plot_error, plot_strips, save_fig
from lvmdrp.core.provenance import record_input
from lvmdrp.core.rss import RSS
from lvmdrp.core.spectrum1d import _spec_from_lines, _cross_match
from lvmdrp.core.tracemask import TraceMask
from lvmdrp.utils.bench_temperature import add_bench_temperatures
from lvmdrp.utils.hdrfix import apply_hdrfix
from lvmdrp.utils.stopped import ReductionStopped
from lvmdrp.utils.convert import dateobs_to_sjd, correct_sjd
from lvmdrp.utils.timer import Timer


NQUADS = 4
# largest value the 16-bit raw frames can hold [ADU]
SATURATION_LEVEL = 2**16 - 1
DEFAULT_IMAGETYP = "object"
DEFAULT_TRIMSEC = [
    "[1:2043, 2041:4080]",
    "[2078:4120, 2041:4080]",
    "[1:2043, 1:2040]",
    "[2078:4120, 1:2040]",
]
DEFAULT_BIASSEC = [
    "[2044:2060, 2041:4080]",
    "[2061:2077, 2041:4080]",
    "[2044:2060, 1:2040]",
    "[2061:2077, 1:2040]",
]
DEFAULT_BGSEC = [
    "[1:2043, 61:70]",
    "[1:2043, 61:70]",
    "[1:2043, 1991:2000]",
    "[1:2043, 1991:2000]",
]
# PAVAN'S FIT OF GAIN
DEFAULT_GAIN = {
    "b1": [2.71, 2.71, 2.69, 2.68],
    "b2": [2.62, 2.69, 2.69, 2.68],
    "b3": [2.71, 2.77, 2.73, 2.69],
    "r1": [2.75, 2.79, 2.74, 2.68],
    "r2": [2.64, 2.79, 2.67, 2.68],
    "r3": [2.74, 2.76, 2.81, 2.73],
    "z1": [2.76, 2.65, 2.78, 2.89],
    "z2": [2.70, 2.76, 2.81, 2.71],
    "z3": [2.75, 2.85, 2.79, 2.74]
}
DEFAULT_PTC_PATH = os.path.join(os.environ["LVMCORE_DIR"], "metrology", "PTC_fit.txt")

# per-quadrant gain corrections, the header gains are divided by these (see correct_gains)
gain_corrs = {'b1': numpy.asarray([1.        , 0.96936066, 0.98936944, 0.99164104]),
 'b2': numpy.asarray([1.        , 0.99146405, 1.00614175, 1.01945662]),
 'b3': numpy.asarray([1.        , 0.97158781, 1.01023353, 1.01257099]),
 'r1': numpy.asarray([1.        , 0.99306088, 0.97766919, 1.00602193]),
 'r2': numpy.asarray([1.        , 0.97837479, 1.01929449, 1.03547192]),
 'r3': numpy.asarray([1.        , 0.99283228, 1.0197669 , 1.04401763]),
 'z1': numpy.asarray([1.        , 0.91468884, 1.04798286, 0.98482936]),
 'z2': numpy.asarray([1.        , 1.04603072, 0.97786641, 1.05365208]),
 'z3': numpy.asarray([1.        , 1.00523225, 1.00502321, 1.06469578])}


def correct_gains(camera, gains):
    """Applies the per-quadrant gain corrections to the header gains of a camera

    Parameters
    ----------
    camera : str
        camera name, e.g. 'b1'
    gains : array-like
        header gains of the four quadrants (e-/ADU)

    Returns
    -------
    numpy.ndarray
        corrected gains, rounded to two decimals
    """
    return numpy.round(numpy.asarray(gains, dtype=float) / gain_corrs[camera], 2)


description = "Provides Methods to process 2D images"

__all__ = [
    "find_peaks_auto",
    "trace_peaks",
    "subtract_straylight",
    "traceFWHM_drp",
    "extract_spectra",
    "preproc_raw_frame",
    "detrend_frame",
    "create_master_frame",
]


def _nonlinearity_correction(ptc_params: None | numpy.ndarray, nominal_gain: float, quadrant: Image, iquad: int) -> Image:
    """calculates non-linearity correction for input quadrant

    Parameters
    ----------
    ptc_params : numpy.ndarray
        table with non-linearity correction parameters
    nominal_gain : float
        gain value of the input quadrant
    quadrant : Image
        input quadrant
    iquad : int
        quadrant number (1-index based)

    Returns
    -------
    Image
        gain map

    """
    quad = {1: "TL", 2: "TR", 3: "BL", 4: "BR"}[iquad]
    camera = quadrant._header["CCD"]


    if ptc_params is not None:
        row_qc = (ptc_params["C"] == camera) & (ptc_params["Q"] == quad)
        col_coeffs = "a1 a2 a3".split()

        a1, a2, a3 = ptc_params[row_qc][col_coeffs][0]
        log.info(f"calculating gain map using parameters: {a1 = :.2g}, {a2 = :.2g}, {a3 = :.2g}")
        gain_map = Image(data=1 / (a1 + a2*a3 * quadrant._data**(a3-1)))
        gain_map.setData(data=nominal_gain, select=numpy.isnan(gain_map._data), inplace=True)

        gain_med = bn.nanmedian(gain_map._data)
        gain_min, gain_max = bn.nanmin(gain_map._data), bn.nanmax(gain_map._data)
        log.info(f"gain map stats: {gain_med = :.2f} [{gain_min = :.2f}, {gain_max = :.2f}] ({nominal_gain = :.2f} e-/ADU)")
    else:
        log.warning("cannot apply non-linearity correction")
        log.info(f"using {nominal_gain = } (e-/ADU)")
        gain_map = Image(data=numpy.ones(quadrant._data.shape) * nominal_gain)
    return gain_map


def _exposed_std_fibers(header):
    """Labels of the standard fibers that received light in an exposure

    In a science exposure these are the fibers of the acquired standards (``STDnFIB`` with
    ``STDnACQ = True``). In a flat (twilight or dome, ``IMAGETYP = flat``) the fiber named by
    ``CALIBFIB`` is lit as well: it is kept, so that the fiber flat of each standard fiber is
    measured in the exposure in which it was lit.

    Parameters
    ----------
    header : astropy.io.fits.Header
        Header of the exposure

    Returns
    -------
    numpy.ndarray or None
        Labels of the exposed standard fibers, or None when the header has no ``STDnACQ``
        keywords (then no standard fiber is masked)
    """
    acquired = numpy.array(list(header["STD*ACQ"].values()), dtype=bool)
    if len(acquired) == 0:
        return None
    exposed_std = numpy.array(list(header["STD*FIB"].values()))[acquired]
    calibfib = header.get("CALIBFIB")
    if str(header.get("IMAGETYP", "")).strip() == "flat" and calibfib:
        exposed_std = numpy.append(exposed_std, str(calibfib).strip())
    return exposed_std


def _create_trace_regions(out_trace, table_data, table_poly, table_poly_all, label=None, display_plots=False):
    """Creates three DS9 region files with the trace data

    Parameters
    ----------
    out_trace : str
        output trace file
    table_data : numpy.ndarray
        trace data (measurements)
    table_poly : numpy.ndarray
        trace polynomial evaluated at the trace data
    table_poly_all : numpy.ndarray
        trace polynomial evaluated at all pixels
    label : str, optional
        label for the trace, by default None
    display_plots : bool, optional
        display plots, by default False
    """
    if len(table_data) == 0 or len(table_poly) == 0:
        return
    coords_file = out_trace.replace("calib", "ancillary").replace(".fits", "_coords.txt")
    os.makedirs(os.path.dirname(coords_file), exist_ok=True)
    poly_file = coords_file.replace("_coords.txt", "_poly.txt")
    poly_all_file = coords_file.replace("_coords.txt", "_poly_all.txt")
    log.info(f"writing trace data to files: {os.path.basename(coords_file)}, {os.path.basename(poly_file)} and {os.path.basename(poly_all_file)}")
    numpy.savetxt(coords_file, 1+table_data, fmt="%.5f")
    numpy.savetxt(poly_file, 1+table_poly, fmt="%.5f")
    numpy.savetxt(poly_all_file, 1+table_poly_all, fmt="%.5f")

    # plot trace fitting residuals
    if label is None:
        label = os.path.basename(out_trace).replace(".fits", "")

    fig, ax = create_subplots(1, 1, figsize=(10, 10))
    ax.axhspan(-1, 1, color="k", alpha=0.1)
    ax.axhspan(-10, 10, color="k", alpha=0.1)
    residuals = (table_poly[:, 1] - table_data[:, 1]) / table_data[:, 1] * 100
    ax.plot(table_data[:, 0], residuals, "o", ms=1, color="k")
    ax.set_ylim(-25, 25)
    ax.set_xlabel("y (pixel)")
    ax.set_ylabel("residuals (%)")
    ax.set_title(f"{label} residuals")
    save_fig(fig, out_trace, label="residuals", figure_path="qa", to_display=display_plots)


def _fix_fiber_thermal_shifts(image, trace_cent, trace_width=None, trace_amp=None, fiber_model=None,
                              columns=[500, 1000, 1500, 2000, 2500, 3000],
                              column_width=100, shift_range=[-5,5], per_block=False, max_departure=1.0, axs=None):
    """Returns the updated fiber trace centroids after fixing the thermal shifts

    Each fiber block gets its own shift. The reference traces of a few blocks (those with a standard fiber) come from
    another dome flat than the rest of the camera, so their shifts can depart from the shift of the camera (the median
    over the blocks) by several tenths of a pixel. A block that departs by more than `max_departure` was matched to the
    wrong fibers: it is measured again around the shift of the camera. Columns that still depart are not used, and a
    block with less than half of its columns left (too faint, or matched to the wrong fibers) takes the camera shift.

    Parameters
    ----------
    image : Image
        the target image
    trace_cent : TraceMask
        the fiber trace centroids
    trace_width : TraceMask
        the fiber trace widths, defaults to None
    trace_amp : TraceMask
        the fiber trace amplitudes, defaults to None
    fiber_model : Image
        2D fiber model image, defaults to None
    columns : list
        list of columns to evaluate the continuum model, defaults to [500, 1000, 1500, 2000, 2500, 3000, 3500]
    column_width : int
        number of columns to add around the given columns, defaults to 100
    shift_range : list
        range of shifts to consider, defaults to [-5,5]
    per_block : bool
        measure one shift per fiber block, defaults to False (one for all fibers)
    max_departure : float
        largest departure (pixels) of the shift of a block from the shift of the camera, defaults to 1.0

    Returns
    -------
    numpy.ndarray
        the calculated column shifts
    numpy.ndarray
        the mean shifts
    numpy.ndarray
        the standard deviation of the shifts
    TraceMask
        the updated fiber trace centroids
    Image
        the evaluated continuum model at the given columns
    """
    # generate the continuum model using the master traces only along the specific columns
    if fiber_model is None:
        fiber_model, _, _, _ = image.evaluate_fiber_model(
            traces={"counts": trace_amp, "centroids": trace_cent, "sigmas": trace_width}, profile="normal",
            columns=columns, column_width=column_width)

    mjd = image._header["SMJD"]
    expnum = image._header["EXPOSURE"]
    camera = image._header["CCD"]
    channel = camera[0]
    specid = int(camera[1])

    # calculate thermal shifts
    centroid_blocks = [trace_cent.get_block(iblock) for iblock in range(LVM_NBLOCKS)]  if per_block else [trace_cent]
    log.info(f"measuring fiber shifts for {mjd = } {expnum = }, {camera = }")
    column_shifts = []
    lags, cc, cc_model = [], [], []
    for cent_block in centroid_blocks:
        shifts, matches = image.measure_fiber_shifts(fiber_model, cent_block, columns=columns, column_width=column_width, shift_range=shift_range)

        column_shifts.append(shifts)

        lags.append(matches.get("lags"))
        cc.append(matches.get("cc"))
        cc_model.append(matches.get("model"))

    column_shifts = numpy.asarray(column_shifts)

    # measure again, around the shift of the camera, the blocks matched to the wrong fibers
    mu = float(numpy.nan_to_num(bn.nanmedian(column_shifts)))
    departures = numpy.abs(numpy.nan_to_num(bn.nanmedian(column_shifts, axis=1) - mu))
    for iblock in numpy.where(departures > max_departure)[0]:
        first_shift = bn.nanmedian(column_shifts[iblock])
        column_shifts[iblock], matches = image.measure_fiber_shifts(
            fiber_model, centroid_blocks[iblock], columns=columns, column_width=column_width,
            shift_range=shift_range, guess_shift=int(round(mu)))
        lags[iblock], cc[iblock], cc_model[iblock] = matches.get("lags"), matches.get("cc"), matches.get("model")
        log.info(f"fiber block {iblock+1} measured again around the shift of the camera ({mu:.3f} pixels): "
                 f"{first_shift:.3f} -> {bn.nanmedian(column_shifts[iblock]):.3f} pixels")

    # calculate per-fiber-block statistics
    mu = numpy.nan_to_num(bn.nanmedian(column_shifts))
    sg = numpy.nan_to_num(bn.nanstd(column_shifts))
    good_columns = numpy.abs(column_shifts - mu) <= max_departure
    mu_blk = numpy.nan_to_num(bn.nanmedian(numpy.where(good_columns, column_shifts, numpy.nan), axis=1))
    sg_blk = numpy.nan_to_num(bn.nanstd(column_shifts, axis=1))
    mu_col = numpy.nan_to_num(bn.nanmedian(column_shifts, axis=0))
    sg_col = numpy.nan_to_num(bn.nanstd(column_shifts, axis=0))

    # replace shifts far from the shift of the camera, or measured in too few columns
    substituted = good_columns.sum(axis=1) < 0.5 * len(columns)
    mu_blk_th = numpy.where(substituted, mu, mu_blk)
    if per_block:
        quality.record_block_shifts(image._header, image._slitmap, substituted, channel, specid)
    mu_col_th = numpy.where(numpy.abs(mu_col - mu) <= max_departure, mu_col, mu)

    # report thresholded shifts
    for idx in zip(*numpy.where(numpy.abs(column_shifts - mu) > max_departure)):
        if any(idx):
            b, c = idx[0] + 1, columns[idx[1]]
            warnings.warn(f"large thermal shift @ (block, column) = {(b, c)}: {column_shifts[idx]:.3f}")
            image.add_header_comment(f"large thermal shift @ (block, column) = {(b, c)}: {column_shifts[idx]:.3f}")

    # report measured shifts
    for iblock, (block_shifts, block_median, block_std) in enumerate(zip(column_shifts, mu_blk_th, sg_blk)):
        log.info(
            "  %s: median = %.3f+/-%.3f pixels, per column shifts = %s",
            f"fiber block {iblock+1:2d}" if per_block else "all fibers",
            block_median,
            block_std,
            numpy.round(block_shifts,3).tolist(),
        )

    # apply average shift to the zeroth order trace coefficients
    per_fiber_shifts = numpy.repeat(mu_blk_th, LVM_BLOCKSIZE if per_block else LVM_NFIBERS)
    trace_cent_fixed = copy(trace_cent)
    if trace_cent_fixed._coeffs is not None:
        trace_cent_fixed._coeffs[:, 0] += per_fiber_shifts
        trace_cent_fixed.eval_coeffs()
    else:
        trace_cent_fixed._data += per_fiber_shifts[:, None]
    if trace_cent_fixed._slitmap is not None:
        trace_cent_fixed._slitmap[f"ypix_{channel}"] = trace_cent_fixed._slitmap[f"ypix_{channel}"].astype("float32")
        select_spec = trace_cent_fixed._slitmap["spectrographid"] == specid
        trace_cent_fixed._slitmap[f"ypix_{channel}"][select_spec] += numpy.nan_to_num(per_fiber_shifts)

    # make QA plots for fiber shift measurements
    if axs is not None:
        blocks = numpy.arange(column_shifts.shape[0]) + 1
        flagged = list(zip(*numpy.where(numpy.abs(column_shifts - mu) > max_departure)))
        idx = numpy.argpartition(numpy.abs(numpy.nan_to_num(column_shifts)).ravel(), -5)[-5:][::-1]
        worse = list(zip(*numpy.unravel_index(idx, column_shifts.shape)))

        ax_col = axs.get("column")
        ax_blk = axs.get("block")
        ax_flg = axs.get("flagged")
        ax_ccf = axs.get("ccf")


        if ax_col is not None:
            for shift in column_shifts:
                ax_col.plot(columns, shift, ".-", lw=0.5, alpha=0.5)
            ax_col.plot(columns, mu_col, "--", color="0.7")
            ax_col.plot(columns, mu_col_th, "-", color="0.2")
            ax_col.fill_between(columns, mu_col_th-sg_col, mu_col_th+sg_col, lw=0, color="0.7", alpha=0.5, zorder=-1)
            ax_col.set_ylim((mu-3*sg).max(), (mu+3*sg).max())
            ax_col.set_xticks(columns)

        if ax_blk is not None:
            for shift in column_shifts.T:
                ax_blk.plot(blocks, shift, ".-", lw=0.5, alpha=0.5)
            ax_blk.plot(blocks, mu_blk, "--", color="0.7")
            ax_blk.plot(blocks, mu_blk_th, "-", color="0.2")
            ax_blk.fill_between(blocks, mu_blk_th-sg_blk, mu_blk_th+sg_blk, lw=0, color="0.7", alpha=0.5, zorder=-1)
            ax_blk.set_xlim(0.5, 18.5)
            ax_blk.set_ylim((mu-3*sg).max(), (mu+3*sg).max())
            ax_blk.set_xticks(blocks)

        if ax_flg is not None:
            for b, c in worse:
                ax_flg.plot(b+1, c+1, "ow", mew=0, ms=15)
            for b, c in flagged:
                ax_flg.plot(b+1, c+1, "x", mew=2, color="tab:red", ms=10)
            im = ax_flg.imshow(column_shifts.T, origin="lower", extent=[0.5, 18.5, 0.5, len(columns)+0.5], interpolation="none", cmap="coolwarm", vmin=mu-max_departure, vmax=mu+max_departure, aspect="auto")
            ax_flg.set_xticks(range(1, len(blocks)+1))
            ax_flg.set_yticks(range(1, len(columns)+1))
            ax_flg.set_yticklabels(columns)
            cax = inset_axes(ax_flg,
                             width="20%",
                             height="5%",
                             loc="upper right",
                            #  bbox_transform=ax_flg.transAxes,
                             borderpad=0.3)
            cb = ax_flg.figure.colorbar(im, cax=cax, orientation="horizontal")
            cb.ax.xaxis.set_ticks_position("bottom")
            cb.ax.xaxis.set_label_position("bottom")
            cax.tick_params(labelsize="small")
            cb.set_label("Shift", fontsize="small")

        if ax_ccf is not None:
            for i, (b,c) in enumerate(worse):
                lag = lags[b][c]
                mu_col = numpy.nan_to_num(column_shifts[b, c])
                mask = (mu_col-7 <= lag) & (lag <= mu_col+7)
                mask_r = (mu_col-2.5 <= lag) & (lag <= mu_col+2.5)
                ax_ccf[i].axhline(ls="--", color="0.7", lw=1)
                ax_ccf[i].axvline(ls="--", color="0.7", lw=1)
                ax_ccf[i].plot(lag[mask], cc[b][c][mask], "-", color="0.2")
                ax_ccf[i].plot(lag[mask_r], cc_model[b][c](lag[mask_r]), "-", color="tab:red")
                ax_ccf[i].plot(lag[mask_r], (cc_model[b][c](lag) - cc[b][c])[mask_r], ".", color="tab:red")
                ax_ccf[i].axvline(column_shifts[b, c], ls="--", color="tab:red", lw=1)
                ax_ccf[i].axhspan(-0.02, 0.02, color="0.7", alpha=0.5, lw=0)
                ax_ccf[i].set_title(f"shift = {column_shifts[b, c]:.2f} @ ({blocks[b]},{columns[c]})", fontsize="large")
                ax_ccf[i].set_ylim(-0.1, 1.1)
                ax_ccf[i].set_xlabel("Lag (pixel)")

                if (b, c) in flagged:
                    ax_ccf[i].spines['bottom'].set_color("tab:red")
                    ax_ccf[i].spines['top'].set_color("tab:red")
                    ax_ccf[i].spines['right'].set_color("tab:red")
                    ax_ccf[i].spines['left'].set_color("tab:red")
                    ax_ccf[i].tick_params(colors="tab:red", which="both")

    return trace_cent_fixed, column_shifts, mu, sg, fiber_model


# TODO: en un frame de ciencia colapsar 100 columnas centrales y correr la deteccion de picos
# TODO: comparar con picos del fiberflat, medir shift en las mismas 100 columnas
# TODO: tener en cuenta stretching, no solo cc
# TODO: agregar informacion del fibermap en la salida de esta funcion
# TODO: independientemente de cuantas fibras se detecten, el output tiene que tener todas las fibras + flags
# TODO: agregar informacion de posicion de las fibras al fibermap, para usar como referencia
# esta funcion se corre solo una vez o con frecuencia baja
@skip_on_missing_input_path(["in_image"])
def find_peaks_auto(
    in_image: str,
    out_peaks: str,
    out_region: str = None,
    slice: int = None,
    pixel_range: List[int] = [0, 4080],
    fibers_dmin: int = 5,
    threshold: int = 1.0,
    nfibers: int = None,
    disp_axis: str = "X",
    median_box: List[int] = [1, 10],
    method: str = "hyperbolic",
    init_sigma: float = 1.0,
    display_plots: bool = False,
):
    """
    Finds the exact subpixel cross-dispersion position of a given number of fibers at a certain dispersion column on the raw CCD frame.
    If a predefined number of pixel are expected, the initial threshold value for the minimum peak height will varied until the expected number
    pixels are detected.
    If instead the number of fibers is set to 0, all peaks above the threshold peak height value will be consider as fibers without further iterations.
    The results are stored in an ASCII file for further processing.

    Parameters
    ----------
    image: string
        Name of the Continuum FITS file in which the fiber position along cross-dispersion direction will be measured
    out_peaks : string
        Name of the ASCII file in which the resulting fiber peak positions are stored
    slice: string of integer, optional with default: ''
        Traces the peaks along a given dispersion slice column number. If empty, the dispersion column with the average maximum counts will be used
    pixel_range: string of integer, optional with default: '[0,4080]'
        Defines the range of pixels along the cross-dispersion axis to be considered for the peak finding
    nfibers: string of integer > 0
        Number of fibers for which need to be identified in cross-dispersion
    disp_axies: string of float, optional  with default: 'X'
        Define the dispersion axis, either 'X', 'x', or 0 for the  x axis or 'Y', 'y', or 1 for the y axis.
    threshold: string of float or integer  > 0
        Init threshold for the peak heights to be considered as a fiber peak.
    median_box: string of integer, optional  with default: '8'
        Defines a median smoothing box along dispersion axis to  reduce effects of cosmics or bad pixels
    method: string, optional with default: 'gauss'
        Set the method to measure the peaks positions, either 'gauss' or 'hyperbolic'.
    init_sigma: string of  float, optional with default: '1.0'
        Init guess for the  sigma width (in pixels units)  for the Gaussian fitting, only used if method 'gauss' is selected
    display_plots: string of integer (0 or 1), optional  with default: 1
        Show information during the processing on the command line (0 - no, 1 - yes)

    Examples
    --------
    user:> lvmdrp image findPeaksAuto IMAGE.fits OUT_PEAKS.txt 382  method='gauss', init_sigma=1.3
    """
    # TODO: read fibermap information (with the initial position of the fibers)
    # TODO: flag saturated fibers around those initial positions
    npeaks = nfibers

    # Load Image
    img = loadImage(in_image)

    # swap axes so that the dispersion axis goes along the x axis
    if disp_axis == "X" or disp_axis == "x":
        pass
    elif disp_axis == "Y" or disp_axis == "y":
        img.swapaxes()

    # perform median filtering along the dispersion axis to clean cosmic rays
    if 0 not in median_box:
        img = img.medianImg(median_box)

    # if no slice is given find the cross-dispersion cut with the highest signal
    if slice is None:
        log.info("collapsing image along Y-axis using a median statistic")
        median_cut = img.collapseImg(
            axis="y", mode="median"
        )  # median collapse of image along cross-dispersion axis
        maximum = median_cut.max()  # get maximum value along dispersion axis
        column = maximum[2]  # pixel position of maximum value
        log.info(f"selecting {column = } to locate fibers")
        cut = img.getSlice(column, axis="y")  # extract this column from image
    else:
        column = int(slice)  # convert column to integer value
        log.info(f"selecting {column = } to locate fibers")
        cut = img.getSlice(column, axis="y")  # extract this column from image

    # find location of peaks (local maxima) either above a fixed threshold or to reach a fixed number of peaks
    log.info("locating fibers")
    pixels, _, peaks = cut.findPeaks(
        pix_range=pixel_range, min_dwave=fibers_dmin, threshold=threshold, npeaks=npeaks
    )
    log.info(f"found {len(pixels)} fibers")

    # find the subpixel centroids of the peaks from the central 3 pixels using either a hyperbolic approximation
    # or perform a leastsq fit with a Gaussian
    log.info("refining fiber location")
    centers = cut.measure_centroids(pixels, method, init_sigma, threshold=0, max_diff=1.0)[0]
    # round the subpixel peak positions to their nearest integer value
    round_cent = numpy.round(centers).astype(int)
    log.info(f"final number of fibers found {len(round_cent)}")

    # write number of peaks and their position
    log.info(f"writing {os.path.basename(out_peaks)}")
    columns = [
        pyfits.Column(name="FIBER", format="I", array=numpy.arange(centers.size)),
        pyfits.Column(name="PIXEL", format="I", array=round_cent),
        pyfits.Column(name="SUBPIX", format="D", array=centers),
        pyfits.Column(name="QUALITY", format="I", array=numpy.zeros_like(centers)),
    ]
    table = pyfits.BinTableHDU().from_columns(columns)
    table.header["XPIX"] = (column, "X coordinate of the fibers [pix]")
    hdu_list = pyfits.HDUList([pyfits.PrimaryHDU(header=img._header), table])
    hdu_list.writeto(out_peaks, overwrite=True)
    # write .reg file for ds9
    if out_region is not None:
        with open(out_region, "w") as reg_out:
            reg_out.write("# Region file format: DS9 version 4.1\n")
            reg_out.write(
                'global color=green dashlist=8 3 width=1 font="helvetica 10 normal roman" select=1 highlite=1 dash=0 fixed=0 edit=1 move=1 delete=1 include=1 source=1\n'
            )
            reg_out.write("physical\n")
            for i in range(len(centers)):
                reg_out.write(
                    "# text(%.4f,%.4f) text={%i, %i}\n"
                    % (column+1, centers[i]+1, i + 1, round_cent[i])
                )
        # with open(out_region.replace(".reg", ".txt"), "w") as txt_out:
        #     for i in range(len(centers)-1, -1, -1):
        #         txt_out.write("%i %i\n" % (i + 1, round_cent[i]))

    # plot figure
    fig, ax = create_subplots(to_display=display_plots, figsize=(15, 10))
    ax.step(cut._pixels, cut._data, "-k", lw=1, where="mid")
    ax.plot(pixels, peaks, "o", color="tab:red", mew=0, ms=5)
    ax.plot(
        centers,
        numpy.ones(len(centers)) * bn.nanmax(peaks) * 0.5,
        "x",
        mew=1,
        ms=7,
        color="tab:blue",
    )
    ax.set_xlabel("cross-dispersion axis (pix)")
    ax.set_ylabel("fiber profile")
    save_fig(
        fig,
        product_path=out_peaks,
        to_display=display_plots,
        figure_path="qa",
        label=None,
    )


# TODO: guardar tabla con los pixeles usados en el trazado (antes del fitting)
# TODO: guardar polinomio evaluado (con buen muestreo)
# TODO: graficar los coeficientes versus los puntos usados en el ajuste polinomial
def trace_peaks(
    in_image: str,
    out_trace: str,
    in_peaks: str = None,
    ref_column: int = 2000,
    correct_ref: bool = False,
    write_trace_data: bool = False,
    disp_axis: str = "X",
    method: str = "gauss",
    median_box: int = 10,
    median_cross: int = 1,
    steps: int = 30,
    coadd: int = 5,
    poly_disp: int = 6,
    init_sigma: float = 1.0,
    threshold: float = 0.5,
    max_diff: int = 1,
    display_plots: bool = True,
):
    """
    Traces the peaks of fibers along the dispersion axis. The peaks at a specific dispersion
    column had to be determined before. Two scheme of measuring the subpixel peak positionare
    available: A hyperbolic approximation or fitting a Gaussian profile to the brightest
    3 pixels of a peak. In both cases the resulting fiber traces along the dispersion axis are
    smoothed by modelling it with a polynomial function.

    Parameters
    ----------
    image: string
        Name of the Continuum exposure FITS file  used to trace the fibre positions
    peaks_file : string
        Name of peaks file containing previously estimated peak position for a certain cross-disperion profile at a specific dispersion column
    trace_out: string
        Name of the  FITS file in which the trace mask will be stored
    disp_axis: string of float, optional  with default: 'X'
        Define the dispersion axis, either 'X','x', or 0 for the  x axis or 'Y','y', or 1 for the y axis.
    method: string, optional with default: 'gauss'
        Set the method to measure the peaks positions, either 'gauss' or 'hyperbolic'.
    median_box: string of integer, optional  with default: '7'
        Set a median box size for a median filtering in cross-dispersion direction (reduces artifiacts)
    steps : string of int, optional with default :'30'
        Steps in dispersions direction for which to measure the cross-dispersion fibre positions (saves times)
    coadd: string of integer, optional with default: '30'
        Coadd number of pixels in dispersion direction to increase the S/N of the data
    poly_disp: string of integer, optional with default: '-6'
        Order of the polynomial used to smooth the measured peak position along dispersion axis (positiv: normal polynomial, negative: Legandre polynomial)
    init_sigma: string of float, optional with default: '1.0'
        Initial guess for the width of the Gaussian profiles to measure the peak positions (only used in with method 'gauss')
    threshold: string of float, optional  with default: '100.0'
        Minimum contrast between peak height and the adjacent continuuml counts to be considered as a good measurement
    max_diff: string of float, optional with default: '1.0'
        Maximum difference between the peak position of each fiber in adjacent measurements (steps) along  dispersion direction
    verbose: string of integer (0 or 1), optional  with default: 1
        Show information during the processing on the command line (0 - no, 1 - yes)

    Examples
    --------
    user:> lvmdrp image tracePeaks IMAGE.fits OUT_PEAKS.txt x method=gauss steps=40 coadd=20 smooth_poly=-8
    """

    # load continuum image  from file
    log.info(f"using flat image {os.path.basename(in_image)} for tracing")
    img = loadImage(in_image)
    img.setData(data=numpy.nan_to_num(img._data), error=numpy.nan_to_num(img._error))

    # orient image so that the cross-dispersion is along the first and the dispersion is along the second array axis
    if disp_axis == "X" or disp_axis == "x":
        pass
    elif disp_axis == "Y" or disp_axis == "y":
        img.swapaxes()

    dim = img.getDim()
    # perform median filtering along the dispersion axis to clean cosmic rays
    if median_box != 0 or median_cross != 0:
        median_box = max(median_box, 1)
        median_cross = max(median_cross, 1)
        img = img.medianImg((median_cross, median_box))

    # coadd images along the dispersion axis to increase the S/N of the peaks
    if coadd != 0:
        coadd_kernel = numpy.ones(
            (1, coadd), dtype="uint8"
        )  # create convolution kernel array for coaddition
        img = img.convolveImg(coadd_kernel)  # perform convolution to coadd the signal
        threshold = (
            threshold * coadd
        )  # adjust the minimum contrast threshold for the peaks

    # load the initial positions of the fibers at a certain column
    if in_peaks is None:
        # read slitmap extension
        slitmap = img.getSlitmap()
        slitmap = slitmap[slitmap["spectrographid"] == int(img._header["SPEC"][-1])]

        channel = img._header["CCD"][0]
        positions = slitmap[f"ypix_{channel}"]
        fibers = positions.size

        # correct reference fiber positions
        profile = img.getSlice(ref_column, axis="y")._data
        if correct_ref:
            ypix = numpy.arange(profile.size)
            guess_heights = numpy.ones_like(positions) * bn.nanmax(profile)
            ref_profile = _spec_from_lines(positions, sigma=1.2, wavelength=ypix, heights=guess_heights)
            log.info(f"correcting guess positions for column {ref_column}")
            cc, bhat, mhat = _cross_match(
                ref_spec=ref_profile,
                obs_spec=profile,
                stretch_factors=numpy.linspace(0.7,1.3,5000),
                shift_range=[-100, 100])
            log.info(f"stretch factor: {mhat:.3f}, shift: {bhat:.3f}")
            positions = positions * mhat + bhat
        # set mask
        fibers_status = slitmap["fibstatus"]
        bad_fibers = (fibers_status == 1) | (profile[positions.astype(int)] < threshold)
        good_fibers = numpy.where(numpy.logical_not(bad_fibers))[0]
    else:
        ref_column, _, _, positions, bad_fibers = _read_fiber_ypix(in_peaks)
        fibers = positions.size
        good_fibers = numpy.where(numpy.logical_not(bad_fibers))[0]

    # create empty trace mask for the image
    trace = TraceMask()
    trace.createEmpty(data_dim=(fibers, dim[1]))
    trace.setFibers(fibers)
    trace._good_fibers = good_fibers
    # add the positions of the previous identified peaks
    trace.setSlice(
        ref_column, axis="y", data=positions, mask=numpy.zeros(len(positions), dtype="bool")
    )

    # select cross-dispersion ref_column for the measurements of the peaks
    # TODO: fix this mess with the steps
    first = numpy.arange(ref_column - 1, -1, -1)
    select_first = first % steps == 0
    second = numpy.arange(ref_column + 1, dim[1], 1)
    select_second = second % steps == 0
    # iterate towards index 0 along dispersion axis
    log.info("tracing fibers along dispersion axis")
    iterator = tqdm(
        first[select_first],
        total=select_first.sum(),
        desc=f"tracing fiber left from pixel {ref_column}",
        ascii=True,
        unit="pixel",
    )
    for i in iterator:
        cut_iter = img.getSlice(i, axis="y")  # extract cross-dispersion ref_column
        # infer pixel position of the previous ref_column
        # log.info(f"counter: {i}")
        if i == first[select_first][0]:
            pix = numpy.round(trace.getData()[0][:, ref_column]).astype("int16")
        else:
            pix = numpy.round(trace.getData()[0][:, i + steps]).astype("int16")

        # measure the peaks for the ref_column and store it in the trace
        centers = cut_iter.measure_centroids(pix, method, init_sigma, threshold=threshold, max_diff=float(max_diff))
        trace.setSlice(i, axis="y", data=centers[0], mask=centers[1])

    # iterate towards the last index along dispersion axis
    iterator = tqdm(
        second[select_second],
        total=select_second.sum(),
        desc=f"tracing fiber right from pixel {ref_column}",
        ascii=True,
        unit="pixel",
    )
    for i in iterator:
        cut_iter = img.getSlice(i, axis="y")  # extract cross-dispersion ref_column
        # infer pixel position of the previous ref_column
        if i == second[select_second][0]:
            pix = numpy.round(trace.getData()[0][:, ref_column]).astype("int16")
        else:
            pix = numpy.round(trace.getData()[0][:, i - steps]).astype("int16")

        # measure the peaks for the ref_column and store it in the trace
        centers = cut_iter.measure_centroids(
            pix, method, init_sigma, threshold=threshold, max_diff=float(max_diff)
        )
        trace.setSlice(i, axis="y", data=centers[0], mask=centers[1])

    # define trace data before polynomial smoothing
    trace_data = copy(trace)

    # mask zeros and data outside threshold and max_diff
    trace._mask |= (trace._data <= 0)
    # smooth all trace by a polynomial
    log.info(f"fitting trace with {numpy.abs(poly_disp)}-deg polynomial")
    table, table_poly, table_poly_all = trace.fit_polynomial(poly_disp, poly_kind="poly")
    # set bad fibers in trace mask
    trace._mask[bad_fibers] = True

    if write_trace_data:
        _create_trace_regions(out_trace, table, table_poly, table_poly_all, display_plots=display_plots)

    # linearly interpolate coefficients at masked fibers
    log.info(f"interpolating coefficients at {bad_fibers.sum()} masked fibers")
    x_pixels = numpy.arange(trace._data.shape[1])
    y_pixels = numpy.arange(trace._fibers)
    for column in range(trace._data.shape[1]):
        mask = trace._mask[:, column]
        for order in range(trace._coeffs.shape[1]):
            trace._coeffs[mask, order] = numpy.interp(y_pixels[mask], y_pixels[~mask], trace._coeffs[~mask, order])
    # evaluate trace at interpolated fibers
    for ifiber in y_pixels[bad_fibers]:
        poly = numpy.polynomial.Polynomial(trace._coeffs[ifiber, :])
        trace._data[ifiber, :] = poly(x_pixels)

    # create new header
    log.info(f"writing output trace at {os.path.basename(out_trace)}")
    new_header = img._header.copy()
    new_header["IMAGETYP"] = "trace"
    trace.setHeader(new_header)
    # write trace mask to file
    trace.writeFitsData(out_trace)

    # plot traces and data used in the fitting
    log.info("plotting traces and data used in the fitting")
    pix_ranges = [(0, 300), (1900, 2200), (3700, trace._data.shape[1])]
    fig, axs = plt.subplots(1, len(pix_ranges), figsize=(5 * len(pix_ranges), 10), sharey=True)

    figtitle = os.path.basename(out_trace.replace(".fits", ""))
    fig.suptitle(f"{figtitle}", size="large")

    img.apply_pixelmask()
    fiberflat_data = img._data

    pixels = numpy.arange(trace_data._data.shape[1])
    mask = (trace_data._data != 0).sum(axis=0).astype(bool)
    x = numpy.tile(pixels[mask], trace_data._fibers)
    y = trace_data._data[:, mask].flatten()

    for i, pix_range in enumerate(pix_ranges):
        axs[i].scatter(x, y, c="r", s=10)

        norm = simple_norm(fiberflat_data, stretch="asinh")
        axs[i].imshow(fiberflat_data, norm=norm, origin="lower", cmap="binary_r")

        for ifiber in range(trace._fibers):
            fiber = trace.getSpec(ifiber)
            axs[i].plot(fiber._pixels, fiber._data, color=plt.cm.rainbow(ifiber/trace._fibers), lw=0.5)

        axs[i].set_xlim(*pix_range)
        axs[i].set_ylim(3500, 4100)

    fig.tight_layout()
    save_fig(
        fig,
        product_path=out_trace,
        to_display=display_plots,
        figure_path="qa",
        label="traces",
    )

    return trace_data, trace


def subtract_straylight(
    in_image: str,
    in_cent_trace: str,
    out_image: str,
    out_stray: str = None,
    select_nrows: int = 5,
    margin: int = 7,
    nsigma: float = 3.0,
    n_knots_x: int = 70,
    n_knots_y: int = 70,
    lam_x: float = 1000,
    lam_y: float = 1000,
    niter: int = 5,
    use_weights: bool = False,
    median_box: int|None = None,
    display_plots: bool = False,
) -> Tuple[Image, Image, Image]:
    """Subtracts diffuse background (stray light) from a raw 2D image using inter-fiber regions.

    The function masks out fiber traces using a trace mask, estimates the background
    from the remaining pixels (between fibers and optionally at the top/bottom of the CCD),
    fits a smooth 2D spline to this background, and subtracts it from the original image.

    Parameters
    ----------
    in_image : str
        Path to the input FITS image from which stray light will be subtracted.
    in_cent_trace : str
        Path to the FITS file containing the fiber trace mask.
    out_image : str
        Path to the output FITS file for the stray-light-subtracted image.
    out_stray : str, optional
        Path to the output FITS file for the stray light model (default: None).
    select_nrows : int or tuple of int, optional
        Number of rows at the top and bottom of the CCD to use for background estimation
        (default: 20).
    margin : int, optional
        Number of pixels to skip before/after fiber centroids (default: 7).
    nsigma : float, optional
        Sigma threshold for clipping outlier bins, (default: 5.0).
    clip : tuple[float,float] | None, optional
        Valid range of values, out of which data will be clipped, (default: (0.0, None))
    median_box : int, optional
        Width of the median filter along the dispersion axis (default: None).
    display_plots : bool, optional
        If True, display diagnostic plots (default: False).

    Returns
    -------
    img_median : Image
        Median-filtered version of the input image.
    img_stray : Image
        Fitted stray light background model.
    img_out : Image
        Stray-light-subtracted image.
    """
    # load image data
    log.info(f"using image {os.path.basename(in_image)} for stray light subtraction")
    img = loadImage(in_image)

    # smooth image along dispersion axis with a median filter excluded NaN values
    if median_box is not None:
        log.info(f"median filtering image along dispersion axis with a median filter of width {median_box}")
        median_box = (1, max(1, median_box))
        img_median = img.replaceMaskMedian(*median_box, replace_error=None)
        img_median._data = numpy.nan_to_num(img_median._data)
        img_median = img_median.medianImg(median_box)
    else:
        img_median = copy(img)

    # load trace mask
    log.info(f"using centroids trace {os.path.basename(in_cent_trace)} to mask fibers")
    trace_mask = TraceMask.from_file(in_cent_trace)

    # update mask
    if img_median._mask is None:
        img_median._mask = numpy.zeros(img_median._data.shape, dtype=bool)
    img_median._mask = img_median._mask | numpy.isnan(img_median._data) | numpy.isinf(img_median._data) | (img_median._data == 0)

    log.info(f"binning with parameters: {margin = }, {select_nrows = }")
    strips, _, _ = img_median.straylight_binning(trace_mask, y_margin=margin, nrows=select_nrows, return_bins=False)

    log.info(
        f"fitting straylight with parameters: "
        f"n_knots = {n_knots_x, n_knots_y}, "
        f"lambdas = {lam_x, lam_y}, "
        f"{nsigma = }, {niter = }, "
        f"{use_weights = }"
        )
    fig, axs = create_straylight_axes(img_median, len(strips))
    img_stray = img_median.fit_straylight(
        strips, n_knots_x=n_knots_x, n_knots_y=n_knots_y,
        lam_x=lam_x, lam_y=lam_y,
        nsigma=nsigma, niter=niter,
        use_weights=use_weights, axs=axs)

    # subtract smoothed background signal from original image
    log.info("subtracting the smoothed background signal from the original image")
    img_out = copy(img)
    img_out.setData(data=img._data-img_stray._data)

    # include header and write out file
    log.info(f"writing stray light subtracted image to {os.path.basename(out_image)}")
    img_out.writeFitsData(out_image)

    # plot results: polyomial fitting & smoothing, both with masked regions on
    save_fig(fig, product_path=out_image, to_display=display_plots, figure_path="qa", label="straylight_model", dpi=100, transparent=False)

    # write out stray light image
    if out_stray is not None:
        log.info(f"writing stray light image to {os.path.basename(out_stray)}")
        img_stray.writeFitsData(out_stray)
        # masked = img_median._data.copy()
        # masked[img_median._mask] = numpy.nan
        # hdus = pyfits.HDUList()
        # hdus.append(pyfits.PrimaryHDU(img_stray._data, header=img._header))
        # hdus.append(pyfits.ImageHDU(img_out._data, name="CLEANED"))
        # hdus.append(pyfits.ImageHDU(masked, name="MASKED"))
        # hdus.append(pyfits.ImageHDU(img_stray._data, name="SPLINE"))
        # hdus.writeto(out_stray, overwrite=True)

    return img_median, img_stray, img_out

def traceFWHM_drp(
    in_image,
    in_trace,
    out_fwhm,
    disp_axis="X",
    blocks="20",
    steps="100",
    coadd="10",
    median_box="10",
    median_cross="1",
    poly_disp="5",
    poly_kind="poly",
    threshold_flux="50.0",
    init_fwhm="2.0",
    clip="",
    parallel="auto",
):
    """
    Measures the FWHM of the cross-dispersion fiber profile across the CCD.  It assumes that the profiles have a Gaussian shape and that the width  is CONSTANT for
    a BLOCK of fibers in cross-dispersion direction.  If the FITS image contains an extension with the error, the error frame will be taken into account in the Gaussian fitting.
    To increase the speed only the cross-dispersion profiles at certain position along the dispersion axis with a certain distance (steps)
    in pixels are modelled. The FWHM are then extrapolate by fitting a polynomial of given order along the dispersion axis.

    Parameters
    ----------
    image: string
        Name of the Continuum FITS image from which the fiber profile width should be estimate.
    trace: string
        Name of the  FITS file representing the trace mask of the fibers
    fwhm_out: string
        Name of the FITS file in which the FWHM trace image will be stored
    disp_axis: string of float, optional  with default: 'X'
        Define the dispersion axis, either 'X','x', or 0 for the  x axis or 'Y','y', or 1 for the y axis.
    blocks: string of integer, optional  with default: '20'
        Number of fiber blocks that are modelled simultaneously with the same FWHM in cross-dispersion direction.
        The actual number of fibers per block is roughly the total number of fibers divided by the number of blocks.
    steps : string of int, optional with default :'100'
        Steps in dispersions direction columns to measure the cross-dispersion fibre positions
    coadd: string of integer, optional with default: '10'
        Coadd number of pixels in dispersion direction to increase the S/N of the data
    poly_disp: string of integer, optional with default: '5'
        Order of the polynomial used to extrapolate the FWHM  values along dispersion direction for each block
        (positiv: normal polynomial, negativ: Legandre polynomial)
    poly_kind : string, optional with default: 'poly'
        the type of polynomial to use when extrapolating the FWHM
    threshold_flux: sting of float, optional with default: '50.0'
        Minimum integrated counts for a valid fiber per dispersion element
    init_fwhm: string of float, optional with default: '2.0'
        Initial guess of the cross-dispersion fiber FWHM
    clip: string of two comma separated floats, optional with default: ''
        Minimum and maximum number of FWHM in the resulting FWHM trace image. If some value are below or above
        the given limits they are replaced by those limits.
    parallel: either string of integer (>0) or  'auto', optional with default: 'auto'
        Number of CPU cores used in parallel for the computation. If set to auto, the maximum number of CPUs
        for the given system is used.

    Examples
    --------
    user:> lvmdrp image traceFWHM IMAGE.fits TRACE.fits FWHM.fits x blocks=32 steps=50 poly_disp=20 clip=2,6 parallel=2
    """

    # convert input parameters to proper type
    steps = int(steps)
    blocks = int(blocks)
    poly_disp = int(poly_disp)
    init_fwhm = float(init_fwhm)
    coadd = int(coadd)
    median_box, median_cross = int(median_box), int(median_cross)
    threshold_flux = float(threshold_flux)
    if clip != "":
        clip = clip.split(",")
        clip = [float(clip[0]), float(clip[1])]
    else:
        clip = None

    # load image data
    img = loadImage(in_image)
    img.setData(data=numpy.nan_to_num(img._data), error=numpy.nan_to_num(img._error))

    # median_box, median_cross = 10, 1
    if median_box != 0 or median_cross != 0:
        median_box = max(median_box, 1)
        median_cross = max(median_cross, 1)
        img = img.medianImg((median_cross, median_box))

    img._mask[...] = False

    # plt.figure(figsize=(20,10))
    # plt.plot(img.getSlice(1300, axis="y")._error.tolist(), lw=0.6, color="0.7")
    # plt.plot(img.getSlice(1200, axis="y")._error.tolist(), lw=1)
    # plt.show()
    # return

    # orient image so that the cross-dispersion is along the first and the dispersion is along the second array axis
    if disp_axis == "X" or disp_axis == "x":
        pass
    elif disp_axis == "Y" or disp_axis == "y":
        img.swapaxes()
    dim = img.getDim()

    # coadd images along the dispersion axis to increase the S/N of the peaks
    if coadd != 0:
        coadd_kernel = numpy.ones(
            (1, coadd), dtype="uint8"
        )  # create convolution kernel array for coaddition
        img = img.convolveImg(coadd_kernel)  # perform convolution to coadd the signal
        threshold_flux = (
            threshold_flux * coadd
        )  # adjust threshold flux to the coadded signal

    # load trace
    trace_mask = TraceMask()
    trace_mask.loadFitsData(in_trace)

    orig_trace = copy(trace_mask)
    trace_mask._mask[...] = False

    # create a trace mask for the image
    traceFWHM = TraceMask()

    # define the cross-dispersion slices to be modelled with Gaussian profiles
    axis = numpy.arange(dim[1])
    select_steps = axis % steps == 0
    select_steps[-1] = True

    if parallel == "auto":
        fragments = multiprocessing.cpu_count()
    else:
        fragments = int(parallel)
    if fragments > 1:
        split_img = img.split(fragments, axis="X")
        split_trace = trace_mask.split(fragments, axis="X")
        pool = Pool()
        threads = []
        fwhm = []
        mask = []
        select = numpy.array_split(select_steps, fragments)
        for i in range(fragments):
            threads.append(
                pool.apply_async(
                    split_img[i].traceFWHM,
                    (
                        select[i],
                        split_trace[i],
                        blocks,
                        init_fwhm,
                        threshold_flux,
                        dim[0],
                    ),
                )
            )

        for i in range(fragments):
            result = threads[i].get()
            fwhm.append(result[0])
            mask.append(result[1])

        pool.close()
        pool.join()
        traceFWHM = TraceMask(data=numpy.concatenate(fwhm, axis=1), mask=numpy.concatenate(mask, axis=1))
    else:
        fwhm, mask = img.traceFWHM(select_steps, trace_mask, blocks, init_fwhm, threshold_flux, max_pix=dim[0])

    for ifiber in range(orig_trace._fibers):
        if orig_trace._mask[ifiber].all():
            continue
        good_pix = (~mask[ifiber]) & (~numpy.isnan(fwhm[ifiber])) & (fwhm[ifiber] != 0.0) & ((clip[0]<fwhm[ifiber]) & (fwhm[ifiber]<clip[1]))
        f_data = interpolate.interp1d(axis[good_pix], fwhm[ifiber, good_pix], kind="linear", bounds_error=False, fill_value="extrapolate")
        f_mask = interpolate.interp1d(axis[good_pix], mask[ifiber, good_pix], kind="nearest", bounds_error=False, fill_value=0)
        fwhm[ifiber] = f_data(axis)
        mask[ifiber] = f_mask(axis).astype(bool)


    traceFWHM = TraceMask(data=fwhm, mask=mask | orig_trace._mask)

    # smooth the FWHM trace with a polynomial fit along dispersion axis (uncertain pixels are not used)
    # traceFWHM.fit_polynomial(deg=poly_disp, poly_kind=poly_kind, clip=clip)

    # write out FWHM trace to FITS file
    traceFWHM.writeFitsData(out_fwhm)

    return fwhm[:, select_steps], mask[:, select_steps]


# TODO: suggestion from Oleg: test a voigt profile for the flux extraction
# it might be better in dealing with cross-talk
# TODO:
# * define lvm-frame ancillary product to replace for out_rss
@skip_on_missing_input_path(["in_image", "in_trace"])
def extract_spectra(
    in_image: str,
    out_rss: str,
    in_trace: str,
    in_sigma: str = None,
    in_model: str = None,
    in_acorr: str = None,
    assume_thermal_shift: float = None,
    columns: List[int] = [500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000],
    column_width: int = 100,
    method: str = "optimal",
    aperture: int = 3,
    fwhm: float = 2.5,
    disp_axis: str = "X",
    replace_error: float = 1.0e10,
    display_plots: bool = False,
    parallel: str|int = 0,
):
    """
    Extracts the flux for each fiber along the dispersion direction which is written into an RSS FITS file format.
    Either a simple aperture or an optimal extraction scheme may be used.
    In the optimal extraction scheme each cross-dispersion profile is fitted with independent Gaussian for each fiber where
    the position and fwhm is fixed according to the input parameters. This allows for a linear fitting scheme where only the fluxes per fiber
    are the only free parameter.

    Parameters
    --------------
    image: string
                    Name of the Continuum FITS image from which the fiber profile width should be estimate.
    trace: string
                    Name of the  FITS file representing the trace mask of the fibers
    out_rss: string
                    Name of the extracted RSS FITS file
    method: string, optional with default: 'optimal'
                    Available methods are either
                    1. 'optimal': using Gaussian profile fitting to extract the flux. The fwhm parameter needs to be set properly
                    2. 'aperture': simple aperture extraction. The aperture parameter needs to be set as desired
    aperture: string of integer (>0), optional with default: '7'
                    Size of the aperture around the peak position in cross-dispersion direction as used to integrate the flux.
                    Only used if method is set to 'aperture' otherwise this parameter is ignored.
    fwhm: string or string of float, optional with default: '2.5'
                    Set the FWHM in case of the Gaussian profile fitting in optimal method. Either a signle value or the name of a fits file containing
                    a spatially resolved FWHM map is provided. Only used if method is set to 'optimal', otherwise this parameter is ignored.
    disp_axis: string of float, optional  with default: 'X'
                    Define the dispersion axis, either 'X','x', or 0 for the  x axis or 'Y','y', or 1 for the y axis.
    parallel: either string of integer (>0) or  'auto', optional with default: 0
            Number of CPU cores used in parallel for the computation. If set to auto, the maximum number of CPUs
            for the given system is used.

    Examples
    ----------------
    user:> lvmdrp image extractSpec IMAGE.fits TRACE.fits RSS.fits optimal fwhm=FWHM.fits
    """

    if method == 'optimal':
        log.info(f"extracting fiber spectra using fiber profile fitting from {os.path.basename(in_image)}")
    else:
        log.info(f"extraction using aperture of {aperture} pixels")

    img = loadImage(in_image)
    mjd = img._header["SMJD"]
    camera = img._header["CCD"]
    expnum = img._header["EXPOSURE"]


    # orient image so that the cross-dispersion is along the first and the dispersion is along the second array axis
    if disp_axis == "X" or disp_axis == "x":
        pass
    elif disp_axis == "Y" or disp_axis == "y":
        img.swapaxes()

    trace_mask = TraceMask.from_file(in_trace)

    # check if fwhm trace is given and exists
    if in_sigma is None or not os.path.isfile(in_sigma):
        trace_sigma = TraceMask()
        trace_sigma.setData(data=numpy.ones(trace_mask._data.shape) * float(fwhm) / 2.354)
        trace_sigma._coeffs = numpy.ones((trace_mask._data.shape[0], 1)) * float(fwhm) / 2.354
    else:
        trace_sigma = TraceMask.from_file(in_sigma)

    # load fiber model if given
    if in_model is not None and os.path.isfile(in_model):
        fiber_model = loadImage(in_model)
    else:
        fiber_model = None

    fig = plt.figure(figsize=(15, 4*4), layout="constrained")
    fig.subplots_adjust(hspace=0.5)
    fig.suptitle(f"Thermal fiber shifts for {mjd = }, {camera = }, {expnum = }", fontsize="x-large")
    gs = GridSpec(4, 15, figure=fig)
    # plot shifts versus colunms
    ax_col = fig.add_subplot(gs[0, :])
    ax_col.set_title("Concensus of fiber trace positions vs columns", loc="left")
    ax_col.axhline(ls="--", lw=1, color="0.7")
    ax_col.set_xlabel("Columns (pixel)")
    ax_col.set_ylabel("Shift (pixel)")
    # plot shifts versus fiber blocks
    ax_blk = fig.add_subplot(gs[1, :])
    ax_blk.set_title("Consensus of fiber trace positions vs fiber block", loc="left")
    ax_blk.axhline(ls="--", lw=1, color="0.7")
    ax_blk.set_xlabel("Block ID")
    ax_blk.set_ylabel("Shift (pixel)")
    # plot shifts map
    ax_flg = fig.add_subplot(gs[2, :])
    ax_flg.set_title("Flagged measurements", loc="left")
    ax_flg.set_xlabel("Block ID")
    ax_flg.set_ylabel("Column (pixel)")
    ax_ccs = [fig.add_subplot(gs[3, i*3:(i+1)*3]) for i in range(5)]
    ax_ccs[0].set_ylabel("Normalized CCF")

    # fix centroids for thermal shifts
    if assume_thermal_shift is not None:
        log.info(f"assuming fiber thermal shift {assume_thermal_shift:.4f}")
        median_shift = assume_thermal_shift
        trace_mask._data += median_shift
    else:
        log.info(f"measuring fiber thermal shifts @ columns: {','.join(map(str, columns))}")
        trace_mask._slitmap[f"ypix_{camera[0]}"] = trace_mask._slitmap[f"ypix_{camera[0]}"].astype("float32")

        trace_mask, _, median_shift, _, _ = _fix_fiber_thermal_shifts(img, trace_mask, trace_sigma,
                                                                        fiber_model=fiber_model,
                                                                        trace_amp=10000,
                                                                        columns=columns,
                                                                        column_width=column_width,
                                                                        shift_range=[-3, 3],
                                                                        per_block=True,
                                                                        axs={"column": ax_col, "block": ax_blk, "flagged": ax_flg, "ccf": ax_ccs})

        save_fig(fig, product_path=out_rss, to_display=display_plots, figure_path="qa", label="fiber_thermal_shifts")

    if method == "optimal":
        # set up parallel run
        if parallel == "auto":
            fragments = multiprocessing.cpu_count()
        else:
            fragments = int(parallel)

        # run extraction algorithm
        if fragments > 1:
            split_img = img.split(fragments)
            split_trace = trace_mask.split(fragments)
            split_fwhm = trace_sigma.split(fragments)
            pool = Pool()
            threads = []
            data = []
            error = []
            mask = []
            for i in range(fragments):
                threads.append(
                    pool.apply_async(
                        split_img[i].extractSpecOptimal, (split_trace[i], split_fwhm[i])
                    )
                )
            for i in range(fragments):
                result = threads[i].get()
                data.append(result[0])
                error.append(result[1])
                mask.append(result[2])
            pool.close()
            pool.join()
            data = numpy.concatenate(data, axis=1)
            if error[0] is not None:
                error = numpy.concatenate(error, axis=1)
            else:
                error = None
            if mask[0] is not None:
                mask = numpy.concatenate(mask, axis=1)
            else:
                mask = None
        else:
            with Timer(name="extract optimal", logger=log.info):
                (data, error, mask) = img.extractSpecOptimal(trace_mask, trace_sigma, plot_fig=display_plots)
    elif method == "aperture":
        trace_sigma = None

        (data, error, mask) = img.extractSpecAperture(trace_mask, aperture)

        # apply aperture correction given in in_acorr
        if in_acorr is not None and os.path.isfile(in_acorr):
            log.info(f"applying aperture correction in {os.path.basename(in_acorr)}")
            acorr = loadImage(in_acorr)
            data = data * acorr._data
            if error is not None:
                error = error * acorr._data
        else:
            log.warning("no aperture correction applied")
            img.add_header_comment("no aperture correction applied")

    # mask non-exposed standard fibers
    slitmap = img.getSlitmap()
    select_spec = slitmap["spectrographid"] == int(img._header["SPEC"][-1])
    slitmap_spec = slitmap[select_spec]
    # mask fibers that are not exposed
    # TODO: use the more reliable image method get_exposed_std once is merged from addqa branch
    exposed_std = _exposed_std_fibers(img._header)
    if exposed_std is not None:
        mask |= (~(numpy.isin(slitmap_spec["orig_ifulabel"], exposed_std))&((slitmap_spec["telescope"] == "Spec")))[:, None]

    # mask broken fibers
    mask |= (slitmap_spec["fibstatus"] == 1)[:, None]

    # propagate thermal shift to slitmap
    channel = camera[0]
    slitmap[f"ypix_{channel}"] = slitmap[f"ypix_{channel}"].astype("float32")
    slitmap[f"ypix_{channel}"][select_spec] = trace_mask._slitmap[f"ypix_{channel}"][select_spec]
    # propagate bad fibers to slitmap
    slitmap_spec["fibstatus"][mask.all(axis=1)] = 5
    slitmap["fibstatus"][select_spec] = slitmap_spec["fibstatus"]

    if error is not None:
        error[mask] = replace_error
    rss = RSS(
        data=data,
        mask=mask,
        error=error,
        good_fibers=trace_mask._good_fibers,
        cent_trace=trace_mask,
        width_trace=trace_sigma,
        header=img.getHeader(),
        slitmap=slitmap
    )
    rss.setHdrValue("NAXIS2", data.shape[0])
    rss.setHdrValue("NAXIS1", data.shape[1])
    rss.setHdrValue("DISPAXIS", 1, "axis of spectral dispersion")
    rss.setHdrValue(f"HIERARCH {camera.upper()} FIBER SHIFT", numpy.round(median_shift, 4), "median fiber shift [pix]")
    rss.setHdrValue(f"HIERARCH {camera.upper()} FIBER CENT_MIN", numpy.round(bn.nanmin(trace_mask._data),4), "min. fiber centroid [pix]")
    rss.setHdrValue(f"HIERARCH {camera.upper()} FIBER CENT_MAX", numpy.round(bn.nanmax(trace_mask._data),4), "max. fiber centroid [pix]")
    rss.setHdrValue(f"HIERARCH {camera.upper()} FIBER CENT_AVG", numpy.round(bn.nanmean(trace_mask._data),4), "avg. fiber centroid [pix]")
    rss.setHdrValue(f"HIERARCH {camera.upper()} FIBER CENT_STD", numpy.round(bn.nanstd(trace_mask._data),4), "stddev. fiber centroid [pix]")
    if method == "optimal":
        rss.setHdrValue(f"HIERARCH {camera.upper()} FIBER WIDTH_MIN", numpy.round(bn.nanmin(trace_sigma._data),4), "min. fiber width [pix]")
        rss.setHdrValue(f"HIERARCH {camera.upper()} FIBER WIDTH_MAX", numpy.round(bn.nanmax(trace_sigma._data),4), "max. fiber width [pix]")
        rss.setHdrValue(f"HIERARCH {camera.upper()} FIBER WIDTH_AVG", numpy.round(bn.nanmean(trace_sigma._data),4), "avg. fiber width [pix]")
        rss.setHdrValue(f"HIERARCH {camera.upper()} FIBER WIDTH_STD", numpy.round(bn.nanstd(trace_sigma._data),4), "stddev. fiber width [pix]")

    rss.add_header_comment(f"{in_trace}, fiber centroids used for {camera}")
    rss.add_header_comment(f"{in_sigma}, fiber width (FWHM) used for {camera}")
    rss.add_header_comment(f"{in_model}, fiber model used for {camera}")
    rss.add_header_comment(f"{in_acorr}, fiber aperture correction used for {camera}")
    for kind, path in (("CENT", in_trace), ("WIDT", in_sigma), ("MODL", in_model), ("ACOR", in_acorr)):
        record_input(rss._header, kind, camera, path)

    # create error propagation plot
    fig = plt.figure(figsize=(15, 5), layout="constrained")
    gs = GridSpec(1, 14, figure=fig)

    ax_1 = fig.add_subplot(gs[0, :-4])
    ax_2 = fig.add_subplot(gs[0, -4:])

    plot_error(frame=rss, axs=[ax_1, ax_2], counts_threshold=(3000, 60000), labels=True)
    save_fig(fig, product_path=out_rss, to_display=display_plots, figure_path="qa", label="extracted_error")

    # save extracted RSS
    log.info(f"writing extracted spectra to {os.path.basename(out_rss)}")
    rss.writeFitsData(out_rss)


def _gen_mexhat_basis(x, centroids, sigmas, fiber_radius, oversampling_factor):
    dx = x[1, 0] - x[0, 0]
    x_os = fp.oversample(x, oversampling_factor)
    dx_os = dx / oversampling_factor

    x_kernel = numpy.arange(0, 2*fiber_radius + dx_os, dx_os)
    kernel = fp.fiber_profile(centroids=fiber_radius, radii=fiber_radius, x=x_kernel)
    psfs = fp.gaussians((numpy.ones_like(centroids), centroids, sigmas), x_os.T, alpha=2, collapse=False)[0].T

    profiles = signal.fftconvolve(psfs, kernel.T, mode="same", axes=0)
    profiles /= integrate.trapezoid(profiles, x_os, axis=0)[None, :]

    # reshape model into oversampled bins: (x, oversampling_factor)
    profiles_binned = profiles.reshape((x.shape[0], oversampling_factor, x.shape[1]))
    profiles = integrate.trapezoid(profiles_binned, dx=dx_os, axis=1)
    return profiles


# TODO: for arcs take short exposures for bright lines & long exposures for faint lines
# TODO: Argon: 10s + 300s
# TODO: Neon: 10s + 300s
# TODO: HgNe: 15s (particularly helpful for r and NIR strong lines) + 300s (not so many lines in NIR or r)
# TODO: Xenon: 300s
# TODO: correct non-linear region using the PTC
# TODO: Quartz lamp flat-fielding, 10 exptime is fine
@skip_on_missing_input_path(["in_image", "in_mask"])
def preproc_raw_frame(
    in_image: str,
    out_image: str,
    in_mask: str = None,
    assume_imagetyp: str = None,
    assume_trimsec: str = None,
    assume_biassec: str = None,
    assume_gain: list = None,
    assume_rdnoise: list = None,
    gain_prefix: str = "GAIN",
    rdnoise_prefix: str = "RDNOISE",
    subtract_overscan: bool = True,
    overscan_stat: str = "biweight",
    overscan_threshold: float = 3.0,
    overscan_model: str = "spline",
    replace_with_nan: bool = True,
    display_plots: bool = False,
):
    """produces a preprocessed frame given an LVM raw frame

    this taks performs the following steps:

        - identifies and extracts the overscan region, per quadrant
        - identifies extracts the science regions per quadrant
        - optionally subtracts the overscan regions in three possible modes:
            * median value (constant)
            * spline fit
            * polynomial fit
        - computes the saturated pixel mask
        - optionally propagates the "dead" and "hot" pixel mask into the processed frame

    Parameters
    ----------
    in_image : str
        input raw frame path
    out_image : str
        output preprocessed frame path
    in_mask : str, optional
        input pixel mask path, by default None
    assume_imagetyp : str, optional
        whether to assume this image type or use the one in header, by default None
    assume_trimsec : str, optional
        useful data section for each quadrant, by default None
    assume_biassec : str, optional
        overscan section for each quadrant, by default None
    assume_gain : list, optional
        gain values for each quadrant, by default None
    assume_rdnoise : list, optional
        read noise for each quadrant, by default None
    gain_prefix : str, optional
        gain keyword prefix, by default "GAIN"
    rdnoise_prefix : str, optional
        read noise keyword prefix, by default "RDNOISE"
    subtract_overscan : bool, optional
        whether to subtract the overscan for each quadrant or not, by default True
    overscan_stat : str, optional
        statistics to use when coadding pixels along the X axis, by default "biweight"
    overscan_threshold : float, optional
        number of standard deviations to reject pixels in overscan, by default 3.0
    overscan_model : str, optional
        model used to fit the overscan profile of each quadrant, by default "spline"
    replace_with_nan : bool, optional
        whether to replace masked pixels with NaNs or not, by default True
    display_plots : bool, optional
        whether to show plots on display or not, by default False
    """
    # load image
    log.info(f"starting preprocessing of raw image '{os.path.basename(in_image)}'")
    org_img = loadImage(in_image)

    # fix the header with header fix file
    # convert real MJD to SJD
    try:
        sjd = int(dateobs_to_sjd(org_img._header.get("OBSTIME")))
        sjd = correct_sjd(in_image, sjd)
        org_img._header = apply_hdrfix(sjd, hdr=org_img._header) or org_img._header
    except ValueError as e:
        log.error(f"cannot apply header fix: {e}")
        # a science exposure may then have a wrong target or be marked as bad without our knowing
        if str(assume_imagetyp or org_img._header.get("IMAGETYP")).lower() == "object":
            raise ReductionStopped(f"cannot apply the header fixes: {e}") from e
    else:
        # temperatures of the science telescope bench: a recorded value is never replaced
        add_bench_temperatures(org_img._header, sjd)

    org_header = org_img.getHeader()
    camera = org_header["CCD"]

    # whether a value is missing in the header and a default is used
    header_default = False
    # what a science frame can't do without
    missing = []

    # assume imagetyp or not
    if assume_imagetyp:
        log.warning(f"assuming IMAGETYP = '{assume_imagetyp}'")
        org_img.add_header_comment(f"assuming IMAGETYP = '{assume_imagetyp}'")
        org_header["IMAGETYP"] = assume_imagetyp
    elif "IMAGETYP" not in org_header:
        log.error(
            f"IMAGETYP not found in header. Assuming IMAGETYP = {DEFAULT_IMAGETYP}"
        )
        org_header["IMAGETYP"] = DEFAULT_IMAGETYP
        header_default = True
    else:
        log.info(f"using header IMAGETYP = '{org_header['IMAGETYP']}'")

    # extract exptime
    exptime = org_header["EXPTIME"]
    log.info(f"exposure time {exptime} (s)")

    # extract TRIMSEC or assume default value
    if assume_trimsec:
        log.info(f"using given TRIMSEC = {assume_trimsec}")
        sc_sections = [sec for sec in assume_trimsec]
    elif not org_header["TRIMSEC?"]:
        log.warning(f"assuming TRIMSEC = {DEFAULT_TRIMSEC}")
        org_img.add_header_comment(f"assuming default TRIMSEC = {DEFAULT_TRIMSEC}")
        sc_sections = DEFAULT_TRIMSEC
        header_default = True
    else:
        sc_sections = list(org_header["TRIMSEC?"].values())
        log.info(f"using header TRIMSEC = {sc_sections}")

    # extract BIASSEC or assume default value
    if assume_biassec:
        log.info(f"using given BIASSEC = {assume_biassec}")
        os_sections = [sec for sec in assume_biassec]
    elif not org_header["BIASSEC?"]:
        log.warning(f"assuming BIASSEC = {DEFAULT_BIASSEC}")
        org_img.add_header_comment(f"assuming default BIASSEC = {DEFAULT_BIASSEC}")
        os_sections = DEFAULT_BIASSEC
        header_default = True
    else:
        os_sections = list(org_header["BIASSEC?"].values())
        log.info(f"using header BIASSEC = {os_sections}")

    # extract gain
    gain = numpy.ones(NQUADS)
    if assume_gain:
        log.info(f"using given GAIN = {assume_gain} (e-/ADU)")
        gain = numpy.asarray(assume_gain)
    elif not org_header[f"{gain_prefix}?"]:
        log.error(f"no GAIN in the header, assuming {gain.tolist()} (e-/ADU)")
        missing.append('gain')
        org_img.add_header_comment(f"assuming default GAINs = {gain.tolist()}")
        header_default = True
    else:
        # gain = numpy.asarray(DEFAULT_GAIN[org_header["CCD"]])
        gain = numpy.asarray([org_header[f"{gain_prefix}{iquad+1}"] for iquad in range(NQUADS)])

        gain = correct_gains(camera, gain)

        log.info(f"using header GAIN = {gain.tolist()} (e-/ADU)")

    # initialize overscan stats, quadrants lists and, gains and rnoise
    os_bias_med, os_bias_std = numpy.zeros(NQUADS), numpy.zeros(NQUADS)
    sc_quads, os_quads = [], []
    os_profiles, os_models = [], []
    nsaturated = 0
    # process each quadrant
    for i, (sc_xy, os_xy) in enumerate(zip(sc_sections, os_sections)):
        # get overscan and science quadrant & convert to electron
        sc_quad = org_img.getSection(section=sc_xy)
        # count the saturated pixels in the raw values, before the overscan is subtracted
        nsaturated += int((sc_quad._data >= SATURATION_LEVEL).sum())
        os_quad = org_img.getSection(section=os_xy)
        # subtract overscan bias from image if requested
        if subtract_overscan:
            if overscan_model not in ["const", "poly", "spline"]:
                log.warning(f"overscan model '{overscan_model}' not implemented, using 'spline'")
                org_img.add_header_comment(f"overscan model '{overscan_model}' not implemented, using 'spline'")
                overscan_model = "spline"
            if overscan_model == "spline":
                os_kwargs = {"nknots": 300}
            elif overscan_model == "poly":
                os_kwargs = {"deg": 9}
            else:
                os_kwargs = {}

            os_data, os_profile, os_model = _model_overscan(os_quad, axis=1, overscan_stat=overscan_stat, threshold=overscan_threshold, **os_kwargs)
            os_quad._data = os_data

            if numpy.isnan(os_data).any():
                os_nmask = numpy.isnan(os_data).sum()
                log.info(f"masked {os_nmask} ({os_nmask/os_data.size*100:.2f}%) pixels in overscan above {overscan_threshold} standard deviations")

            sc_quad = sc_quad - os_model

            os_profiles.append(os_profile)
            os_models.append(os_model)

        # compute overscan stats
        os_bias_med[i] = numpy.round(bn.nanmedian(os_quad._data, axis=None), 2)
        os_bias_std[i] = numpy.round(bn.nanmedian(bn.nanstd(os_quad._data, axis=1), axis=None), 2)
        log.info(
            f"median and standard deviation in OS quadrant {i+1}: "
            f"{os_bias_med[i]:.2f} +/- {os_bias_std[i]:.2f} (ADU)"
        )

        sc_quads.append(sc_quad)
        os_quads.append(os_quad)

    # extract rdnoise
    rdnoise = os_bias_std * gain
    if assume_rdnoise:
        log.info(f"using given RDNOISE = {assume_rdnoise} (e-)")
        rdnoise = numpy.asarray(assume_rdnoise)
    elif not org_header[f"{rdnoise_prefix}?"]:
        log.warning(f"assuming RDNOISE = {rdnoise.tolist()} (e-)")
        org_img.add_header_comment(f"assuming RDNOISE = {rdnoise.tolist()} (e-)")
        header_default = True
    else:
        rdnoise = numpy.asarray([org_header[f"{rdnoise_prefix}{iquad+1}"] for iquad in range(NQUADS)])

        log.info(f"using header RDNOISE = {rdnoise.tolist()} (e-)")

    # join images
    QUAD_POSITIONS = ["01", "11", "00", "10"]
    proc_img = glueImages(sc_quads, positions=QUAD_POSITIONS)
    proc_img.setHeader(org_header)
    # update/set unit
    proc_img.setHdrValue("BUNIT", "adu", "physical units of the array values")
    # flip along dispersion axis
    try:
        ccd = org_header["CCD"]
    except KeyError:
        ccd = os.path.basename(in_image).split(".")[0].split("-")[1]
        org_header["CCD"] = ccd
    if ccd.startswith("z") or ccd.startswith("b"):
        log.info("flipping along X-axis")
        proc_img.orientImage("X")
        # NOTE: need to flip per quadrant quantities 1 <--> 2, 3 <--> 4
        gain2, gain1, gain4, gain3 = gain
        gain = [gain1, gain2, gain3, gain4]
        rdnoise2, rdnoise1, rdnoise4, rdnoise3 = rdnoise
        rdnoise = [rdnoise1, rdnoise2, rdnoise3, rdnoise4]

    # update header
    log.info("updating header with per quadrant stats")
    # add amplifier quadrants
    for i in range(NQUADS):
        ysize, xsize = sc_quads[i]._dim
        x, y = int(QUAD_POSITIONS[i][0]), int(QUAD_POSITIONS[i][1])
        proc_img.setHdrValue(
            f"HIERARCH {camera.upper()} AMP{i+1} TRIMSEC",
            f"[{x*xsize+1}:{xsize*(x+1)}, {y*ysize+1}:{ysize*(y+1)}]",
            f"region of amp. {i+1}",
        )
    # add gain keywords for the different subimages (CCDs/Amplifiers)
    for i in range(NQUADS):
        proc_img.setHdrValue(
            f"HIERARCH {camera.upper()} AMP{i+1} {gain_prefix}",
            gain[i],
            f"gain value of amp. {i+1} [electron/adu]",
        )
    # add read-out noise keywords for the different subimages (CCDs/Amplifiers)
    for i in range(NQUADS):
        proc_img.setHdrValue(
            f"HIERARCH {camera.upper()} AMP{i+1} {rdnoise_prefix}",
            rdnoise[i],
            f"read-out noise of amp. {i+1} [electron]",
        )
    # add bias of overscan region for the different subimages (CCDs/Amplifiers)
    for i in range(NQUADS):
        proc_img.setHdrValue(
            f"HIERARCH {camera.upper()} AMP{i+1} OVERSCAN_MED",
            os_bias_med[i],
            f"overscan median of amp. {i+1} [adu]",
        )
    # add bias std of overscan region for the different subimages (CCDs/Amplifiers)
    for i in range(NQUADS):
        proc_img.setHdrValue(
            f"HIERARCH {camera.upper()} AMP{i+1} OVERSCAN_STD",
            os_bias_std[i],
            f"overscan std of amp. {i+1} [adu]",
        )

    # load master pixel mask
    if in_mask and proc_img._header["IMAGETYP"] not in {"bias", "dark", "pixflat"}:
        log.info(f"loading master pixel mask from {os.path.basename(in_mask)}")
        master_mask = loadImage(in_mask)._mask.astype(bool)
    else:
        if not in_mask:
            missing.append('pixel mask')
        master_mask = numpy.zeros_like(proc_img._data, dtype=bool)

    # create pixel mask on the original image
    log.info("building pixel mask")
    proc_img._mask = master_mask
    # NOTE: saturated pixels are counted for the quality flag, but not masked

    # NOTE: this is a patch to mask first/last 3 columns as they don't have any useful data
    proc_img._mask[:, :3] |= True
    proc_img._mask[:, -3:] |= True

    # log number of masked pixels
    nmasked = proc_img._mask.sum()
    log.info(f"{nmasked} ({nmasked / proc_img._mask.size * 100:.2g} %) pixels masked")

    # update masked pixels with NaNs if needed
    if replace_with_nan:
        log.info(f"replacing {nmasked} masked pixels with NaNs")
        proc_img.apply_pixelmask()

    # update data reduction quality flag
    log.info(f"{nsaturated} ({nsaturated / proc_img._mask.size * 100:.2g} %) pixels saturated")
    quality.start(proc_img._header)
    quality.record(proc_img._header, "SATURATED",
                   nsaturated / proc_img._mask.size > quality.MAX_SATURATED_FRACTION, camera[0])
    quality.record(proc_img._header, "RAWBAD", proc_img._header.get("QAQUAL", "GOOD") != "GOOD")
    quality.record(proc_img._header, "HDRDEFAULT", header_default)
    quality.record_exposure_time(proc_img._header)
    quality.record_missing_calibrations(proc_img._header, missing)

    # set drp tag version
    proc_img.setHdrValue("DRPVER", DRPVER, comment='data reduction pipeline software tag')
    # set drp commit SHA
    proc_img.setHdrValue("COMMIT", DRP_COMMIT, comment="data reduction pipeline commit HASH")
    # add calibrations used to header
    proc_img.add_header_comment(f"{in_mask}, pixel mask used for {camera}")
    record_input(proc_img._header, "MASK", camera, in_mask)

    # write out FITS file
    log.info(f"writing preprocessed image to {os.path.basename(out_image)}")
    proc_img.writeFitsData(out_image)

    # plot overscan strips along X and Y axes
    log.info("plotting results")
    # show column between ac and bd
    fig, axs = create_subplots(
        display_plots, nrows=2, ncols=1, figsize=(15, 10), sharex=True, sharey=False
    )
    axs[-1].set_xlabel("X (pixel)")
    fig.supylabel("median counts (ADU)")
    fig.suptitle("overscan cut along X-axis", size="xx-large")

    os_ab = glueImages(os_quads[:2], positions=["00", "10"])
    os_cd = glueImages(os_quads[2:], positions=["00", "10"])
    for i, os_quad in enumerate([os_ab, os_cd]):
        plot_strips(
            os_quad,
            axis=0,
            nstrip=1,
            ax=axs[i],
            mu_stat=bn.nanmedian,
            sg_stat=lambda x, axis: bn.nanmedian(numpy.std(x, axis=axis)),
            labels=True,
        )
        os_x, os_y = _parse_ccd_section(list(os_sections)[0])
        axs[i].axvline(os_x[1] - os_x[0], ls="--", color="0.5", lw=1)
        axs[i].set_title(f"overscan for quadrants {['12','34'][i]}", loc="left")
    save_fig(
        fig,
        product_path=out_image,
        to_display=display_plots,
        figure_path="qa",
        label="os_strips_12-34_x",
    )

    # show median counts along Y-axis
    fig, axs = create_subplots(
        to_display=display_plots,
        nrows=2,
        ncols=1,
        figsize=(15, 10),
        sharex=True,
        sharey=False,
    )
    axs[-1].set_xlabel("Y (pixel)")
    fig.supylabel("counts (ADU)")
    fig.suptitle("overscan cut along Y-axis", size="xx-large")
    os_ac = glueImages(os_quads[::2], positions=["00", "01"])
    os_bd = glueImages(os_quads[1::2], positions=["00", "01"])
    for i, os_quad in enumerate([os_ac, os_bd]):
        plot_strips(
            os_quad,
            axis=1,
            nstrip=1,
            ax=axs[i],
            mu_stat=bn.nanmedian,
            sg_stat=lambda x, axis: bn.nanmedian(numpy.std(x, axis=axis)),
            show_individuals=True,
            labels=True,
        )
        os_x, os_y = _parse_ccd_section(list(os_sections)[0])
        axs[i].axvline(os_y[1] - os_y[0], ls="--", color="0.5", lw=1)
        axs[i].set_title(f"overscan for quadrants {['13','24'][i]}", loc="left")
    save_fig(
        fig,
        product_path=out_image,
        to_display=display_plots,
        figure_path="qa",
        label="os_strips_13-24_y",
    )

    # show median counts for all quadrants along Y-axis
    fig, axs = create_subplots(
        to_display=display_plots, nrows=4, ncols=1, figsize=(15, 10), sharex=True
    )
    fig.supxlabel("Y (pixel)")
    fig.supylabel("counts (ADU)")
    fig.suptitle("overscan for all quadrants", size="xx-large")
    for i, os_quad in enumerate(os_quads):
        plot_strips(
            os_quad,
            axis=1,
            nstrip=1,
            ax=axs[i],
            mu_stat=bn.nanmedian,
            sg_stat=lambda x, axis: bn.nanmedian(numpy.std(x, axis=axis)),
            labels=True,
        )
        axs[i].step(
            numpy.arange(os_profiles[i].size), os_profiles[i], color="tab:orange", lw=1
        )
        axs[i].step(numpy.arange(os_profiles[i].size), os_models[i], color="k", lw=1)
        axs[i].axhline(
            bn.nanmedian(os_quad._data.flatten()) + rdnoise[i],
            ls="--",
            color="tab:purple",
            lw=1,
            label=f"median + {rdnoise_prefix}",
        )
        axs[i].set_title(f"quadrant {i+1}", loc="left")
    save_fig(
        fig,
        product_path=out_image,
        to_display=display_plots,
        figure_path="qa",
        label="os_strips",
    )

    return org_img, os_profiles, os_models, proc_img


@skip_on_missing_input_path(["in_image"])
# @skip_if_drpqual_flags(["SATURATED"], "in_image")
def detrend_frame(
    in_image: str,
    out_image: str,
    in_bias: str = None,
    in_dark: str = None,
    in_pixelflat: str = None,
    in_nonlinearity: str = None,
    in_slitmap: Table = None,
    convert_to_e: bool = True,
    calculate_error: bool = True,
    replace_with_nan: bool = True,
    reject_cr: bool = True,
    increase_radius: int = 1,
    median_box: list = [0, 0],
    normalize_pixelflat: bool = True,
    display_plots: bool = False,
):
    """detrends input image by subtracting bias, dark and flatfielding

    Parameters
    ----------
    in_image : str
        path to input image
    out_image : str
        path to output detrended image
    in_bias : str, optional
        path to bias frame, by default None
    in_dark : str, optional
        path to dark frame, by default None
    in_pixelflat : str, optional
        path to pixelflat frame, by default None
    in_nonlinearity : str, optional
        path to non-linearity correction table, by default None
    in_slitmap: fits.BinTableHDU, optional
        FITS binary table containing the slitmap to be added to `out_image`, by default None
    calculate_error : bool, optional
        whether to calculate Poisson errors or not, by default True
    replace_with_nan : bool, optional
        whether to replace or not NaN values by zeros, by default True
    reject_cr : bool, optional
        whether to reject or not cosmic rays from detrended image, by default True
    increase_radius : int, optional
        Number of pixels by which the mask will be growth through a convolution with box kernel of side 2*increase_radius+1, by default 1
    median_box : tuple, optional
        size of the median box to refine pixel mask, by default [0,0]
    normalize_pixelflat : bool, optional
        normalize by median value pixel flat frames, defaults to True
    display_plots : str, optional
        whether to show plots on display or not, by default False
    """

    # TODO: Normalization of flats. This is for combining them right? Need to make sure median is not dominated by diferences in background.
    # We need bright pixels on fiber cores to be scaled to the same level.
    # TODO: Confirm that dark is not being flat fielded in current logic
    # TODO: What is the difference between "flat" and "flatfield"? Pixel flats should not be pixel flatted but regular flats (dome and twilight) yes.
    org_img = loadImage(in_image)
    camera = org_img._header["CCD"]
    exptime = org_img._header["EXPTIME"]
    img_type = org_img._header["IMAGETYP"].lower()
    log.info(
        "target frame parameters: "
        f"MJD = {org_img._header['MJD']}, "
        f"exptime = {exptime}, "
        f"camera = {org_img._header['CCD']}"
    )

    # skip detrending for bias frame
    if img_type == "bias":
        log.info(f"skipping detrending for bias frame: {img_type =}")
        return org_img, None, None, None, None, None

    # read master bias
    if img_type in ["bias"] or (in_bias is None or not os.path.isfile(in_bias)):
        if in_bias and not os.path.isfile(in_bias):
            log.warning(f"master bias '{in_bias}' not found. Using dummy bias")
            org_img.add_header_comment(f"master bias '{in_bias}' not found. Using dummy bias")
        mbias_img = Image(data=numpy.zeros_like(org_img._data))
    else:
        log.info(f"using bias calibration frame '{os.path.basename(in_bias)}'")
        mbias_img = loadImage(in_bias)

    # read master dark
    if img_type in ["bias", "dark"] or (in_dark is None or not os.path.isfile(in_dark)):
        if in_dark and not os.path.isfile(in_dark):
            log.warning(f"master dark '{in_dark}' not found. Using dummy dark")
            org_img.add_header_comment(f"master dark '{in_dark}' not found. Using dummy dark")
        mdark_img = Image(data=numpy.zeros_like(org_img._data))
    else:
        log.info(f"using dark calibration frame '{os.path.basename(in_dark)}'")
        mdark_img = loadImage(in_dark)
        mdark_img = mdark_img / mdark_img._header["EXPTIME"] * exptime

    # read master flat
    if img_type in ["bias", "dark", "pixflat"] or (
        in_pixelflat is None or not os.path.isfile(in_pixelflat)
    ):
        if in_pixelflat and not os.path.isfile(in_pixelflat):
            log.warning(f"master flat '{in_pixelflat}' not found. Using dummy flat")
            org_img.add_header_comment(f"master flat '{in_pixelflat}' not found. Using dummy flat")
        mflat_img = Image(data=numpy.ones_like(org_img._data))
    else:
        log.info(
            f"using pixelflat calibration frame '{os.path.basename(in_pixelflat)}'"
        )
        mflat_img = loadImage(in_pixelflat)

    # bias correct image
    if in_bias:
        log.info("subtracting master bias")
    bcorr_img = org_img - mbias_img

    # read in non_linearity correction table
    if in_nonlinearity is not None:
        ptc_params = numpy.loadtxt(in_nonlinearity, comments="#",
                                 dtype=[("C", "|U2",), ("Q", "|U2",),
                                        ("a1", float,), ("a2", float,),
                                        ("a3", float,)])
    else:
        ptc_params = None

    # convert to electrons if requested
    if convert_to_e:
        # calculate Poisson errors
        log.info("applying gain correction per quadrant")
        for i, quad_sec in enumerate(bcorr_img.getHdrValue(f"{camera.upper()} AMP? TRIMSEC").values()):
            log.info(f"processing quadrant {i+1}: {quad_sec}")
            # extract quadrant image
            quad = bcorr_img.getSection(quad_sec)
            # extract quadrant gain and rdnoise values
            gain = quad.getHdrValue(f"{camera.upper()} AMP{i+1} GAIN")
            rdnoise = quad.getHdrValue(f"{camera.upper()} AMP{i+1} RDNOISE")

            # non-linearity correction
            gain_map = _nonlinearity_correction(ptc_params, gain, quad, iquad=i+1)
            # gain-correct quadrant
            quad *= gain_map
            # propagate new NaNs to the mask
            quad._mask |= numpy.isnan(quad._data)

            quad.computePoissonError(rdnoise)
            bcorr_img.setSection(section=quad_sec, subimg=quad, inplace=True)
            log.info(f"median error in quadrant {i+1}: {bn.nanmedian(quad._error):.2f} (e-)")

        bcorr_img.setHdrValue("BUNIT", "electron", "physical units of the array values")
    else:
        # convert to ADU
        log.info("leaving original ADU units")
        bcorr_img.setHdrValue("BUNIT", "adu", "physical units of the array values")

    # complete image detrending
    if in_dark:
        log.info("subtracting master dark")
    elif in_dark and in_pixelflat:
        log.info("subtracting master dark and dividing by master pixelflat")

    detrended_img = (bcorr_img - mdark_img.convertUnit(to=bcorr_img._header["BUNIT"]))
    # NOTE: this is a hack to avoid the error propagation of the division in Image
    detrended_img._data = detrended_img._data / numpy.nan_to_num(mflat_img._data, nan=1.0)

    # propagate pixel mask
    log.info("propagating pixel mask")
    nanpixels = numpy.isnan(detrended_img._data)
    infpixels = numpy.isinf(detrended_img._data)
    detrended_img._mask = numpy.logical_or(org_img._mask, nanpixels)
    detrended_img._mask = numpy.logical_or(detrended_img._mask, infpixels)

    # reject cosmic rays
    if reject_cr:
        log.info("rejecting cosmic rays")
        rdnoise = detrended_img.getHdrValue(f"{camera.upper()} AMP1 RDNOISE")
        detrended_img.reject_cosmics(gain=1.0, rdnoise=rdnoise, rlim=1.3, iterations=5, fwhm_gauss=[2.75, 2.75],
                                     replace_box=[10,2], replace_error=1e6,
                                     increase_radius=increase_radius, verbose=True, inplace=True)

    # replace masked pixels with NaNs
    if replace_with_nan:
        log.info(f"replacing {detrended_img._mask.sum()} masked pixels with NaNs")
        detrended_img.apply_pixelmask()

    # normalize in case of pixel flat calibration
    # 'pixflat' is the imagetyp that a pixel flat can have
    if img_type == "pixflat" and normalize_pixelflat:
        flat_array = numpy.ma.masked_array(
            detrended_img._data, mask=detrended_img._mask
        )
        detrended_img = detrended_img / numpy.ma.median(flat_array)

    # add slitmap information if given
    if in_slitmap is not None and detrended_img._header["IMAGETYP"] in {'flat', 'arc', 'object', 'science'}:
        log.info("adding slitmap information")
        detrended_img.setSlitmap(in_slitmap)
    else:
        log.warning("no slitmap information to be added")
        detrended_img.add_header_comment("no slitmap information to be added")

    # a science frame that lacks a calibration is masked in the lvmFrame
    missing = [name for name, file in (("bias", in_bias), ("pixel flat", in_pixelflat)) if not file or not os.path.isfile(file)]
    quality.record_missing_calibrations(detrended_img._header, missing, detrended_img._slitmap)

    # add calibrations used to header
    detrended_img.add_header_comment(f"{in_bias}, bias used for {camera}")
    detrended_img.add_header_comment(f"{in_dark}, dark used for {camera}")
    detrended_img.add_header_comment(f"{in_pixelflat}, pixel flat used for {camera}")
    detrended_img.add_header_comment(f"{in_nonlinearity}, non-linearity correction used for {camera}")
    for kind, path in (("BIAS", in_bias), ("DARK", in_dark), ("PFLT", in_pixelflat), ("NLIN", in_nonlinearity)):
        record_input(detrended_img._header, kind, camera, path)

    # save detrended image
    log.info(f"writing detrended image to '{os.path.basename(out_image)}'")
    detrended_img.writeFitsData(out_image)

    # show plots
    log.info("plotting results")
    # detrending process
    fig = plt.figure(figsize=(15, 10), layout="constrained")
    gs = GridSpec(3, 14, figure=fig)

    ax1 = fig.add_subplot(gs[0, :7])
    ax2 = fig.add_subplot(gs[0, 7:], sharex=ax1, sharey=ax1)
    ax3 = fig.add_subplot(gs[1, :7], sharex=ax1, sharey=ax1)
    ax4 = fig.add_subplot(gs[1, 7:], sharex=ax1, sharey=ax1)
    ax1.tick_params(labelbottom=False)
    ax2.tick_params(labelbottom=False)
    ax2.tick_params(labelleft=False)
    ax4.tick_params(labelleft=False)
    ax_1 = fig.add_subplot(gs[2, :-4])
    ax_2 = fig.add_subplot(gs[2, -4:], sharey=ax_1)
    plot_detrend(ori_image=org_img, det_image=detrended_img, axs=[ax1, ax2, ax3, ax4], mbias=mbias_img, mdark=mdark_img, labels=True)
    # Poisson error
    plot_error(frame=detrended_img, axs=[ax_1, ax_2], labels=True)
    save_fig(
        fig,
        product_path=out_image,
        to_display=display_plots,
        figure_path="qa",
        label="detrending",
    )

    return (
        org_img,
        mbias_img,
        mdark_img,
        mflat_img,
        detrended_img,
    )


@drop_missing_input_paths(["in_images"])
def create_master_frame(in_images: List[str], out_image: str, batch_size: int = 30, force_master: bool = True, master_mjd: int = None,
                        max_memory: float = 1.0):
    """Combines the given calibration frames (bias, dark, or pixelflat) into a
    master calibration frame.

    When only one frame is given and `force_master==True`, it is still flagged
    as master, but a warning will be thrown.

    Parameters
    ----------
    in_images : List[str]
        list of paths to images that are going to be combined into a master frame
    out_image : str
        path to output master frame
    force_master : bool, optional
        whether to force or not creation of master frame, by default True, by default True
    max_memory : float, optional
        approximate memory in GB for combining bias frames, which are read a strip of rows at a
        time (see :func:`lvmdrp.core.image.combine_median_from_files`), by default 1.0

    Returns
    -------
    org_ims : List[Image]
        list of original images (None for bias frames, which are not loaded whole)
    master_img : Image
        master image
    """
    if len(in_images) == 0:
        log.error("skipping master frame calculation, no input images given")
        return
    elif len(in_images) == 1:
        if not force_master:
            log.error(
                f"skipping master frame calculation, {len(in_images)} frame to combine"
            )
            return
        else:
            log.warning("building master frame with one image file")

    log.info(f"input frames: {','.join(in_images)}")

    # select only a maximum of `batch_size` images
    if len(in_images) > batch_size:
        log.info(f"selecting {batch_size} random images")
        in_images = numpy.random.choice(in_images, batch_size, replace=False)
    nexp = len(in_images)

    # check if all images have the same imagetyp
    imagetyps = [pyfits.getheader(in_image, 0)["IMAGETYP"].lower() for in_image in in_images]
    master_type, counts = numpy.unique(imagetyps, return_counts=True)
    master_type = master_type[numpy.argmax(counts)]
    if numpy.any(master_type != numpy.asarray(imagetyps)):
        log.warning(f"not all imagetyp = {master_type}")

    # load images (the bias frames are read a strip of rows at a time instead)
    org_imgs = None if master_type == "bias" else [loadImage(in_image) for in_image in in_images]

    # combine images
    log.info(f"combining {nexp} frames into master frame")
    if master_type == "bias":
        master_img = combine_median_from_files(in_images, normalize=True, normalize_percentile=50, max_memory=max_memory)
    elif master_type == "dark":
        master_img = combineImages(org_imgs, method="median", normalize=False)
    elif master_type == "pixflat":
        master_img = combineImages(
            [img / bn.nanmedian(img._data) for img in org_imgs],
            method="median",
            normalize=True,
            normalize_percentile=75,
        )
        master_img = master_img / master_img.medianImg(size=21, propagate_error=True)
    elif master_type == "arc":
        master_img = combineImages(
            org_imgs, method="median", normalize=True, normalize_percentile=99
        )
    elif master_type == "flat":
        master_img = combineImages(
            org_imgs, method="median", normalize=True, normalize_percentile=75
        )

    # write output master
    log.info(f"writing master frame to '{os.path.basename(out_image)}'")
    if master_mjd is not None:
        master_img._header["MJD"] = master_mjd
    master_img.writeFitsData(out_image)

    return org_imgs, master_img


# @skip_on_missing_input_path(["in_bias", "in_dark", "in_pixelflat"])
# @skip_if_drpqual_flags(["SATURATED"], "in_bias")
# @skip_if_drpqual_flags(["SATURATED"], "in_dark")
# @skip_if_drpqual_flags(["SATURATED"], "in_pixelflat")
# def create_pixelmask(
#     in_bias: str,
#     in_dark: str,
#     out_mask: str,
#     in_pixelflat: str = None,
#     median_box: int = [31, 31],
#     cen_stat: str = "median",
#     low_nsigma: int = 3,
#     high_nsigma: int = 7,
#     column_threshold: float = 0.3,
# ):
#     """create a pixel mask using a simple sigma clipping

#     Given a bias, dark, and pixelflat image, this function will calculate a
#     a pixel mask by performing the following steps:
#         * smooth images with a median filter set by `median_box`
#         * subtract smoothed images from original images
#         * calculate a sigma clipping mask using `cen_stat` and `low_/high_nsigma`
#         * mask whole column if fraction of masked pixels is above `column_threshold`
#         * combine all masks into a single mask

#     By using a low threshold we should be able to pick up weak bad columns, while the
#     high threshold should be able to pick up hot pixels.

#     Parameters
#     ----------
#     in_image : str
#         input image from which the pixel mask will be created
#     out_image : str
#         output image where the resulting pixel mask will be stored
#     cen_stat : str, optional
#         central statistic to use when sigma-clipping, by default "median"
#     nstd : int, optional
#         number of sigmas above which a pixel will be masked, by default 3
#     """
#     # verify of pixelflat exists, ignore if not
#     if in_pixelflat is not None and not os.path.isfile(in_pixelflat):
#         log.warning(f"pixel flat at '{in_pixelflat}' not found, ignoring")
#         in_pixelflat = None

#     imgs, med_imgs, masks = [], [], []
#     for in_image in filter(lambda i: i is not None, [in_bias, in_dark, in_pixelflat]):
#         img = loadImage(in_image)

#         log.info(f"creating pixel mask using '{os.path.basename(in_image)}'")

#         # define pixelmask image
#         mask = Image(data=numpy.ones_like(img._data), mask=numpy.zeros_like(img._data, dtype=bool))

#         quad_sections = img.getHdrValue("AMP? TRIMSEC").values()
#         for sec in quad_sections:
#             log.info(f"processing quadrant = {sec}")
#             quad = img.getSection(sec)
#             msk_quad = mask.getSection(sec)

#             # create a smoothed image using a median rolling box
#             log.info(f"smoothing image with median box {median_box = }")
#             med_quad = quad.medianImg(size=median_box)
#             # subtract that smoothed image from the master dark
#             quad = quad - med_quad

#             # calculate central value
#             # log.info(f"calculating central value using {cen_stat = }")
#             if cen_stat == "mean":
#                 cen = bn.nanmean(quad._data)
#             elif cen_stat == "median":
#                 cen = bn.nanmedian(quad._data)
#             log.info(f"central value = {cen = }")

#             # calculate standard deviation
#             # log.info("calculating standard deviation using biweight_scale")
#             std = biweight_scale(quad._data, M=cen, ignore_nan=True)
#             log.info(f"standard deviation = {std}")

#             # create pixel masks for low and high nsigmas
#             # log.info(f"creating pixel mask for {low_nsigma = } sigma")
#             badcol_mask = (quad._data < cen - low_nsigma * std)
#             badcol_mask |= (quad._data > cen + low_nsigma * std)
#             # log.info(f"creating pixel mask for {high_nsigma = } sigma")
#             if img._header["IMAGETYP"] != "bias":
#                 hotpix_mask = (quad._data < cen - high_nsigma * std)
#                 hotpix_mask |= (quad._data > cen + high_nsigma * std)
#             else:
#                 hotpix_mask = numpy.zeros_like(quad._data, dtype=bool)

#             # mask whole columns if fraction of masked pixels is above threshold
#             bad_columns = numpy.sum(badcol_mask, axis=0) > column_threshold * quad._dim[0]
#             log.info(f"masking {bad_columns.sum()} bad columns")
#             # reset mask to clean good pixels
#             badcol_mask[...] = False
#             # mask only bad columns
#             badcol_mask[:, bad_columns] = True

#             # combine bad column and hot pixel masks
#             msk_quad._mask = badcol_mask | hotpix_mask
#             log.info(f"masking {msk_quad._mask.sum()} pixels in total")

#             # set section to pixelmask image
#             mask.setSection(section=sec, subimg=msk_quad, inplace=True)

#         imgs.append(img)
#         masks.append(mask)

#     # define header for pixel mask
#     new_header = img._header
#     new_header["IMAGETYP"] = "pixmask"
#     new_header["EXPTIME"] = 0
#     new_header["DARKTIME"] = 0
#     # define image object to store pixel mask
#     new_mask = Image(data=mask._data, mask=numpy.any([mask._mask for mask in masks], axis=0), header=new_header)
#     new_mask.apply_pixelmask()
#     log.info(f"writing pixel mask to '{os.path.basename(out_mask)}'")
#     new_mask.writeFitsData(out_mask)

#     return imgs, med_imgs, masks


def create_pixelmask(in_short_dark, in_long_dark, out_pixmask, in_flat_a=None, in_flat_b=None,
                     dc_low=1.0, dc_high=10, dark_low=0.8, dark_high=1.2,
                     flat_low=0.2, flat_high=1.1, display_plots=False):
    """create a pixel mask using a simple sigma clipping

    Given a long and short dark image, this function will calculate a
    a pixel mask by performing the following steps:
        * calculate dark current
        * calculate ratio of darks
        * mask pixels with dark current below `dc_low`
        * mask pixels with ratio below `dark_low` or above `dark_high`

    Parameters
    ----------
    in_short_dark : str
        path to short dark image
    in_long_dark : str
        path to long dark image
    out_pixmask : str
        path to output pixel mask
    in_flat_a : str, optional
        path to flat A image, by default None
    in_flat_b : str, optional
        path to flat B image, by default None
    dc_low : float, optional
        reliable dark current threshold, by default 1.0
    dc_high : float, optional
        high dark current threshold, by default 10
    dark_low : float, optional
        lower ratio threshold, by default 0.8
    dark_high : float, optional
        upper ratio threshold, by default 1.2
    flat_low : float, optional
        lower flat threshold, by default 0.2
    flat_high : float, optional
        upper flat threshold, by default 1.1
    display_plots : bool, optional
        whether to show plots on display or not, by default False

    Returns
    -------
    pixmask : Image
        pixelmask image
    ratio_dark : Image
        ratio of darks image
    ratio_flat : Image
        ratio of flats image, None if no flats were given
    """

    # define dark current unit
    unit = "electron/s"

    # load short/long dark and convert to dark current
    log.info(f"loading short dark '{os.path.basename(in_short_dark)}'")
    short_dark = loadImage(in_short_dark).convertUnit(unit)
    log.info(f"loading long dark '{os.path.basename(in_long_dark)}'")
    long_dark = loadImage(in_long_dark).convertUnit(unit)

    if in_flat_a is not None:
        log.info(f"loading flat A '{os.path.basename(in_flat_a)}'")
        flat_a = loadImage(in_flat_a)
    else:
        flat_a = None
    if in_flat_b is not None:
        log.info(f"loading flat B '{os.path.basename(in_flat_b)}'")
        flat_b = loadImage(in_flat_b)
    else:
        flat_b = None

    # define exposure times
    short_exptime = short_dark._header["EXPTIME"]
    long_exptime = long_dark._header["EXPTIME"]
    log.info(f"short exposure time = {short_exptime}s")
    log.info(f"long exposure time = {long_exptime}s")

    # define ratio of darks
    ratio_dark = short_dark / long_dark

    # define quadrant sections
    camera = short_dark.getHdrValue("CCD")
    sections = short_dark.getHdrValue(f"{camera.upper()} AMP? TRIMSEC")

    # define pixelmask image
    pixmask = Image(data=numpy.zeros_like(short_dark._data), mask=numpy.zeros_like(short_dark._data, dtype="bool"))

    # create histogram figure
    fig_dis, axs_dis = create_subplots(to_display=display_plots, nrows=2, ncols=2, figsize=(15,10), sharex=True, sharey=True)
    plt.subplots_adjust(hspace=0.1, wspace=0.1)
    fig_dis.suptitle(os.path.basename(out_pixmask))
    # create ratio figure
    fig_rat, axs_rat = create_subplots(to_display=display_plots, nrows=2, ncols=2, figsize=(15, 10), sharex=True, sharey=True)
    plt.subplots_adjust(hspace=0.1, wspace=0.1)
    fig_rat.suptitle(os.path.basename(out_pixmask))

    log.info(f"creating pixel mask using dark current threshold = {dc_low} {unit}")
    for iquad, section in enumerate(sections.values()):
        log.info(f"processing quadrant = {section}")
        # get sections
        squad = short_dark.getSection(section)
        lquad = long_dark.getSection(section)
        rquad = ratio_dark.getSection(section)
        mquad = pixmask.getSection(section)

        # define good current mask
        good_dc = (lquad._data > dc_low)
        log.info(f"selecting {good_dc.sum()} pixels with dark current > {dc_low} {unit}")
        # define quadrant pixelmask
        mask_hotpix = (squad._data > dc_high) | ((dark_low >= rquad._data) | (rquad._data >= dark_high))
        # set quadrant pixelmask
        log.info(f"masking {(good_dc & mask_hotpix).sum()} pixels with DC ratio < {dark_low} or > {dark_high}")
        mquad.setData(mask=good_dc & mask_hotpix)
        pixmask.setSection(section, mquad, inplace=True)

        # plot count distribution of short / long exposures
        log.info("plotting count distribution of short / long exposures")
        axs_dis[iquad].hist(squad._data.flatten(), bins=1000, label=f"{short_exptime}s", color="tab:blue", histtype="stepfilled", alpha=0.5)
        axs_dis[iquad].hist(lquad._data.flatten(), bins=1000, label=f"{long_exptime}s", color="tab:red", histtype="stepfilled", alpha=0.5)
        axs_dis[iquad].axvline(dc_low, lw=1, ls="--", color="0.2")
        axs_dis[iquad].set_title(f"quadrant {iquad+1}", loc="left")
        axs_dis[iquad].set_xscale("log")
        axs_dis[iquad].set_yscale("log")
        axs_dis[iquad].grid(color="0.9", ls="--", lw=0.5)
        # plot ratios and hot/cold pixel rejection
        log.info("plotting ratio of short / long exposures")
        axs_rat[iquad].axhspan(dark_low, dark_high, color="0.7", alpha=0.3)
        axs_rat[iquad].plot(squad._data[good_dc].flatten(), rquad._data[good_dc].flatten(), 'o', color="0.2", label='good DC')
        axs_rat[iquad].plot(squad._data[good_dc&mask_hotpix].flatten(), rquad._data[good_dc&mask_hotpix].flatten(), '.', color="tab:red", label='bad pixels')
        axs_rat[iquad].axhline(1, lw=1, ls="--", color="0.2", label="1:1 relationship")
        axs_rat[iquad].set_title(f"quadrant {iquad+1}", loc="left")
        axs_rat[iquad].set_yscale("log")
        axs_rat[iquad].grid(color="0.9", ls="--", lw=0.5)
    axs_dis[0].legend(loc="upper right")
    fig_dis.supxlabel(f'dark current ({unit})')
    fig_dis.supylabel('number of pixels')
    axs_rat[0].legend(loc="lower right")
    fig_rat.supxlabel(f"dark current ({unit}), {short_exptime}s exposure")
    fig_rat.supylabel("ratio, short / long exposure")
    save_fig(fig_dis, product_path=out_pixmask, to_display=display_plots, figure_path="qa", label="dc_hist")
    save_fig(fig_rat, product_path=out_pixmask, to_display=display_plots, figure_path="qa", label="dc_ratio")

    # mask pixels using flats ratio if possible
    ratio_flat = None
    if flat_a is not None and flat_b is not None:
        # median normalize flats
        median_box = 20
        log.info(f"normalizing flats background with {median_box = }")
        flat_a = flat_a / flat_a.medianImg(size=median_box)
        flat_b = flat_b / flat_b.medianImg(size=median_box)

        med_a, med_b = bn.nanmedian(flat_a._data), bn.nanmedian(flat_b._data)
        log.info(f"normalizing flats by median: {med_a = :.2f}, {med_b = :.2f}")
        flat_a = flat_a / med_a
        flat_b = flat_b / med_b

        # calculate ratio of flats
        ratio_flat = flat_a / flat_b
        ratio_med = bn.nanmedian(ratio_flat._data)
        ratio_min = bn.nanmin(ratio_flat._data)
        ratio_max = bn.nanmax(ratio_flat._data)
        log.info(f"calculating ratio of flats: {ratio_med = :.2f} [{ratio_min = :.2f}, {ratio_max = :.2f}]")

        # plot flats histograms
        log.info("plotting flats histograms")
        fig, ax = create_subplots(to_display=display_plots, figsize=(10,5))
        fig.suptitle(os.path.basename(out_pixmask))
        ax.axvspan(flat_low, flat_high, color="0.7", alpha=0.3)
        ax.hist(flat_a._data.ravel(), bins=1000, color="tab:blue", alpha=0.5, label=f"flat A ({os.path.basename(in_flat_a)})")
        ax.hist(flat_b._data.ravel(), bins=1000, color="tab:red", alpha=0.5, label=f"flat B ({os.path.basename(in_flat_b)})")
        ax.axvline(ratio_med, lw=1, ls="--", color="0.2")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(color="0.9", ls="--", lw=0.5)
        ax.legend(loc="upper right")
        ax.set_xlabel("flat")
        ax.set_ylabel("number of pixels")
        save_fig(fig, product_path=out_pixmask, to_display=display_plots, figure_path="qa", label="flat_hist")

        # create pixel mask using flat ratio
        flat_mask = (ratio_flat._data < flat_low) | (ratio_flat._data > flat_high)
        log.info(f"masking {flat_mask.sum()} pixels with flats ratio < {flat_low} or > {flat_high}")

        # update pixel mask
        pixmask.setData(mask=(pixmask._mask | flat_mask), inplace=True)

    # set masked pixels to NaN
    log.info(f"masked {pixmask._mask.sum()} pixels in total ({pixmask._mask.sum()/pixmask._mask.size*100:.2f}%)")
    pixmask.setData(data=numpy.nan, select=pixmask._mask)

    # write output mask
    log.info(f"writing pixel mask to '{os.path.basename(out_pixmask)}'")
    pixmask.writeFitsData(out_pixmask)

    return pixmask, ratio_dark, ratio_flat


def guess_fibers_params(in_image: str,
                        out_fiber_guess: str,
                        correct_ref: bool = True,
                        median_box: tuple = (1, 10),
                        coadd: int = None,
                        fwhms_guess: float = 2.5,
                        counts_range: Tuple[float] = [0.0, numpy.inf],
                        centroids_range: Tuple[float] = [-2.0, +2.0],
                        fwhms_range: Tuple[float] = [2.0, 3.5],
                        ncolumns: int | Tuple[int] = 140,
                        poly_degs: Dict[str, int] = {"centroids": 5, "fwhms": 6},
                        display_plots: bool = False) -> Tuple[Dict[str, TraceMask], Image]:

    # load continuum image  from file
    log.info(f"using flat image {os.path.basename(in_image)} for tracing")
    img = loadImage(in_image)
    img.setData(data=numpy.nan_to_num(img._data), error=numpy.nan_to_num(img._error))

    # extract usefull metadata from the image
    channel = img._header["CCD"][0]

    # read slitmap extension
    slitmap = img.getSlitmap()
    slitmap = slitmap[slitmap["spectrographid"] == int(img._header["SPEC"][-1])]
    # bad_fibers = slitmap["fibstatus"] == 1

    # perform median filtering along the dispersion axis to clean cosmic rays
    img = img.enhance(median_box=median_box, coadd=coadd, trust_errors=True, apply_mask=False)
    # fix counts boundaries after coadding columns

    # calculate centroids for reference column
    if correct_ref:
        ref_cent = img.match_reference_column(ref_column=LVM_REFERENCE_COLUMN)
    else:
        ref_cent = img._slitmap[f"ypix_{channel}"].data

    # trace centroids in each column
    log.info(f"going to trace fiber centroids using {ncolumns} columns")
    counts_guess, centroids_guess, fwhms_guess = img.guess_fibers(ref_column=LVM_REFERENCE_COLUMN, ref_centroids=ref_cent, fwhms_guess=fwhms_guess,
                                                                  counts_range=counts_range, centroids_range=centroids_range, fwhms_range=fwhms_range,
                                                                  ncolumns=ncolumns, solver="dogbox")

    # apply naive smoothing using a interpolant spline
    log.info("interpolating counts along X")
    counts_guess.fit_spline(smoothing=0.0, use_weights=False, min_samples_frac=0.7)
    log.info("interpolating centroids along X")
    centroids_guess.fit_polynomial(deg=poly_degs["centroids"], min_samples_frac=0.7)
    log.info("interpolating FWHMs along X")
    fwhms_guess.fit_polynomial(deg=poly_degs["fwhms"], min_samples_frac=0.7, clip=fwhms_range)
    counts_guess._coeffs = None
    centroids_guess._coeffs = None
    fwhms_guess._coeffs = None
    # counts_guess._samples_error = None
    # centroids_guess._samples_error = None
    # fwhms_guess._samples_error = None

    counts_guess.interpolate_data(axis="Y")
    centroids_guess.interpolate_data(axis="Y")
    fwhms_guess.interpolate_data(axis="Y")

    # convert to sigma
    sigmas_guess = copy(fwhms_guess) / 2.354

    guess_params = {
        "counts": counts_guess,
        "centroids": centroids_guess,
        "fwhms": fwhms_guess,
        "sigmas": sigmas_guess
    }
    for name, out_path in out_fiber_guess.items():
        guess_params[name].writeFitsData(out_path)

    return guess_params, img


def fit_fibers_params(
    in_image: str,
    in_fiber_guess: dict,
    out_fiber_pars: None | dict = None,
    out_model: str = None,
    out_ratio: str = None,
    median_box: tuple = (1, 10),
    coadd: None | int = None,
    ncolumns: int | Tuple[int] = 40,
    iblocks: List = range(LVM_NBLOCKS),
    npixels: int = 5,
    oversampling_factor: int = 10,
    niter: int = 2,
    measuring_conf: Dict = None,
    smoothing_conf: Dict = None,
    display_plots: bool = False
) -> Tuple[TraceMask, TraceMask, TraceMask]:
    """Trace fibers in a given image

    Given a continuum exposure, this function will trace the fibers
    and return the fiber centroids, flux, and FWHM.

    The first step is to perform a median filtering along the dispersion axis
    to clean cosmic rays. Then, the image is coadded using a Gaussian
    convolution along the dispersion axis to increase the S/N of the peaks. The
    fiber positions are extracted from the fibermap extension of the image
    header. The reference fiber positions are corrected using a
    cross-correlation between the reference fiber profile and the observed
    fiber profile.

    The first measurement of the fiber centroids is performed using individual
    Gaussian fittings per column in a selection of ncolumns across the X-axis.
    This first guess of the centroids is fitted with a polynomial.

    The centroids measured and fitted in the previous step are used to fit for
    the fiber profiles in the image along each ncolumns columns in the image. A
    number of nblocks of Gaussians are fitted simultaneously along each column.
    From each fitting the amplitude, centroid, and FWHM are estimated.

    Optionally, the amplitude, centroid, and FWHM traces can be fitted with
    polynomial functions or interpolated along the X-axis to fully sample the
    fibers.

    Optionally, bad/missing (non-illuminated) fibers can be interpolated using
    the information of the neighboring fibers. If the traces where fitted using
    polynomial functions, the bad/missing fibers are interpolated in the
    coefficients space. The interpolation of bad/missing fibers happens in data
    space otherwise.

    Parameters
    ----------
    in_image : str
        path to input image
    out_trace_cent : str
        path to output centroid trace
    out_trace_amp : str
        path to output amplitude trace
    out_trace_fwhm : str
        path to output FWHM trace
    in_trace_cent_guess : str
        path to input centroid guess trace
    correct_ref : bool, optional
        whether to correct reference fiber positions, by default False
    median_box : tuple, optional
        median box to use for cleaning cosmic rays, by default (1, 10)
    coadd : int, optional
        number of pixels to coadd along dispersion axis, by default 5
    method : str, optional
        method to use for tracing, by default "gauss"
    guess_fwhm : float, optional
        guess FWHM of fiber profiles, by default 3.0
    counts_threshold : float, optional
        threshold to use for fiber detection, by default 0.5
    max_diff : int, optional
        maximum difference between consecutive fiber positions, by default 1.5
    ncolumns : int or 2-tuple, optional
        number of columns to use for tracing, by default 18
    nblocks : int, optional
        number of blocks to use for tracing, by default 18
    iblocks : list, optional
        list of blocks to trace, by default []
    fwhm_limits: tuple, optional
        limits to use for FWHM fitting, by default (1.0, 3.5)
    fit_poly : bool, optional
        whether to fit a polynomial to the dispersion solution, by default False (interpolate in X axis)
    poly_deg : int or 3-tuple, optional
        degree of polynomial(s) to use when fitting amplitude, centroid and FWHM, by default 6
    intrpolate_missing : bool, optional
        whether to interpolate bad/missing fibers, by default True
    only_centroids : bool, optional
        whether to only trace centroids, by default False
    use_given_centroids : bool, optional
        whether to use given centroids, by default False
    display_plots : bool, optional
        whether to show plots on display or not, by default True

    Returns
    -------
    centroids : TraceMask
        fiber centroids
    flux : TraceMask
        fiber flux
    fwhm : TraceMask
        fiber FWHM

    Raises
    ------
    ValueError
        invalid polynomial degree
    ValueError
        invalid number of columns
    """

    if "centroids" not in in_fiber_guess:
        raise ValueError(f"Missing fiber 'centroids' in fibers guess parameters: {in_fiber_guess.keys()}")

    # define some LVM constants: profile shape and free parameters
    PROFILE_NAME = "mexhat"
    PROFILE = fp.PROFILES.get(PROFILE_NAME)
    PROFILE_PARNAMES = PROFILE.PARNAMES
    FREE_PARNAMES = ["counts", "centroids", "sigmas"]
    # define naive guess values
    GUESS = {"counts": 100e3, "sigmas": 0.5}
    # define naive bounds
    BOUNDS = {
        "counts": {"kind": "absolute", "range": (0.0, 1e7)},
        "centroids": {"kind": "relative", "range": (-0.5, +0.5)},
        "sigmas": {"kind": "absolute", "range": (0.1, 1.5)}}

    # load continuum image  from file
    log.info(f"using flat image {os.path.basename(in_image)} for tracing")
    img = loadImage(in_image)
    camera = img._header["CCD"]
    exposure = img._header["EXPOSURE"]
    img.setData(data=numpy.nan_to_num(img._data), error=numpy.nan_to_num(img._error))
    # enhance image by interpolating bad pixels with local median & coadding columns for higher SNR
    log.info(f"interpolating bad pixels with {median_box = } pixels and coadding {coadd} columns")
    img = img.enhance(median_box=median_box, coadd=coadd, trust_errors=True, apply_mask=True)

    # get fiber guess parameters
    columns = numpy.linspace(5, 4080, ncolumns, dtype="int")
    fixed_traces = {}
    for name in PROFILE_PARNAMES:
        if os.path.isfile(in_fiber_guess.get(name, "")):
            log.info(f"loading guess fiber '{name}' from '{os.path.basename(in_fiber_guess[name])}'")
            fixed_traces[name] = TraceMask.from_file(in_fiber_guess[name])
            fixed_traces[name].set_samples(columns=columns, from_data=True)
            fixed_traces[name].set_samples_error(columns=columns, from_error=True)
        else:
            fixed_traces[name] = TraceMask.create_empty(data_dim=(LVM_NFIBERS,img._dim[1]), samples_columns=columns, header=img._header, slitmap=img._slitmap)
            fixed_traces[name].fill(data=GUESS.get(name, numpy.nan), error=1.0, mask=False, samples=GUESS.get(name, numpy.nan), samples_error=1.0)
    guess_traces = {name: fixed_traces.pop(name) for name in FREE_PARNAMES}
    bounds = {name: BOUNDS.get(name) for name in FREE_PARNAMES}
    smoothing_conf["counts"][1]["clip"] = bounds["counts"]["range"]
    smoothing_conf["sigmas"][1]["clip"] = bounds["sigmas"]["range"]

    fitted_traces = copy(guess_traces)
    for iblock in iblocks:
        fitted_traces = img.iterative_block_trace(
                PROFILE_NAME, fitted_traces, fixed_traces, iblock, columns, bounds, measuring_conf, smoothing_conf,
                npixels=npixels, oversampling_factor=oversampling_factor, niter=niter)

    # define full set of fiber parameters
    fiber_params = fitted_traces.copy()
    fiber_params.update(fixed_traces)

    # evaluate model image
    log.info("evaluating model image")
    model_sum = ImageSum()
    for iblock in iblocks:
        fig, axs = create_subplots(to_display=display_plots, nrows=5, ncols=1, figsize=(15,7), sharey=True, sharex=True, layout="constrained")
        fig.suptitle(f"Isolated fibers in {exposure = } | {camera = } | {iblock = }", fontsize="xx-large")
        fig.supxlabel("Delta Y (pixel)", fontsize="xx-large")
        fig.supylabel("(model - data) / column counts", fontsize="xx-large")
        plt.ylim(-0.07, 0.07)
        model, _, _, _ = img.evaluate_fiber_model(traces=fiber_params, profile=PROFILE_NAME, iblock=iblock, axs=axs)
        model_sum.add(model)
        del model
        save_fig(fig, in_image, label=f"fiber_modeling_B{iblock+1}", figure_path="qa", to_display=display_plots)

    model = model_sum.result()
    del model_sum
    ratio = model / img

    if out_model is not None and out_ratio is not None:
        model.writeFitsData(out_model)
        ratio.writeFitsData(out_ratio)

    # write output traces
    if out_fiber_pars is not None:
        for name, out_fiber_par in out_fiber_pars.items():
            log.info(f"writing '{name}' trace to '{out_fiber_par}'")
            fitted_traces[name].writeFitsData(out_fiber_par)

    return fitted_traces, img, model, ratio


