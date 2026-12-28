# encoding: utf-8
#
# @Author: Alfredo Mejía-Narváez
# @Date: Feb 4, 2024
# @Filename: run_twilights.py
# @License: BSD 3-Clause
# @Copyright: SDSS-V LVM

from __future__ import annotations

import warnings
from typing import Tuple, List
from copy import deepcopy as copy
import numpy as np
from astropy.table import Table
from scipy.ndimage import median_filter
from scipy import interpolate
from matplotlib.gridspec import GridSpec

import bottleneck as bn
from lvmdrp import log
from lvmdrp.core.constants import SPEC_CHANNELS
from lvmdrp.core.header import read_frames_extension, write_frames_extension
from lvmdrp.core.tracemask import TraceMask
from lvmdrp.core.spectrum1d import Spectrum1D
from lvmdrp.core.rss import RSS, lvmFrame
from lvmdrp.core.fluxcal import butter_lowpass_filter
from lvmdrp.core.fit_profile import IFUGradient
from lvmdrp.utils import progress
from lvmdrp.core import dataproducts as dp
from lvmdrp.core.plot import plt, slit, plot_gradient_fit, plot_flat_consistency, save_fig
from lvmdrp import main as drp
from astropy import wcs
from astropy.io import fits
from astropy.stats import biweight_location


MASTER_CON_LAMPS = {"b": "ldls", "r": "ldls", "z": "quartz"}
SLITMAP = Table(drp.fibermap.data)


class lvmFlat(lvmFrame):
    """lvmFlat class"""

    def __init__(self, data=None, error=None, mask=None,
                 cent_trace=None, width_trace=None, wave_trace=None, lsf_trace=None,
                 header=None, slitmap=None, superflat=None, **kwargs):
        lvmFrame.__init__(self, data=data, error=error, mask=mask,
                     cent_trace=cent_trace, width_trace=width_trace,
                     wave_trace=wave_trace, lsf_trace=lsf_trace,
                     header=header, slitmap=slitmap, superflat=superflat)

        self._blueprint = dp.load_blueprint(name="lvmFlat")
        self._template = dp.dump_template(dataproduct_bp=self._blueprint, save=False)


def mkifuimage(
    x, y, flux, fibid, posang=0, RAobs=0, DECobs=0,
    platescale=112.36748321030637, # Focal plane platescale in "/mm
    pscale=0.01 # IFU image pixel scale in mm/pix
):

    # Create fiber image
    rspaxel=35.3/platescale/2 # spaxel radius in mm assuming 35.3" diameter chromium mask
    npix=flux.size # size of IFU image
    ima=np.zeros((npix,npix))+np.nan
    xima=x*pscale # x coordinate in mm of each pixel in image
    yima=y*pscale # y coordinate in mm of each pixel in image
    for i in range(len(flux)):
        sel=(xima-x[i])**2+(yima-y[i])**2<=rspaxel**2
        ima[sel]=flux[i]
    # flag CRPIX for visual reference
    ima[int(npix/2), int(npix/2)]=0

    # Create WCS for IFU image
    w = wcs.WCS(naxis=2)
    w.wcs.crpix = [int(npix/2)+1, int(npix/2)+1]
    skypscale=pscale*platescale/3600 # IFU image pixel scale in deg/pix
    posangrad=posang*np.pi/180
    w.wcs.cd=np.array([[skypscale*np.cos(posangrad), -1*skypscale*np.sin(posangrad)],[-1*skypscale*np.sin(posangrad), -1*skypscale*np.cos(posangrad)]])
    w.wcs.crval = [RAobs,DECobs]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    header = w.to_header()

    # create image
    hdu = fits.PrimaryHDU(ima, header=header)

    return ima, hdu


def fit_continuum(spectrum: Spectrum1D, mask_bands: List[Tuple[float,float]],
                  median_box: int, niter: int, threshold: Tuple[float,float]|float, knots: int|np.ndarray):
    """Fit a continuum to a spectrum using a spline interpolation

    Given a spectrum, this function fits a continuum using a spline
    interpolation and iteratively masks outliers below a given threshold of the
    fitted spline.

    Parameters
    ----------
    spectrum : lvmdrp.core.spectrum1d.Spectrum1D
        Spectrum to fit the continuum
    mask_bands : list
        List of wavelength bands to mask
    median_box : int
        Size of the median filter box
    niter : int
        Number of iterations to fit the continuum
    threshold : float or tuple of floats
        Threshold to mask outliers, if tuple, the first element is the lower
        threshold and the second element is the upper threshold
    knots : int or np.ndarray[float]
        Number of knots or actual knots to use in the spline fitting

    Returns
    -------
    best_continuum : np.ndarray
        Best fit continuum
    continuum_models : list
        List of continuum models for each iteration
    masked_pixels : np.ndarray
        Masked pixels in all iterations
    tck : tuple
        Spline parameters
    """
    # early return if no good pixels
    continuum_models = []
    masked_pixels = copy(spectrum._mask)
    good_pix = ~masked_pixels
    if good_pix.sum() == 0:
        return np.ones_like(spectrum._wave) * np.nan, continuum_models, masked_pixels, np.array([])

    # define main arrays
    wave = spectrum._wave[good_pix]
    data = spectrum._data[good_pix]

    # define spline fitting parameters
    if isinstance(knots, int):
        nknots = knots
        knots = np.linspace(wave[wave.size // nknots], wave[-1 * wave.size // nknots], nknots)
    elif isinstance(knots, (list, tuple, np.ndarray)):
        knots = np.asarray(knots)
    else:
        raise TypeError(f"invalid type for {knots = }, {type(knots)}")
    if mask_bands:
        mask = np.ones_like(knots, dtype="bool")
        for iwave, fwave in mask_bands:
            mask[(iwave<=knots)&(knots<=fwave)] = False
        knots = knots[mask]

    # fit first spline
    tck = interpolate.splrep(wave, data, t=knots, task=-1)
    spline = interpolate.splev(spectrum._wave, tck)

    # iterate to mask outliers and update spline
    if threshold is not None and isinstance(threshold, (float, int)):
        threshold = (threshold, np.inf)
    for i in range(niter):
        residuals = spline - spectrum._data
        mask = spline - threshold[0]*np.nanstd(residuals) > spectrum._data
        mask |= spline + threshold[1]*np.nanstd(residuals) < spectrum._data

        # add new outliers to mask
        masked_pixels |= mask

        # update spline
        tck = interpolate.splrep(spectrum._wave[~masked_pixels], spectrum._data[~masked_pixels], t=knots, task=-1)
        new_spline = interpolate.splev(spectrum._wave, tck)
        continuum_models.append(new_spline)
        if np.mean(np.abs(new_spline - spline) / spline) <= 0.01:
            break
        else:
            spline = new_spline

    best_continuum = continuum_models.pop(-1)
    return best_continuum, continuum_models, masked_pixels, tck


def to_native_wave(rss, wave=None):

    if not rss._header.get("WAVREC", False):
        warnings.warn("input RSS is not rectified, nothing to do")
        return rss

    # get native wavelength grid or use the one given
    if wave is None and rss._wave_trace is not None:
        trace = TraceMask.from_coeff_table(rss._wave_trace)
        wave = trace.eval_coeffs()
    elif wave is not None:
        pass
    else:
        raise ValueError(f"missing wavelength trace information: {rss._wave_trace = }")

    new_rss = copy(rss)
    new_rss.setData(
        data=np.zeros((rss._fibers, wave.shape[1]), dtype="float32"),
        error=np.zeros((rss._fibers, wave.shape[1]), dtype="float32"),
        mask=np.zeros((rss._fibers, wave.shape[1]), dtype="bool")
    )

    # reset header keywords to match original wavelength grid state
    new_rss._header["WAVREC"] = False
    if "CRPIX1" in new_rss._header:
        del new_rss._header["CRPIX1"]
    if "CRVAL1" in new_rss._header:
        del new_rss._header["CRVAL1"]
    if "CDELT1" in new_rss._header:
        del new_rss._header["CDELT1"]
    if "CTYPE1" in new_rss._header:
        del new_rss._header["CTYPE1"]

    # interpolate data, error, mask and sky arrays from rectified grid to original grid
    for ifiber in range(rss._fibers):
        f = interpolate.interp1d(rss._wave, rss._data[ifiber], kind="linear", bounds_error=False, fill_value=np.nan)
        new_rss._data[ifiber] = f(wave[ifiber]).astype("float32")
        f = interpolate.interp1d(rss._wave, rss._error[ifiber], kind="linear", bounds_error=False, fill_value=np.nan)
        new_rss._error[ifiber] = f(wave[ifiber]).astype("float32")
        f = interpolate.interp1d(rss._wave, rss._mask[ifiber], kind="nearest", bounds_error=False, fill_value=1)
        new_rss._mask[ifiber] = f(wave[ifiber]).astype("bool")

    return new_rss


def _unlit_std_fibers(fflat: RSS, select_exposed: np.ndarray, threshold: float = 0.5, half_width: int = 15,
                      expnum: int = None) -> np.ndarray:
    """Find the standard fibers named as exposed in a flat exposure that received no light

    The flat of each such fiber is compared with the median flat of the good science fibers
    within `half_width` slit positions on the same spectrograph. Lit standard fibers are at
    0.9-1.3 of their neighbors; a fiber named by CALIBFIB that was not lit is near 0.

    Parameters
    ----------
    fflat : RSS
        Fiber flat of one exposure
    select_exposed : numpy.ndarray
        Boolean selection of the standard fibers named as exposed
    threshold : float, optional
        Lowest ratio to the neighbors counted as lit, by default 0.5
    half_width : int, optional
        Half width in slit positions of the neighborhood, by default 15
    expnum : int, optional
        Exposure number, for the log only

    Returns
    -------
    numpy.ndarray
        Boolean selection of the named standard fibers that received no light
    """
    slitmap = fflat._slitmap
    spec = np.asarray(slitmap["spectrographid"])
    good_sci = (slitmap["telescope"] == "Sci") & (slitmap["fibstatus"] == 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        level = np.nanmedian(np.where(fflat._mask, np.nan, fflat._data), axis=1)
    unlit = np.zeros(len(slitmap), dtype=bool)
    for i in np.where(select_exposed)[0]:
        lo, hi = max(i - half_width, 0), min(i + half_width + 1, len(slitmap))
        near = np.arange(lo, hi)[good_sci[lo:hi] & (spec[lo:hi] == spec[i])]
        ref = np.nanmedian(level[near]) if len(near) else np.nan
        ratio = level[i] / ref if np.isfinite(ref) and ref > 0 else np.nan
        if not ratio >= threshold:
            unlit[i] = True
            log.warning(f"  for {expnum = } standard fiber {slitmap['orig_ifulabel'][i]} was named as exposed but is at "
                        f"{ratio:.3f} of its science neighbors: not lit, interpolated from its slit neighbors")
            progress.note(f"WARNING standard fiber {slitmap['orig_ifulabel'][i]} not lit in twilight {expnum}")
    return unlit


def _removed_gradient_cards(fflats: List[RSS], channel: str) -> List[Tuple[str, float, str]]:
    """Header cards with what was removed from the flat exposures of a master flat, and when they were taken

    The IFU gradient and the spectrograph factors removed from each exposure are in its
    FIBERFLAT GCOEFF and FACTOR keywords (see `fit_fiberflat`). The master has none of them,
    so it records their median over the exposures and, for the gradient and the factors,
    their standard deviation. The cards are named `<channel> TWIREM ...`, not FIBERFLAT,
    because the FIBERFLAT keywords of a master stand for corrections applied to the master.

    Parameters
    ----------
    fflats : list[RSS]
        Fiber flats of the exposures, with the headers written by `fit_fiberflat`
    channel : str
        Channel of the flats

    Returns
    -------
    list[tuple[str, float, str]]
        Keyword, value and comment of each card; values missing in all exposures are left out
    """
    sci = np.asarray(fflats[0]._slitmap["telescope"] == "Sci")
    x = np.asarray(fflats[0]._slitmap["xpmm"], dtype=float)[sci]
    y = np.asarray(fflats[0]._slitmap["ypmm"], dtype=float)[sci]

    removed = {"GX": [], "GY": [], "F1": [], "F2": [], "F3": []}
    for fflat in fflats:
        hdr = fflat._header
        try:
            coeffs = [float(hdr[f"{channel} FIBERFLAT GCOEFF{i}"]) for i in (1, 2, 3, 4)]
            factors = np.array([float(hdr[f"{channel} FIBERFLAT FACTOR{i}"]) for i in (1, 2, 3)])
        except KeyError:
            continue
        # coefficients of 1, y, x and xy
        level = np.nanmean(IFUGradient.ifu_gradient(coeffs, x, y, normalize=False))
        removed["GX"].append(1000 * coeffs[2] / level)
        removed["GY"].append(1000 * coeffs[1] / level)
        for i, factor in enumerate(factors / factors.mean()):
            removed[f"F{i+1}"].append(100 * (factor - 1))

    cards = [(f"{channel} TWIREM NEXP", len(removed["GX"]), "exposures with gradient and factors removed")]
    if removed["GX"]:
        for name, values in removed.items():
            what, unit = (f"gradient in {name[1].lower()}", "%/10mm") if name[0] == "G" else (f"factor of sp{name[1]}", "%")
            cards.append((f"{channel} TWIREM {name}", round(float(np.median(values)), 3), f"removed {what}, median [{unit}]"))
            cards.append((f"{channel} TWIREM {name}SD", round(float(np.std(values)), 3), f"removed {what}, std dev [{unit}]"))

    for name, key, comment in (("KMIRROR", "TESCIKM", "Sci K-mirror angle, median [deg]"),
                               ("FOCUS", "TESCIFO", "Sci telescope focus, median"),
                               ("BENTEMPI", "BENTEMPI", "Sci telescope bench temperature, median [degC]"),
                               ("TEMPSCI", "TEMPSCI", "outside the Sci telescope, median [degC]"),
                               ("LABTEMP", "LABTEMP", "spectrograph room temperature, median [degC]")):
        values = []
        for fflat in fflats:
            try:
                value = float(fflat._header[key])
            except (KeyError, TypeError, ValueError):
                continue
            # -999 stands for a missing value
            if np.isfinite(value) and value > -900:
                values.append(value)
        if values:
            cards.append((f"{channel} TWIREM {name}", round(float(np.median(values)), 2), comment))
    return cards


def combine_twilight_sequence(in_twilights: list[str], in_fflats: List[str], out_mflat: str, out_lvmflats: List[str],
                              in_cents: List[str], in_widths: List[str],
                              in_waves: List[str], in_lsfs: List[str], comb_method: str = "biweight",
                              display_plots: bool = False) -> RSS:
    """Combine twilight exposures into a master fiberflat RSS object and create lvmFlat products.

    This function processes a sequence of twilight exposures and their
    corresponding fiberflats to create a master fiberflat RSS object. It
    averages the fiber throughput of all non-standard fibers while ensuring
    that standard fibers are placed in their respective positions. The
    resulting master fiberflat is resampled to a native wavelength grid,
    interpolated to handle masked fibers, and saved to the specified output
    path. Additionally, lvmFlat products are created for each twilight
    exposure, incorporating calibration information.

    Parameters
    ----------
    in_twilights : list[str]
        List of paths to twilight RSS exposures.
    in_fflats : list[str]
        List of paths to individual fiberflat exposures.
    out_mflat : str
        Output path to save the master fiberflat RSS object.
    out_lvmflats : list[str]
        List of output paths to save the lvmFlat objects for each twilight exposure.
    in_cents : list[str]
        List of paths to fiber centroid traces for each channel.
    in_widths : list[str]
        List of paths to fiber width traces for each channel.
    in_waves : list[str]
        List of paths to wavelength solution traces for each channel.
    in_lsfs : list[str]
        List of paths to LSF solution traces for each channel.
    comb_method : str, optional
        Method used to combine the individual fiberflats, by default "biweight".
    display_plots : bool, optional
        Whether to display diagnostic plots during processing, by default False.

    Returns
    -------
    mflat : RSS
        Master fiberflat RSS object.

    Notes
    -----
    To keep the memory low, the twilights are read one at a time, twice (to find the
    exposed standard fiber, then to make the lvmFlat products), and each lvmFlat is
    written and released before the next is made. Only the individual fiberflats,
    which are combined together, are held all at once.
    """

    log.info(f"loading {len(in_fflats)} flat fields")
    fflats = [RSS.from_file(in_fflat) for in_fflat in in_fflats]

    log.info(f"loading fiber centroids from {in_cents}")
    mcent = TraceMask.from_spectrographs(*[TraceMask.from_file(in_cent) for in_cent in in_cents])
    log.info(f"loading fiber widths from {in_widths}")
    mwidth = TraceMask.from_spectrographs(*[TraceMask.from_file(in_width) for in_width in in_widths])
    log.info(f"loading wavelength traces from {in_waves}")
    mwave = TraceMask.from_spectrographs(*[TraceMask.from_file(in_wave) for in_wave in in_waves])
    log.info(f"loading LSF traces from {in_lsfs}")
    mlsf = TraceMask.from_spectrographs(*[TraceMask.from_file(in_lsf) for in_lsf in in_lsfs])

    # select non-std fibers
    fibermap =  fflats[0]._slitmap
    select_allstd = fibermap["telescope"] == "Spec"
    # select_nonstd = ~select_allstd
    log.info(f"identifying exposed standard fibers in sequence of {len(fflats)} flat fields:")
    for in_twilight, fflat in zip(in_twilights, fflats):
        twilight = RSS.from_file(in_twilight)
        expnum = twilight._header["EXPOSURE"]

        # get exposed standard fiber ID
        fiber_id = twilight._header.get("CALIBFIB")
        if fiber_id is None:
            snrs = bn.nanmedian(twilight._data / twilight._error, axis=1)
            select_nonexposed = select_allstd & (snrs < 50)
            fiber_id = fibermap[~select_nonexposed]["orig_ifulabel"]
            log.info(f"  for {expnum = } no CALIBFIB header keyword found, inferred {fiber_id = }")
        else:
            select_nonexposed = select_allstd & (fibermap["orig_ifulabel"] != fiber_id)
            log.info(f"  for {expnum = } exposed {fiber_id = }")
        # a named standard fiber that received no light (CALIBFIB set, nothing lit) is not used
        select_nonexposed |= _unlit_std_fibers(fflat, select_allstd & ~select_nonexposed, expnum=expnum)
        # put std fibers in the right position
        fflat._data[select_nonexposed] = np.nan
        fflat._error[select_nonexposed] = np.nan
        fflat._mask[select_nonexposed] = True
    del twilight

    # TODO: reject outlying flat fields before combining
    log.info(f"combining {len(fflats)} individual flat fields using {comb_method = }")
    mflat = RSS()
    mflat.combineRSS(fflats, method=comb_method)
    channel = mflat._header["CCD"]
    # clean all factor-related keywords to avoid confusion when correcting mflat later
    del mflat._header[f"{channel} FIBERFLAT CWAVE"]
    del mflat._header[f"{channel} FIBERFLAT DWAVE"]
    del mflat._header[f"{channel} FIBERFLAT COADD"]
    del mflat._header["*FIBERFLAT GCOEFF?"]
    del mflat._header["*FIBERFLAT FACTOR?"]
    # record what was removed from the exposures, and their conditions
    for keyword, value, comment in _removed_gradient_cards(fflats, channel):
        mflat.setHdrValue(f"HIERARCH {keyword}", value, comment)

    # mask invalid pixels
    mflat._mask |= np.isnan(mflat._data) | (mflat._data <= 0) | np.isinf(mflat._data)
    mflat._mask |= np.isnan(mflat._error) | (mflat._error <= 0) | np.isinf(mflat._error)
    # record which standard fibers were measured and which are interpolated from their slit neighbors
    std_interpolated = select_allstd & mflat._mask.all(axis=1)
    mflat.setHdrValue("STDFMEAS", int((select_allstd & ~std_interpolated).sum()), "standard fibers with a measured flat")
    mflat.setHdrValue("STDFINTP", int(std_interpolated.sum()), "standard fibers interpolated from slit neighbors")
    missing = sorted(int(label.split("-")[1]) for label in fibermap[std_interpolated]["orig_ifulabel"] if label.startswith("P1-"))
    mflat.setHdrValue("STDFMISS", ",".join(map(str, missing)), "P1 standard fibers not measured")
    log.info(f"standard fibers: {(select_allstd & ~std_interpolated).sum()} measured, {std_interpolated.sum()} interpolated "
             f"({', '.join(fibermap[std_interpolated]['orig_ifulabel'])})")
    log.info(f"interpolating {mflat._mask.sum()} masked pixels ({mflat._mask.all(axis=1).sum()} fibers)")
    # interpolate masked fibers if any remaining
    mflat = mflat.interpolate_data(axis="X")
    mflat = mflat.interpolate_data(axis="Y")

    ncols = 6
    nrows = int(np.ceil(len(fflats)/ncols))
    fig = plt.figure(figsize=(14,3*(3+len(fflats))))
    fig.suptitle(f"Combined flat field consistency for {channel = }", fontsize="xx-large")
    gs = GridSpec(nrows + len(fflats), ncols, hspace=0.3, wspace=0.05, left=0.07, right=0.99, bottom=0.1, top=0.97, figure=fig)
    axs_con = [fig.add_subplot(gs[i, j]) for i in range(nrows) for j in range(ncols)]
    [ax.tick_params(labelbottom=ax.get_subplotspec().is_last_row(), labelleft=ax.get_subplotspec().is_first_col()) for ax in axs_con]
    [(ax.sharex(axs_con[0]), ax.sharey(axs_con[0])) for ax in axs_con[1:]]
    [ax.set_ylabel("Frequency", fontsize="large") for ax in axs_con[::ncols]]
    [ax.set_xlabel("mflat / flat", fontsize="large") for i, ax in enumerate(axs_con[-ncols:])]
    plot_flat_consistency(fflats=fflats, mflat=mflat, log_scale=False, spec_wise=True, labels=True, axs=axs_con)

    mflat.set_wave_trace(mwave)
    mflat.set_lsf_trace(mlsf)
    mflat = to_native_wave(mflat)
    log.info(f"writing master flat field to {out_mflat}")
    mflat.writeFitsData(out_mflat, replace_masked=False)

    # create lvmFlat objects
    log.info(f"creating lvmFlat products for {len(in_twilights)} exposures:")
    for i, (fflat, in_twilight) in enumerate(zip(fflats, in_twilights)):
        twilight = RSS.from_file(in_twilight)
        # collect parameters for fitting factors in twilights
        cwave, dwave = fflat._header[f"{channel} FIBERFLAT CWAVE"], fflat._header[f"{channel} FIBERFLAT DWAVE"]
        groupby = fflat._header[f"{channel} FIBERFLAT GROUPBY"]
        coadd_method = fflat._header[f"{channel} FIBERFLAT COADD"]

        expnum = twilight._header["EXPOSURE"]
        twilight.set_wave_trace(mwave)
        twilight.set_lsf_trace(mlsf)
        if twilight._header.get("WAVEREC", False):
            raise ValueError(f"twilight of {expnum = } is wavelength-rectified")

        twilight /= mflat
        lvmflat = lvmFlat(data=twilight._data, error=twilight._error, mask=twilight._mask, header=twilight._header,
                          cent_trace=mcent, width_trace=mwidth,
                          wave_trace=mwave, lsf_trace=mlsf,
                          superflat=mflat._data, slitmap=twilight._slitmap)
        log.info(f"  writing lvmFlat to {out_lvmflats[i]}")
        lvmflat.writeFitsData(out_lvmflats[i])

        log.info(f"  resampling exposure {expnum = } to rectified wavelength grid")
        lvmflat_r = lvmflat.rectify_wave(wave_range=SPEC_CHANNELS[channel], wave_disp=0.5)

        # fit factors in twilights
        log.info(f"  removing factors with parameters: {cwave = :.2f}, {dwave = :.2f} Angstrom, {coadd_method = } and fibers {groupby = }")
        x, y, z, coeffs, factors = lvmflat_r.fit_ifu_gradient(
            guess_coeffs=[1,0,0,0], fixed_coeffs=[3],
            cwave=cwave, dwave=dwave, coadd_method=coadd_method, groupby=groupby)
        lvmflat_r = lvmflat_r.remove_ifu_gradient(coeffs=coeffs, factors=factors, groupby=groupby)

        ax_twi = fig.add_subplot(gs[nrows+i, :], sharex=locals().get("ax_twi"))
        ax_twi.tick_params(labelbottom=ax_twi.get_subplotspec().is_last_row())
        ax_twi.set_ylim(0.98, 1.02)
        if ax_twi.get_subplotspec().is_last_row():
            ax_twi.set_xlabel("Fiber ID", fontsize="large")
        ax_twi.set_ylabel("Normalized counts")
        ax_twi.set_title(f"{expnum = }", fontsize="large", loc="left")
        # every 20th wavelength column only: the figure keeps each column as a line until it is saved
        # (all ~4500 columns of all exposures took ~5 GB); alpha raised to keep the cloud's density
        slit(rss=lvmflat_r, cwave=cwave, dwave=dwave, comb_stat=np.nanmean, data=lvmflat_r._data[:, ::20],
             data_alpha=0.4, ax=ax_twi, margins_percent=[0.2,0.5,1.0])
        del twilight, lvmflat, lvmflat_r
    save_fig(fig, out_mflat, to_display=display_plots, figure_path="qa", label="fiberflat_consistency")

    return mflat

def _reference_error(rss, ref_kind, interpolate_invalid=False):
    if isinstance(rss, RSS):
        error = rss._error.copy()
    elif isinstance(rss, np.ndarray):
        error = np.atleast_2d(rss).T * 0.0
    else:
        raise TypeError(f"Invalid type for `rss`: {type(rss)}. Expected lvmdrp.core.rss.RSS or numpy array")

    if callable(ref_kind):
        ref_error = np.sqrt(ref_kind(error**2, axis=0))
    elif isinstance(ref_kind, int):
        ref_error = error[ref_kind, :]
    else:
        raise TypeError(f"Invalid type for `ref_kind`: {type(ref_kind)}. Expected an integer or a callable(x, axis)")

    if interpolate_invalid:
        mask = np.isfinite(ref_error)
        ref_error = np.interp(rss._wave, rss._wave[mask], ref_error[mask])

    return ref_error

def _reference_fiber(rss, ref_kind, interpolate_invalid=True, ax=None):

    if isinstance(rss, RSS):
        data = rss._data.copy()
    elif isinstance(rss, np.ndarray):
        data = np.atleast_2d(rss).T
    else:
        raise TypeError(f"Invalid type for `rss`: {type(rss)}. Expected lvmdrp.core.rss.RSS or numpy array")

    if callable(ref_kind):
        ref_spectrum = ref_kind(data, axis=0)
    elif isinstance(ref_kind, int):
        ref_spectrum = data[ref_kind, :]
    else:
        raise TypeError(f"Invalid type for `ref_kind`: {type(ref_kind)}. Expected an integer or a callable(x, axis)")

    if interpolate_invalid:
        mask = np.isfinite(ref_spectrum)
        ref_spectrum = np.interp(rss._wave, rss._wave[mask], ref_spectrum[mask])

    ref_error = _reference_error(rss, ref_kind, interpolate_invalid)

    if ax is not None:
        ax.step(rss._wave, ref_spectrum, where="mid", color="0.2", lw=1)
        ylims = ax.get_ylim()
        ax.fill_between(rss._wave, ref_spectrum-ref_error, ref_spectrum+ref_error, step="mid", color="0.2", lw=0, alpha=0.2, zorder=-999)
        if "mask" in locals():
            ax.vlines(rss._wave[~mask], *ax.get_ylim(), lw=2, color="0.8", zorder=-9)
        ax.set_ylim(*ylims)

    return ref_spectrum

def get_flatfield(rss, ref_kind=lambda x: biweight_location(x, ignore_nan=True), norm_column=None, norm_kind=np.nanmean, interpolate_invalid=True, smoothing=0.1, axs={}):

    ref_fiber = _reference_fiber(rss, ref_kind=ref_kind, interpolate_invalid=interpolate_invalid, ax=axs.pop("ref_fiber", None))

    flatfield_r = rss / ref_fiber
    if norm_column is not None:
        if callable(norm_kind):
            normalization = norm_kind(flatfield_r._data[:, norm_column], axis=0)
        elif isinstance(norm_kind, int):
            normalization = flatfield_r._data[norm_kind, norm_column]
        else:
            raise TypeError(f"Invalid type for `norm_kind`: {type(norm_kind)}. Expected an integer or a callable(x, axis)")
    else:
        normalization = 1.0

    flatfield_r /= normalization
    flatfield = copy(flatfield_r)

    if interpolate_invalid or smoothing > 0:
        flatfield = flatfield.interpolate_data(axis="X")
    if smoothing > 0:
        nyq = 1 / (rss._wave[1] - rss._wave[0])
        for ifiber in range(flatfield_r._fibers):
            spec = flatfield.getSpec(ifiber)

            select = np.isfinite(spec._data)
            # reject fiber that has half of the pixels masked or
            # less than `padlen` valid pixels
            if spec._mask.sum() >= spec._mask.size // 2 or select.sum() <= 15:
                continue

            spec._data[select] = butter_lowpass_filter(median_filter(spec._data[select], 51), smoothing, nyq)
            spec._error[select] = np.sqrt(butter_lowpass_filter(median_filter(spec._error[select]**2, 51), smoothing, nyq))

            flatfield.setSpec(ifiber, spec)

    axs_sm = axs.get("smoothing", None)
    if axs_sm is not None:
        wave_ = np.repeat([rss._wave], rss._fibers, axis=0)
        zscores = (flatfield._data - flatfield_r._data) / np.sqrt(flatfield_r._error**2 + flatfield._error**2)
        mean = bn.nanmean(zscores, axis=0)
        stddev = bn.nanstd(zscores, axis=0)
        axs_sm.axhspan(-1.0, +1.0, lw=0, fc="0.7", alpha=0.5)
        axs_sm.axhline(ls="--", lw=0.5, color="w")
        axs_sm.plot(wave_.T, zscores.T, ",", color="0.2", alpha=0.1)
        axs_sm.plot(rss._wave, mean, lw=0.5, color="0.8")
        axs_sm.plot(rss._wave, mean-stddev, lw=0.5, color="0.8")
        axs_sm.plot(rss._wave, mean+stddev, lw=0.5, color="0.8")
        axs_sm.set_ylim(-1.5, +1.5)

    return flatfield, flatfield_r, ref_fiber, normalization

def get_flatfield_sequence(rsss, ref_kind=lambda x: biweight_location(x, ignore_nan=True), norm_column=None, norm_kind=np.nanmean, interpolate_invalid=True):
    flatfields, flatfields_r = [], []
    ref_fibers = np.zeros((len(rsss), rsss[0]._pixels.size))
    normalizations = np.zeros(len(rsss))
    for i, rss in enumerate(rsss):
        flatfield, flatfield_r, ref_fibers[i], normalizations[i] = get_flatfield(rss, ref_kind=ref_kind, norm_column=norm_column, norm_kind=norm_kind, interpolate_invalid=interpolate_invalid)
        flatfields.append(flatfield)
        flatfields_r.append(flatfield_r)
    return flatfields, flatfields_r, ref_fibers, normalizations

def normalize_spec(rss, cwave, dwave=8, norm_stat=np.nanmean):
    slitmap = rss._slitmap
    sp1_sel = slitmap["spectrographid"] == 1
    sp2_sel = slitmap["spectrographid"] == 2
    sp3_sel = slitmap["spectrographid"] == 3

    hw = dwave // 2
    wave_sel = (cwave-hw < rss._wave)&(rss._wave < cwave+hw)
    data = rss._data.copy()
    data[:, ~wave_sel] = np.nan
    sp1_norm = norm_stat(data[sp1_sel])
    sp2_norm = norm_stat(data[sp2_sel])
    sp3_norm = norm_stat(data[sp3_sel])

    rss_n = copy(rss)
    rss_n._data[sp1_sel] /= sp1_norm
    rss_n._data[sp2_sel] /= sp2_norm
    rss_n._data[sp3_sel] /= sp3_norm
    return rss_n

def iterate_gradient_fit(rss, cwave, dwave=8, guess_coeffs=[1,2,3,0], fixed_coeffs=[3], groupby="spec", coadd_method="average", niter=10, thresholds=(0.005, 0.005), axs=None):

    rss_g = copy(rss)

    # first gradient fit
    x, y, z, coeffs, factors = rss_g.fit_ifu_gradient(cwave=cwave, dwave=dwave, guess_coeffs=guess_coeffs, fixed_coeffs=fixed_coeffs, groupby=groupby, coadd_method=coadd_method)
    _, gradient_final, factors_final = rss_g.eval_ifu_gradient(coeffs, factors, groupby, normalize=True)
    log.info(f"initial factors         = {np.round(factors, 4)}")
    log.info(f"initial gradient across = {gradient_final.max()/gradient_final.min():.4f}")

    fthr, gthr = thresholds

    i = 0
    log.info(f"iteratively fitting gradient for up to {niter = }")
    while True:
        # gradient residual
        rss_g = rss_g.remove_ifu_gradient(coeffs=coeffs, factors=factors, groupby=groupby)
        x, y, z_res, coeffs, factors = rss_g.fit_ifu_gradient(cwave=cwave, dwave=dwave,
                                                              guess_coeffs=guess_coeffs, fixed_coeffs=fixed_coeffs,
                                                              groupby=groupby, coadd_method=coadd_method)
        _, gradient_residual, factors_residual = rss_g.eval_ifu_gradient(coeffs, factors, groupby, normalize=True)
        fres, gres = np.abs(factors_residual.max() - 1), np.abs(gradient_residual.max() / gradient_residual.min() - 1)

        log.info(f" iteration {i+1}/{niter}")
        log.info(f"     factors            = {np.round(factors_residual[::rss._fibers//factors.size], 4)}")
        log.info(f"     gradient across    = {gradient_residual.max()/gradient_residual.min():.4f}")
        log.info(f"     factors residuals  = {fres:.4f}")
        log.info(f"     gradient residuals = {gres:.4f}")
        if (fthr > fres and gthr > gres) or i+1 == niter:
            break

        # propagate residuals
        gradient_final *= gradient_residual
        factors_final *= factors_residual
        i += 1
    if i == 0:
        log.info("no further iterations needed")

    log.info(f"fitted factors          = {np.round(factors_final[::rss._fibers//factors.size], 4)}")
    log.info(f"fitted gradient across  = {gradient_final.max()/gradient_final.min():.4f}")

    rss_gradient = rss / rss_g
    _, _, _, coeffs, factors = rss_gradient.fit_ifu_gradient(cwave=cwave, dwave=dwave, guess_coeffs=guess_coeffs, fixed_coeffs=fixed_coeffs, groupby=groupby, coadd_method=coadd_method)

    if isinstance(axs, (list, tuple)) and len(axs) == 2:
        axs_fin, axs_res = axs
        plot_gradient_fit(rss._slitmap, z, gradient_final, factors_final, telescope="Sci", marker_size=15, axs=axs_fin, labels=True)
        plot_gradient_fit(rss_g._slitmap, z_res, gradient_residual, factors_residual, telescope="Sci", marker_size=15, axs=axs_res, labels=False)
    elif isinstance(axs, plt.Axes):
        plot_gradient_fit(rss._slitmap, z, gradient_final, factors_final, telescope="Sci", marker_size=15, axs=axs_fin, labels=True)

    return x, y, z, coeffs, factors

def fit_fiberflat(in_rss, out_flat, out_rss, ref_kind=600, guess_coeffs=[1,2,3,0], fixed_coeffs=[3], groupby="spec",
                  norm_cwave=None, norm_dwave=8, coadd_method="average", smoothing=0.1, interpolate_invalid=True, display_plots=False):
    """Creates a flatfield given a flat (twilight, dome) exposure

    The input RSS needs to be wavelength calibrated, rectified and LSF matched

    The following steps are followed:
        - For each exposure:
            * Normalize by the chosen reference fiber
            * Normalize by spectrograph at `norm_cwave` (chosen to be a strong sky line)
        - Combine the resulting flatfields into a master
        - For each exposure:
            * Apply flatfield to each twilight exposure
            * Fit gradient and correct each telescope IFU by it
        - Combine gradient corrected flatfields into final master

    **NOTE:** This algorithm proposed by Guillermo Blanc, will produce a
    flatfield that accounts for the spectrograph shutter timing issue at the
    cost of a flatfield that doesn't fully account for spectrograph to
    spectrograph throughput variations. As a consequence the resulting
    flatfield will have to be corrected using the same sky line at `norm_cwave`
    extracted and measured during science reductions, where we expect shutter
    timing issues to be within 1%.

    **NOTE:** This same procedure could be applied to dome flats, provided we
    can use >80s exposures to reliably measure the spectrograph to spectrograph
    throughput. LDLS seem to be the best option.

    Parameters
    ----------
    in_rss : str
        Path to inpput flat exposure (e.g., twilight, dome)
    out_flat : str
        Path to output flatfield
    out_rss : str, optional
        Path to self-flatfielded flat exposure
    ref_kind : int|callable, optional
        Position of the reference fiber in RSS or a callable to produce one, by default 600
    groupby : str, optional
        Fit factors to fiber groups by 'spec' or 'quad', by default 'spec'
    norm_cwave : int|None, optional
        Normalization wavelength, by default None
    norm_dwave : int, optional
        Normalization wavelength window around `norm_cwave`, by default 8 Angstroms
    coadd_method : str, optional
        Coadding method used during IFU gradient fitting, by default 'average'
    interpolate_invalid : bool, optional
        Interpolate invalid pixels (NaN, infinity), by default True
    smoothing : float, optional
        Perform a low-pass filtering to remove artifacts and denoise, by default 0.1
    display_plots : bool, optional
        Whether to display plots or not, by default False

    Returns
    -------
    lvmdrp.core.rss.RSS
        Flatfield with not gradient/factor corrections
    lvmdrp.core.rss.RSS
        Flatfield with gradient/factor corrections
    lvmdrp.core.rss.RSS
        Flatfielded flat exposure
    """

    log.info(f"loading flat exposure at {in_rss}")
    rss = RSS.from_file(in_rss)
    expnum = rss._header["EXPOSURE"]
    imagetyp = rss._header["IMAGETYP"]
    channel = rss._header["CCD"]
    unit = rss._header['BUNIT']

    fig = plt.figure(figsize=(14,3*5))
    fig.suptitle(f"Fiber flatfield from '{imagetyp}' exposure, {channel = }, {expnum = }", fontsize="xx-large")
    gs_sed = GridSpec(5, 5, hspace=0.3, wspace=0.01, left=0.07, right=0.99, bottom=0.1, top=0.9, figure=fig)
    gs_ifu = GridSpec(5, 5, hspace=0.01, wspace=0.01, left=0.07, right=0.99, bottom=0.01, top=0.9, figure=fig)
    ax_ref = fig.add_subplot(gs_sed[:2, :])
    ax_ref.tick_params(labelbottom=False)
    ax_ref.set_title(f"Reference fiber using {ref_kind.__name__ if callable(ref_kind) else ref_kind}", loc="left", fontsize="large")
    ax_ref.set_ylabel(f"Counts ({unit})", fontsize="large")
    ax_ref.ticklabel_format(axis="y", style="sci", scilimits=(-4, 4))
    ax_ref.axvspan(norm_cwave-norm_dwave//2, norm_cwave+norm_dwave//2, color="tab:blue", alpha=0.5, lw=0)
    ax_smo = fig.add_subplot(gs_sed[-3, :], sharex=ax_ref)
    ax_smo.set_title(f"Smoothing quality with {smoothing = }", loc="left", fontsize="large")
    ax_smo.set_ylabel("Z-scores", fontsize="large")
    ax_smo.set_xlabel("Wavelength (Angstroms)", fontsize="large")
    axs_fin = [fig.add_subplot(gs_ifu[-2, j]) for j in range(5)]
    axs_fin[0].set_ylabel("gradient correction", fontsize="large")
    axs_res = [fig.add_subplot(gs_ifu[-1, j]) for j in range(5)]
    axs_res[0].set_ylabel("gradient residual", fontsize="large")

    log.info(f"calculating flatfield from '{imagetyp}' exposure, {channel = }, {expnum = }, with parameters: {ref_kind = }, {interpolate_invalid = }, {smoothing = }")
    flat, _, ref_fiber, _ = get_flatfield(rss=rss, ref_kind=ref_kind, interpolate_invalid=interpolate_invalid, smoothing=smoothing, axs={"ref_fiber": ax_ref, "smoothing": ax_smo})

    log.info(f"fitting and correcting IFU gradient and '{groupby}' factors @ {norm_cwave:.2f} Angstroms")
    # fit gradient with spectrograph normalizations (make n-iterations of this or stop when gradient is <1% across)
    x, y, z_ori, coeffs, factors = iterate_gradient_fit(rss, cwave=norm_cwave, dwave=norm_dwave, coadd_method=coadd_method, groupby=groupby,
                                                        guess_coeffs=guess_coeffs, fixed_coeffs=fixed_coeffs, axs=(axs_fin,axs_res))

    # apply gradient correction
    rss_g = rss.remove_ifu_gradient(coeffs=coeffs, factors=factors, groupby=groupby)
    # get corrected flatfield
    flat_g, _, _, _ = get_flatfield(rss=rss_g, ref_kind=ref_kind, interpolate_invalid=interpolate_invalid, smoothing=smoothing)

    save_fig(fig, out_flat, to_display=display_plots, figure_path="qa", label="twilight_fiberflat")

    log.info(f"writing fiber flatfield to {out_flat}")
    flat_g.setHdrValue(f"HIERARCH {channel} FIBERFLAT CWAVE", norm_cwave, "norm. wavelength [Angstrom]")
    flat_g.setHdrValue(f"HIERARCH {channel} FIBERFLAT DWAVE", norm_dwave, "norm. window width [Angstrom]")
    flat_g.setHdrValue(f"HIERARCH {channel} FIBERFLAT COADD", coadd_method, "coadding method")
    flat_g.setHdrValue(f"HIERARCH {channel} FIBERFLAT SKYCORR", False, "fiberflat skyline-corrected?")
    flat_g.setHdrValue(f"HIERARCH {channel} FIBERFLAT GROUPBY", groupby, "fiber grouping")
    for i, factor in enumerate(factors):
        flat_g.setHdrValue(f"HIERARCH {channel} FIBERFLAT FACTOR{i+1}", np.round(factor, 5), f"fiberflat factor {groupby}{i+1}")
    for i, coeff in enumerate(coeffs):
        flat_g.setHdrValue(f"HIERARCH {channel} FIBERFLAT GCOEFF{i+1}", np.round(coeff, 5), f"IFU gradient coeff #{i+1}")
    flat_g.writeFitsData(out_flat)
    log.info(f"writing flatfielded exposure to {out_rss}")
    (rss_g/flat_g).writeFitsData(out_rss)

    return flat, flat_g, rss_g, coeffs, factors

def _ffactor_correction_model(mflat, coeffs, factors, groupby, apply_gradient=True):
    """Per-fiber correction applied to a master fiberflat by `do_ffactor_correction`.

    The per-spectrograph factors are applied to all fibers. The IFU gradient is
    fitted jointly with the factors on Sci fibers only (see `fit_ifu_gradient`),
    so when `apply_gradient` is True it is applied to the Sci fibers only,
    normalized to unit mean over them. Spec and sky fibers get the factors only.

    Parameters
    ----------
    mflat : RSS
        Master fiberflat, used for its slitmap.
    coeffs : sequence of float
        IFU gradient coefficients.
    factors : sequence of float
        Per-group fiberflat correction factors.
    groupby : str
        Fiber grouping for the factors.
    apply_gradient : bool, optional
        Whether to include the IFU gradient, by default True.

    Returns
    -------
    numpy.ndarray
        Multiplicative correction per fiber.
    """
    _, gradient_model, factors_model = mflat.eval_ifu_gradient(coeffs=coeffs, factors=factors, groupby=groupby, normalize=True)
    flatfield_corr = np.array(factors_model, dtype=float)
    if apply_gradient:
        sci = mflat._slitmap["telescope"] == "Sci"
        flatfield_corr[sci] *= gradient_model[sci] / bn.nanmean(gradient_model[sci])
    return flatfield_corr

def do_ffactor_correction(in_mflat, coeffs, factor, sky_cwave, dwave, coadd_method, write_output=False):
    """Apply fiberflat skyline-factor corrections to a master flat.

    Parameters
    ----------
    in_mflat : str or path-like
        Path to the master fiberflat file to modify.
    coeffs : sequence of float
        IFU gradient coefficients used for the correction.
    factor : sequence of float
        Per-group fiberflat correction factors to apply.
    sky_cwave : float
        Central wavelength used for the correction.
    dwave : float
        Wavelength window width used for the correction.
    coadd_method : str
        Method used to coadd the spectra when the correction was derived.
    write_output : bool, optional
        Whether to overwrite the input master fiberflat file with the corrected
        data, by default False.

    Returns
    -------
    tuple
        The corrected RSS object, the array of applied flatfield factors, and
        the previous correction state.
    """
    mflat = RSS.from_file(in_mflat)
    channel = mflat._header["CCD"]

    was_corrected = mflat._header.get(f"{channel} FIBERFLAT SKYCORR")
    groupby = mflat._header.get(f"{channel} FIBERFLAT GROUPBY")

    if was_corrected:
        log.info("correction already applied, nothing to do")
        return mflat, np.ones(mflat._fibers, dtype="float32"), was_corrected

    flatfield_corr = _ffactor_correction_model(mflat, coeffs=coeffs, factors=factor, groupby=groupby, apply_gradient=True)
    log.info(f"fiber flat not corrected; doing '{groupby}' correction with: {factor} and IFU gradient {coeffs} (Sci fibers only)")
    mflat *= flatfield_corr[:, None]
    mflat.setHdrValue(f"HIERARCH {channel.upper()} FIBERFLAT CWAVE", sky_cwave, "norm. wavelength [Angstrom]")
    mflat.setHdrValue(f"HIERARCH {channel.upper()} FIBERFLAT DWAVE", dwave, "norm. window width [Angstrom]")
    mflat.setHdrValue(f"HIERARCH {channel.upper()} FIBERFLAT COADD", coadd_method, "coadding method")
    mflat.setHdrValue(f"HIERARCH {channel.upper()} FIBERFLAT SKYCORR", True, "fiberflat skyline-corrected?")
    mflat.setHdrValue(f"HIERARCH {channel.upper()} FIBERFLAT GRADAPP", True, "IFU gradient applied to Sci fibers?")
    mflat.setHdrValue(f"HIERARCH {channel.upper()} FIBERFLAT GROUPBY", groupby, "fiber grouping")
    for i, f in enumerate(factor):
        mflat.setHdrValue(f"HIERARCH {channel.upper()} FIBERFLAT FACTOR{i+1}", np.round(f, 5), f"fiberflat factor {groupby}{i+1}")
    for i, c in enumerate(coeffs):
        mflat.setHdrValue(f"HIERARCH {channel.upper()} FIBERFLAT GCOEFF{i+1}", np.round(c, 5), f"IFU gradient coeff #{i+1}")

    if write_output:
        log.info(f"writing corrected master fiberflat to {in_mflat}")
        frames = read_frames_extension(in_mflat)
        mflat.writeFitsData(in_mflat)
        if frames is not None:
            write_frames_extension(in_mflat, frames)

    return mflat, flatfield_corr, was_corrected

def undo_ffactor_correction(in_mflat, write_output=False):
    """Remove previously applied fiberflat skyline-factor corrections.

    Parameters
    ----------
    in_mflat : str or path-like
        Path to the master fiberflat file to modify.
    write_output : bool, optional
        Whether to overwrite the input master fiberflat file with the
        uncorrected data, by default False.

    Returns
    -------
    tuple
        The uncorrected RSS object, the inverse flatfield factors, and the
        previous correction state.
    """

    mflat = RSS.from_file(in_mflat)
    channel = mflat._header["CCD"]

    was_corrected = mflat._header.get(f"{channel} FIBERFLAT SKYCORR")
    groupby = mflat._header.get(f"{channel} FIBERFLAT GROUPBY")
    fiber_groups = mflat._get_fiber_groups(by=groupby)
    ngroups = len(set(fiber_groups))

    if was_corrected is None:
        warnings.warn("no fiber flat correction information, assuming this is an old version of fiber flats and skipping")
        return mflat, np.ones(mflat._fibers, dtype="float32"), None

    if not was_corrected:
        log.info("no correction applied, nothing to undo")
        return mflat, np.ones(mflat._fibers, dtype="float32"), was_corrected

    factors = [mflat._header.get(f"{channel} FIBERFLAT FACTOR{i+1}") for i in range(ngroups)]
    # flats written before the IFU gradient was applied (no GRADAPP keyword) carry only the factors
    gradient_applied = bool(mflat._header.get(f"{channel} FIBERFLAT GRADAPP", False))
    if gradient_applied:
        coeffs = []
        while f"{channel} FIBERFLAT GCOEFF{len(coeffs)+1}" in mflat._header:
            coeffs.append(mflat._header[f"{channel} FIBERFLAT GCOEFF{len(coeffs)+1}"])
        flatfield_corr = _ffactor_correction_model(mflat, coeffs=coeffs, factors=factors, groupby=groupby, apply_gradient=True)
        log.info(f"fiber flat already corrected; undoing '{groupby}' correction with: {factors} and IFU gradient {coeffs} (Sci fibers only)")
    else:
        flatfield_corr = IFUGradient.ifu_factors(factors, fiber_groups)
        log.info(f"fiber flat already corrected; undoing '{groupby}' correction with: {factors}")
    mflat /= flatfield_corr[:, None]
    if f"{channel} FIBERFLAT GRADAPP" in mflat._header:
        del mflat._header[f"{channel} FIBERFLAT GRADAPP"]
    del mflat._header[f"{channel} FIBERFLAT CWAVE"]
    del mflat._header[f"{channel} FIBERFLAT DWAVE"]
    del mflat._header[f"{channel} FIBERFLAT COADD"]
    del mflat._header["*FIBERFLAT GCOEFF?"]
    del mflat._header["*FIBERFLAT FACTOR?"]
    mflat.setHdrValue(f"HIERARCH {channel.upper()} FIBERFLAT SKYCORR", False)

    if write_output:
        log.info(f"writing uncorrected master fiberflat to {in_mflat}")
        frames = read_frames_extension(in_mflat)
        mflat.writeFitsData(in_mflat)
        if frames is not None:
            write_frames_extension(in_mflat, frames)

    return mflat, flatfield_corr, was_corrected
