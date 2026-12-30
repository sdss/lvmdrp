#!/usr/bin/env python
# encoding: utf-8
#

import os
import pathlib
import shutil
import sys
from itertools import groupby
from typing import List

import click
import cloup
from cloup.constraints import mutually_exclusive, RequireExactly

import bottleneck as bn
from astropy.stats import biweight_location

from lvmdrp.core.constants import CAMERAS, CALIBRATION_TYPES, LVM_REFERENCE_COLUMN, SKYLINES_FIBERFLAT
from lvmdrp import log, __version__ as drpver
from lvmdrp.main import (run_drp, run_outcomes, reduce_file, check_daily_mjd, parse_mjds, parse_expnums, read_expfile,
                         create_drpall, cache_std_xp_spectra, cache_sci_xp_spectra)
from lvmdrp.functions.skyMethod import configureSkyModel_drp, SKY_METHODS
from lvmdrp.core.geocoronal import table_name as geocoronal_table_name
from lvmdrp.utils.metadata import get_frames_metadata, get_master_metadata
from lvmdrp.utils.cluster import run_cluster, run_cluster_cals

from lvmdrp.functions.run_calseq import (
    CALIBRATION_EPOCHS_PATH,
    load_epochs_file,
    get_epoch,
    validate_calibration_epochs,
    detrend_calibrations,
    reduce_nightly_sequence,
    reduce_longterm_sequence,
    longterm_frame_selection,
    frame_selection_summary,
    fix_raw_pixel_shifts,
    create_calibfib_hdrfix,
    create_imagetyp_hdrfix,
    create_qaqual_bad_hdrfix,
    tag_longterm_calibrations,
    create_twilight_fiberflats,
    create_dome_fiberflats,
    create_fiberflats_corrections,
    measure_fiberflat_factors)
from lvmdrp.functions.pixelflats import (
    load_pixflat_epochs,
    create_pixflats,
    create_super_pixflats,
    tag_pixelflats,
    ARTIFACT_BINS,
)
from lvmdrp.qa.pixelflats import qa_pixelflats, qa_raw_pixelflats, QA_PARTS
from lvmdrp.qa.wavelengths import qa_arc_combinations
from lvmdrp.qa.arc_sky import qa_arc_sky
from lvmdrp.qa.fiberflats import (
    find_frames, run_flatfield_qa_batch, report_flatfield_qa, qa_fiberflat_epochs, load_calibration_epochs,
    flatfield_qa_name, default_flatfield_qa_dir, qa_twilight_sequence, qa_twilight_trends, qa_dome_sequence, qa_dome_trends, TELESCOPES as QA_TELESCOPES,
)
from lvmdrp.qa.science import qa_science_exposure, QA_PARTS as SCIENCE_QA_PARTS
from lvmdrp.qa.calibrations import (frame_qa_table, master_qa_table, write_qa_table, frame_qa_path,
                                    master_qa_path, MASTER_KINDS, read_qa_table, check_masters,
                                    check_frames, epoch_summary, epoch_summary_path, set_summary,
                                    plot_master_checks, refresh_frame_table)


from sdss_access import Access
from sdss_access.path.path import AccessError


calibration_types = set(CALIBRATION_TYPES) - {"bias", "dome"}
CALIBRATION_SCRIPTS = ["detrend", "long-term", "nightly", "ffactors-experiment", "fiberflats", "fiberflat-corrections"]


class StrListType(click.ParamType):
    name = 'str_list'

    def convert(self, value, param, ctx):
        try:
            parts = value.split(',')

            return parts

        except ValueError:
            self.fail(f'{value} is not a valid input', param, ctx)


class IntListType(click.ParamType):
    name = 'int_list'

    def convert(self, value, param, ctx):
        try:
            # Split the input value by commas
            if isinstance(value, str):
                parts = value.split(',')
            else:
                parts = value

            return [int(part) for part in parts]

        except ValueError:
            self.fail(f'{value} is not a valid input', param, ctx)


class IntRangeType(click.ParamType):
    name = 'int_ranges'

    def convert(self, value, param, ctx):
        try:
            # Split the input value by commas
            if isinstance(value, str):
                parts = value.split('-')
            else:
                parts = value

            if len(parts) == 1:
                # If only one part, treat it as a single integer
                return [int(parts[0])]
            elif len(parts) == 2:
                # If two parts, treat them as initial and final values for a range
                start, end = map(int, parts)
                return list(range(start, end + 1))

            self.fail(f'{value} is not a valid input', param, ctx)

        except ValueError:
            self.fail(f'{value} is not a valid input', param, ctx)


class WaveRange(click.ParamType):
    name = 'wave_ranges'

    def convert(self, value, param, ctx):
        try:
            # Split the input value by commas
            if isinstance(value, str):
                waves = value.split(',')
            else:
                waves = value

            if len(waves) == 2:
                # Only if two parts, treat them as initial and final values for a range
                return tuple(map(float, waves))

            self.fail(f'{value} is not a valid input', param, ctx)

        except ValueError:
            self.fail(f'{value} is not a valid input', param, ctx)


class DrpGroup(click.Group):
    """The drp group, keeping the subcommand's arguments for the group callback (click clears them)."""
    def invoke(self, ctx):
        ctx.meta['drp_args'] = [*getattr(ctx, '_protected_args', []), *ctx.args]
        return super().invoke(ctx)


@click.group('drp', cls=DrpGroup, short_help='CLI for the LVM data reduction')
@click.pass_context
def cli(ctx):
    # a calibration directory named in lvmdrp.yaml replaces $LVM_MASTER_DIR, unless --calib-dir is given
    from lvmdrp import log
    from lvmdrp.core.constants import (apply_configured_calib_dir, calib_dir_in_args, get_masters_dir,
                                       help_requested)
    from lvmdrp.core.provenance import set_command
    args = ctx.meta.get('drp_args', [])
    set_command(sys.argv)
    if ctx.resilient_parsing or help_requested(ctx.command, ctx, args):
        return
    if args and args[0] == 'get-calibs':
        # get-calibs chooses the directory itself, and may be what creates it
        return
    explicit = calib_dir_in_args(args)
    try:
        configured = apply_configured_calib_dir(explicit=explicit)
    except FileNotFoundError as err:
        raise click.ClickException(str(err)) from err
    log.info(f'DRP version label {drpver}; calibration directory '
             f'{"given by --calib-dir" if explicit else get_masters_dir()}'
             f'{" (from lvmdrp.yaml)" if configured else ""}')


@cloup.command(short_help='Run the DRP reduction', show_constraints=True)
@click.option('-m', '--mjd', type=int, help='an MJD to reduce')
@click.option('-l', '--mjd-list', type=int, multiple=True, help='a list of specific MJDs to reduce')
@click.option('-r', '--mjd-range', type=str, help='a range of MJDs to reduce')
@click.option('--with-cals', is_flag=True, default=False, help='Flag to include indiviual calibration frames')
@click.option('--no-sci', is_flag=True, default=False, help='Flag to exclude science frame reductions')
@click.option('-e', '--expnum', type=int, help='an exposure number to reduce')
@click.option('-el', '--exp-list', type=int, multiple=True, help='a list of specific exposures to reduce')
@click.option('-er', '--exp-range', type=str, help='a range of exposure numbers to reduce')
@click.option('-F', '--exp-file', type=str, help='a file containing a list of exposure numbers')
@click.option('-f', '--fluxcal-method', type=str, help='Use "NONE" or "STD" for standard stars or "MOD" for standard stars with template matching or "SCI" for field stars')
@click.option('-2d', '--skip-2d', is_flag=True, default=False, help='Skip preprocessing and detrending')
@click.option('-1d', '--skip-1d', is_flag=True, default=False, help='Skip astrometry, straylight subtraction and extraction')
@click.option('-wc', '--skip-wavecal', is_flag=True, default=False, help='Skip wavelength calibration and fiber flat fielding')
@click.option('-wr', '--skip-waveres', is_flag=True, default=False, help='Skip the flux-calibration sky and wavelength resampling')
@click.option('-fl', '--skip-fluxcal', is_flag=True, default=False, help='Skip flux calibration')
@click.option('-sk', '--skip-skysub', is_flag=True, default=False, help='Skip sky subtraction')
@click.option('-da', '--skip-drpall', is_flag=True, default=False, help='Skip create/update drpall summary file')
@click.option('--skip-flatgrad', is_flag=True, default=False, help='Skip the large-scale flat-field correction')
@click.option('--flatgrad-direct/--no-flatgrad-direct', default=True, help="Correct the large-scale flat field with what the exposure's own sky lines show, and with the model where they can't be used (default); or always with the model")
@click.option('--flatgrad-cframe', is_flag=True, default=False, help='Correct the science fibers of the lvmCFrames, with the model of the ffactor epoch, instead of the lvmFrames')
@click.option('--from-cframe', is_flag=True, default=False, help='Start from the existing lvmCFrames: redo the sky subtraction and the drpall (with --flatgrad-cframe, correct them first)')
@click.option('--from-frame', is_flag=True, default=False, help='Start from the existing lvmFrames: correct all fibers for the flat-field error measured in the lvmCFrame (and the model, if any), then redo the sky, resampling, flux calibration, joining, sky subtraction and the drpall')
@click.option('--new-cframe', is_flag=True, default=False, help='With --from-cframe, write the corrected frames as new .flatgrad.fits files and leave the originals and the drpall as they are (for testing)')
@click.option('-c', '--clean-ancillary', is_flag=True, default=False, help='Remove ancillary paths after run')
@click.option('-d', '--debug-mode', is_flag=True, default=False, help='Set debug mode on to run using aperture extraction and skip CR rejection')
@click.option('--force-run', is_flag=True, default=False, help='force reduction even if the exposure was flagged as BAD by the QC pipeline')
@click.option('--force-excluded', is_flag=True, default=False, help='force reduction of exposures listed in $LVMCORE_DIR/etc/exclude-exposures.yaml')
@click.option('--use-nightly-cals', is_flag=True, default=False, help='Use nightly calibrations from same MJD as science frame(s). This option implies --use-untagged-cals')
@click.option('--use-untagged-cals', is_flag=True, default=False, help='Use calibrations from the untagged (not sandbox) directory')
@click.option('--calib-dir', type=str, default=None, help='Calibration directory to use instead of $LVM_MASTER_DIR (same layout); takes precedence over the environment')
@click.option('--sky-method', type=click.Choice(SKY_METHODS), default=None, help='Sky-subtraction method, instead of the one in lvmdrp.yaml (skyml-block unless changed there)')
@cloup.constraint(mutually_exclusive, ['mjd', 'mjd_list', 'mjd_range'])
# @cloup.constraint(RequireExactly(1), ['mjd', 'mjd_list', 'mjd_range'])
@cloup.constraint(mutually_exclusive, ['expnum', 'exp_list', 'exp_range'])
def run(mjd, mjd_list, mjd_range, with_cals, no_sci, expnum, exp_list, exp_range, exp_file, fluxcal_method,
         skip_2d, skip_1d, skip_wavecal, skip_waveres, skip_fluxcal, skip_skysub, skip_drpall, skip_flatgrad, flatgrad_direct,
         flatgrad_cframe,
         from_cframe, from_frame, new_cframe, clean_ancillary, debug_mode, force_run, force_excluded, use_nightly_cals,
         use_untagged_cals, calib_dir, sky_method):
    """ Run the DRP reduction for a given MJD or range of MJDs

    Run the DRP for an MJD or range of MJDs.  Various flags and options are available
    for filtering on calibration or science frames, or specific exposures.

    Ends with one line counting the science exposures done, skipped (excluded, or flagged BAD)
    and failed, and exits with 0 if none failed or was skipped, 3 if some were skipped but none
    failed, and 1 if any failed (an error, a reduction stopped early, or an exposure asked for
    but not found).
    """
    if exp_file is not None:
        expnum = read_expfile(exp_file)
    else:
        mjd = mjd or mjd_list or mjd_range
        expnum = expnum or exp_list or exp_range

    if fluxcal_method is None:
        fluxcal_method = 'MOD'
    assert (fluxcal_method in ['STD', 'SCI', 'MOD', 'NONE']), 'Fluxcal method must be either STD or SCI or MOD or NONE'

    if use_nightly_cals:
        use_untagged_cals = True
    if new_cframe and not from_cframe:
        raise click.UsageError('--new-cframe only applies with --from-cframe')
    if from_frame and from_cframe:
        raise click.UsageError('--from-frame and --from-cframe are alternatives')

    outcomes = run_drp(mjd=mjd, expnum=expnum, no_sci=no_sci, with_cals=with_cals, fluxcal_method=fluxcal_method,
            skip_2d=skip_2d,
            skip_1d=skip_1d,
            skip_wavecal=skip_wavecal,
            skip_waveres=skip_waveres,
            skip_fluxcal=skip_fluxcal,
            skip_skysub=skip_skysub,
            skip_drpall=skip_drpall,
            clean_ancillary=clean_ancillary,
            use_nightly_cals=use_nightly_cals,
            use_untagged_cals=use_untagged_cals,
            debug_mode=debug_mode,
            force_run=force_run,
            force_excluded=force_excluded,
             skip_flatgrad=skip_flatgrad,
             flatgrad_direct=flatgrad_direct,
             flatgrad_cframe=flatgrad_cframe,
             from_cframe=from_cframe,
             from_frame=from_frame,
             new_cframe=new_cframe,
             calib_dir=calib_dir,
             sky_method=sky_method)

    requested = parse_expnums(expnum) if expnum else None
    if isinstance(requested, tuple):     # an open range: nothing to check against
        requested = None
    groups, code = run_outcomes(outcomes, requested=requested)
    parts = [f'{len(groups[k])} {k}' + (f' ({", ".join(map(str, groups[k]))})' if k != 'done' and groups[k] else '')
             for k in ('done', 'skipped', 'failed')]
    log.info(f'drp run: science exposures {"; ".join(parts)}')
    sys.exit(code)


# register full DRP command
cli.add_command(run)


@cli.command('check', short_help='Check for daily run of the DRP at Utah')
@click.option('-t', '--test', is_flag=True, default=False, help='Test the check without running the DRP')
@click.option('--with-cals', is_flag=True, default=False, help='Flag to include indiviual calibration frames')
def check_daily(test, with_cals):
    """ Checks the current MJD and starts the DRP

    Checks the current daily MJD againt the Utah data transfer, and if
    complete, starts the DRP run at Utah.

    """
    check_daily_mjd(test=test, with_cals=with_cals)


@cli.command('reduce_file', short_help='Reduce a single file')
@click.option('-f', '--filename', type=str, help='a full path filename to reduce')
def run_reduce_file(filename):
    """ Run a single raw sdR frame file through the LVM DRP """
    reduce_file(filename)


@click.group('sky', short_help='Run routines related to sky subtraction')
def skycli():
    pass


@skycli.command('configure', short_help='Configure the ESO sky routines')
@click.option('-l', '--library', is_flag=True, default=False, show_default=True,
              help='Flag to run ESO routines to build a spectral library')
@click.option('-m', '--multiscat', is_flag=True, default=False, show_default=True,
              help='Flag to run ESO "estmultiscat" routine for multiple scattering corrections')
def sky_configure(library, multiscat):
    """ Run the sky module configuration """
    configureSkyModel_drp(run_libary=library, run_multiscat=multiscat)


cli.add_command(skycli)


@click.group('fluxcal', short_help='Routines for the flux calibration')
def fluxcal_cli():
    pass


@fluxcal_cli.command('reference', short_help='Build the reference sensitivity curves from the FFrames of a DRP version')
@click.option('--drpver', type=str, required=True, help='the DRP version whose FFrames are read')
@click.option('--first-mjd', type=int, default=60177, show_default=True, help='first night (SJD)')
@click.option('--last-mjd', type=int, default=99999, show_default=True, help='last night (SJD)')
@click.option('--drpall', 'drpall_file', type=str, default=None,
              help='the drpall file listing the exposures; default: that of --drpver')
@click.option('--breaks', type=IntListType(), default=None,
              help='first nights of new segments (changes of the throughput), comma-separated; '
                   'default: 60985,61277 (the first mirror wash, the end of the snow-storm shutdown)')
@click.option('--half-window', type=int, default=7, show_default=True,
              help='nights on each side in the running median along time')
@click.option('--output-name', type=str, default=None,
              help='file name of the table; default: lvm-fluxref-drp<DRPVER>-<YYMMDD>.fits')
@click.option('--calib-dir', type=str, default=None,
              help='calibration directory to write into (fluxcal/<name>); default: the one in use')
@click.option('--exptime', type=float, default=None,
              help='use only the exposures of this exposure time (s), e.g. 900; default: all')
@click.option('--jobs', 'n_jobs', type=int, default=1, show_default=True, help='processes reading the FFrames')
def fluxcal_reference(drpver, first_mjd, last_mjd, drpall_file, breaks, half_window, output_name, calib_dir,
                      exptime, n_jobs):
    """Build the reference sensitivity curves of the flux calibration: for each channel and night, the
    MOD sensitivity of the FFrames of a DRP version (the median of the night, then a running median
    over neighboring nights that restarts at each break), written into the calibration directory as
    fluxcal/<name>. Name the table as fluxcal_reference in lvmdrp.yaml for the reductions to use it.
    An existing table of the same name is moved to <name>.old.fits.
    """
    from lvmdrp.core import fluxref

    if first_mjd > last_mjd:
        raise click.BadParameter(f'{first_mjd} is after {last_mjd}', param_hint='--first-mjd')
    fluxref.build(drpver, first_mjd=first_mjd, last_mjd=last_mjd, drpall_file=drpall_file,
                  breaks=fluxref.DEFAULT_BREAKS if breaks is None else breaks, half_window=half_window,
                  output_name=output_name, calib_dir=calib_dir, n_jobs=n_jobs, exptime=exptime)


@fluxcal_cli.command('sci-level', short_help='Measure the level of SCI against MOD and add it to a reference table')
@click.option('--table', type=str, required=True, help='name of the reference table in fluxcal/ of the calibration directory')
@click.option('--drpver', type=str, required=True, help='the DRP version whose FFrames are read; reduced with a reference table')
@click.option('--first-mjd', type=int, default=60177, show_default=True, help='first night (SJD)')
@click.option('--last-mjd', type=int, default=99999, show_default=True, help='last night (SJD)')
@click.option('--drpall', 'drpall_file', type=str, default=None,
              help='the drpall file listing the exposures; default: that of --drpver')
@click.option('--half-window', type=int, default=30, show_default=True,
              help='nights on each side in the running median along time')
@click.option('--output-name', type=str, default=None, help='file name of the new table; default: that of --table')
@click.option('--calib-dir', type=str, default=None, help='calibration directory with the table; default: the one in use')
@click.option('--jobs', 'n_jobs', type=int, default=1, show_default=True, help='processes reading the FFrames')
def fluxcal_sci_level(table, drpver, first_mjd, last_mjd, drpall_file, half_window, output_name, calib_dir, n_jobs):
    """Measure the level of the SCI flux calibration against MOD, by channel and night, in the exposures of a
    DRP version that have both, and add it to a reference table. The reductions that use the table take it
    out of SCI. An existing table of the same name is moved to <name>.old.fits.
    """
    from lvmdrp.core import fluxref

    if first_mjd > last_mjd:
        raise click.BadParameter(f'{first_mjd} is after {last_mjd}', param_hint='--first-mjd')
    fluxref.add_sci_level(table, drpver, first_mjd=first_mjd, last_mjd=last_mjd, drpall_file=drpall_file,
                          half_window=half_window, output_name=output_name, calib_dir=calib_dir, n_jobs=n_jobs)


cli.add_command(fluxcal_cli)

# METADATA CLI ----------------------------------------------------------------------------------------------------------------------------
@click.group('metadata', short_help='Run routines related to frame metadata')
def metacli():
    pass


@cloup.command('regenerate', short_help='Regenerate the frames metadata file')
@click.option('-m', '--mjd', type=int, default=None, help='the MJD to regenerate the metadata for (by default all MJDs)')
@click.option('-l', '--mjd-list', type=int, multiple=True, help='a list of specific MJDs to regenerate metadata for')
@click.option('-r', '--mjd-range', type=str, help='a range of MJDs to regenerate metadata for')
@click.option('-a', '--masters', is_flag=True, default=False, help='Flag to regenerate the masters metadata')
def regen(mjd: int, mjd_list: List[int], mjd_range: str, masters: bool):
    """ Regenerate the raw or master frames metadata file """
    if masters:
        get_master_metadata(overwrite=True)
    else:
        # parse given MJD arguments
        mjds = parse_mjds(mjd=mjd or mjd_list or mjd_range or None)
        # get all MJDs if no MJD argument given
        mjds = mjds or sorted([int(mjd) for mjd in os.listdir(os.getenv('LVM_DATA_S')) if mjd.isdigit()])
        if not isinstance(mjds, (list, tuple)):
            mjds = [mjds]

        for mjd in mjds:
            get_frames_metadata(mjd=mjd, overwrite=True)


metacli.add_command(regen)

cli.add_command(metacli)

# CALIBRATIONS CLI ------------------------------------------------------------------------------------------------------------------------


@cli.command('validate-epochs', short_help='Validates calibration epochs file', context_settings=dict(show_default=True))
@click.option('-m', '--mjd', type=int, help='an MJD to reduce')
@click.option('-l', '--mjd-list', type=IntListType(), help='a list of specific MJDs to reduce')
@click.option('-r', '--mjd-range', type=str, help='a range of MJDs to reduce')
@click.option('-c', '--calibration', type=click.Choice(CALIBRATION_TYPES), default=None, help='a calibration type')
@click.option('--epochs-path', type=str, default=CALIBRATION_EPOCHS_PATH, help='a path to a calibration epochs YAML file')
@click.option('--ring', type=click.Choice(["primary", "secondary", "both"]), default="primary", help='calibration types with exposed fibers, select the standard fibers ring')
@cloup.constraint(mutually_exclusive, ['mjd', 'mjd_list', 'mjd_range'])
@cloup.constraint(RequireExactly(1), ['mjd', 'mjd_list', 'mjd_range'])
def validate_epochs(mjd, mjd_list, mjd_range, calibration, epochs_path, ring):
    mjds = parse_mjds(mjd=mjd or mjd_list or mjd_range or None)
    if not isinstance(mjds, (list, tuple)):
        mjds = [mjds]

    calibrations = CALIBRATION_TYPES if calibration is None else [calibration]

    for mjd in mjds:
        for calibration in calibrations:
            validate_calibration_epochs(mjd, calibration, epochs_path, ring)


@cli.command('detrend', short_help='Run detrending of calibrations', context_settings=dict(show_default=True))
@click.option('-m', '--mjd', type=int, help='an MJD to reduce')
@click.option('-l', '--mjd-list', type=IntListType(), help='a list of specific MJDs to reduce')
@click.option('-r', '--mjd-range', type=str, help='a range of MJDs to reduce')
@click.option('-c', '--calibration', type=click.Choice(CALIBRATION_TYPES), default=None, help='a calibration type')
@click.option('-s', '--skip-done', is_flag=True, default=False, help='flag to skip reduction steps that have already been done')
@click.option("--dry-run", is_flag=True, default=False, help="Shows useful information about the current setup without actually running reductions")
@cloup.constraint(mutually_exclusive, ['mjd', 'mjd_list', 'mjd_range'])
@cloup.constraint(RequireExactly(1), ['mjd', 'mjd_list', 'mjd_range'])
def detrend(mjd, mjd_list, mjd_range, calibration, dry_run, skip_done):
    mjds = parse_mjds(mjd=mjd or mjd_list or mjd_range or None)
    if not isinstance(mjds, (list, tuple)):
        mjds = [mjds]

    calibrations = CALIBRATION_TYPES if calibration is None else [calibration]

    for mjd in mjds:
        for calibration in calibrations:
            detrend_calibrations(mjd, calibration, dry_run, skip_done)


@cli.command('long-term', short_help='Run long-term calibrations', context_settings=dict(show_default=True))
@click.option('-m', '--mjd', type=int, help='an MJD to reduce')
@click.option('-l', '--mjd-list', type=IntListType(), help='a list of specific MJDs to reduce')
@click.option('-r', '--mjd-range', type=str, help='a range of MJDs to reduce')
@click.option('--from-epochs', is_flag=True, default=False, help="Use fiducial or given epochs file to produce long-term calibrations")
@click.option('--epochs-file', type=str, default=None, help="Path to a calibrations epoch file")
@click.option('--skip-sequence-selection', is_flag=True, default=False, help='skip selection of calibration sequence, select all matching flavor instead')
@click.option('--skip-combination', is_flag=True, default=False, help='skip combining calibrations into master frame')
@click.option('-b', '--skip-bias', is_flag=True, default=False, help='skip bias calibrations')
@click.option('-t', '--skip-trace', is_flag=True, default=False, help='skip fiber traces')
@click.option('-w', '--skip-wavelength', is_flag=True, default=False, help='skip wavelength calibrations')
@click.option('--with-dome/--skip-dome', default=False, help='produce dome fiberflats, only needed for testing; science reductions use the twilight fiberflats')
@click.option('-f', '--skip-twilight', is_flag=True, default=False, help='skip twilight fiberflats')
@click.option('--cent-ncolumns', type=int, default=140, help='number of columns to trace fiber centroids')
@click.option('--full-ncolumns', type=int, default=40, help='number of columns to full fiber tracing')
@click.option('-s', '--skip-done', is_flag=True, default=False, help='flag to skip reduction steps that have already been done')
@click.option('--remeasure-arcs', is_flag=True, default=False, help='measure the arc lines again, refit the wavelength/LSF solutions and rectify the arcs again even with --skip-done; detrended and extracted arcs are reused')
@click.option('--keep-ancillary', is_flag=True, default=False, help='keep all the ancillary files; by default they are deleted at the end of each epoch once its frame table is complete, except the per-exposure fiber flats and the extracted arcs')
@click.option("--dry-run", is_flag=True, default=False, help="Shows useful information about the current setup without actually running reductions")
@cloup.constraint(mutually_exclusive, ['mjd', 'mjd_list', 'mjd_range'])
@cloup.constraint(RequireExactly(1), ['mjd', 'mjd_list', 'mjd_range'])
def longterm(mjd, mjd_list, mjd_range, from_epochs, epochs_file,
             skip_sequence_selection, skip_combination,
             skip_bias, skip_trace, skip_wavelength,
             with_dome, skip_twilight,
             cent_ncolumns, full_ncolumns,
             skip_done, remeasure_arcs, keep_ancillary, dry_run):
    """ Run calibration sequence reduction """

    only_cals = {flavor for flavor, skip in zip(["bias", "trace", "wave", "dome", "twilight"],
                                                [skip_bias, skip_trace, skip_wavelength, not with_dome, skip_twilight]) if not skip}

    # parse calibration MJDs
    epochs = {}
    mjds = parse_mjds(mjd=mjd or mjd_list or mjd_range or None)
    if mjds is not None and not isinstance(mjds, (list, tuple)):
        mjds = [mjds]
    # if no MJD, get fiducial calibration epochs
    if from_epochs or mjds is None:
        epochs = load_epochs_file(epochs_kind="calibration", epochs_path=epochs_file, filter_by_mjds=mjds)
        mjds = sorted(list(epochs.keys()))

    # run reduction sequence
    for mjd in mjds:
        reduce_longterm_sequence(
            mjd=mjd, epochs=epochs,
            only_cals=only_cals,
            cent_guess_ncolumns=cent_ncolumns, trace_full_ncolumns=full_ncolumns,
            skip_sequence_selection=skip_sequence_selection,
            skip_combination=skip_combination,
            skip_done=skip_done,
            remeasure_arcs=remeasure_arcs,
            keep_ancillary=keep_ancillary,
            dry_run=dry_run)


@cli.command('selection-summary', short_help='Summarize the frames the long-term build would choose for each epoch', context_settings=dict(show_default=True))
@click.option('-m', '--mjd', type=int, help='an epoch MJD')
@click.option('-l', '--mjd-list', type=IntListType(), help='a list of epoch MJDs')
@click.option('-r', '--mjd-range', type=str, help='a range of epoch MJDs')
@click.option('--epochs-file', type=str, default=None, help="Path to a calibrations epoch file. Defaults to the one in lvmcore")
@click.option('--with-dome/--skip-dome', default=False, help='include the dome fiberflats')
@click.option('-o', '--output', type=str, default='lvm-calibrations-selection.txt', help='Summary file; the frames chosen go into a CSV file of the same name')
@cloup.constraint(mutually_exclusive, ['mjd', 'mjd_list', 'mjd_range'])
def selection_summary(mjd, mjd_list, mjd_range, epochs_file, with_dome, output):
    """Summarize the frames the long-term build would choose, epoch by epoch, without reducing anything.

    Each step of the build is run as a dry run, so the selection is exactly that of the build. One line
    per epoch gives the number of exposures of each calibration type; epochs to look at are listed below:
    a step that found no frames or failed, fewer than nine cameras, unusually few exposures, or a type
    with an implausible number of nights in the epochs file (e.g. a mistyped range). Without -m, -l or
    -r, all the epochs of the epochs file. The metadata of the nights are read as the build reads them
    (and extracted from the raw frames where missing).
    """
    import pandas as pd
    epochs = load_epochs_file(epochs_kind="calibration", epochs_path=epochs_file, verbose=False) or {}
    mjds = parse_mjds(mjd=mjd or mjd_list or mjd_range or None)
    if mjds is None:
        mjds = sorted(epochs)
    elif not isinstance(mjds, (list, tuple)):
        mjds = [mjds]
    only_cals = {"bias", "trace", "wave", "twilight"} | ({"dome"} if with_dome else set())
    tables, problems = [], []
    for epoch in mjds:
        table, found = longterm_frame_selection(epoch, epochs=epochs, only_cals=only_cals)
        tables.append(table)
        problems += found
    tables = [t for t in tables if len(t)]
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=["epoch", "calib"])
    summary = frame_selection_summary(table, problems)
    with open(output, 'w') as f:
        f.write(summary)
    frames_path = os.path.splitext(output)[0] + '.csv'
    table.to_csv(frames_path, index=False)
    click.echo(summary)
    click.echo(f'written to {output}; frames chosen in {frames_path}')


@cli.command('build-status', short_help='Which epoch builds finished, failed or are still to run', context_settings=dict(show_default=True))
@click.option('-m', '--mjd', type=int, help='an epoch MJD')
@click.option('-l', '--mjd-list', type=IntListType(), help='a list of epoch MJDs')
@click.option('-r', '--mjd-range', type=str, help='a range of epoch MJDs')
@click.option('--epochs-file', type=str, default=None, help="Path to a calibrations epoch file. Defaults to the one in lvmcore")
@click.option('-d', '--drpver', type=str, default=None, help='version label of the builds; by default the current one')
@click.option('--ended', is_flag=True, default=False, help='the batch run has ended: builds with no end line were killed and are run again')
@click.option('-o', '--output', type=str, default='lvm-calibrations-status.txt', help='summary file; the epochs to run again go into <output>-rerun.txt')
@cloup.constraint(mutually_exclusive, ['mjd', 'mjd_list', 'mjd_range'])
def build_status(mjd, mjd_list, mjd_range, epochs_file, drpver, ended, output):
    """Report, epoch by epoch, how the latest long-term build ended, and list the epochs to run again.

    Read from the files each build leaves: its PROGRESS file (steps started and done, how the run
    ended), the summary beside its log (whether the frame table is complete, what happened to the
    ancillary files) and its masters. Outcomes: finished; check (all steps done, frame table not
    complete); failed (stopped in a step); no end (still running, or killed); not started; unknown
    (no PROGRESS file). Failed and not-started epochs, and with --ended those with no end line, are
    written to <output>-rerun.txt, one per line, with the command to run them again. Without -m, -l
    or -r, all the epochs of the epochs file.
    """
    from lvmdrp import __version__
    from lvmdrp.qa.calibrations import build_status_summary, epoch_build_status
    drpver = drpver or __version__
    mjds = parse_mjds(mjd=mjd or mjd_list or mjd_range or None)
    if mjds is None:
        mjds = sorted(load_epochs_file(epochs_kind="calibration", epochs_path=epochs_file, verbose=False) or {})
    elif not isinstance(mjds, (list, tuple)):
        mjds = [mjds]
    statuses = [epoch_build_status(epoch, drpver) for epoch in mjds]
    summary, rerun = build_status_summary(statuses, ended=ended, drpver=drpver)
    with open(output, 'w') as f:
        f.write(summary)
    rerun_path = os.path.splitext(output)[0] + '-rerun.txt'
    with open(rerun_path, 'w') as f:
        f.write(''.join(f'{epoch}\n' for epoch in rerun))
    click.echo(summary)
    if rerun:
        click.echo('to run them again (--skip-done keeps the masters already made):\n'
                   f'   drp calibrations cluster --routine long-term {" ".join(f"-l {e}" for e in rerun)} '
                   '--drp-options="--skip-done"')
    click.echo(f'written to {output}; epochs to run again in {rerun_path}')


@cli.command('nightly', short_help='Run nightly calibrations', context_settings=dict(show_default=True))
@click.option('-m', '--mjd', type=int, help='an MJD to reduce')
@click.option('-l', '--mjd-list', type=IntListType(), help='a list of specific MJDs to reduce')
@click.option('-r', '--mjd-range', type=str, help='a range of MJDs to reduce')
@click.option('-b', '--skip-bias', is_flag=True, default=False, help='skip bias calibrations')
@click.option('-t', '--skip-trace', is_flag=True, default=False, help='skip fiber traces')
@click.option('-w', '--skip-wavelength', is_flag=True, default=False, help='skip wavelength calibrations')
@click.option('-d', '--skip-dome', is_flag=True, default=False, help='skip dome fiberflats')
@click.option('--cent-ncolumns', type=int, default=140, help='number of columns to trace fiber centroids')
@click.option('--full-ncolumns', type=int, default=40, help='number of columns to full fiber tracing')
@click.option('-s', '--skip-done', is_flag=True, default=False, help='flag to skip reduction steps that have already been done')
@click.option('--remeasure-arcs', is_flag=True, default=False, help='measure the arc lines again, refit the wavelength/LSF solutions and rectify the arcs again even with --skip-done; detrended and extracted arcs are reused')
@click.option("--dry-run", is_flag=True, default=False, help="Shows useful information about the current setup without actually running reductions")
@cloup.constraint(mutually_exclusive, ['mjd', 'mjd_list', 'mjd_range'])
@cloup.constraint(RequireExactly(1), ['mjd', 'mjd_list', 'mjd_range'])
def nightly(mjd, mjd_list, mjd_range,
            skip_bias, skip_trace, skip_wavelength, skip_dome,
            cent_ncolumns, full_ncolumns,
            skip_done, remeasure_arcs, dry_run):
    """ Run nightly calibration sequence reduction, to track the instrument and the long-term calibrations """

    only_cals = {flavor for flavor, skip in zip(["bias", "trace", "wave", "dome"],
                                                [skip_bias, skip_trace, skip_wavelength, skip_dome]) if not skip}

    # parse MJDs
    mjds = parse_mjds(mjd=mjd or mjd_list or mjd_range or None)
    if not isinstance(mjds, (list, tuple)):
        mjds = [mjds]

    # run reduction sequence
    for mjd in mjds:
        reduce_nightly_sequence(
            mjd=mjd,
            only_cals=only_cals,
            cent_guess_ncolumns=cent_ncolumns, trace_full_ncolumns=full_ncolumns,
            skip_done=skip_done, remeasure_arcs=remeasure_arcs,
            dry_run=dry_run)


@cli.command('fiberflat-corrections', short_help='Run fiberflat skyline correction using science frames', context_settings=dict(show_default=True))
@click.option('-m', '--mjd', type=int, help='an MJD for which fiberflats will be corrected')
@click.option('-l', '--mjd-list', type=IntListType(), help='a list of specific MJDs to reduce')
@click.option('-r', '--mjd-range', type=str, help='a range of MJDs to reduce')
@click.option('--channels', type=str, default="brz", help="Spectrograph channels that will be analysed")
@click.option('--calibration-epochs-file', type=str, default=None, help='Path to a calibrations epoch file')
@click.option('--ffactor-epochs-file', type=str, default=None, help="Path to a fiber flat factors epoch file")
@click.option('--undo-correction', is_flag=True, default=False, help='flag to undo correction if already applied')
@click.option('-s', '--skip-done', is_flag=True, default=False, help='flag to skip reduction steps that have already been done')
@click.option("--dry-run", is_flag=True, default=False, help="Shows useful information about the current setup without actually running reductions")
@cloup.constraint(mutually_exclusive, ['mjd', 'mjd_list', 'mjd_range'])
@cloup.constraint(RequireExactly(1), ['mjd', 'mjd_list', 'mjd_range'])
def fiberflat_corrections(mjd, mjd_list, mjd_range, channels, calibration_epochs_file, ffactor_epochs_file,
                          undo_correction, skip_done, dry_run):

    # parse MJDs
    mjds = parse_mjds(mjd=mjd or mjd_list or mjd_range or None)
    if mjds is None:
        raise click.UsageError("One of --mjd, --mjd-list, or --mjd-range is required.")

    if not isinstance(mjds, (list, tuple)):
        mjds = [mjds]
    mjds = [int(mjd) for mjd in mjds]

    # require either both epoch files or sience-mjds/expnums or twilight-mjds/expnums
    calibration_epochs = load_epochs_file(epochs_kind="calibration", epochs_path=calibration_epochs_file, verbose=False)
    ffactor_epochs = load_epochs_file(epochs_kind="ffactor", epochs_path=ffactor_epochs_file, verbose=False)

    # filter mjds for factors epoch
    _mjds = [mjd for mjd in mjds if mjd in ffactor_epochs]
    if not _mjds:
        raise ValueError(f"Invalid values in `mjds`: {mjds}. Expected values in {list(ffactor_epochs.keys())}")

    for mjd in _mjds:
        for channel in channels:
            create_fiberflats_corrections(mjd=mjd, channel=channel, ffactor_epochs=ffactor_epochs, calibration_epochs=calibration_epochs,
                                          skip_done=skip_done, undo_correction=undo_correction, display_plots=False, dry_run=dry_run)


@cli.command('fit-fiberflat-gradient', short_help='Fit the large-scale flat-field error model to the sky-line planes in a drpall file', context_settings=dict(show_default=True))
@click.option('--drpall', type=str, default=None, help='drpall file (HDF5 or FITS) with the skyplane_* columns; default: that of --drpver')
@click.option('--drpver', type=str, default=None, help='DRP version of the reduction to fit; default: the current version')
@click.option('--channels', type=str, default='brz', help='spectrograph channels to fit')
@click.option('--ffactor-epochs-file', type=str, default=None, help='path to a fiber flat factors epoch file')
@click.option('--out-dir', type=str, default=None, help='write <out-dir>/<epoch>/lvm-mfiberflat_gradient-<channel>.fits (e.g. the calibration set the models are for)')
@click.option('--to-redux', is_flag=True, default=False, help='write into the calibration directories of the --drpver reduction')
@click.option('--to-calib-dir', is_flag=True, default=False, help='write into the calibration directory in use (lvmdrp.yaml calib_dir, else $LVM_MASTER_DIR)')
@click.option('--minexp', type=float, default=300.0, help='shortest exposure time used, in seconds')
@click.option('--dry-run', is_flag=True, default=False, help='fit and report, but write nothing')
@click.option('--epochs', 'epochs_kind', type=click.Choice(['ffactor', 'calibration']), default='ffactor', help='model epochs: the ffactor epochs (flats with stage-2 factors) or the calibration epochs (twilight flats alone, with drp run --from-frame)')
@click.option('--calib-epochs-file', type=str, default=None, help='path to a calibration epochs file (with --epochs calibration)')
@click.option('--shared-from', type=str, default=None, help='directory with lvm-mfiberflat_gradient-<channel>.fits files whose focus and K-mirror terms are held fixed; only the epoch terms are fitted')
@click.option('--epoch-terms', type=str, default='c0,t1,t2,t3', help='epoch terms to fit: a constant c0 and Legendre drift terms t1-t3 (e.g. c0 for a few nights per epoch)')
def fit_fiberflat_gradient(drpall, drpver, channels, ffactor_epochs_file, out_dir, to_redux, to_calib_dir, minexp,
                           dry_run, epochs_kind, calib_epochs_file, shared_from, epoch_terms):
    """Fit the model of the large-scale flat-field error (sdss/lvmdrp#268)

    The model (spectrograph factors and a plane across the science IFU, as a constant and drift per
    ffactor epoch plus focus and K-mirror terms) is fitted to the sky-line planes measured in the
    lvmCFrames of a reduction and written as one lvm-mfiberflat_gradient-<channel>.fits file per epoch.
    Where they are written has to be given (--out-dir, --to-redux or --to-calib-dir): every reduction
    with that calibration set applies them.
    """
    from lvmdrp import __version__, path
    from lvmdrp.core.constants import get_masters_dir
    from lvmdrp.functions.flatgradient import create_flat_models

    ndest = sum([out_dir is not None, to_redux, to_calib_dir])
    if ndest > 1 or (ndest == 0 and not dry_run):
        raise click.UsageError('give where the models go: one of --out-dir DIR, --to-redux or --to-calib-dir')
    if to_calib_dir:
        from lvmdrp import log
        log.info(f'writing the models into the calibration directory in use, {get_masters_dir()}')
    drpver = drpver or __version__
    if drpall is None:
        drpall = path.full('lvm_drpall', drpver=drpver).replace('.fits', '.h5')
    if epochs_kind == 'calibration':
        epochs = load_epochs_file(epochs_kind='calibration', epochs_path=calib_epochs_file, verbose=False)
    else:
        epochs = load_epochs_file(epochs_kind='ffactor', epochs_path=ffactor_epochs_file, verbose=False)
    if not epochs:
        raise click.ClickException(f'no {epochs_kind} epochs found')
    terms = tuple(t.strip() for t in epoch_terms.split(','))
    bad = [t for t in terms if t not in ('c0', 't1', 't2', 't3')]
    if bad or 'c0' not in terms:
        raise click.UsageError(f'--epoch-terms must include c0 and only c0, t1, t2, t3 (got {epoch_terms})')
    create_flat_models(drpall, sorted(int(e) for e in epochs), channels=channels, drpver=drpver, out_dir=out_dir,
                       from_sandbox=not to_redux, minexp=minexp, dry_run=dry_run, shared_from=shared_from,
                       epoch_terms=terms)


@cli.command('build-calib-set', short_help='Build a calibration set: links to an existing set, with the masters a reduction rebuilt', context_settings=dict(show_default=True))
@click.option('--out', 'out_dir', type=str, required=True, help='the calibration set to build or update (e.g. $SAS_BASE_DIR/sdsswork/lvm/sandbox/calib_2.0.0dev)')
@click.option('--from', 'source_dir', type=str, default=None, help='the set to link from; default: $SAS_BASE_DIR/sdsswork/lvm/sandbox/calib')
@click.option('--masters-from', type=str, default=None, help='version label of the reduction whose masters of each epoch are copied in (drp calibrations long-term, fiberflats -e)')
@click.option('--flats-from', type=str, default=None, help='like --masters-from, but copies only the stage-1 twilight flats (drp calibrations fiberflats -e)')
@click.option('-e', '--epoch', type=IntListType(), default=None, help='epochs whose masters are copied; default: all with masters in --masters-from')
@click.option('--dry-run', is_flag=True, default=False, help='report what would be done, change nothing')
@click.option('--checksum', is_flag=True, default=False, help='record the MD5 checksum of every file in MANIFEST.csv (reads every file once)')
@click.option('--accept-changes', is_flag=True, default=False, help='go ahead although the set differs from its MANIFEST.csv (something changed underneath it), and record the new state')
def build_calib_set(out_dir, source_dir, masters_from, flats_from, epoch, dry_run, checksum, accept_changes):
    """Build or update a calibration set (sdss/lvmdrp#268, #272, #280)

    Every file of the source set gets a symbolic link in the new set, except entries the new set already
    has (so copies made earlier stay), and the Gaia cache is shared. With --masters-from, the masters that
    reduction made for each epoch (in redux/<label>/0011XX/11111/<epoch>/calib: bias, traces, wavelength
    and LSF, twilight flats) are copied in place of their links; kinds it didn't remake stay links, and a
    kind that lacks some cameras is an error. The source set is never changed, and nothing is written into
    it (unlike create-tag); each run is recorded in README.txt in the new set. Reductions use the set with
    drp run --calib-dir, or calib_dir in lvmdrp.yaml. Every build writes MANIFEST.csv (what each link
    points to, size, time); a later build stops if the set differs from it (drp calibrations
    check-calib-set), unless --accept-changes.
    """
    from lvmdrp.utils.calibset import CalibrationSetChanged, build_calibration_set
    if masters_from and flats_from:
        raise click.UsageError('give --masters-from or --flats-from, not both')
    if epoch and not (masters_from or flats_from):
        raise click.UsageError('--epoch needs --masters-from (or --flats-from)')
    try:
        result = build_calibration_set(out_dir, source_dir=source_dir, masters_from=masters_from,
                                       flats_from=flats_from, epochs=epoch, dry_run=dry_run,
                                       checksum=checksum, accept_changes=accept_changes)
    except CalibrationSetChanged as err:
        raise click.ClickException(f'{err}. Check with drp calibrations check-calib-set; '
                                   'give --accept-changes to go ahead') from err
    except (ValueError, FileNotFoundError) as err:
        raise click.ClickException(str(err)) from err
    if result['missing']:
        raise click.ClickException(f'no masters in {masters_from or flats_from} for epochs {result["missing"]}')


@cli.command('copy-calib-set', short_help='Copy a calibration set into a new set of real files', context_settings=dict(show_default=True))
@click.option('--out', 'out_dir', type=str, required=True, help='the new calibration set (e.g. $SAS_BASE_DIR/sdsswork/lvm/sandbox/calib_<version>); must not exist')
@click.option('--from', 'source_dir', type=str, default=None, help='the set to copy; default: the calibration directory in use (calib_dir in lvmdrp.yaml, else $LVM_MASTER_DIR)')
@click.option('--checksum', is_flag=True, default=False, help='record the MD5 checksum of every file in MANIFEST.csv (reads every file once)')
@click.option('--accept-changes', is_flag=True, default=False, help='go ahead although the source set differs from its MANIFEST.csv')
@click.option('--dry-run', is_flag=True, default=False, help='report the number and size of the files, copy nothing')
def copy_calib_set(out_dir, source_dir, checksum, accept_changes, dry_run):
    """Copy a calibration set into a new set of real files, e.g. a release set from the development set

    Every file is copied, links followed, so the new set depends on no other set; only gaia_cache is a
    link, to the shared Gaia cache. The new set gets a README.txt and a MANIFEST.csv, against which drp
    calibrations check-calib-set compares it later.
    """
    from lvmdrp.utils.calibset import CalibrationSetChanged, copy_calibration_set
    try:
        copy_calibration_set(out_dir, source_dir=source_dir, checksum=checksum, dry_run=dry_run,
                             accept_changes=accept_changes)
    except CalibrationSetChanged as err:
        raise click.ClickException(f'{err}. Check with drp calibrations check-calib-set; '
                                   'give --accept-changes to go ahead') from err
    except (ValueError, FileNotFoundError, FileExistsError) as err:
        raise click.ClickException(str(err)) from err


@cli.command('check-calib-set', short_help='Check a calibration set against its MANIFEST.csv', context_settings=dict(show_default=True))
@click.option('--set', 'set_dir', type=str, default=None, help='the calibration set; default: the calibration directory in use (lvmdrp.yaml calib_dir, else $LVM_MASTER_DIR)')
@click.option('--checksum', is_flag=True, default=False, help='compare checksums too, where the manifest has them (reads every file)')
def check_calib_set(set_dir, checksum):
    """Check a calibration set against its manifest (sdss/lvmdrp#280)

    Lists the files that changed (a link pointing elsewhere, a different size or time, or checksum), went
    missing, or were added since the set was last built with drp calibrations build-calib-set. Exits with
    an error if anything differs, so that it can guard a reduction script.
    """
    from lvmdrp import log
    from lvmdrp.core.constants import get_masters_dir
    from lvmdrp.utils.calibset import check_calibration_set
    set_dir = set_dir or get_masters_dir()
    diff = check_calibration_set(set_dir, checksum=checksum)
    if diff is None:
        raise click.ClickException(f'{set_dir} has no MANIFEST.csv (made by drp calibrations build-calib-set)')
    for kind, paths in diff.items():
        for p in paths:
            log.warning(f'{kind}: {p}')
    if any(diff.values()):
        raise click.ClickException(f'{set_dir} differs from its manifest: '
                                   + ', '.join(f'{len(v)} {k}' for k, v in diff.items() if v))
    log.info(f'{set_dir} agrees with its manifest')


@cli.command('ffactors-experiment', short_help='Run a fiber flat-field factor experiment with given parameters', context_settings=dict(show_default=True))
@click.option('-m', '--mjd', type=int, help='an MJD to reduce')
@click.option('-l', '--mjd-list', type=IntListType(), help='a list of specific MJDs to reduce')
@click.option('-r', '--mjd-range', type=str, help='a range of MJDs to reduce')
@click.option('--drpver', type=str, help='Version of the science frame reductions to use for factor measurements')
@click.option('--channel', type=click.Choice("brz"), default="b", help='channel for which factors will be measured')
@click.option('--b-skyline', type=float, default=SKYLINES_FIBERFLAT["b"], help='sky line in b-channel')
@click.option('--r-skyline', type=float, default=SKYLINES_FIBERFLAT["r"], help='sky line in r-channel')
@click.option('--z-skyline', type=float, default=SKYLINES_FIBERFLAT["z"], help='sky line in z-channel')
@click.option('--dwave', type=float, default=20.0, help='width of the wavelength window around the sky line in Angstroms')
@click.option('--fiber-radius', type=float, default=0.01, help='fiber radius in pixels')
@click.option('--oversampling-factor', type=int, default=100, help='oversampling factor used when fitting the sky line')
@click.option('--quantiles', type=click.Tuple([float, float]), nargs=2, default=(5.0, 97.0), help='quantiles used to reject contaminated fibers')
@click.option('--groupby', type=click.Choice(["spec", "quad"]), default="spec", help='type of fiber grouping to use')
@click.option('--coadd-method', type=click.Choice(["fit", "average", "integrate"]), default="fit", help='type of pixel coadding performed around the sky line')
@click.option('--norm-stat', type=click.Choice(["biweight", "mean", "median"]), default="biweight", help='type of normalization to calculate the factors')
@click.option('--fit-gradient', is_flag=True, default=False, help='flag to allow for IFU gradient fitting')
@click.option('--label', type=str, help='label for the output tables')
@click.option('--table-dir', type=str, help='directory path where the output tables will be stored')
@click.option('--overwrite', is_flag=True, default=False, help='overwrite existing output tables')
@click.option('--use-untagged-cals', is_flag=True, default=False, help='use fiber flat field from the untagged (not sandbox) directory')
@click.option('--version-cals', type=str, help='fiber flat field version to use if --use-untagged-cals is given')
@click.option("--dry-run", is_flag=True, default=False, help="shows useful information about the current setup without actually running experiment")
@cloup.constraint(mutually_exclusive, ['mjd', 'mjd_list', 'mjd_range'])
@cloup.constraint(RequireExactly(1), ['mjd', 'mjd_list', 'mjd_range'])
def ffactors_experiment(mjd, mjd_list, mjd_range, drpver, channel, b_skyline, r_skyline, z_skyline, dwave,
                        fiber_radius, oversampling_factor, quantiles, groupby, coadd_method, norm_stat,
                        fit_gradient, label, table_dir, overwrite, use_untagged_cals, version_cals, dry_run):

    if use_untagged_cals and version_cals is None:
        raise click.UsageError(
            "--version-cals is required when --use-untagged-cals is used"
        )

    STATS = {
        "mean": bn.nanmean,
        "median": bn.nanmedian,
        "biweight": lambda x: biweight_location(x, ignore_nan=True)
    }

    mjds = parse_mjds(mjd=mjd or mjd_list or mjd_range or None)
    if mjds is None:
        root = pathlib.Path(os.environ["LVM_SPECTRO_REDUX"]) / drpver
        mjds = set(p.parts[-3] for p in root.glob("*XX/*/*/ancillary/lvm-wobject-?-????????.fits"))
    if mjds is not None and not isinstance(mjds, (list, tuple, set)):
        mjds = [mjds]

    sky_lines = {"b": b_skyline, "r": r_skyline, "z": z_skyline}
    for mjd in mjds:
        measure_fiberflat_factors(int(mjd), drpver=drpver, channel=channel, sky_cwaves=sky_lines, dwave=dwave,
                                  fiber_radius=fiber_radius, oversampling_factor=oversampling_factor,
                                  quantiles=quantiles, groupby=groupby, coadd_method=coadd_method,
                                  norm_stat=STATS[norm_stat], fit_gradient=fit_gradient, label=label,
                                  write_table=True, table_dir=table_dir, overwrite=overwrite,
                                  use_untagged_cals=use_untagged_cals, version_cals=version_cals,
                                  dry_run=dry_run)


@cli.command('fiberflats', short_help='Run twilight or dome fiberflat reductions', context_settings=dict(show_default=True))
@click.option('-m', '--mjd', type=int, help='an MJD to reduce')
@click.option('-l', '--mjd-list', type=IntListType(), help='a list of specific MJDs to reduce')
@click.option('-r', '--mjd-range', type=str, help='a range of MJDs to reduce')
@click.option('-k', '--kind', type=click.Choice(["twilight", "dome"]), default="twilight", help='Kind of fiber flats to reduce')
@click.option('--epochs-file', type=str, default=None, help="Path to a calibrations epoch file")
@click.option('--channels', type=str, default="brz", help="Spectrograph channels that will be analysed")
@click.option('--skip-sequence-selection', is_flag=True, default=False, help='skip selection of calibration sequence, select all matching flavor instead')
@click.option('--skip-combination', is_flag=True, default=False, help='skip combining calibrations into master frame')
@click.option('-s', '--skip-done', is_flag=True, default=False, help='flag to skip reduction steps that have already been done')
@click.option("--dry-run", is_flag=True, default=False, help="Shows useful information about the current setup without actually running reductions")
@click.option('-e', '--epoch', type=IntListType(), default=None, help='calibration epochs (e.g. 60465,60511): the master twilight flats of each epoch from its twilight nights in the epochs file, with the masters of the calibration directory in use linked into the reduction tree first')
@cloup.constraint(mutually_exclusive, ['mjd', 'mjd_list', 'mjd_range', 'epoch'])
@cloup.constraint(RequireExactly(1), ['mjd', 'mjd_list', 'mjd_range', 'epoch'])
def fiberflats(mjd, mjd_list, mjd_range, kind, epochs_file, channels, skip_sequence_selection, skip_combination, skip_done, dry_run, epoch):

    if epoch:
        # stage 1 of whole calibration epochs, with their twilight nights (sdss/lvmdrp#268)
        from lvmdrp.core.constants import get_masters_dir
        from lvmdrp.utils.calibset import link_epoch_masters
        if kind != 'twilight':
            raise click.UsageError('--epoch is for the twilight flats (-k twilight)')
        epochs = load_epochs_file(epochs_kind="calibration", epochs_path=epochs_file, verbose=False)
        unknown = [e for e in epoch if e not in epochs]
        if unknown:
            raise click.UsageError(f'not calibration epochs: {unknown}')
        calib_dir = get_masters_dir()
        for e in epoch:
            _, missing = link_epoch_masters(calib_dir, drpver, e, dry_run=dry_run)
            if missing and not dry_run:
                raise click.ClickException(f'epoch {e}: {len(missing)} masters missing in {calib_dir}, e.g. {missing[0]}')
            create_twilight_fiberflats(mjd=e, epochs=epochs, cals_mjd=e, channels=channels,
                                       skip_sequence_selection=skip_sequence_selection,
                                       skip_combination=skip_combination, skip_done=skip_done, dry_run=dry_run)
        return

    # parse MJDs
    mjds = parse_mjds(mjd=mjd or mjd_list or mjd_range or None)
    if mjds is None:
        raise click.UsageError("One of --mjd, --mjd-list, or --mjd-range is required.")

    if not isinstance(mjds, (list, tuple)):
        mjds = [mjds]
    mjds = [int(mjd) for mjd in mjds]

    epochs = load_epochs_file(epochs_kind="calibration", epochs_path=epochs_file, verbose=False)
    mjd_epochs = sorted(list(epochs.keys())) + [99999]

    cals_mjd = {mjd: mjd_epochs[i] for mjd in mjds for i in range(len(mjd_epochs) - 1) if mjd >= mjd_epochs[i] and mjd < mjd_epochs[i+1]}

    # run reduction sequence
    create_fiberflats = create_twilight_fiberflats if kind == "twilight" else create_dome_fiberflats
    for mjd in mjds:
        create_fiberflats(
            mjd=mjd,
            cals_mjd=cals_mjd[mjd],
            channels=channels,
            skip_sequence_selection=skip_sequence_selection,
            skip_combination=skip_combination,
            skip_done=skip_done,
            dry_run=dry_run)


@cli.command('pixelflats', short_help='Run pixelflats reductions', context_settings=dict(show_default=True))
@click.option('-m', '--mjd', type=int, help='an MJD to reduce')
@click.option('-l', '--mjd-list', type=IntListType(), help='a list of specific MJDs to reduce')
@click.option('-r', '--mjd-range', type=str, help='a range of MJDs to reduce')
@click.option('--epochs-file', type=str, default=None, help="Path to a calibrations epoch file")
@click.option('--cameras', type=StrListType(), default=",".join(CAMERAS), help="Spectrograph camera that will be analysed")
@click.option('--smoothing-box', type=int, default=31, help="Size in pixels of the median-smoothing box used to remove background")
@click.option('--min-flatfield', type=float, default=0.0, help="Minimum valid flat field value, values below will be set to 1.0")
@click.option('-s', '--skip-done', is_flag=True, default=False, help='flag to skip reduction steps that have already been done')
@click.option("--dry-run", is_flag=True, default=False, help="Shows useful information about the current setup without actually running reductions")
@cloup.constraint(mutually_exclusive, ['mjd', 'mjd_list', 'mjd_range'])
def pixelflats(mjd, mjd_list, mjd_range, epochs_file, cameras, smoothing_box, min_flatfield, skip_done, dry_run):

    # parse MJDs
    mjds = parse_mjds(mjd=mjd or mjd_list or mjd_range or None)
    if mjds is not None and not isinstance(mjds, (list, tuple)):
        mjds = [mjds]

    # use these mjds to filter pixelflats epochs
    pixflat_epochs = load_pixflat_epochs(epochs_path=epochs_file, filter_by_mjds=mjds, filter_by_cameras=cameras)

    # throw error if filtered epochs are empty
    if not pixflat_epochs:
        available = list(load_pixflat_epochs(epochs_path=epochs_file, verbose=False))
        raise ValueError(f"Invalid values in `mjds`: {mjds}. Expected values in {available}")

    for mjd_epoch, pixflat_epoch in pixflat_epochs.items():
        mjds = pixflat_epoch.get("sources")
        sequences = pixflat_epoch.get("sequences", {})
        for camera, sequence in sequences.items():
            create_pixflats(
                mjds=mjds,
                mjd_epoch=mjd_epoch,
                camera=camera,
                sequence=sequence,
                size=smoothing_box,
                min_flatfield=min_flatfield,
                skip_done=skip_done,
                dry_run=dry_run)


@cli.command('super-pixelflats', short_help='Run pixelflats reductions combining all epochs into a super pixel flat field', context_settings=dict(show_default=True))
@click.option('--mjd-epoch', type=int, required=True, help='MJD of the super pixel flat fields epoch')
@click.option('-m', '--mjd', type=int, help='an MJD to reduce')
@click.option('-l', '--mjd-list', type=IntListType(), help='a list of specific MJDs to reduce')
@click.option('-r', '--mjd-range', type=str, help='a range of MJDs to reduce')
@click.option('--epochs-file', type=str, default=None, help="Path to a calibrations epoch file")
@click.option('--cameras', type=StrListType(), default=",".join(CAMERAS), help="Spectrograph camera that will be analysed")
@click.option('--smoothing-box', type=int, default=31, help="Size in pixels of the median-smoothing box used to remove background")
@click.option('--min-flatfield', type=float, default=0.0, help="Minimum valid flat field value, values below will be set to 1.0")
@click.option('-s', '--skip-done', is_flag=True, default=False, help='flag to skip reduction steps that have already been done')
@click.option("--dry-run", is_flag=True, default=False, help="Shows useful information about the current setup without actually running reductions")
@cloup.constraint(mutually_exclusive, ['mjd', 'mjd_list', 'mjd_range'])
def super_pixelflats(mjd_epoch, mjd, mjd_list, mjd_range, epochs_file, cameras, smoothing_box, min_flatfield, skip_done, dry_run):

    # parse MJDs
    mjds = parse_mjds(mjd=mjd or mjd_list or mjd_range or None)
    if mjds is not None and not isinstance(mjds, (list, tuple)):
        mjds = [mjds]

    # use these mjds to filter pixelflats epochs
    pixflat_epochs = load_pixflat_epochs(epochs_path=epochs_file, filter_by_mjds=mjds, filter_by_cameras=cameras)

    # throw error if filtered epochs are empty
    if not pixflat_epochs:
        available = list(load_pixflat_epochs(epochs_path=epochs_file, verbose=False))
        raise ValueError(f"Invalid values in `mjds`: {mjds}. Expected values in {available}")

    create_super_pixflats(
        pixflat_epochs=pixflat_epochs,
        mjd_epoch=mjd_epoch,
        size=smoothing_box,
        min_flatfield=min_flatfield,
        skip_done=skip_done,
        dry_run=dry_run)


@click.command('create-tag', short_help='Copy the masters of epochs into the calibration set in use', context_settings=dict(show_default=True))
@click.option('-m', '--mjd', type=int, help='an MJD to reduce')
@click.option('-l', '--mjd-list', type=IntListType(), help='a list of specific MJDs to reduce')
@click.option('-r', '--mjd-range', type=str, help='a range of MJDs to reduce')
@click.option('--from-epochs', is_flag=True, default=False, help="Use fiducial or given epochs file to produce long-term calibrations")
@click.option('--epochs-file', type=str, default=None, help="Path to a calibrations epoch file")
@click.option('--calib-dir', type=str, default=None, help='the calibration set to copy into; default: the calibration directory in use (calib_dir in lvmdrp.yaml, else $LVM_MASTER_DIR)')
@click.option('--into-sandbox-calib', is_flag=True, default=False, help='allow copying into the shared sandbox/calib, which is refused otherwise')
@click.option('--accept-changes', is_flag=True, default=False, help='go ahead although the set differs from its MANIFEST.csv (something changed underneath it)')
@click.option("--dry-run", is_flag=True, default=False, help="Shows what would be copied, without copying")
@cloup.constraint(mutually_exclusive, ['mjd', 'mjd_list', 'mjd_range'])
@cloup.constraint(RequireExactly(1), ['mjd', 'mjd_list', 'mjd_range'])
def create_longterm_tag(mjd, mjd_list, mjd_range, from_epochs, epochs_file, calib_dir, into_sandbox_calib,
                        accept_changes, dry_run):
    """Copy the masters of epochs from the reduction tree into the calibration set in use (sdss/lvmdrp#327)

    The masters drp calibrations long-term made for each epoch (redux/<label>/0011XX/11111/<epoch>/calib:
    bias, traces, wavelength and LSF, twilight flats) replace those of the same name in <set>/<epoch>/. A
    symbolic link in the set is replaced by the file, so the set it points to is never written. The shared
    sandbox/calib is refused unless --into-sandbox-calib. A set with a MANIFEST.csv (drp calibrations
    build-calib-set) is checked against it first, and its manifest and README.txt are updated afterwards.
    """
    from lvmdrp.utils.calibset import CalibrationSetChanged

    # parse calibration MJDs
    epochs = {}
    mjds = parse_mjds(mjd=mjd or mjd_list or mjd_range or None)
    if mjds is not None and not isinstance(mjds, (list, tuple)):
        mjds = [mjds]
    # if no MJD, get fiducial calibration epochs
    if from_epochs or mjds is None:
        epochs = load_epochs_file(epochs_kind="calibration", epochs_path=epochs_file, filter_by_mjds=mjds, verbose=False)
        mjds = sorted(list(epochs.keys()))

    for mjd in mjds:
        try:
            tag_longterm_calibrations(mjd=mjd, calib_dir=calib_dir, into_sandbox_calib=into_sandbox_calib,
                                      dry_run=dry_run, accept_changes=accept_changes)
        except CalibrationSetChanged as err:
            raise click.ClickException(f'{err}. Check with drp calibrations check-calib-set; '
                                       'give --accept-changes to go ahead') from err
        except (ValueError, FileNotFoundError) as err:
            raise click.ClickException(f'epoch {mjd}: {err}') from err


@cli.command('tag-pixelflats', short_help='Copy the pixel flats of an epoch into the calibration set in use', context_settings=dict(show_default=True))
@click.option('-m', '--mjd', type=int, required=True, help='Pixel-flat epoch MJD to tag')
@click.option('--version', type=str, default=drpver, help='Version label of the reduction that made the pixel flats')
@click.option('--calib-dir', type=str, default=None, help='the calibration set to copy into; default: the calibration directory in use (calib_dir in lvmdrp.yaml, else $LVM_MASTER_DIR)')
@click.option('--into-sandbox-calib', is_flag=True, default=False, help='allow copying into the shared sandbox/calib, which is refused otherwise')
@click.option('--accept-changes', is_flag=True, default=False, help='go ahead although the set differs from its MANIFEST.csv (something changed underneath it)')
@click.option("--dry-run", is_flag=True, default=False, help="Show source and destination paths without copying files")
def create_pixelflats_tag(mjd, version, calib_dir, into_sandbox_calib, accept_changes, dry_run):
    """Copy the pixel flats of an epoch into pixelmasks/ of the calibration set in use (sdss/lvmdrp#327).

    A symbolic link in the set is replaced by the file, so the set it points to is never written. The
    shared sandbox/calib is refused unless --into-sandbox-calib.
    """
    from lvmdrp.utils.calibset import CalibrationSetChanged
    try:
        tag_pixelflats(epoch_mjd=mjd, version=version, dry_run=dry_run, calib_dir=calib_dir,
                       into_sandbox_calib=into_sandbox_calib, accept_changes=accept_changes)
    except CalibrationSetChanged as err:
        raise click.ClickException(f'{err}. Check with drp calibrations check-calib-set; '
                                   'give --accept-changes to go ahead') from err
    except (ValueError, FileNotFoundError) as err:
        raise click.ClickException(str(err)) from err


def _parse_artifact_bins(ctx, param, value):
    try:
        return tuple(tuple(int(edge) for edge in pair.split('-')) for pair in value.split(','))
    except ValueError:
        raise click.BadParameter(f"expected comma-separated 'min-max' pairs, got {value!r}")


@cli.command('qa-raw-pixelflats', short_help='Run the QA of the raw pixel-flat sequences of an epoch', context_settings=dict(show_default=True))
@click.option('-m', '--mjd-epoch', type=int, required=True, help='MJD of the pixel-flat epoch, as in the epochs file')
@click.option('--cameras', type=StrListType(), default=",".join(CAMERAS), help="Spectrograph cameras to check")
@click.option('--epochs-file', type=str, default=None, help="Path to a pixel-flat epochs file")
@click.option('-o', '--output-dir', type=str, default=None, help="Directory of the dashboard and measurements table. Defaults to a pixflat_qa directory in the epoch's ancillary directory")
@click.option('-n', '--nprocs', type=int, default=1, help="Number of processes measuring the raw frames")
@click.option('--cut-rows', type=IntListType(), default="1020,3060", help="Rows of the illumination cuts along X")
@click.option('--cut-columns', type=IntListType(), default="1021,3098", help="Columns of the illumination cuts along Y")
@click.option('--cut-width', type=int, default=21, help="Width in pixels of the band collapsed into each cut")
@click.option('--combined', is_flag=True, default=False, help="Make the illumination cuts on the average of all the flats instead of the first one")
@click.option('--image-binning', type=int, default=16, help="Binning factor of the raw image shown next to the cuts")
@click.option('--n-contrast', type=int, default=5, help="Number of contrast measurements per cut, from the CCD center towards the edge")
@click.option('--contrast-window', type=int, default=51, help="Width in pixels of each contrast window")
@click.option('--saturation', type=float, default=65000.0, help="Raw count level (ADU) at and above which a pixel counts as saturated")
@click.option('--target-precision', type=float, default=0.002, help="Poisson-limited precision the accumulated flats should reach")
@click.option('--max-level-deviation', type=float, default=0.02, help="Largest deviation of a flat's level from the sequence median before it is flagged")
@click.option('--max-saturated', type=float, default=1e-4, help="Largest fraction of saturated pixels in a flat quadrant before it is flagged")
@click.option('--max-dark-signal', type=float, default=20.0, help="Largest signal in a dark (e-/pixel above the overscan) before it is flagged")
@click.option('--remeasure', is_flag=True, default=False, help="Measure all the raw frames again instead of reusing the measurements table")
@click.option("--dry-run", is_flag=True, default=False, help="Show the sequences, raw files found and output paths without measuring anything")
def qa_raw_pixelflats_cli(mjd_epoch, cameras, epochs_file, output_dir, nprocs, cut_rows, cut_columns, cut_width, combined,
                          image_binning, n_contrast, contrast_window, saturation, target_precision, max_level_deviation,
                          max_saturated, max_dark_signal, remeasure, dry_run):
    """Check the raw pixel-flat sequences of an epoch and write an HTML dashboard."""
    epochs = load_pixflat_epochs(epochs_path=epochs_file, verbose=False) if epochs_file else None
    qa_raw_pixelflats(mjd_epoch=mjd_epoch, cameras=cameras, epochs=epochs, output_dir=output_dir, nprocs=nprocs,
                      cut_rows=cut_rows, cut_columns=cut_columns, cut_width=cut_width, combined=combined,
                      image_binning=image_binning, n_contrast=n_contrast, contrast_window=contrast_window,
                      saturation=saturation, target_precision=target_precision, max_level_deviation=max_level_deviation,
                      max_saturated=max_saturated, max_dark_signal=max_dark_signal, skip_done=not remeasure, dry_run=dry_run)


def _max_four_fibers(ctx, param, value):
    if value is not None and len(value) > 4:
        raise click.BadParameter(f"at most 4 fibers, got {len(value)}")
    return value


@cli.command('qa-wavelengths', short_help='Run the QA of the master wavelength/LSF solutions of an epoch', context_settings=dict(show_default=True))
@click.option('-m', '--mjd-epoch', type=int, required=True, help='MJD of the calibration epoch, as in the calibration epochs file')
@click.option('-k', '--kind', type=click.Choice(["longterm", "nightly"]), default="longterm", help="Arc sequence to use")
@click.option('--cameras', type=StrListType(), default=",".join(CAMERAS), help="Spectrograph cameras to compare")
@click.option('--epochs-file', type=str, default=None, help="Path to a calibration epochs file")
@click.option('-o', '--output-dir', type=str, default=None, help="Directory of the dashboard and of anything measured for it. Defaults to a wave_qa directory in the epoch's ancillary directory")
@click.option('--with-sum', is_flag=True, default=False, help="Also compare with the arcs summed in pixels, which needs one line measurement per camera")
@click.option('--fibers', type=IntListType(), default=None, callback=_max_four_fibers, help="Up to four comma-separated fibers whose arc spectra are shown next to the reference fiber. Defaults to fibers spread along the slit")
@click.option('-e', '--extract', is_flag=True, default=False, help="Detrend and extract the arcs needed and not extracted yet")
@click.option('-n', '--nprocs', type=int, default=1, help="Number of processes measuring the arcs")
@click.option('--remeasure', is_flag=True, default=False, help="Measure again what this dashboard measured before, instead of reusing it from the output directory. Pipeline products are always reused")
@click.option("--dry-run", is_flag=True, default=False, help="Show the products found and output paths without measuring anything")
def qa_wavelengths_cli(mjd_epoch, kind, cameras, epochs_file, output_dir, with_sum, fibers, extract, nprocs, remeasure, dry_run):
    """Check the master wavelength/LSF solutions of an epoch from its lvmArc products and write an HTML dashboard."""
    epochs = load_epochs_file(epochs_kind="calibration", epochs_path=epochs_file, verbose=False) if epochs_file else None
    qa_arc_combinations(mjd_epoch=mjd_epoch, cameras=cameras, kind=kind, epochs=epochs, output_dir=output_dir, with_sum=with_sum, fibers=fibers,
                        extract=extract, nprocs=nprocs, skip_done=not remeasure, dry_run=dry_run)


def _at_most_two_versions(ctx, param, value):
    if value is not None and len(value) > 2:
        raise click.BadParameter(f"at most 2 versions, got {len(value)}")
    return value


@cli.command('qa-arc-sky', short_help='Compare the arc LSF of an epoch with sky line widths in a science exposure', context_settings=dict(show_default=True))
@click.option('-m', '--mjd-epoch', type=int, required=True, help='MJD of the calibration epoch whose arcs and master solutions are compared')
@click.option('-x', '--expnum', type=int, required=True, help='Science exposure whose sky lines are measured')
@click.option('--versions', type=StrListType(), default=drpver, callback=_at_most_two_versions, help="One or two comma-separated pipeline versions to compare, e.g. the previous and the current arc combination")
@click.option('--science-version', type=str, default=None, help="Version holding the extracted science frame. Defaults to the first of --versions")
@click.option('--mjd', type=int, default=None, help="MJD of the science exposure. Found from its raw frames if not given")
@click.option('--tileid', type=int, default=None, help="Tile of the science exposure. Found in the metadata if not given")
@click.option('--cameras', type=StrListType(), default=",".join(CAMERAS), help="Spectrograph cameras to compare")
@click.option('--sky-fibers', type=IntListType(), default=None, callback=_max_four_fibers, help="Up to four comma-separated sky telescope fibers (rows of each camera's frame) whose line profiles are shown. Defaults to fibers spread along the slit")
@click.option('--sci-fibers', type=IntListType(), default=None, callback=_max_four_fibers, help="As --sky-fibers, for the science telescope")
@click.option('--max-dx', type=float, default=40, help="Largest separation along X in pixels of a sky line and the arc line it is compared with")
@click.option('-r', '--reduce', is_flag=True, default=False, help="Detrend, extract and measure the arcs and science exposure missing for the current pipeline version")
@click.option('-n', '--nprocs', type=int, default=1, help="Number of processes measuring and extracting arcs")
@click.option('-o', '--output-dir', type=str, default=None, help="Directory of the dashboard and of anything measured for it. Defaults to a wave_qa directory in the epoch's ancillary directory")
def qa_arc_sky_cli(mjd_epoch, expnum, versions, science_version, mjd, tileid, cameras, sky_fibers, sci_fibers, max_dx, reduce, nprocs, output_dir):
    """Compare the LSF and arc lines of a calibration epoch with sky lines in a science exposure, fitted alike, and write an HTML dashboard."""
    qa_arc_sky(epoch=mjd_epoch, expnum=expnum, cameras=cameras, versions=versions, science_version=science_version, mjd=mjd, tileid=tileid,
               output_dir=output_dir, sky_fibers=sky_fibers, sci_fibers=sci_fibers, max_dx=max_dx, reduce=reduce, nprocs=nprocs)


@cloup.command('qa-pixelflats', short_help='Run the QA of the pixel flats of an epoch against a reference epoch', show_constraints=True, context_settings=dict(show_default=True))
@click.option('-t', '--mjd-tar', type=int, required=True, help='MJD of the target pixel-flat epoch, the one being checked')
@click.option('-r', '--mjd-ref', type=int, required=True, help='MJD of the reference pixel-flat epoch, the one to compare against')
@click.option('--cameras', type=StrListType(), default=",".join(CAMERAS), help="Spectrograph cameras to check")
@click.option('--parts', type=StrListType(), default=",".join(QA_PARTS), help=f"Parts of the QA to run, any of {','.join(QA_PARTS)}")
@click.option('--test-mjd', type=int, default=None, help='MJD of the exposure used for the flat-fielded comparison')
@click.option('--test-expnum', type=int, default=None, help='Exposure number used for the flat-fielded comparison. If omitted, the comparison is skipped')
@click.option('--epochs-file', type=str, default=None, help="Path to a pixel-flat epochs file")
@click.option('-o', '--output-dir', type=str, default=None, help="Directory of the dashboard. Defaults to a pixflat_qa directory in the target epoch's ancillary directory")
@click.option('--bins', type=str, default=",".join(f"{lo}-{hi}" for lo, hi in ARTIFACT_BINS), callback=_parse_artifact_bins, help="Region-size bins used to group artifacts, as comma-separated 'min-max' pairs")
@click.option('--bbox-size', type=int, default=30, help="Width of each artifact cutout in pixels")
@click.option('--max-regions', type=int, default=10, help="Maximum number of artifact regions shown per size bin")
@click.option('--min-consistency', type=float, default=99.0, help="Lowest percentage of pixels within 1%% of the reference before a camera is flagged")
@click.option('-s', '--skip-done', is_flag=True, default=False, help='flag to reuse existing test-frame reductions')
@click.option("--dry-run", is_flag=True, default=False, help="Show the cameras, test-frame paths and dashboard path without running any check")
@cloup.constraint(cloup.constraints.all_or_none, ['test_mjd', 'test_expnum'])
def qa_pixelflats_cli(mjd_tar, mjd_ref, cameras, parts, test_mjd, test_expnum, epochs_file, output_dir,
                      bins, bbox_size, max_regions, min_consistency, skip_done, dry_run):
    """Compare the pixel flats of a target epoch against a reference epoch and write an HTML dashboard."""
    unknown = set(parts).difference(QA_PARTS)
    if unknown:
        raise click.BadParameter(f"unknown parts {sorted(unknown)}, expected any of {', '.join(QA_PARTS)}", param_hint="--parts")
    test_frames = None
    if test_expnum is not None:
        test_frames = get_frames_metadata(mjd=test_mjd, suffix="fits.gz", overwrite=False).query("expnum == @test_expnum")
        if test_frames.empty:
            raise click.BadParameter(f"exposure {test_expnum} not found in MJD {test_mjd}", param_hint="--test-expnum")

    epochs = load_pixflat_epochs(epochs_path=epochs_file, verbose=False) if epochs_file else None

    qa_pixelflats(mjd_tar=mjd_tar, mjd_ref=mjd_ref, skip_done=skip_done, dry_run=dry_run, cameras=cameras, parts=parts,
                  test_frames=test_frames, epochs=epochs, output_dir=output_dir,
                  bins=bins, bbox_size=bbox_size, max_regions=max_regions, min_consistency=min_consistency)


def _parse_mjd_range(value):
    """Parse an 'MJD1-MJD2' range into an inclusive (min, max) tuple."""
    try:
        start, end = map(int, value.split("-"))
    except ValueError:
        raise click.BadParameter(f"expected 'MJD1-MJD2', got {value!r}", param_hint="--mjd-range")
    return min(start, end), max(start, end)


@cloup.command('qa-flatfield', short_help='Run the flat-field QA on flat-fielded science frames and write an HTML report', show_constraints=True, context_settings=dict(show_default=True))
@click.option('-d', '--drpver', type=str, default=drpver, help='Pipeline version (tag) whose lvmFrame files are checked')
@click.option('--redux-dir', type=str, default=None, help='Reductions root directory. Defaults to $LVM_SPECTRO_REDUX')
@click.option('-m', '--mjd', type=int, help='an MJD to check')
@click.option('-l', '--mjd-list', type=IntListType(), help='a list of specific MJDs to check')
@click.option('-r', '--mjd-range', type=str, help="a range of MJDs to check, as 'MJD1-MJD2'")
@click.option('-t', '--tileid-list', type=IntListType(), default=None, help='a list of tile IDs to check')
@click.option('-F', '--frames-file', type=click.Path(exists=True, dir_okay=False), default=None, help='a text file with one lvmFrame path per line, instead of searching the reductions')
@click.option('-c', '--channels', type=str, default="brz", help='Channels to check')
@click.option('-o', '--output-dir', type=str, default=None, help='Directory of the report and summary table. Defaults to qa/flatfield/{selection} in the reductions of --drpver, e.g. qa/flatfield/mjd_60300-61330')
@click.option('--label', type=str, default="flatfield_qa", help='Name of the summary table and report')
@click.option('--title', type=str, default="LVM Flat-Field QA", help='Title of the HTML report')
@click.option('-n', '--nprocs', type=int, default=1, help='Number of processes measuring frames')
@click.option('--min-exptime', type=float, default=0.0, help='Frames with shorter exposure times (seconds) are skipped')
@click.option('--telescopes', type=StrListType(), default=",".join(QA_TELESCOPES), help='Telescopes whose fibers are measured')
@click.option('--line-method', type=click.Choice(["fit", "integrate"]), default="fit", help='Sky line measurement: Gaussian plus continuum floor fit, or sideband-subtracted window sum')
@click.option('--gradient-deg', type=click.Choice(["0", "1", "2", "none"]), default="1", help='Degree of the sky gradient fitted across each IFU with the spectrograph offsets (0: offsets only, none: no correction)')
@click.option('--min-snr', type=float, default=10.0, help='Minimum median S/N of a reliable feature')
@click.option('--min-good-fraction', type=float, default=0.8, help='Minimum fraction of good line fits of a reliable sky line')
@click.option('--min-contrast', type=float, default=1.0, help='Minimum median line peak over continuum of a reliable sky line')
@click.option('--max-deviation', type=float, default=0.02, help='Deviation from 1 of a normalized flux counted as an outlier fiber')
@click.option('--checkpoint-every', type=int, default=200, help='Number of frames after which the summary table is written')
@click.option('--frame-plots', is_flag=True, default=False, help='Also save the QA plot of each frame')
@click.option('--overwrite', is_flag=True, default=False, help='Measure all frames again instead of resuming from an existing summary table')
@click.option('--report-only', is_flag=True, default=False, help='Only regenerate the HTML report from an existing summary table')
@click.option('--dry-run', is_flag=True, default=False, help='Show the frames found and the output paths without measuring anything')
@cloup.constraint(mutually_exclusive, ['mjd', 'mjd_list', 'mjd_range'])
@cloup.constraint(mutually_exclusive, ['frames_file', 'mjd'])
@cloup.constraint(mutually_exclusive, ['frames_file', 'mjd_list'])
@cloup.constraint(mutually_exclusive, ['frames_file', 'mjd_range'])
def qa_flatfield_cli(drpver, redux_dir, mjd, mjd_list, mjd_range, tileid_list, frames_file, channels, output_dir, label, title,
                     nprocs, min_exptime, telescopes, line_method, gradient_deg, min_snr, min_good_fraction, min_contrast,
                     max_deviation, checkpoint_every, frame_plots, overwrite, report_only, dry_run):
    """Measure sky lines and continuum windows in lvmFrame files, and write an HTML report of the flat-field quality across wavelength and time.

    Runs can be resumed: frames already in the summary table are skipped unless --overwrite is given.
    """
    mjds = [mjd] if mjd is not None else (mjd_list or None)
    mjd_range = _parse_mjd_range(mjd_range) if mjd_range else None
    if output_dir is None:
        name = flatfield_qa_name(mjds=mjds, mjd_range=mjd_range, tileids=tileid_list, frames_file=frames_file)
        output_dir = default_flatfield_qa_dir(drpver, name, redux_dir=redux_dir)
    table_path = os.path.join(output_dir, f"{label}.fits")
    html_path = os.path.join(output_dir, f"{label}.html")

    if report_only:
        if not os.path.isfile(table_path):
            raise click.UsageError(f"no summary table to report from: {table_path}")
        if dry_run:
            click.echo(f"would regenerate {html_path} from {table_path}")
            return
        report_flatfield_qa(table_path, out_html=html_path, title=title, run_info={"telescopes": telescopes})
        click.echo(f"report written to {html_path}")
        return

    if frames_file:
        with open(frames_file) as f:
            frame_paths = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    else:
        frame_paths = find_frames(drpver, channels=channels, mjds=mjds, tileids=tileid_list, redux_dir=redux_dir,
                                  mjd_range=mjd_range)
    if not frame_paths:
        raise click.UsageError("no lvmFrame files found for the given selection")

    if dry_run:
        click.echo(f"{len(frame_paths)} lvmFrame files, e.g.:")
        for path in frame_paths[:5]:
            click.echo(f"  {path}")
        click.echo(f"summary table: {table_path}")
        click.echo(f"report: {html_path}")
        return

    run_flatfield_qa_batch(frame_paths, out_dir=output_dir, label=label, nprocs=nprocs, frame_plots=frame_plots,
                           min_exptime=min_exptime, overwrite=overwrite, checkpoint_every=checkpoint_every, report_title=title,
                           telescopes=tuple(telescopes), line_method=line_method,
                           gradient_deg=None if gradient_deg == "none" else int(gradient_deg),
                           min_snr=min_snr, min_good_fraction=min_good_fraction, min_contrast=min_contrast,
                           max_deviation=max_deviation)
    click.echo(f"report written to {html_path}")


@cloup.command('qa-twilights', short_help='Check the gradient removed from a twilight sequence against the sky geometry', show_constraints=True, context_settings=dict(show_default=True))
@click.option('-m', '--mjd', type=int, help='an MJD of twilight exposures')
@click.option('-l', '--mjd-list', type=IntListType(), help='a list of MJDs of twilight exposures')
@click.option('-r', '--mjd-range', type=str, help="a range of MJDs of twilight exposures, as 'MJD1-MJD2'")
@click.option('-c', '--channels', type=str, default="brz", help='Channels to check')
@click.option('-d', '--drpver', type=str, default=drpver, help='Pipeline version of the per-exposure twilight flats')
@click.option('--no-raw', is_flag=True, default=False, help='Leave out the twilight exposures without a per-exposure flat, instead of showing their sky geometry from the raw headers')
@click.option('-t', '--trends', is_flag=True, default=False, help='Write a summary of the gradient over all the nights instead of the per-exposure dashboard: gradient strength and direction versus time, Sun, Moon, pointing and lab conditions')
@click.option('-k', '--kmirror', type=str, default=None, help="Infer the position angle from the K-mirror angle (TESCIKM) when POSCIPA is missing: a drpall file (FITS or .h5) to calibrate the relation on guider-solved frames, or a kmirror_pa.json saved by a previous run")
@click.option('-o', '--output-dir', type=str, default=None, help="Directory of the dashboard and table. Defaults to fiberflat_qa/twilights_{mjds} in the ancillary directory of the first MJD")
@click.option('--dry-run', is_flag=True, default=False, help='Show the per-exposure flats found and the output paths without reading them')
@cloup.constraint(mutually_exclusive, ['mjd', 'mjd_list', 'mjd_range'])
@cloup.constraint(RequireExactly(1), ['mjd', 'mjd_list', 'mjd_range'])
def qa_twilights_cli(mjd, mjd_list, mjd_range, channels, drpver, no_raw, trends, kmirror, output_dir, dry_run):
    """Compare the gradient and spectrograph factors removed from each twilight exposure with its sky geometry and write an HTML dashboard.

    Uses the per-exposure flats of the twilight fiber flat procedure; make them with
    'drp calibrations fiberflats --skip-combination'.
    """
    mjds = parse_mjds(mjd=mjd or mjd_list or mjd_range or None)
    mjds = [int(m) for m in (mjds if isinstance(mjds, (list, tuple)) else [mjds])]
    try:
        if trends:
            result = qa_twilight_trends(mjds, channels=channels, drpver=drpver, kmirror=kmirror, output_dir=output_dir, dry_run=dry_run)
        else:
            result = qa_twilight_sequence(mjds, channels=channels, drpver=drpver, include_raw=not no_raw,
                                          kmirror=kmirror, output_dir=output_dir, dry_run=dry_run)
    except (FileNotFoundError, ValueError) as e:
        raise click.UsageError(str(e))
    if result["report"]:
        click.echo(f"dashboard written to {result['report']}")


@cloup.command('qa-domes', short_help='Check the gradient removed from a dome flat sequence against the pointing geometry', show_constraints=True, context_settings=dict(show_default=True))
@click.option('-e', '--epoch', type=int, help="a calibration epoch MJD; uses its 'dome' MJDs from the epochs file")
@click.option('-m', '--mjd', type=int, help='an MJD of dome flat exposures')
@click.option('-l', '--mjd-list', type=IntListType(), help='a list of MJDs of dome flat exposures')
@click.option('-r', '--mjd-range', type=str, help="a range of MJDs of dome flat exposures, as 'MJD1-MJD2'")
@click.option('--epochs-file', type=str, default=None, help='Path to a calibrations epoch file. Defaults to the one in lvmcore')
@click.option('-c', '--channels', type=str, default="brz", help='Channels to check')
@click.option('-d', '--drpver', type=str, default=drpver, help='Pipeline version of the per-exposure dome flats')
@click.option('--no-raw', is_flag=True, default=False, help='Leave out the dome flat exposures without a per-exposure flat, instead of showing their geometry from the raw headers')
@click.option('-t', '--trends', is_flag=True, default=False, help='Write a summary of the gradient over all the nights instead of the per-exposure dashboard: gradient strength and direction versus time, pointing, Sun, Moon and lab conditions')
@click.option('-k', '--kmirror', type=str, default=None, help="Infer the position angle from the K-mirror angle (TESCIKM) when POSCIPA is missing: a drpall file (FITS or .h5) to calibrate the relation on guider-solved frames, or a kmirror_pa.json saved by a previous run")
@click.option('-o', '--output-dir', type=str, default=None, help="Directory of the dashboard and table. Defaults to fiberflat_qa/domes_{epoch} (or dome_trends_{mjds} with --trends) in the ancillary directory of the epoch, or of the first MJD")
@click.option('--dry-run', is_flag=True, default=False, help='Show the per-exposure flats found and the output paths without reading them')
@cloup.constraint(RequireExactly(1), ['epoch', 'mjd', 'mjd_list', 'mjd_range'])
def qa_domes_cli(epoch, mjd, mjd_list, mjd_range, epochs_file, channels, drpver, no_raw, trends, kmirror, output_dir, dry_run):
    """Compare the gradient and spectrograph factors removed from each dome flat exposure with its pointing geometry and write an HTML dashboard.

    The dome version of 'qa-twilights', with the same plots. Uses the per-exposure flats of the dome
    fiber flat procedure; make them with 'drp calibrations fiberflats --kind dome --skip-combination'
    or 'drp calibrations long-term --with-dome'.
    """
    if epoch is not None:
        epochs = load_epochs_file(epochs_kind="calibration", epochs_path=epochs_file, verbose=False)
        if epoch not in epochs:
            raise click.UsageError(f"no calibration epoch {epoch} in the epochs file")
        mjds = get_epoch(mjd=epoch, epochs=epochs, epochs_kind="calibration")["dome"]
    else:
        mjds = parse_mjds(mjd=mjd or mjd_list or mjd_range or None)
    mjds = [int(m) for m in (mjds if isinstance(mjds, (list, tuple)) else [mjds])]
    try:
        if trends:
            result = qa_dome_trends(mjds, channels=channels, drpver=drpver, kmirror=kmirror, output_dir=output_dir, dry_run=dry_run)
        else:
            result = qa_dome_sequence(mjds, channels=channels, drpver=drpver, include_raw=not no_raw, kmirror=kmirror,
                                      epoch_mjd=epoch, output_dir=output_dir, dry_run=dry_run)
    except (FileNotFoundError, ValueError) as e:
        raise click.UsageError(str(e))
    if result["report"]:
        click.echo(f"dashboard written to {result['report']}")


@cloup.command('qa-fiberflats', short_help='Compare the master fiber flats of all calibration epochs against a reference epoch', show_constraints=True, context_settings=dict(show_default=True))
@click.option('-r', '--mjd-ref', type=int, default=None, help='MJD of the reference calibration epoch. Defaults to the latest epoch with flats in all channels')
@click.option('-c', '--channels', type=str, default="brz", help='Channels to compare')
@click.option('-k', '--kind', type=click.Choice(["twilight", "dome"]), default="twilight", help='Kind of fiber flat')
@click.option('--epochs-file', type=str, default=None, help='Path to a calibration epochs file. Defaults to calibration-epochs.yaml in $LVMCORE_DIR/calibrations')
@click.option('--flats-dir', type=str, default=None, help='Master calibrations directory. Defaults to $LVM_MASTER_DIR')
@click.option('-d', '--drpver', type=str, default=None, help='Compare the master fiber flats of this pipeline version instead of the master calibrations directory')
@click.option('--redux-dir', type=str, default=None, help='Reductions root directory for --drpver. Defaults to $LVM_SPECTRO_REDUX')
@click.option('-o', '--output-dir', type=str, default=None, help='Directory of the dashboard and summary table. Defaults to qa/fiberflat/{kind}_vs_{mjd_ref} in the master calibrations directory, or the reference epoch ancillary directory of --drpver')
@click.option('--bin-width', type=float, default=50.0, help='Width in Angstroms of the wavelength bins the flats are compared in')
@click.option('--telescopes', type=StrListType(), default=",".join(QA_TELESCOPES), help='Telescopes whose fibers enter the ratio statistics')
@click.option('--max-deviation', type=float, default=0.01, help='Deviation of a ratio from 1 counted as off')
@click.option('--gradient-deg', type=click.IntRange(0, 2), default=1, help='Degree of the gradient across each IFU in the decomposition of the ratios')
@click.option('--dry-run', is_flag=True, default=False, help='Show the flats found and the output paths without reading flats')
@cloup.constraint(cloup.constraints.If('redux_dir', then=cloup.constraints.require_all), ['drpver'])
@cloup.constraint(mutually_exclusive, ['flats_dir', 'drpver'])
def qa_fiberflats_cli(mjd_ref, channels, kind, epochs_file, flats_dir, drpver, redux_dir, output_dir, bin_width, telescopes,
                      max_deviation, gradient_deg, dry_run):
    """Compare the master fiber flats of the calibration epochs against a reference epoch and write an HTML dashboard.

    The epochs, their triggers and comments come from the calibration epochs file.
    """
    epochs = load_calibration_epochs(epochs_file)
    try:
        result = qa_fiberflat_epochs(mjd_ref=mjd_ref, channels=channels, kind=kind, epochs=epochs, flats_dir=flats_dir,
                                     drpver=drpver, redux_dir=redux_dir, output_dir=output_dir, bin_width=bin_width,
                                     telescopes=tuple(telescopes), max_deviation=max_deviation, gradient_deg=gradient_deg,
                                     dry_run=dry_run)
    except (ValueError, FileNotFoundError) as e:
        raise click.UsageError(str(e))
    if result["report"]:
        click.echo(f"dashboard written to {result['report']}")


@cloup.command('qa-calib-frames', short_help='Write a table of the quality values of every calibration frame of an epoch build', context_settings=dict(show_default=True))
@click.option('-e', '--epoch', type=int, required=True, help='MJD of the calibration epoch')
@click.option('-d', '--drpver', type=str, default=drpver, help='Pipeline version of the build')
@click.option('--epochs-file', type=str, default=None, help='Path to a calibration epochs file. Defaults to the one in lvmcore')
@click.option('--redux-dir', type=str, default=None, help='Reductions root directory. Defaults to $LVM_SPECTRO_REDUX')
@click.option('-c', '--cameras', type=StrListType(), default=",".join(CAMERAS), help='Cameras to include')
@click.option('-o', '--output', type=str, default=None, help='Output FITS table. Defaults to calib/lvm-qa_frames-{epoch}.fits in the epoch directory of the build')
def qa_calib_frames_cli(epoch, drpver, epochs_file, redux_dir, cameras, output):
    """Collect the quality values that the build wrote into the headers of each calibration frame's files.

    One row per frame and camera: overscan, gain and read noise per amplifier, fiber shift and width,
    wavelength and LSF fit RMS, twilight factors and gradient, DRPQUAL and QAQUAL. The frames are those
    with a preprocessed file in the ancillary directories of the epoch's nights, so run it before the
    ancillary files are deleted.
    """
    from lvmdrp.functions.run_calseq import load_epochs_file
    epochs = load_epochs_file('calibration', epochs_path=epochs_file, verbose=False)
    if not epochs or epoch not in epochs:
        raise click.UsageError(f'no calibration epoch {epoch} in the epochs file')
    table = frame_qa_table(epoch, drpver, epochs=epochs, redux_dir=redux_dir, cameras=cameras)
    if len(table) == 0:
        raise click.UsageError(f'no calibration frames found for epoch {epoch} in {drpver}')
    output = output or frame_qa_path(epoch, drpver, redux_dir=redux_dir)
    write_qa_table(table, output)
    click.echo(f'{len(table)} frames ({", ".join(f"{k} {v}" for k, v in table.calib.value_counts().items())}) written to {output}')


@cloup.command('qa-calib-masters', short_help='Write a table of quality numbers measured on the masters of the calibration epochs', show_constraints=True, context_settings=dict(show_default=True))
@click.option('-e', '--epochs', type=IntListType(), default=None, help='MJDs of the calibration epochs. Defaults to all epochs of the epochs file')
@click.option('--epochs-file', type=str, default=None, help='Path to a calibration epochs file. Defaults to the one in lvmcore')
@click.option('--calib-dir', type=str, default=None, help='Calibration set directory, one directory per epoch. Defaults to $LVM_MASTER_DIR')
@click.option('-d', '--drpver', type=str, default=None, help='Measure the masters in the reductions of this pipeline version instead of a calibration set')
@click.option('--redux-dir', type=str, default=None, help='Reductions root directory for --drpver. Defaults to $LVM_SPECTRO_REDUX')
@click.option('-k', '--kinds', type=StrListType(), default=",".join(MASTER_KINDS), help='Kinds of master to measure')
@click.option('-c', '--cameras', type=StrListType(), default=",".join(CAMERAS), help='Cameras to include (their channels for the fiber flats)')
@click.option('-o', '--output', type=str, default=None, help='Output FITS table. Defaults to qa/calib/masters/lvm-qa_masters.fits in the calibration set, or in the reductions of --drpver')
@cloup.constraint(mutually_exclusive, ['calib_dir', 'drpver'])
def qa_calib_masters_cli(epochs, epochs_file, calib_dir, drpver, redux_dir, kinds, cameras, output):
    """Measure the masters of the calibration epochs: one row per epoch, kind and camera.

    Bias level and noise per quadrant, trace positions and widths, wavelength, dispersion and LSF at the
    reference column, twilight fiber flat statistics and factors, bad pixels and fibers. Works on any
    calibration set, so masters made by different versions can be compared epoch by epoch.
    """
    unknown = set(kinds).difference(MASTER_KINDS)
    if unknown:
        raise click.BadParameter(f'unknown kinds {sorted(unknown)}, expected any of {", ".join(MASTER_KINDS)}', param_hint='--kinds')
    if not epochs:
        from lvmdrp.functions.run_calseq import load_epochs_file
        epochs = sorted(load_epochs_file('calibration', epochs_path=epochs_file, verbose=False) or [])
    table = master_qa_table(epochs, calib_dir=calib_dir, drpver=drpver, redux_dir=redux_dir, kinds=kinds, cameras=cameras)
    if len(table) == 0:
        raise click.UsageError('no masters found')
    output = output or master_qa_path(calib_dir=calib_dir, drpver=drpver, redux_dir=redux_dir)
    write_qa_table(table, output)
    click.echo(f'{len(table)} masters of {table.epoch.nunique()} epochs written to {output}')


@cloup.command('qa-calib-problems', short_help='List what is wrong with the calibration epochs, the errors first', context_settings=dict(show_default=True))
@click.option('-e', '--epochs', type=IntListType(), default=None, help='MJDs of the calibration epochs. Defaults to all epochs of the epochs file')
@click.option('--epochs-file', type=str, default=None, help='Path to a calibration epochs file. Defaults to the one in lvmcore')
@click.option('--calib-dir', type=str, default=None, help='Calibration set directory, one directory per epoch. Defaults to $LVM_MASTER_DIR')
@click.option('-d', '--drpver', type=str, default=None, help='Check the build of this pipeline version instead of a calibration set')
@click.option('--redux-dir', type=str, default=None, help='Reductions root directory for --drpver. Defaults to $LVM_SPECTRO_REDUX')
@click.option('-o', '--output', type=str, default='lvm-calibrations-problems.txt', help='Text file for the list')
@click.option('--into-set', is_flag=True, default=False, help='Also write the list of each epoch into the set of --calib-dir, beside its masters, where the reductions read it')
@click.option('--accept-changes', is_flag=True, default=False, help='With --into-set, go ahead although the set differs from its MANIFEST.csv')
@cloup.constraint(mutually_exclusive, ['calib_dir', 'drpver'])
def qa_calib_problems_cli(epochs, epochs_file, calib_dir, drpver, redux_dir, output, into_set, accept_changes):
    """List what is wrong with the calibration epochs: one line per problem, the errors first.

    ERROR: do not use the calibration before someone has looked at it (a master is missing, or fewer than
    8 standard fibers have a measured twilight flat). WARNING: it can be used, but not everything was as it
    should be (standard fibers not lit, incomplete arc sets, few exposures, frames marked bad). With
    --drpver, the warnings of the build and its frame tables are read too; a calibration set holds only
    masters. Each long-term build writes the same list for its own epoch beside its log.

    A calibration set has the list of each epoch beside its masters (lvm-mproblems-all.fits), written by
    create-tag and build-calib-set; the reductions flag the channels with an ERROR (CALIBPROBLEM). For a
    set made before that, --into-set writes the lists; the shared sandbox/calib is refused.
    """
    if into_set and not calib_dir:
        raise click.UsageError('--into-set needs --calib-dir, the set to write into')
    from lvmdrp.qa.calib_problems import problems_text, set_problems
    if not epochs:
        from lvmdrp.functions.run_calseq import load_epochs_file
        epochs = sorted(load_epochs_file('calibration', epochs_path=epochs_file, verbose=False) or [])
    if not epochs:
        raise click.UsageError('no calibration epochs')
    problems = set_problems(epochs, calib_dir=calib_dir, drpver=drpver, redux_dir=redux_dir)
    label = drpver or (os.path.basename(os.path.normpath(calib_dir)) if calib_dir else None)
    text = problems_text(problems, epochs, label=label)
    with open(output, 'w') as f:
        f.write(text)
    click.echo(text)
    click.echo(f'written to {output}')
    if into_set:
        from lvmdrp.utils.calibset import CalibrationSetChanged, write_problem_lists
        try:
            written = write_problem_lists(calib_dir, epochs, accept_changes=accept_changes)
        except (CalibrationSetChanged, ValueError, FileNotFoundError) as err:
            raise click.ClickException(str(err)) from err
        click.echo(f'lists of {len(written)} epochs written into {calib_dir}')


@cloup.command('qa-calib-check', short_help='Check the masters and frames of a calibration epoch and write a summary of the outliers', context_settings=dict(show_default=True))
@click.option('-e', '--epoch', type=int, default=None, help='MJD of the calibration epoch. Without it, the masters of all the epochs of the master table are checked')
@click.option('-d', '--drpver', type=str, default=None, help='Pipeline version of the build to check: with -e, its masters of the epoch are measured and its frame table read; without, its master table is checked')
@click.option('--masters-table', type=str, default=None, help='Master table of the other epochs (qa-calib-masters). Defaults to the one of --drpver if it exists, else to the one of the calibration set')
@click.option('--calib-dir', type=str, default=None, help='Calibration set whose master table is the default. Defaults to $LVM_MASTER_DIR')
@click.option('--frames-table', type=str, default=None, help='Frame table of the epoch (qa-calib-frames). Defaults to the one of the --drpver build')
@click.option('--rebuild/--no-rebuild', default=True, help='With -e and --drpver, make the frame table again from the ancillary files if they are there (a saved table is kept if the rebuilt one would lack any of its frames)')
@click.option('--epochs-file', type=str, default=None, help='Calibration epochs file, for the nights of the epoch when the frame table is rebuilt. Defaults to the one in lvmcore')
@click.option('--redux-dir', type=str, default=None, help='Reductions root directory for --drpver. Defaults to $LVM_SPECTRO_REDUX')
@click.option('--nsigma', type=float, default=5.0, help='Threshold, in units of the scatter between epochs (masters) or frames')
@click.option('--label', type=str, default=None, help='Name of the set for the titles of the summary and figures. Defaults to --drpver, or the calibration set')
@click.option('--plots/--no-plots', default=True, help='Without -e, also write the figures of the master table beside the summary')
@click.option('-o', '--output', type=str, default=None, help='Summary file. Defaults, with -e, to lvm-calibrations-11111-{epoch}-qa.txt beside the log of the --drpver build, else in the current directory; without -e, to lvm-qa_masters-summary.txt beside the master table')
def qa_calib_check_cli(epoch, drpver, masters_table, calib_dir, frames_table, rebuild, epochs_file, redux_dir, nsigma, label, plots, output):
    """Check a calibration epoch, or all of them, and write a short summary of the outliers.

    Without -e, the masters of every epoch of the master table are checked (e.g. a whole calibration set,
    after the calibrations are made) and one summary is written: the outliers per epoch, then their list.
    With it come three kinds of figure (unless --no-plots): the main quantities against epoch
    (lvm-qa_masters-values.png), every quantity of each kind of master (lvm-qa_masters-values-{kind}.png)
    and a map of where the checks fired (lvm-qa_masters-map.png).

    Masters: each is compared with the masters of the neighbouring epochs, earlier and later, from a
    master table; a master is an outlier if it differs from both sides in the same direction (a lasting
    change of the instrument differs from one side only). With --drpver, the epoch's masters are measured
    in that build and replace those of the table, which should then preferably hold masters of the same
    version. Frames: each is compared with the other frames of the same kind and camera of the epoch;
    frames with DRPQUAL not 0 or QAQUAL not GOOD are listed too. With --drpver, the frame table is
    made again from the ancillary files when they are there (so changes to the table are tested), and
    the saved one is used when they are gone; a saved table is never replaced by one with fewer frames.
    """
    if masters_table is None:
        candidates = ([master_qa_path(drpver=drpver, redux_dir=redux_dir)] if drpver else []) + [master_qa_path(calib_dir=calib_dir)]
        masters_table = next((p for p in candidates if os.path.isfile(p)), None)
        if masters_table is None:
            raise click.UsageError(f'no master table found ({", ".join(candidates)}); make one with qa-calib-masters or give --masters-table')
    import pandas as pd
    table = read_qa_table(masters_table)
    if epoch is None:
        outliers = check_masters(table, nsigma=nsigma)
        label = label or drpver or (os.path.basename(os.path.normpath(calib_dir)) if calib_dir else None)
        summary = set_summary(table, outliers, label=label or masters_table)
        output = output or os.path.join(os.path.dirname(os.path.abspath(masters_table)), 'lvm-qa_masters-summary.txt')
        with open(output, 'w') as f:
            f.write(summary)
        click.echo('\n'.join(summary.splitlines()[:6]))
        click.echo(f'written to {output} (masters of {masters_table})')
        if plots:
            for path in plot_master_checks(table, os.path.dirname(os.path.abspath(output)), label=label, nsigma=nsigma):
                click.echo(f'figure written to {path}')
        return
    if drpver:
        own = master_qa_table([epoch], drpver=drpver, redux_dir=redux_dir)
        table = pd.concat([table[table.epoch != epoch], own], ignore_index=True)
        n_masters = len(own)
    else:
        n_masters = int((table.epoch == epoch).sum())
    master_outliers = check_masters(table, epochs=[epoch], nsigma=nsigma) if n_masters else None

    frame_outliers, n_frames, notes, frames = None, None, [], None
    if frames_table is None and drpver:
        epochs = None
        if epochs_file:
            from lvmdrp.functions.run_calseq import load_epochs_file
            epochs = load_epochs_file('calibration', epochs_path=epochs_file, verbose=False) or {}
        frames, note = refresh_frame_table(epoch, drpver, epochs=epochs, redux_dir=redux_dir, rebuild=rebuild)
        notes.append(note)
    elif frames_table and os.path.isfile(frames_table):
        frames = read_qa_table(frames_table)
        notes.append(f'frame table: {frames_table}')
    if frames is not None and len(frames):
        frame_outliers, n_frames = check_frames(frames, nsigma=nsigma), len(frames)

    summary = epoch_summary(epoch, master_outliers=master_outliers, frame_outliers=frame_outliers,
                            n_masters=n_masters, n_frames=n_frames,
                            reference_epochs=sorted(table.epoch.unique()), label=label or drpver, notes=notes)
    output = output or (epoch_summary_path(epoch, drpver, redux_dir=redux_dir) if drpver
                        else f'lvm-calibrations-11111-{epoch}-qa.txt')
    with open(output, 'w') as f:
        f.write(summary)
    click.echo(summary)
    click.echo(f'written to {output} (masters compared using {masters_table})')


@cli.command('fix-pixel-shifts', short_help='Fix the electronic pixel shifts in the raw data', context_settings=dict(show_default=True))
@click.option('-m', '--mjd', type=int, help='the MJD to reduce')
@click.option('-e', '--expnums', type=IntListType(), help='a list of exposure numbers to reduce')
@click.option('-r', '--ref-expnums', type=IntListType(), help='a list of reference exposure numbers')
@click.option('--img-types', type=StrListType(), help='a list of image types to analyse')
@click.option('-s', '--specs', type=str, default='123', help='spectrographs to analyze')
@click.option('-c', '--custom-shift', type=(str, int, int), multiple=True, help='3-tuple of spectrograph, exposure and pixel row to shift from')
@click.option('-f', '--flat-spikes', type=int, default=21, help='the window within which to filter spikes')
@click.option('-t', '--threshold-spikes', type=float, default=0.6, help='the threshold for the spikes filtering')
@click.option('-i', '--interactive', is_flag=True, default=False, help='flag to run in interactive mode when QC and DRP discrepancies are found')
def detect_shifts(mjd, expnums, ref_expnums, img_types, specs, custom_shift, flat_spikes, threshold_spikes, interactive):
    """ Fix the electronic pixel shifts in the raw data """
    custom_shifts = {}
    for key, vals in groupby(custom_shift, key=lambda t: t[:2]):
        custom_shifts[key] = list(v[-1] for v in vals)

    fix_raw_pixel_shifts(mjd=mjd, expnums=expnums, ref_expnums=ref_expnums, imagetyps=img_types, specs=specs,
                         shift_rows=custom_shifts, flat_spikes=flat_spikes,
                         threshold_spikes=threshold_spikes,
                         interactive=interactive)


@click.command('calibfib-hdrfix', short_help='HdrFix for CALIBFIB header keyword in dome/twilight flats and arcs calibration')
@click.option('-m', '--mjd', type=int, help='an MJD to analyze')
@click.option('-l', '--mjd-list', type=IntListType(), help='a list of specific MJDs to analyze')
@click.option('-r', '--mjd-range', type=str, help='a range of MJDs to analyze')
@click.option('-c', '--calibration', type=click.Choice(calibration_types), default=None, help='a calibration type')
@cloup.constraint(mutually_exclusive, ['mjd', 'mjd_list', 'mjd_range'])
@cloup.constraint(RequireExactly(1), ['mjd', 'mjd_list', 'mjd_range'])
def calibfib_hdrfix(mjd, mjd_list, mjd_range, calibration):

    REF_COLUMNS = {"wave": 1000}
    NCOLUMNS = {"wave": 1000}

    mjds = parse_mjds(mjd=mjd or mjd_list or mjd_range or None)
    if not isinstance(mjds, (list, tuple)):
        mjds = [mjds]

    calibrations = calibration_types if calibration is None else [calibration]

    for mjd in mjds:
       for calibration in calibrations:
            create_calibfib_hdrfix(
                mjd=mjd,
                calibration=calibration,
                ref_column=REF_COLUMNS.get(calibration, LVM_REFERENCE_COLUMN),
                ncolumns=NCOLUMNS.get(calibration, 1000))


@click.command('imagetyp-hdrfix', short_help='HdrFix for IMAGETYP header keyword in dome/twilight flats and arcs calibration')
@click.option('-m', '--mjd', type=int, help='an MJD to analyze')
@click.option('-l', '--mjd-list', type=IntListType(), help='a list of specific MJDs to analyze')
@click.option('-r', '--mjd-range', type=str, help='a range of MJDs to analyze')
@click.option('-c', '--calibration', type=click.Choice(CALIBRATION_TYPES), default=None, help='a calibration type')
@cloup.constraint(mutually_exclusive, ['mjd', 'mjd_list', 'mjd_range'])
@cloup.constraint(RequireExactly(1), ['mjd', 'mjd_list', 'mjd_range'])
def imagetyp_hdrfix(mjd, mjd_list, mjd_range, calibration):
    mjds = parse_mjds(mjd=mjd or mjd_list or mjd_range or None)
    if not isinstance(mjds, (list, tuple)):
        mjds = [mjds]

    calibrations = CALIBRATION_TYPES if calibration is None else [calibration]

    for mjd in mjds:
       for calibration in calibrations:
            create_imagetyp_hdrfix(mjd=mjd, calibration=calibration)


@click.command('qaqual-bad-hdrfix', short_help='HdrFix for QAQUAL header keyword in dome/twilight flats and arcs calibration')
@click.option('-m', '--mjd', type=int, help='an MJD to analyze')
@click.option('-l', '--mjd-list', type=IntListType(), help='a list of specific MJDs to analyze')
@click.option('-r', '--mjd-range', type=str, help='a range of MJDs to analyze')
@click.option('-e', '--expnum', type=int, help='a exposure number to analyze')
@click.option('-el', '--expnum-list', type=IntListType(), help='a list of specific exposure numbers to analyze')
@click.option('-er', '--expnum-range', type=IntRangeType(), help='a range of exposure numbers to analyze')
@cloup.constraint(mutually_exclusive, ['mjd', 'mjd_list', 'mjd_range'])
@cloup.constraint(mutually_exclusive, ['expnum', 'expnum_list', 'expnum_range'])
@cloup.constraint(RequireExactly(1), ['mjd', 'mjd_list', 'mjd_range'])
@cloup.constraint(RequireExactly(1), ['expnum', 'expnum_list', 'expnum_range'])
def qaqual_bad_hdrfix(mjd, mjd_list, mjd_range, expnum, expnum_list, expnum_range):
    mjds = parse_mjds(mjd=mjd or mjd_list or mjd_range or None)
    if not isinstance(mjds, (list, tuple)):
        mjds = [mjds]

    expnums = expnum or expnum_list or expnum_range or None
    if not isinstance(expnums, (list, tuple)):
        expnums = [expnums]

    for mjd in mjds:
        create_qaqual_bad_hdrfix(mjd=mjd, expnums=expnums)


@cli.command('cluster', short_help='Batch run a calibration routine, through Slurm or locally (--local)', context_settings=dict(show_default=True))
@click.option('-l', '--mjd-list', type=int, default=None, multiple=True, help='a list of specific MJDs to reduce')
@click.option('-r', '--mjd-range', type=str, default=None, help='a range of MJDs to reduce')
@click.option('--from-epochs', is_flag=True, default=False, help="Use fiducial or given epochs file to produce long-term calibrations")
@click.option('--epochs-file', type=str, default=None, help="Path to a calibrations epoch file")
@click.option('--routine', type=click.Choice(CALIBRATION_SCRIPTS), default="long-term", help="run detrend, long-term, nightly, ffactors-experiment, fiberflats or fiberflat-corrections calibrations only")
@click.option('-n', '--nodes', type=int, default=2, help='Slurm: with --ppn, at most nodes x ppn jobs run at once')
@click.option('-p', '--ppn', type=int, default=64, help='Slurm: see --nodes')
@click.option('-w', '--walltime', type=str, default="24:00:00", help='Slurm: the time each job is allowed to run')
@click.option('--mem', type=str, default='16G', help='Slurm: the memory of each job')
@click.option('-a', '--alloc', type=click.Choice(['sdss-np', 'sdss-kp']), default='sdss-np', help='Slurm: the account, partition and qos')
@click.option('-s', '--submit', is_flag=True, type=bool, default=True, help='flag to submit the job or not')
@click.option('-v', '--verbose', is_flag=True, type=bool, default=False, help='flag to display full epochs file at the start of the run')
@click.option('--drp-options', type=str, default="", help="pass options to drp run command")
@click.option("--dry-run", is_flag=True, default=False, help="Logs useful information abaut the current setup without actually reducing, by default False")
@click.option('--local', is_flag=True, default=False, help='run the jobs on this machine, --np at a time, instead of submitting them to Slurm')
@click.option('--np', 'nproc', type=int, default=30, help='with --local: the number of jobs running at once')
@click.option('--log-dir', type=str, default='logs', help='directory for one log per job and summary.txt (one line per job); with Slurm also the job scripts')
@click.option('--stagger', type=float, default=20.0, help='with --local: seconds between the starts of the first --np jobs')
@click.option('--skip-metadata', is_flag=True, default=False, help="long-term: don't regenerate the metadata of the epochs' nights before the jobs start")
def cluster_calibs(mjd_list, mjd_range, from_epochs, epochs_file, routine, nodes, ppn, walltime, mem, alloc, submit, verbose, drp_options,
                   dry_run, local, nproc, log_dir, stagger, skip_metadata):
    """ Run a calibration routine for several MJDs (or all calibration epochs): through Slurm, or locally with --local

    One job per MJD (drp calibrations <routine> -m <mjd>), each with its log in --log-dir. Through
    Slurm the jobs are submitted with sbatch as a job array; locally, --np jobs run at once and the
    command exits with 1 if any job failed.
    """

    mjds = parse_mjds(mjd=mjd_list or mjd_range or None)
    epochs = {}
    # if no MJD, get fiducial calibration epochs
    if from_epochs or mjds is None:
        epochs = load_epochs_file(
            epochs_kind="ffactor" if routine == "fiberflat-corrections" else "calibration",
            epochs_path=epochs_file,
            filter_by_mjds=mjds,
            verbose=verbose)
        mjds = sorted(list(epochs.keys()))

    # the nights whose metadata are regenerated first: those the jobs read (the epochs file
    # only with --from-epochs, as the jobs)
    code = run_cluster_cals(mjds, from_epochs=from_epochs, nodes=nodes, ppn=ppn, walltime=walltime, alloc=alloc,
                            submit=submit, routine=routine, drp_options=drp_options, dry_run=dry_run,
                            local=local, np=nproc, log_dir=log_dir, stagger=stagger, mem=mem,
                            epochs=epochs if from_epochs else {}, metadata=not skip_metadata,
                            epochs_file=epochs_file)
    sys.exit(code)


@click.group('calibrations', short_help="Calibrations pipeline. Handles the creation, tagging and bookkeeping of calibration frames")
def calibrations():
    pass


calibrations.add_command(validate_epochs)
calibrations.add_command(calibfib_hdrfix)
calibrations.add_command(imagetyp_hdrfix)
calibrations.add_command(qaqual_bad_hdrfix)
calibrations.add_command(detect_shifts)
calibrations.add_command(detrend)
calibrations.add_command(longterm)
calibrations.add_command(selection_summary)
calibrations.add_command(nightly)
calibrations.add_command(fiberflats)
calibrations.add_command(pixelflats)
calibrations.add_command(super_pixelflats)
calibrations.add_command(qa_pixelflats_cli)
@cli.command('qa-science', short_help='Run the QA of the reduction of a science exposure and write an HTML dashboard', context_settings=dict(show_default=True))
@click.option('-e', '--expnum', type=int, required=True, help='Exposure number of the science exposure')
@click.option('-d', '--drpver', type=str, default=drpver, help='Pipeline version of the reductions')
@click.option('--cameras', type=StrListType(), default=",".join(CAMERAS), help="Cameras of the detrended frames, stray light and fiber shifts parts")
@click.option('--parts', type=StrListType(), default=",".join(SCIENCE_QA_PARTS), help=f"Parts of the dashboard, any of {','.join(SCIENCE_QA_PARTS)}")
@click.option('--sky-lines', type=str, default=None, help="Comma-separated sky lines (Angstroms) of the sky subtraction residual maps. Defaults to the isolated sky lines of the flat-field QA")
@click.option('-o', '--output-dir', type=str, default=None, help="Directory of the dashboard. Defaults to qa/science_qa/{expnum} in the night directory of the tile")
@click.option('--remeasure', is_flag=True, default=False, help="Produce the ancillary products (detrended, stray light subtracted and rectified frames) again in the output directory, with the routines and parameters of the reduction, instead of reusing them")
@click.option('--fetch-xp', is_flag=True, default=False, help="Download the Gaia XP spectra of standard stars missing from the Gaia cache")
@click.option('--use-nightly-cals', is_flag=True, default=False, help='The reduction used nightly calibrations. This option implies --use-untagged-cals')
@click.option('--use-untagged-cals', is_flag=True, default=False, help='The reduction used calibrations from the untagged (not sandbox) directory')
@click.option("--dry-run", is_flag=True, default=False, help="Show the products found and the output paths without measuring anything")
def qa_science_cli(expnum, drpver, cameras, parts, sky_lines, output_dir, remeasure, fetch_xp, use_nightly_cals, use_untagged_cals, dry_run):
    """Check the reduction of a science exposure step by step and write an HTML dashboard.

    Measurements stored in the reduced products are reused. Missing ancillary products are logged and their parts
    skipped, unless --remeasure is given.
    """
    unknown = set(parts).difference(SCIENCE_QA_PARTS)
    if unknown:
        raise click.BadParameter(f"unknown parts {sorted(unknown)}, expected any of {', '.join(SCIENCE_QA_PARTS)}", param_hint="--parts")
    try:
        lines = [float(line) for line in sky_lines.split(",")] if sky_lines else None
    except ValueError:
        raise click.BadParameter(f"expected comma-separated wavelengths, got {sky_lines!r}", param_hint="--sky-lines")
    try:
        result = qa_science_exposure(expnum, cameras=cameras, parts=parts, sky_lines=lines, output_dir=output_dir, remeasure=remeasure,
                                     fetch_xp=fetch_xp, use_nightly_cals=use_nightly_cals, use_untagged_cals=use_untagged_cals,
                                     drpver=drpver, dry_run=dry_run)
    except ValueError as e:
        raise click.UsageError(str(e))
    if result["report"]:
        click.echo(f"dashboard written to {result['report']}")


calibrations.add_command(qa_raw_pixelflats_cli)
calibrations.add_command(qa_fiberflats_cli)
calibrations.add_command(qa_calib_frames_cli)
calibrations.add_command(qa_calib_masters_cli)
calibrations.add_command(qa_calib_check_cli)
calibrations.add_command(qa_calib_problems_cli)
calibrations.add_command(qa_twilights_cli)
calibrations.add_command(qa_domes_cli)
calibrations.add_command(qa_wavelengths_cli)
calibrations.add_command(qa_arc_sky_cli)
calibrations.add_command(fiberflat_corrections)
calibrations.add_command(ffactors_experiment)
calibrations.add_command(fit_fiberflat_gradient)
calibrations.add_command(build_calib_set)
calibrations.add_command(check_calib_set)
calibrations.add_command(copy_calib_set)
calibrations.add_command(cluster_calibs)
calibrations.add_command(build_status)
calibrations.add_command(create_pixelflats_tag)
calibrations.add_command(create_longterm_tag)
cli.add_command(calibrations)
cli.add_command(qa_flatfield_cli)

# -----------------------------------------------------------------------------------------------------------------------------------------

@cli.command('provenance', short_help='Show with which code and master calibrations a file, or a calibration set, was made', context_settings=dict(show_default=True))
@click.argument('path', type=click.Path(exists=True))
@click.option('-o', '--output', type=str, default=None, help='CSV file for the list: the masters of a file, or all files of a calibration set')
def provenance_cli(path, output):
    """Show with which code and master calibrations a file, or a calibration set, was made

    PATH is a FITS file written by the DRP or a calibration set. For a file: the lvmdrp and lvmcore
    commits, the command, the software versions, and the masters used, each with the commits it was
    made with. For a set: the commits with which each kind of master was made.
    """
    from astropy.io import fits
    from lvmdrp.core import provenance
    if os.path.isdir(path):
        table = provenance.set_files(path)
        shown = provenance.summarize_set(table)
        if not len(table):
            raise click.ClickException(f'no calibration files in {path}')
    else:
        header = fits.getheader(path)
        table = shown = provenance.read_inputs(header)
        lvmdrp, lvmcore = provenance.header_versions(header)
        click.echo(f'lvmdrp {lvmdrp}, lvmcore {lvmcore}')
        for key in ('DRPVER', 'DRPDATE', 'DRPCMD', 'CALIBDIR', 'USERCFG', 'SOFTWARE'):
            click.echo(f'{key:8s} {header.get(key, "not recorded")}')
        for line in header.get('HISTORY', []):
            if line.startswith('earlier steps with'):
                click.echo(line)
    click.echo('\n'.join(shown.pformat(max_lines=-1, max_width=-1)) if len(shown) else 'no masters recorded')
    if output:
        table.write(output, format='ascii.csv', overwrite=True)
        log.info(f'{len(table)} files listed in {output}')


@cli.command('erase', short_help='Remove the DRP reductions')
@click.option('-d', '--drpver', type=str, help='the DRP version', required=True)
def erase(drpver: str):
    """ Clean out the DRP reductions for a given version """
    path = pathlib.Path(os.getenv('LVM_SPECTRO_REDUX')) / drpver
    if not path.exists():
        click.echo(f'Path {path} does not exist.')
        return
    shutil.rmtree(path)


@cli.command(short_help='Download the master calibrations')
@click.option('-k', '--kind', type=str, default='*', help='the kind of files to download, e.g "pixmask".', show_default=True)
@click.option('-m', '--mjd', type=str, default='*', help='the MJD folder to download', show_default=True)
@click.option('-c', '--camera', type=str, default='*', help='the camera to download, e.g. "b*" or "b1".', show_default=True)
@click.option('--calib-dir', type=str, default=None,
              help='the calibration directory to download into, from the same path at Utah; '
                   'default: calib_dir in lvmdrp.yaml, else $LVM_MASTER_DIR')
@click.option('--check', is_flag=True, default=False,
              help='download nothing: list the epoch folders here that are no longer at Utah, and those at Utah not yet here')
@click.option('--prune', is_flag=True, default=False,
              help='after downloading, remove the epoch folders here that are no longer at Utah (asks first)')
@click.option('--yes', is_flag=True, default=False, help='with --prune, do not ask before removing')
@click.option('--skip-sky-model', is_flag=True, default=False,
              help='do not download the sky-model version the reductions use (sky_model_version in lvmdrp.yaml)')
def get_calibs(kind, mjd, camera, calib_dir, check, prune, yes, skip_sky_model):
    """ Download the master calibration frames

    Downloads the master calibrations from the Utah SAS into the calibration directory in use:
    --calib-dir, else calib_dir in lvmdrp.yaml, else $LVM_MASTER_DIR (the order every drp command
    uses). The directory must be inside $SAS_BASE_DIR; the files come from the same path below the
    SAS root at Utah, e.g. sandbox/calib_2.0.0dev. Files are only downloaded when they do not exist
    here yet or when the remote ones are newer.

    The files are <calib dir>/[mjd]/lvm-m[kind]-[camera].fits. "mjd" is the epoch folder, "kind" the
    kind of master without the leading "m" (e.g. bias, fiberflat), "camera" a camera (b1) or a
    pattern (b*). The pixel masks and flats (pixelmasks/) and the stellar models (stellar_models/)
    are always included, and so is the sky-model version the reductions use (sky_model_version in
    lvmdrp.yaml, sky_models/<version>/): its checksum list SHA256SUMS first, then the files it lists,
    which are then checked against it. --skip-sky-model leaves the sky model out. The geocoronal table the
    reductions use (geocoronal_table in lvmdrp.yaml, geocoronal/<name>) is included too, and so is the
    flux-calibration reference (fluxcal_reference, fluxcal/<name>), without which drp run stops.

    An epoch folder removed at Utah stays here, and reductions of later exposures can still choose
    it. --check lists such folders; --prune removes them after the download, once you confirm.
    Both compare all epochs, so they cannot be combined with -k, -m or -c.
    """
    from lvmdrp.utils import calibdownload as cd

    if (check or prune) and (kind, mjd, camera) != ('*', '*', '*'):
        raise click.UsageError('--check and --prune compare all epochs: do not combine them with -k, -m or -c')
    try:
        target, how = cd.choose_download_dir(calib_dir)
    except ValueError as err:
        raise click.ClickException(str(err)) from err

    a = Access()
    a.remote()
    cd.add_calib_files(a, target, kind=kind, mjd=mjd, camera=camera)
    a.set_stream()
    version = None if skip_sky_model else cd.sky_model_version()
    click.echo(f'calibration directory: {target}   ({how})')
    click.echo(f'downloading from:      {cd.remote_dir(a.stream.source, target)}   (the same path at Utah)')
    if version:
        click.echo(f'sky model:             {version}   (sky_model_version in '
                   f'{cd.configuration_source("sky_model_version", section=cd.SKY_CONFIG_SECTION)})')
    elif not skip_sky_model:
        click.echo('sky model:             none (sky_model_version is empty)')

    only_here = []
    if check or prune:
        remote = cd.remote_epochs(task['location'] for task in a.stream.task)
        only_here, only_remote = cd.compare_epochs(target, remote)
        click.echo(f'{target}: {len(cd.local_epochs(target))} epoch folders here, {len(remote)} at Utah')
        click.echo(f'{len(only_here)} here but no longer at Utah' + (': ' + ' '.join(only_here) if only_here else ''))
        click.echo(f'{len(only_remote)} at Utah not yet here' + (': ' + ' '.join(only_remote) if only_remote else ''))
        if check:
            return

    listed = [task['destination'] for task in a.stream.task]
    before = cd.file_states(listed)
    a.commit()
    done = cd.compare_states(before, cd.file_states(listed))
    nepochs = len(cd.remote_epochs(task['location'] for task in a.stream.task))
    click.echo(f'{len(listed)} files at Utah for this selection ({nepochs} epoch folders): '
               f'{len(done["new"])} downloaded, {len(done["updated"])} updated, '
               f'{len(done["unchanged"])} already up to date')
    if done['missing']:
        log.warning(f'{len(done["missing"])} files listed at Utah are not here after the download '
                    f'(e.g. {", ".join(os.path.relpath(p, target) for p in done["missing"][:3])}); '
                    'run get-calibs again, or check them at Utah (a link there whose target cannot be read)')

    if version:
        _get_sky_model(cd, target, version)

    geo_table = geocoronal_table_name()
    if geo_table:
        a = Access()
        a.remote()
        path = cd.add_geocoronal_table(a, target, geo_table)
        a.set_stream()
        a.commit()
        if os.path.isfile(path):
            log.info(f'geocoronal table: {path}')
        else:
            log.warning(f'geocoronal table {geo_table}: not found at Utah; no geocoronal estimate in the headers')

    ref_table = cd.fluxcal_reference_name()
    ref_path = None
    if ref_table:
        a = Access()
        a.remote()
        ref_path = cd.add_fluxcal_reference(a, target, ref_table)
        try:
            a.set_stream()
            a.commit()
        except AccessError as err:
            # raised also when the file is not at Utah
            log.error(f'flux-calibration reference {ref_table}: {err}')
        if os.path.isfile(ref_path):
            log.info(f'flux-calibration reference: {ref_path}')

    if prune and only_here:
        if yes or click.confirm(f'remove {len(only_here)} epoch folders from {target}?', default=False):
            for path in cd.remove_epochs(target, only_here):
                log.info(f'removed {path}')
        else:
            click.echo('nothing removed')

    if ref_path and not os.path.isfile(ref_path):
        raise click.ClickException(f'flux-calibration reference {ref_table}: not downloaded from Utah; the other files '
                                   'were, but drp run stops without it (fluxcal_reference in lvmdrp.yaml)')


def _get_sky_model(cd, target, version):
    """ Downloads a sky-model version into the calibration directory `target` and checks it (get-calibs)

    The sky-model folders at Utah are read-only, and rsync -a copies that: with several rsync streams
    at once, a folder one stream has finished and made read-only refuses the files of the others. So
    the sky model is downloaded by a single stream, into folders made writable first.
    """
    top = cd.sky_model_dir(target, version)
    cd.make_dirs_writable(top)
    a = Access(stream_count=1)
    a.remote()
    cd.add_sky_model_files(a, target, version)
    a.set_stream()
    a.commit()
    try:
        sums = cd.read_sky_checksums(top)
    except FileNotFoundError:
        log.warning(f'sky model {version}: no {cd.SKY_CHECKSUMS} at Utah or here ({top}); not downloaded')
        return
    cd.make_dirs_writable(top)
    a = Access(stream_count=1)
    a.remote()
    cd.add_sky_model_files(a, target, version, sums)
    a.set_stream()
    a.commit()
    bad = cd.check_sky_model(top, sums)
    if bad:
        raise click.ClickException(f'sky model {version}: {len(bad)} files missing or different from '
                                   f'{cd.SKY_CHECKSUMS} in {top}: {", ".join(bad[:5])}')
    log.info(f'sky model {version}: {len(sums)} files, all as {cd.SKY_CHECKSUMS} lists ({top})')


@cli.command('cluster', short_help='Batch run the DRP, through Slurm or locally (--local)', context_settings=dict(show_default=True))
@click.option('-l', '--mjd-list', type=int, default=None, multiple=True, help='a list of specific MJDs to reduce')
@click.option('-r', '--mjd-range', type=str, default=None, help='a range of MJDs to reduce')
@click.option('-e', '--expnum', type=int, help='an exposure number to reduce')
@click.option('-el', '--exp-list', type=int, multiple=True, help='a list of specific exposures to reduce')
@click.option('-er', '--exp-range', type=str, help='a range of exposure numbers to reduce')
@click.option('-F', '--exp-file', type=str, help='a file containing a list of exposure numbers')
@click.option('-n', '--nodes', type=int, default=2, help='Slurm: with --ppn, at most nodes x ppn jobs run at once')
@click.option('-p', '--ppn', type=int, default=64, help='Slurm: see --nodes')
@click.option('-w', '--walltime', type=str, default="24:00:00", help='Slurm: the time each job is allowed to run')
@click.option('--mem', type=str, default='16G', help='Slurm: the memory of each job')
@click.option('-a', '--alloc', type=click.Choice(['sdss-np', 'sdss-kp']), default='sdss-np', help='Slurm: the account, partition and qos')
@click.option('-s', '--submit', is_flag=True, type=bool, default=True, help='flag to submit the job or not')
@click.option('--drp-options', type=str, default="", help="pass options to drp run command")
@click.option("--dry-run", is_flag=True, default=False, help="Logs useful information abaut the current setup without actually reducing, by default False")
@click.option('--local', is_flag=True, default=False, help='run the jobs on this machine, --np at a time, instead of submitting them to Slurm')
@click.option('--np', 'nproc', type=int, default=30, help='with --local: the number of jobs running at once')
@click.option('--log-dir', type=str, default='logs', help='directory for one log per job and summary.txt (one line per job); with Slurm also the job scripts')
@click.option('--stagger', type=float, default=20.0, help='with --local: seconds between the starts of the first --np jobs')
@click.option('--skip-metadata', is_flag=True, default=False, help="don't regenerate the metadata of the exposures' nights before the jobs start")
@click.option('--skip-summary', is_flag=True, default=False, help="don't make the drpall after the jobs end")
def cluster(mjd_list, mjd_range, expnum, exp_list, exp_range, exp_file, nodes, ppn, walltime, mem, alloc, submit, drp_options,
            dry_run, local, nproc, log_dir, stagger, skip_metadata, skip_summary):
    """ Batch run the DRP by exposure or by MJD: through Slurm, or locally with --local

    One drp run per exposure (or per night), always with --skip-drpall, each with its log in
    --log-dir and one line in summary.txt there. With exposures, the metadata of their nights is
    regenerated first, one night at a time. Locally, --np jobs run at once, then the drpall is made
    once; the command exits as drp run does (0 all done, 3 some skipped, 1 any failed). Through
    Slurm, the jobs are submitted with sbatch as a job array, and a final job writes summary.txt
    and makes the drpall once they have all ended; the command exits with 0 once submitted.
    """

    # filter the mjds
    expnums = expnum or exp_list or exp_range or exp_file or None
    mjds = mjd_list or mjd_range or None
    if mjds:
        mjds = parse_mjds(mjds)

    # submit the cluster job
    code = run_cluster(mjds=mjds, expnums=expnums, nodes=nodes, ppn=ppn, walltime=walltime, alloc=alloc, submit=submit,
                       drp_options=drp_options, dry_run=dry_run, local=local, np=nproc, log_dir=log_dir,
                       stagger=stagger, metadata=not skip_metadata, summary=not skip_summary, mem=mem)
    sys.exit(code)


@cli.command('summary', short_help='Creates the drpall summary file for the given version of the pipeline')
@click.option('--drp-version', type=str, default=None, help='DRP version for which a drpall summary file will be created')
@click.option('-o', '--overwrite', is_flag=True, default=False, help='Overwrites any existing drpall file before creating a new one')
@click.option('--output-dir', type=str, default=None, help='Write the drpall summary file to this directory instead of the '
                                                             'standard SAS redux location, e.g. when you lack write access there')
@click.option('--cframe', is_flag=True, default=False, help='Summarize the lvmCFrames (e.g. reduced without sky subtraction) '
                                                           'into drpall-cframe-<version> instead of the lvmSFrames')
def summary(drp_version, overwrite, output_dir, cframe):
    """ Creates the DRP summary file for a given version of the DRP """

    create_drpall(drp_version=drp_version, overwrite=overwrite, output_dir=output_dir, cframe=cframe)


@cli.command(short_help='Caches Gaia XP spectra for flux calibration based on standard stars')
@click.option('-m', '--mjd', type=int, help='an MJD to reduce')
@click.option('-l', '--mjd-list', type=int, multiple=True, help='a list of specific MJDs to reduce')
@click.option('-r', '--mjd-range', type=str, help='a range of MJDs to reduce')
@click.option('--dry-run', is_flag=True, default=False)
@click.option("--ignore-cache", is_flag=True, default=False)
def cache_std_xp(mjd, mjd_list, mjd_range, ignore_cache, dry_run):
    """Caches Gaia XP spectra for flux calibration based on standard stars"""
    cache_std_xp_spectra(mjds=mjd or mjd_list or mjd_range, ignore_cache=ignore_cache, dry_run=dry_run)

@cli.command(short_help='Caches Gaia XP spectra for science field calibration')
@click.option('-m', '--mjd', type=int, help='an MJD to reduce')
@click.option('-l', '--mjd-list', type=int, multiple=True, help='a list of specific MJDs to reduce')
@click.option('-r', '--mjd-range', type=str, help='a range of MJDs to reduce')
@click.option("--min-acquired", type=int, default=999, help='minimum number of standard stars acquired to skip caching')
@click.option("--ignore-cache", is_flag=True, default=False)
@click.option('--dry-run', is_flag=True, default=False)
def cache_sci_xp(mjd, mjd_list, mjd_range, min_acquired, ignore_cache, dry_run):
    """"Caches Gaia XP spectra for science field calbration"""
    cache_sci_xp_spectra(mjds=mjd or mjd_list or mjd_range, min_acquired=min_acquired, ignore_cache=ignore_cache, dry_run=dry_run)


@cli.command('gaia-cache', short_help='Check the Gaia cache for the nights given, or fetch what is missing')
@click.option('-m', '--mjd', type=int, help='an MJD')
@click.option('-l', '--mjd-list', type=IntListType(), help='a list of MJDs, comma-separated')
@click.option('-r', '--mjd-range', type=str, help="a range of MJDs, as 'MJD1-MJD2' (nights with raw data only)")
@click.option('--check', is_flag=True, default=False, help='report what is missing; change nothing')
@click.option('--fetch', is_flag=True, default=False,
              help="fetch what is missing, from Utah's cache first, then from the Gaia services, else the "
                   "Gaia DR3 bulk files at ESA; then check again")
@click.option('--skip-utah', is_flag=True, default=False,
              help="with --fetch, ask Gaia only, without copying from Utah's cache (for testing; at Utah the "
                   'cache is Utah\'s and this is automatic)')
@click.option('--gaia-cache-dir', type=str, default=None,
              help='the Gaia cache; default: $LVM_GAIA_CACHE_DIR, else $SAS_BASE_DIR/sdsswork/lvm/sandbox/calib/gaia_cache')
@click.option('--table-prefix', type=str, default='gaia_cache', show_default=True,
              help='prefix of the CSV tables written in the current directory')
def gaia_cache(mjd, mjd_list, mjd_range, check, fetch, skip_utah, gaia_cache_dir, table_prefix):
    """Check the Gaia cache against what each night needs, or fetch what is missing.

    For each good science exposure of the nights given, --check lists the XP spectra of its standard
    stars, its field-star list (with the spectra of the stars on it) and the stars in its three fields, for
    the sky subtraction, that the cache lacks, and writes
    one table per exposure and one per night. --fetch then copies the missing files from Utah's cache and
    asks Gaia for the spectra and the stars still missing, and checks again. Field-star lists are never made here: they
    come from Utah's cache, drp cache-sci-xp or the run.
    """
    from lvmdrp.utils import gaiacache

    if check == fetch:
        raise click.UsageError('give one of --check or --fetch')
    if sum(v is not None and v != [] for v in (mjd, mjd_list, mjd_range)) != 1:
        raise click.UsageError('give one of --mjd, --mjd-list or --mjd-range')
    if mjd is not None:
        mjds = [mjd]
    elif mjd_list:
        mjds = list(mjd_list)
    else:
        try:
            first, last = (int(v) for v in mjd_range.split('-'))
        except ValueError:
            raise click.BadParameter(f"{mjd_range} is not 'MJD1-MJD2'", param_hint='--mjd-range')
        mjds = gaiacache.nights_with_data(first, last)
    if skip_utah and not fetch:
        raise click.UsageError('--skip-utah goes with --fetch')
    sources = ['gaia'] if skip_utah else ['utah', 'gaia']
    gaiacache.check_or_fetch(mjds, fetch=fetch, fetch_from=sources, cache_dir=gaia_cache_dir,
                             table_prefix=table_prefix)


@click.group('geocoronal', short_help='Build the geocoronal table')
def geocoronal_cli():
    pass


@geocoronal_cli.command('build', short_help='Build a geocoronal table from the CFrames of a DRP version')
@click.option('--drpver', type=str, required=True, help='the DRP version whose CFrames are measured')
@click.option('--first-mjd', type=int, default=60177, show_default=True, help='first night (SJD)')
@click.option('--last-mjd', type=int, default=61229, show_default=True,
              help='last night (SJD); the default is the last night before the storm of July 2026')
@click.option('--drpall', 'drpall_file', type=str, default=None,
              help='the drpall file; default: that of --drpver')
@click.option('--measurements', 'measurements_file', type=str, default=None,
              help='refit measurements made before (a measurement file or a table) instead of measuring')
@click.option('--wham-fields', 'fields_file', type=str, default=None,
              help="the dark WHAM fields; default: lvmdrp's etc/darkest_WHAM_list.csv")
@click.option('--output-name', type=str, default=None,
              help='file name of the table; default: lvm-geocoronal-drp<DRPVER>-<YYMMDD>.fits')
@click.option('--calib-dir', type=str, default=None,
              help='calibration directory to write into; default: the one in use')
@click.option('--jobs', 'n_jobs', type=int, default=1, show_default=True,
              help='processes for the measurements')
def geocoronal_build(drpver, first_mjd, last_mjd, drpall_file, measurements_file, fields_file, output_name,
                     calib_dir, n_jobs):
    """Measure the geocoronal Hα at the dark WHAM fields in the CFrames of a DRP version, fit the model,
    and write the table into the calibration directory (geocoronal/<name>).

    The measurements are written to the current directory, so that a table can be refitted with
    --measurements without measuring again. An existing table of the same name is moved to
    <name>.old.fits.
    """
    from lvmdrp.core.geocoronal_build import build

    if first_mjd > last_mjd:
        raise click.BadParameter(f'{first_mjd} is after {last_mjd}', param_hint='--first-mjd')
    build(drpver, first_mjd=first_mjd, last_mjd=last_mjd, drpall_file=drpall_file,
          measurements_file=measurements_file, fields_file=fields_file, output_name=output_name,
          calib_dir=calib_dir, n_jobs=n_jobs)


cli.add_command(geocoronal_cli)


if __name__ == "__main__":
    cli()
