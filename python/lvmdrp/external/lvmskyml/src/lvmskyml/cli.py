"""Command line of lvmskyml."""
from __future__ import annotations

from enum import Enum
import logging
import os
from pathlib import Path
import sys
from typing import Annotated

import typer

from lvmskyml import __version__, paths
from lvmskyml.subtraction.block.options import DEFAULTS, HELP, validate_model
from lvmskyml.subtraction.block.resources import (
    apply_affinity,
    check_runtime_dependencies,
    cpu_budget,
    limit_environment,
    restore_environment,
)

limit_environment()

ROOT_HELP = """Sky subtraction of LVM exposures: every stage, from the median stack to the sky-subtracted frame.

Stages, in order; each reads the files of the stages before it (`lvmskyml COMMAND --help`):

    medians     median Science, SkyNear and SkyFar spectra of a DRP version
    decompose   sky components of the three medians
    context     solar activity, ionosphere and thermosphere of each exposure
    oi-model    Science [O I] 6300 model
    train       sky-transfer network
    prepare-context   GNSS data and context of the CFrames that will be subtracted
    single, batch   subtract the sky of CFrames with the trained files
    sky-model   assemble or check a sky-model version (models and tables) for lvmdrp
    check       which files of these stages exist, are out of date, or must be built

`python -m lvmskyml` is the same command.

Examples:

    lvmskyml single \\
        /data/lvmCFrame-00011017.fits --ml-model-file \\
        /models/sky.pt

    lvmskyml \\
        batch --expnum 11017,11018 \\
        --ml-model-file /models/sky.pt --cpus 2

    lvmskyml batch --input-list \\
        cframes.txt --ml-model-file /models/sky.pt --flat-output \\
        --output-dir /results

Single is the same as python -m lvmskyml.subtraction.block INPUT [OPTIONS].
Batch writes a separate final product for each selected exposure. The trained model option is --ml-model-file, or --ensemble.
Each command has its own --help with examples first and detailed options below.
"""
SINGLE_HELP = """Subtract sky from one observed-flux CFrame.

Examples:

    lvmskyml single \\
        /data/lvmCFrame-00011017.fits --ml-model-file \\
        /models/sky.pt --nproc 1 --cpus 1 --output \\
        /results/lvmSFrame-skyml-block-00011017.fits

    lvmskyml single \\
        /data/lvmCFrame-00011017.fits --ensemble /models/sky.pt \\
        --keep-preparation --output \\
        /results/reference/lvmSFrame-skyml-block-00011017.fits

    lvmskyml single \\
        /data/lvmCFrame-00011017.fits --reuse-state \\
        /results/reference/lvmSFrame-skyml-preparation-00011017.fits \\
        --offset-roughness 0.01 --output \\
        /results/rerun/lvmSFrame-skyml-block-00011017.fits

Ordinary runs calculate intermediate state in memory and write only the final product.
Saved-state reuse is an optional controlled-rerun mode.
"""
BATCH_HELP = """Subtract sky from selected CFrames, writing one final compact SFrame per exposure. Default: one exposure, one computational thread.

Examples:

    lvmskyml \\
        batch --expnum 11017,11018 \\
        --ml-model-file /models/sky.pt --cpus 2 \\
        --output-dir /results --preserve-drp-tree

    lvmskyml \\
        batch --mjd 60325:60330 \\
        --ml-model-file /models/sky.pt --max-exposures 3 --dry-run

    lvmskyml batch --input-list \\
        cframes.txt --ml-model-file /models/sky.pt --flat-output \\
        --output-dir /results --nproc 2 --cpus 4

    lvmskyml batch \\
        --redux-dir /data/redux/VERSION --input-list exposures.txt \\
        --ml-model-file /models/sky.pt --cpus 4

Commas/repeated values mean OR within a selector; different selectors mean AND. Ranges are inclusive.
Input-list files contain either CFrame paths or exposure IDs; do not mix them.
Set --cpus for the total CPU budget and --nproc for workers per exposure.
Concurrent exposures are computed automatically as floor(cpus / nproc).
Serial stages remain serial. Missing/identity-mismatched Gaia cache queries TAP; malformed FITS/schema is an error.
"""


class Existing(str, Enum):
    error = "error"
    skip = "skip"
    overwrite = "overwrite"


class Missing(str, Enum):
    error = "error"
    skip = "skip"


class OnError(str, Enum):
    continue_ = "continue"
    stop = "stop"


class Level(str, Enum):
    debug = "DEBUG"
    info = "INFO"
    warning = "WARNING"
    error = "ERROR"
    critical = "CRITICAL"


app = typer.Typer(name="lvmskyml", help=ROOT_HELP, rich_markup_mode="markdown",
                  no_args_is_help=True, context_settings={"help_option_names": ["-h", "--help"]})

ModelFile = Annotated[Path | None, typer.Option("--ml-model-file", "--ensemble",
                      help=HELP["ensemble"], rich_help_panel="Model and Gaia")]
Gaia = Annotated[Path | None, typer.Option("--gaia-dir", help=HELP["gaia_dir"], rich_help_panel="Model and Gaia")]
OIModel = Annotated[Path | None, typer.Option("--oi-model", exists=True, dir_okay=False, help=HELP["oi_model"],
                                             rich_help_panel="Model and Gaia")]
OINoField = Annotated[Path | None, typer.Option("--oi-model-no-field", exists=True, dir_okay=False,
                                               help=HELP["oi_model_no_field"], rich_help_panel="Model and Gaia")]
NoOIModel = Annotated[bool, typer.Option("--no-oi-model", help=HELP["no_oi_model"], rich_help_panel="Model and Gaia")]
NameTag = Annotated[str | None, typer.Option("--name-tag", help=HELP["name_tag"], rich_help_panel="Final output")]
NoBubbleQA = Annotated[bool, typer.Option("--no-bubble-qa", help=HELP["no_bubble_qa"],
                                          rich_help_panel="Model and Gaia")]
IonexDir = Annotated[Path | None, typer.Option("--ionex-dir", file_okay=False, help=HELP["ionex_dir"],
                                                 rich_help_panel="Model and Gaia")]
Seed = Annotated[Path | None, typer.Option("--reuse-state", "--seed", help=HELP["seed"], rich_help_panel="Optional saved-state reuse")]
Keep = Annotated[bool, typer.Option("--keep-preparation", help=HELP["keep_preparation"], rich_help_panel="Optional saved-state reuse")]
Jobs = Annotated[int, typer.Option("--nproc", "--jobs", min=1, help=HELP["jobs"], rich_help_panel="CPU budget")]
CPUs = Annotated[int | None, typer.Option("--cpus", min=1, help=(
    "Total allowed logical-CPU count for the whole command and descendants, including coordination. "
    "Default: batch uses nproc CPUs; single inherits allowed CPUs. Must cover nproc. "
    "Batch automatically runs floor(cpus / nproc) exposures concurrently."), rich_help_panel="CPU budget")]
CPUList = Annotated[str | None, typer.Option("--cpu-list", help=(
    "Optional exact CPU IDs, e.g. --cpus 4 --cpu-list 8-11 or 0,2,4,6. "
    "Supply --cpus; list must contain exactly that many distinct scheduler-allowed IDs."),
    rich_help_panel="CPU budget")]
Slit = Annotated[int, typer.Option(min=4, help=HELP["slit_count"], rich_help_panel="R/Z block LSF")]
Offset = Annotated[int, typer.Option(min=5, help=HELP["offset_count"], rich_help_panel="R/Z block LSF")]
Wave = Annotated[int, typer.Option(min=4, help=HELP["wave_count"], rich_help_panel="R/Z block LSF")]
OffsetPenalty = Annotated[float, typer.Option(min=0, help=HELP["offset_roughness"], rich_help_panel="R/Z regularization")]
WavePenalty = Annotated[float, typer.Option(min=0, help=HELP["wave_roughness"], rich_help_panel="R/Z regularization")]
SlitPenalty = Annotated[float, typer.Option(min=0, help=HELP["slit_roughness"], rich_help_panel="R/Z regularization")]
Prior = Annotated[float, typer.Option(min=0, help=HELP["reference_prior"], rich_help_panel="R/Z regularization")]
Centered = Annotated[bool, typer.Option("--centered", help=HELP["centered"], rich_help_panel="R/Z block LSF")]
FitSky = Annotated[bool, typer.Option("--fit-sky-fibers", help=HELP["fit_sky_fibers"], rich_help_panel="R/Z block LSF")]
LogLevel = Annotated[Level, typer.Option("--log-level", case_sensitive=False, help=(
    "DEBUG: detailed diagnostics; INFO: normal stages; WARNING: attention; "
    "ERROR: execution errors; CRITICAL: fatal application conditions."),
    rich_help_panel="Run control and logging")]


def _tag(name_tag):
    """--name-tag; it is part of a file name, so it holds no path separator."""
    if name_tag and "/" in name_tag:
        raise typer.BadParameter(f"--name-tag {name_tag!r}: no '/'")
    return name_tag or None


def _model(values):
    model = {name: values[name] for name in ("ensemble", "gaia_dir", "oi_model", "oi_model_no_field", "jobs",
                                             *DEFAULTS)}
    from lvmskyml.sky_model import default_models
    try:  # files that are not given come from the standard locations
        model["ensemble"], model["oi_model"], model["oi_model_no_field"] = default_models(
            model["ensemble"], model["oi_model"], not values["no_oi_model"], model["oi_model_no_field"])
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    typer.echo(f"ML model: {model['ensemble'] or 'none'}; "
               f"[O I] 6300 model: {model['oi_model'] or 'not used'}; "
               f"[O I] 6300 no-field model: {model['oi_model_no_field'] or 'not used'}", err=True)
    return model | {"bubble_qa": not values["no_bubble_qa"]}


def _ionex_dir(path):
    if path is not None:  # read by lvmskyml.context.ionosphere at import; worker processes inherit it
        os.environ["LVMSKY_IONEX_DIR"] = str(path.expanduser().resolve())


def _logging(level):
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s")


def _version(value: bool):
    if value:
        from lvmskyml.provenance import git_revision
        typer.echo(f"lvmskyml {__version__}; revision " + ((git_revision() or {}).get("commit", "unavailable")))
        raise typer.Exit()


def _sky_model_data(version):
    """The ``data/`` directory of the version given with --sky-model."""
    try:
        directory = paths.sky_model_dir(version)
    except RuntimeError as error:
        raise typer.BadParameter(str(error)) from error
    if not (directory / "data").is_dir():
        versions = sorted(p.parent.name for p in directory.parent.glob("[!.]*/data"))
        raise typer.BadParameter(f"--sky-model {version}: no sky-model version (no data/) in {directory}; "
                                 f"available in {directory.parent}: {', '.join(versions) or 'none'}")
    return directory / "data"


@app.callback()
def root(version: Annotated[bool, typer.Option("--version", callback=_version, is_eager=True,
                                              help="Print CLI version and code revision, then exit.")] = False,
         sky_model: Annotated[str | None, typer.Option("--sky-model", help=(
             "Sky-model version (a name in LVM_MASTER_DIR/sky_models, or a directory) whose models and tables are "
             "used, context included; LVMSKY_MODELS and LVMSKY_IONO_TABLES are then ignored. "
             "Default: LVMSKY_DATA_ROOT, else version " + paths.DEFAULT_VERSION + "."))] = None):
    if sky_model:  # read by lvmskyml.paths; worker processes inherit it
        os.environ["LVMSKY_DATA_ROOT"] = str(_sky_model_data(sky_model))
        for name in ("LVMSKY_MODELS", "LVMSKY_IONO_TABLES"):  # their defaults follow LVMSKY_DATA_ROOT
            os.environ.pop(name, None)


@app.command(help=SINGLE_HELP)
def single(
    input: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="One local observed-flux lvmCFrame FITS.")],
    output: Annotated[Path | None, typer.Option(help=(
        "One final FITS file, retaining the lvmSFrame-skyml-block- prefix. Default: beside INPUT, "
        "replace lvmCFrame- with lvmSFrame-skyml-block-; remove trailing .gz. Existing files are protected by default."),
        rich_help_panel="Input and final output")] = None,
    ensemble: ModelFile = None, gaia_dir: Gaia = None, oi_model: OIModel = None, oi_model_no_field: OINoField = None,
    no_oi_model: NoOIModel = False,
    no_bubble_qa: NoBubbleQA = False, ionex_dir: IonexDir = None, name_tag: NameTag = None,
    seed: Seed = None,
    on_existing: Annotated[Existing, typer.Option(help=(
        "error: destination conflict; skip: verify/reuse a matching product; "
        "overwrite: recompute and atomically replace the final FITS only on success."))] = Existing.error,
    jobs: Jobs = 8, cpus: CPUs = None, cpu_list: CPUList = None,
    slit_count: Slit = DEFAULTS["slit_count"], offset_count: Offset = DEFAULTS["offset_count"],
    wave_count: Wave = DEFAULTS["wave_count"],
    offset_roughness: OffsetPenalty = DEFAULTS["offset_roughness"],
    wave_roughness: WavePenalty = DEFAULTS["wave_roughness"],
    slit_roughness: SlitPenalty = DEFAULTS["slit_roughness"],
    reference_prior: Prior = DEFAULTS["reference_prior"],
    centered: Centered = False, keep_preparation: Keep = False, fit_sky_fibers: FitSky = False,
    log_level: LogLevel = Level.info,
):
    _ionex_dir(ionex_dir)
    model = _model(locals())
    _logging(log_level.value)
    try:
        validate_model(model)
        budget = cpu_budget(jobs=jobs, cpus=cpus, cpu_list=cpu_list, strict=False)
        apply_affinity(budget["cpu_ids"])
        from lvmskyml.subtraction.block.planning import exposure_from_file, output_name, prepare_exposure
        entry = exposure_from_file(input)
        entry.output = output.expanduser().resolve() if output else entry.input_path.with_name(
            output_name(entry.expnum, _tag(name_tag)))
        prepare_exposure(entry, model, seed=seed, on_existing=on_existing.value)
    except (ValueError, OSError, KeyError) as error:
        raise typer.BadParameter(str(error)) from error
    if entry.status == "reused":
        typer.echo(f"Reused: {entry.output}")
        return
    logging.info("Input: %s; %s: %s; output: %s; CPU budget: %s",
                 entry.input_path, entry.state_mode, entry.seed or "in-memory", entry.output, budget)
    try:
        from lvmskyml.subtraction.block.resources import limit_numerics, runtime_resources
        limit_numerics()
        from lvmskyml.subtraction.block.pipeline import run
        metadata = dict(fingerprint=entry.fingerprint, state_mode=entry.state_mode,
                        budget=budget, resources=runtime_resources())
        result = run(entry.input_path, output=entry.output, seed=entry.seed,
                     execution_metadata=metadata, overwrite=entry.overwrite, **model)
        typer.echo(str(result))
    except KeyboardInterrupt:
        raise typer.Exit(130) from None
    except Exception as error:
        logging.exception("Exposure %s: %s", entry.expnum, error)
        raise typer.Exit(1) from error


@app.command(help=BATCH_HELP)
def batch(
    inputs: Annotated[list[Path] | None, typer.Argument(help="Explicit CFrame paths; alternative to catalogue selection.")] = None,
    input_list: Annotated[Path | None, typer.Option(help=(
        "File containing CFrame paths (one per line, relative to this file) or exposure IDs "
        "(one per line, whitespace/comma-separated also accepted; requires --redux-dir or SAS environment). "
        "Do not mix IDs and paths. Blank lines/# comments allowed."),
                         rich_help_panel="Input and SDSS paths")] = None,
    sas_base_dir: Annotated[Path | None, typer.Option(help=(
        "SAS mirror root containing sdsswork/, e.g. /data/sas. Default: SAS_BASE_DIR environment. "
        "An explicit value also overrides SAS_BASE_DIR for scientific assets. Use --redux-dir for a partial data mirror."),
        rich_help_panel="Input and SDSS paths")] = None,
    cframe_root: Annotated[Path | None, typer.Option("--redux-dir", "--cframe-root", help=(
        "Input reduction directory containing drpall-VERSION.fits and TILEGROUP/TILE/MJD. "
        "The catalogue determines the DRP version; the directory name is unrestricted. "
        "Overrides SAS/environment data paths. --cframe-root is an alias."),
        rich_help_panel="Input and SDSS paths")] = None,
    drpall: Annotated[Path | None, typer.Option(help=(
        "Explicit complete drpall-VERSION.fits catalogue. Default: discover exactly one "
        "drpall-*.fits in the input directory, excluding *-incomplete.fits. "
        "A relocated catalogue does not relocate an explicit --redux-dir."),
        rich_help_panel="Input and SDSS paths")] = None,
    expnum: Annotated[list[str] | None, typer.Option(help=(
        "Exposure numbers: 11017; 11017,11018; 11017:11025; or 11017,11020:11025. "
        "Repeatable; ranges inclusive. Default: no exposure-number cut."),
        rich_help_panel="Catalogue selection")] = None,
    mjd: Annotated[list[str] | None, typer.Option(help=(
        "Observing nights: 60325,60326 or 60325:60330. Repeatable, inclusive. Default: no night cut."),
        rich_help_panel="Catalogue selection")] = None,
    tileid: Annotated[list[str] | None, typer.Option(help=(
        "Tiles: 1029016,1029017 or open range 11112: (>=11112). Repeatable. Default: no tile cut."),
        rich_help_panel="Catalogue selection")] = None,
    exptime: Annotated[float | None, typer.Option(min=0, help=(
        "Match recorded exposure duration in seconds, e.g. 900; does not rescale flux. Default: no duration cut."),
        rich_help_panel="Catalogue selection")] = None,
    catalog_fluxcal: Annotated[str | None, typer.Option(help=(
        "Match drpall.fluxcal, e.g. MOD. Selects rows only, performs no flux calibration. "
        "Default: all recorded calibration modes."),
        rich_help_panel="Catalogue selection")] = None,
    all_exposures: Annotated[bool, typer.Option("--all-exposures", help=(
        "Select every exposure row in the chosen catalogue. Off by default. Use instead of filters."),
        rich_help_panel="Catalogue selection")] = False,
    max_exposures: Annotated[int | None, typer.Option(min=1, help=(
        "First N selected entries after filtering/deduplication. Catalogue: version/MJD/expnum/tile/path; "
        "explicit paths: expnum/path. "
        "Not a quality ranking. Later skips are not replaced. Default: the whole selected set."),
        rich_help_panel="Catalogue selection")] = None,
    output_dir: Annotated[Path, typer.Option(help="Generated product root; relative to the launch directory.",
                         rich_help_panel="Final output")] = Path("skyml-block-output"),
    preserve_drp_tree: Annotated[bool, typer.Option("--preserve-drp-tree/--flat-output", help=(
        "Preserve: OUTPUT_DIR/TILEGROUP/TILE/MJD/lvmSFrame-skyml-block-EXPNUM.fits. "
        "Flat: write final FITS directly in OUTPUT_DIR. EXPNUM has eight digits."),
        rich_help_panel="Final output")] = True,
    on_existing: Annotated[Existing, typer.Option(help=(
        "error: destination conflict; skip: verify complete FITS, file metadata/settings fingerprint and checksums. "
        "Mismatches remain conflicts in skip mode. overwrite: recompute and atomically replace the final "
        "FITS only on success; retain the old output on failure. No automatic filename versions."),
        rich_help_panel="Final output")] = Existing.error,
    missing_input: Annotated[Missing, typer.Option(help="error: stop planning; skip: record unavailable local CFrame and continue.",
                         rich_help_panel="Catalogue selection")] = Missing.error,
    ensemble: ModelFile = None, gaia_dir: Gaia = None, oi_model: OIModel = None, oi_model_no_field: OINoField = None,
    no_oi_model: NoOIModel = False,
    no_bubble_qa: NoBubbleQA = False, ionex_dir: IonexDir = None, name_tag: NameTag = None,
    reuse_state_dir: Annotated[Path | None, typer.Option(help=(
        "Advanced: existing snapshots from earlier --keep-preparation runs. Preserve-tree mode expects "
        "DIR/TILEGROUP/TILE/MJD/lvmSFrame-skyml-preparation-00011017.fits; flat mode "
        "expects that basename directly under DIR. Each executing exposure needs matching state. "
        "Unset: compute everything; snapshots beside the outputs are not read."),
        rich_help_panel="Optional saved-state reuse")] = None,
    keep_preparation: Keep = False,
    jobs: Jobs = 1,
    cpus: CPUs = None, cpu_list: CPUList = None,
    slit_count: Slit = DEFAULTS["slit_count"], offset_count: Offset = DEFAULTS["offset_count"],
    wave_count: Wave = DEFAULTS["wave_count"],
    offset_roughness: OffsetPenalty = DEFAULTS["offset_roughness"],
    wave_roughness: WavePenalty = DEFAULTS["wave_roughness"],
    slit_roughness: SlitPenalty = DEFAULTS["slit_roughness"],
    reference_prior: Prior = DEFAULTS["reference_prior"], centered: Centered = False,
    fit_sky_fibers: FitSky = False,
    run_dir: Annotated[Path | None, typer.Option(help="Plan/status/results/logs directory; default OUTPUT_DIR/.batch/<UTC run ID>.",
                         rich_help_panel="Run control and logging")] = None,
    on_error: Annotated[OnError, typer.Option(help="continue: schedule independent remaining work; stop: finish active work and stop submissions.",
                         rich_help_panel="Run control and logging")] = OnError.continue_,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print resolved selection, paths, state mode and CPU budget; no fitting, TAP queries or output creation.",
                         rich_help_panel="Run control and logging")] = False,
    log_level: LogLevel = Level.info,
    no_progress: Annotated[bool, typer.Option("--no-progress", help="Hide terminal progress; keep logs/status. Noninteractive output is plain.",
                         rich_help_panel="Run control and logging")] = False,
):
    _ionex_dir(ionex_dir)
    model = _model(locals())
    _logging(log_level.value)
    if sas_base_dir is not None:
        os.environ["SAS_BASE_DIR"] = str(sas_base_dir.expanduser().resolve())
    try:
        validate_model(model)
        budget = cpu_budget(jobs=jobs, cpus=cpus, cpu_list=cpu_list)
        apply_affinity(budget["cpu_ids"])
        from lvmskyml.subtraction.block.planning import make_plan, select_exposures
        entries, context = select_exposures(
            inputs=inputs, input_list=input_list, drpall=drpall, sas_base_dir=sas_base_dir,
            cframe_root=cframe_root, expnum=expnum, mjd=mjd,
            tileid=tileid, exptime=exptime, catalog_fluxcal=catalog_fluxcal,
            all_exposures=all_exposures, max_exposures=max_exposures, missing_input=missing_input.value,
            defer_headers=not dry_run)
        plan_options = dict(output_dir=str(output_dir.expanduser().resolve()), flat_output=not preserve_drp_tree,
                            reuse_state_dir=str(reuse_state_dir.expanduser().resolve()) if reuse_state_dir else None,
                            on_existing=on_existing.value, missing_input=missing_input.value,
                            name_tag=_tag(name_tag))
        make_plan(entries, model, **plan_options, defer=not dry_run)
        if dry_run or log_level == Level.debug:
            typer.echo("Resolved paths: " + str(context))
            typer.echo("CPU allocation: " + str(budget))
            for entry in entries:
                typer.echo(f"{entry.expnum:08d} [{entry.status}] {entry.input_path} -> {entry.output}; "
                           f"{entry.state_mode}: {entry.seed or 'in-memory'}")
        else:
            typer.echo(f"Selected {len(entries)} exposures; up to {budget['processes']} concurrent, "
                       f"{jobs} worker(s) per exposure")
            typer.echo(f"Output: {output_dir.expanduser().resolve()}")
        if dry_run:
            typer.echo("Dry run complete; output directories/files were not created.")
            return
        if any(entry.status == "queued" for entry in entries):
            check_runtime_dependencies()
        from lvmskyml.subtraction.block.batch import run_batch, _timing_lines
        result = run_batch(entries, model, budget, output_dir=output_dir, run_dir=run_dir,
                           context=context, on_error=on_error.value, log_level=log_level.value,
                           no_progress=no_progress, plan_options=plan_options)
    except KeyboardInterrupt:
        raise typer.Exit(130) from None
    except (ValueError, OSError, KeyError) as error:
        raise typer.BadParameter(str(error)) from error
    counts = result["counts"]
    summary = ", ".join(f"{label}={counts.get(status, 0)}" for status, label in (
        ("complete", "OK"), ("error", "failed"), ("reused", "reused"), ("skipped_input", "skipped"),
        ("not_started", "not started")))
    typer.echo(f"Batch {result['state']}: {summary}")
    if no_progress or not sys.stderr.isatty():
        for line in _timing_lines(result.get("timing_seconds", {})):
            typer.echo(line)
    if result["state"] != "complete":
        raise typer.Exit(1)


OI_MODEL_HELP = """Build the Science [O I] 6300 model for a decomposed median stack (new DRP version, new corpus).

One step of the standard workflow, after the medians and their decomposition and before `single` / `batch`:

    lvmskyml oi-model \\
        --decomp-root /data/sky_decomposition \\
        --stem STEM --out /models/oi6300

It reads the context tables of the stack (built by `context`; it stops when they are missing), selects the
training exposures, validates on held-out nights and saves
`<name>.pkl`, `<name>.json` and `<name>_cv.csv`. Pass the `.pkl` to `single` / `batch` with `--oi-model`; the
model built with `--no-sky-field` goes to `--oi-model-no-field` and stands in for exposures outside the corpus.
Everything after `oi-model` goes to `python -m lvmskyml.prediction.oi6300_build`; add `--help` for its options.
"""


CONTEXT_HELP = """Build the atmospheric context of a decomposed median stack (new observations, new DRP version).

The step after `decompose` and before `oi-model` and `train`:

    lvmskyml context \\
        --decomp-root /data/sky_decomposition \\
        --stem STEM

The context is the state of the upper atmosphere at the time and the line of sight of every exposure of the
stack, for each of the three telescopes. It is stored in the table directory (`LVMSKY_IONO_TABLES`):

- solar and geomagnetic activity: F10.7 and Kp (GFZ archive);
- ionosphere: vertical electron content, its gradients and rate of change from IONEX maps, magnetic geometry;
- irregularities: GNSS ROTI near the line of sight, plasma-bubble probability;
- thermosphere: F-layer height and density (IRI), O2, O, N2 and temperature (NRLMSIS), winds (HWM14), model
  [O I] 6300 and O I 7774 emission;
- corpus: all of the above joined with the line coefficients of the decomposition, one row per exposure.

Tables that exist are kept; `--force` rebuilds all. This is the only step that downloads (into
`LVMSKY_IONEX_DIR`) and the only one that needs the thermosphere models (HWM14: `python -m
lvmskyml.context.thermosphere build-hwm`, once per machine). `oi-model`, `train` and `single` / `batch`
read the tables. The Moon, Sun and pointing geometry is not part of this step: it comes from the exposure headers.
Everything after `context` goes to `python -m lvmskyml.context.iono_corpus`; add `--help` for its options.
"""

MEDIANS_HELP = """Build the median stack of Science, SkyNear and SkyFar spectra from the SFrames of a DRP version.

The first step. Its own commands, in this order (`--work-dir` comes before the command name):

    lvmskyml medians --work-dir WORK scan --sframes-root /data/redux/VERSION
    lvmskyml medians --work-dir WORK fetch-gaia
    lvmskyml medians --work-dir WORK build-medians --output /data/STEM.fits

Everything after `medians` goes to `lvmskyml.medians.cli`; `medians --help` and
`medians --work-dir WORK scan --help` give the options.
"""

DECOMPOSE_HELP = """Decompose the Science, SkyNear and SkyFar medians of a stack into sky components.

The step after `medians`; its files are read by `context`, `oi-model` and `train`:

    lvmskyml decompose /data/STEM.fits --n-workers 20 --output-dir /data/sky_decomposition

Everything after `decompose` goes to `python -m lvmskyml.decomposition.run`; add `--help` for its options.
"""

TRAIN_HELP = """Train the sky-transfer ensemble on a decomposed median stack (new DRP version, new corpus).

The step after `context`; its file is the `--ml-model-file` of `single` / `batch`:

    lvmskyml train \\
        --decomp-root /data/sky_decomposition \\
        --stem STEM \\
        --output /models/network.pt

It reads the decomposition and the ionospheric context tables (`LVMSKY_IONO_TABLES`) and downloads nothing; a
training row that is not in the tables stops the run. Needs `LVMCORE_DIR`. The network is an ensemble of 10 seeds
trained for 400 epochs, with three line heads that read the ionospheric context.
Everything after `train` goes to `python -m lvmskyml.prediction.train`; add `--help` for its options.
"""
_FORWARD = {"add_help_option": False, "context_settings": {"allow_extra_args": True, "ignore_unknown_options": True}}


def _help_without_directories(args):
    """Let --help work before the data directories are set: the modules read them at import, the help shows names."""
    if "--help" in args or "-h" in args:
        for name in ("LVM_MASTER_DIR", "SAS_BASE_DIR"):
            os.environ.setdefault(name, f"/${name}")


def _forward(module, ctx):
    import importlib
    _help_without_directories(ctx.args)
    sys.argv[0] = f"lvmskyml {ctx.info_name}"  # shown in the usage line
    importlib.import_module(module).main(ctx.args)


@app.command("medians", help=MEDIANS_HELP, **_FORWARD)
def medians(ctx: typer.Context):
    from lvmskyml.medians.cli import app as medians_app
    medians_app(args=ctx.args, prog_name="lvmskyml medians")


@app.command("decompose", help=DECOMPOSE_HELP, **_FORWARD)
def decompose(ctx: typer.Context):
    _help_without_directories(ctx.args)
    from lvmskyml.decomposition import run
    sys.argv = ["lvmskyml decompose", *ctx.args]  # its parser reads sys.argv
    run.main()


@app.command("context", help=CONTEXT_HELP, **_FORWARD)
def context_build(ctx: typer.Context):
    _forward("lvmskyml.context.iono_corpus", ctx)


@app.command("oi-model", help=OI_MODEL_HELP, **_FORWARD)
def oi_model_build(ctx: typer.Context):
    _forward("lvmskyml.prediction.oi6300_build", ctx)


CHECK_HELP = """Check the files of every stage for one median stack: what exists, what is out of date, what to run.

    lvmskyml check \\
        --decomp-root /data/sky_decomposition \\
        --stem STEM

It builds, downloads and changes nothing. For each stage it prints `ok`, `MISSING` (with the command that builds
the file) or `STALE` (the file was built from other files than the present ones of the stage before it), and
what the `context` build would download. The ensemble and the [O I] 6300 model are looked for in the model
directory `LVMSKY_MODELS` (default: the sky-model version in use) unless given
with `--ml-model-file` and `--oi-model`. The exit code is 1 when a stage is missing or stale.
Everything after `check` goes to `python -m lvmskyml.check`.
"""


@app.command("check", help=CHECK_HELP, **_FORWARD)
def check_files(ctx: typer.Context):
    _forward("lvmskyml.check", ctx)


PREPARE_HELP = """Bring the external data of the CFrames that will be sky-subtracted (before `single` / `batch`).

    lvmskyml prepare-context --input-list cframes.txt \\
        --ionex-dir /data/ionosphere_cache --workers 8

It selects the CFrames as `batch` does and, in parallel with a progress bar: adds the Gaia stars in the fibers
to the Gaia cache of lvmdrp; downloads and reduces the GNSS
station-days of every night (plasma-bubble QA flag), skipping the days in the cache; builds the ionosphere,
ROTI and thermosphere tables of the exposures that are in no stored table and writes them to the context
cache (`LVMSKY_CONTEXT_CACHE`) under `--name`. `single` / `batch` then read all of it. `--dry-run` only counts
what is missing. The tables need the thermosphere models (as `context`); without them the GNSS part is done
and the exposures left are reported.
Everything after `prepare-context` goes to `python -m lvmskyml.subtraction.block.prepare_context`.
"""


@app.command("prepare-context", help=PREPARE_HELP, **_FORWARD)
def prepare_context(ctx: typer.Context):
    from lvmskyml.subtraction.block import prepare_context as step
    step.main(ctx.args)


SKY_MODEL_HELP = """Assemble or check a sky-model version: the directory of models and tables that lvmdrp reads.

    lvmskyml sky-model make drp2.0.0-v1 --ensemble E.pt --oi-model F.pkl --oi-model-no-field N.pkl \\
        --data DIR --context DIR
    lvmskyml sky-model check drp2.0.0-v1

The step after `train`. The version is written to `LVM_MASTER_DIR/sky_models/<version>/` and never changed later.
"""


@app.command("sky-model", help=SKY_MODEL_HELP, **_FORWARD)
def sky_model_files(ctx: typer.Context):
    from lvmskyml import sky_model
    sky_model.main(ctx.args)


@app.command("train", help=TRAIN_HELP, **_FORWARD)
def train_ensemble(ctx: typer.Context):
    restore_environment()  # the one-thread limit of the subtraction commands does not apply to training
    _forward("lvmskyml.prediction.train", ctx)


def main():
    app()


if __name__ == "__main__":
    main()
