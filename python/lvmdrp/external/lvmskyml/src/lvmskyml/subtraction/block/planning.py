"""Deterministic exposure selection, DRP paths and verified product reuse."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
import hashlib
import json
import logging
import math
import os
import re

from lvmskyml import paths as locations
from lvmskyml.provenance import PACKAGE
from lvmskyml.sky_model import table_sums
from lvmskyml.subtraction.block.options import DEFAULTS, validate_model


@dataclass
class Exposure:
    input_path: Path
    expnum: int
    mjd: int
    tileid: int
    version: str
    tilegroup: str
    output: Path | None = None
    seed: Path | None = None
    state_mode: str = ""
    fingerprint: str = ""
    status: str = "queued"
    error: str = ""
    log: str = ""
    pid: int | None = None
    elapsed_seconds: float = 0.0
    overwrite: bool = False
    deferred: bool = False

    @property
    def identity(self):
        return self.version, self.mjd, self.expnum, self.tileid

    def record(self):
        return asdict(self)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def read_metadata(hdus):
    return json.loads(bytes(hdus["SKYML_META"].data).decode("utf-8"))


def _text(value):
    return (value.decode() if isinstance(value, bytes) else str(value)).strip()


def validate_version(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) or value in (".", ".."):
        raise ValueError("DRP version must be one directory name, e.g. 1.3.2")
    return value


def catalogue_version(catalogue):
    match = re.fullmatch(r"drpall-([A-Za-z0-9][A-Za-z0-9_.-]*)\.fits", Path(catalogue).name)
    if match is None or match[1].endswith("-incomplete"):
        raise ValueError(f"Expected a complete drpall-VERSION.fits catalogue: {catalogue}")
    return validate_version(match[1])


def paths(sas_base_dir=None, cframe_root=None, drpall=None):
    sas = Path(sas_base_dir).expanduser() if sas_base_dir else None
    if cframe_root:
        root = Path(cframe_root).expanduser()
    elif sas:
        root = sas / "sdsswork/lvm/spectro/redux"
    elif os.environ.get("LVM_SPECTRO_REDUX"):
        root = Path(os.environ["LVM_SPECTRO_REDUX"]).expanduser()
    elif os.environ.get("SAS_BASE_DIR"):
        root = Path(os.environ["SAS_BASE_DIR"]).expanduser() / "sdsswork/lvm/spectro/redux"
    else:
        raise ValueError("Set --redux-dir, LVM_SPECTRO_REDUX or SAS_BASE_DIR for catalogue selection")
    root = root.resolve()
    if drpall:
        catalogue = Path(drpall).expanduser().absolute()
        version = catalogue_version(catalogue)
        if cframe_root is None and (root / version).is_dir():
            root = root / version
    else:
        candidates = sorted(p for p in root.glob("drpall-*.fits")
                            if p.is_file() and not p.name.endswith("-incomplete.fits"))
        if not candidates and cframe_root is None:
            candidates = sorted(p for p in root.glob("*/drpall-*.fits")
                                if p.is_file() and not p.name.endswith("-incomplete.fits"))
        if len(candidates) != 1:
            raise ValueError(f"Expected exactly one complete drpall-*.fits catalogue under {root}; "
                             f"found {len(candidates)}. Set --redux-dir and/or --drpall explicitly.")
        catalogue = candidates[0]
        catalogue_version(catalogue)
        root = catalogue.parent
    return root, catalogue


def parse_values(values):
    """Represent inclusive/open integer ranges without expanding large ranges."""
    intervals = []
    for value in values or []:
        for token in value.split(","):
            token = token.strip()
            if not re.fullmatch(r"\d+|\d*:\d*", token) or token == ":":
                raise ValueError(f"Invalid selector {token!r}; use 11017,11020:11025 or 11112:")
            if ":" in token:
                lo, hi = token.split(":")
                lo, hi = int(lo) if lo else None, int(hi) if hi else None
            else:
                lo = hi = int(token)
            if lo is not None and hi is not None and hi < lo:
                raise ValueError(f"Range {token!r} must be increasing")
            intervals.append((lo, hi))
    return intervals


def includes(value, intervals):
    return any((lo is None or value >= lo) and (hi is None or value <= hi) for lo, hi in intervals)


def exposure_from_file(path):
    from astropy.io import fits

    path = Path(path).expanduser().resolve()
    if not re.fullmatch(r"lvmCFrame-\d+\.fits(?:\.gz)?", path.name):
        raise ValueError(f"Input must be an lvmCFrame FITS, got {path}")
    header = fits.getheader(path)
    expnum = int(header["EXPOSURE"])
    if int(path.name.split("-")[-1].split(".")[0]) != expnum:
        raise ValueError(f"Input basename and EXPOSURE disagree: {path}")
    version = validate_version(str(header["DRPVER"]).strip())
    tileid = int(header.get("TILE_ID", header.get("TILEID", -1)))
    mjd = int(header["MJD"])
    if min(expnum, tileid, mjd) < 0:
        raise ValueError(f"Invalid exposure/tile/MJD identity in {path}")
    return Exposure(path, expnum, mjd, tileid, version, f"{tileid // 1000:04d}XX")


def _catalogue_exposures(catalogue, root, version, selectors, exptime, fluxcal, all_exposures):
    import numpy as np
    from astropy.table import Table

    table = Table.read(catalogue)
    columns = {name.lower(): name for name in table.colnames}
    for name in ("expnum", "mjd", "tileid"):
        if name not in columns:
            raise ValueError(f"Catalogue requires column {name}: {catalogue}")
    mask = np.ones(len(table), dtype=bool)
    intervals = {name: parse_values(value) for name, value in selectors.items()}
    for name, ranges in intervals.items():
        if ranges:
            mask &= np.array([includes(int(v), ranges) for v in table[columns[name]]])
    if exptime is not None:
        if not math.isfinite(exptime) or exptime < 0:
            raise ValueError("--exptime must be finite and >= 0")
        if "exptime" not in columns:
            raise ValueError("--exptime needs the catalogue exptime column")
        mask &= np.asarray(table[columns["exptime"]], float) == exptime
    if fluxcal is not None:
        if "fluxcal" not in columns:
            raise ValueError("--catalog-fluxcal needs the catalogue fluxcal column")
        mask &= np.array([_text(v) == fluxcal for v in table[columns["fluxcal"]]])
    # Explicit exposure requests must exist even when another selector would filter them.
    if intervals["expnum"]:
        available = set(map(int, table[columns["expnum"]]))
        for lo, hi in intervals["expnum"]:
            if lo is None or hi is None:
                continue
            count = sum(lo <= v <= hi for v in available)
            if count != hi - lo + 1:
                raise ValueError(f"Requested exposure(s) in {lo}:{hi} are absent from {catalogue}")
    result = []
    for row in table[mask]:
        expnum, mjd, tileid = (int(row[columns[n]]) for n in ("expnum", "mjd", "tileid"))
        row_version = _text(row[columns["drpver"]]) if "drpver" in columns else version
        if row_version != version:
            raise ValueError(f"Catalogue DRP version {row_version} differs from requested {version}")
        group = _text(row[columns["tilegrp"]]) if "tilegrp" in columns else f"{tileid // 1000:04d}XX"
        if not re.fullmatch(r"\d+XX", group) or group != f"{tileid // 1000:04d}XX":
            raise ValueError(f"Invalid tile group {group!r} for tile {tileid}")
        expected = (group, str(tileid), str(mjd))
        if "location" in columns:
            location = PurePosixPath(_text(row[columns["location"]]))
            if ".." in location.parts:
                raise ValueError(f"Unsafe catalogue location for exposure {expnum}")
            if location.name and location.parent.parts[-3:] != expected:
                raise ValueError(f"Catalogue location disagrees with tile/MJD for exposure {expnum}")
            if location.name:
                match = re.fullmatch(r"lvm[CS]Frame-(\d+)\.fits(?:\.gz)?", location.name)
                if not match or int(match.group(1)) != expnum:
                    raise ValueError(f"Catalogue location disagrees with exposure {expnum}")
                if len(location.parts) >= 5 and location.parts[-5] != version:
                    raise ValueError(f"Catalogue location has a different DRP version: {location}")
        path = root.joinpath(*expected, f"lvmCFrame-{expnum:08d}.fits")
        if not path.exists() and path.with_suffix(".fits.gz").exists():
            path = path.with_suffix(".fits.gz")
        result.append(Exposure(path.resolve(), expnum, mjd, tileid, version, group))
    return result


def select_exposures(*, inputs=None, input_list=None, drpall=None, sas_base_dir=None,
                     cframe_root=None, expnum=None, mjd=None,
                     tileid=None, exptime=None, catalog_fluxcal=None, all_exposures=False,
                     max_exposures=None, missing_input="error", defer_headers=False):
    if inputs and input_list:
        raise ValueError("Choose positional INPUTS or --input-list, not both")
    if input_list is not None:
        manifest = Path(input_list).expanduser().resolve()
        lines = [line.strip() for line in manifest.read_text().splitlines()
                 if line.strip() and not line.lstrip().startswith("#")]
        if not lines:
            raise ValueError(f"Input list is empty: {manifest}")
        ids = [bool(re.fullmatch(r"\d+(?:[\s,]+\d+)*", line)) for line in lines]
        if any(ids):
            if not all(ids):
                raise ValueError("Input list must contain either exposure IDs or CFrame paths, not both")
            if expnum or all_exposures:
                raise ValueError("Choose an exposure-ID list or --expnum/--all-exposures, not both")
            expnum = [re.sub(r"[\s,]+", ",", line) for line in lines]
        else:
            inputs = []
            for line in lines:
                path = Path(line).expanduser()
                inputs.append(path if path.is_absolute() else manifest.parent / path)
    explicit = bool(inputs)
    selectors = dict(expnum=expnum, mjd=mjd, tileid=tileid)
    filters = any(selectors.values()) or exptime is not None or catalog_fluxcal is not None
    if explicit and (filters or all_exposures or drpall is not None):
        raise ValueError("Choose explicit paths or catalogue selection, not both")
    if all_exposures and filters:
        raise ValueError("Use --all-exposures instead of catalogue filters")
    if not explicit and not (filters or all_exposures):
        raise ValueError("Select --expnum/--mjd/--tileid/other filters, --all-exposures, or explicit INPUTS")
    if max_exposures is not None and max_exposures < 1:
        raise ValueError("--max-exposures must be >= 1")
    context = {}
    if explicit:
        exposures = []
        for path in inputs:
            path = Path(path).expanduser().absolute()
            if defer_headers:
                match = re.fullmatch(r"lvmCFrame-(\d+)\.fits(?:\.gz)?", path.name)
                if not match:
                    raise ValueError(f"Input must be an lvmCFrame FITS, got {path}")
                exposures.append(Exposure(path, int(match[1]), -1, -1, "", "", deferred=True))
                continue
            if not path.is_file() and missing_input == "skip":
                # Unknown header identities use -1; retain each skipped path in run records.
                match = re.fullmatch(r"lvmCFrame-(\d+)\.fits(?:\.gz)?", path.name)
                exposures.append(Exposure(path, int(match[1]) if match else -1, -1, -1,
                                          "", "", status="skipped_input",
                                          error=f"Local CFrame unavailable: {path}"))
            else:
                exposures.append(exposure_from_file(path))
    else:
        root, catalogue = paths(sas_base_dir, cframe_root, drpall)
        drp_version = catalogue_version(catalogue)
        context = dict(cframe_root=str(root), drpall=str(catalogue))
        exposures = _catalogue_exposures(catalogue, root, drp_version, selectors,
                                         exptime, catalog_fluxcal, all_exposures)
    unique = {}
    for item in exposures:
        key = ("exposure", item.expnum) if item.deferred else (
            ("skipped", str(item.input_path)) if item.status == "skipped_input" else item.identity)
        previous = unique.get(key)
        if previous is not None and previous.input_path != item.input_path:
            raise ValueError(f"Conflicting paths for exposure identity {item.identity}")
        unique[key] = item
    selected = sorted(unique.values(), key=(lambda v: (v.expnum, str(v.input_path))) if explicit
                      else (lambda v: (*v.identity, str(v.input_path))))
    if not selected:
        raise ValueError("The selection contains no exposures")
    return selected[:max_exposures] if max_exposures else selected, context


def scientific_implementation():
    """Digest of the code and of the tables in use: ``data/`` and ``context/``, not the context cache.

    Reads every table when the version has no SHA256SUMS: compute it once per run and pass it to ``make_plan``.
    """
    base = PACKAGE
    not_scientific = {base / "cli.py", base / "sky_model.py", *(base / "subtraction/block" / f"{name}.py" for name in (
        "batch", "planning", "resources", "options", "_worker", "__main__"))}
    digest = hashlib.sha256()
    for path in sorted(base.rglob("*.py")):
        if "tests" in path.parts or "__pycache__" in path.parts:
            continue
        if path in not_scientific:
            continue
        digest.update(str(path.relative_to(base)).encode())
        digest.update(path.read_bytes())
    data = locations.data_root()
    digest.update((data / "lsf/manifest.json").read_bytes())
    bundle = data / "bundle_manifest.json"
    if bundle.is_file():
        digest.update(bundle.read_bytes())
    # The manifests do not name every table (sensitivity, geomag, zodiacal light), so the file sums are added.
    for directory in (data, locations.context_dir()):
        digest.update("\n".join(table_sums(directory)).encode())
    return digest.hexdigest()


def _check_state(seed, item, input_stat):
    import numpy as np
    from astropy.io import fits

    required = {"MED_COEF", "MED_LABELS", "ML_COEF", "MED_LSF_COEF", "RENDER_META",
                "LSF_FIBERS", "SLITMAP", "WAVE", "SKYML_META"}
    with fits.open(seed, memmap=True) as saved, fits.open(item.input_path, memmap=True) as source:
        if not required.issubset({h.name for h in saved}):
            raise ValueError(f"Saved state needs compact SkyML median/ML extensions: {seed}")
        provenance = read_metadata(saved)
        if provenance.get("input_stat") is not None:
            matches = provenance["input_stat"] == input_stat
        else:
            # A snapshot without file size and time is identified by the hash of its input.
            matches = provenance.get("input_sha256") == file_sha256(item.input_path)
        if not matches:
            raise ValueError(f"Saved state belongs to a different CFrame: {seed}")
        if (not np.array_equal(saved["WAVE"].data, source["WAVE"].data)
            or not np.array_equal(saved["SLITMAP"].data["fiberid"], source["SLITMAP"].data["fiberid"])):
            raise ValueError(f"Saved-state wavelength/fiber identities differ: {seed}")


def verify_product(item):
    from astropy.io import fits

    from lvmskyml.subtraction.product import SHARED_ORDER

    optional = {"GAIA_SOURCES", "FIT_LSF_HISTORY"}
    required = (set(SHARED_ORDER) - optional) | {
        "BLOCK_LSF_COEF", "BLOCK_LSF_META", "BLOCK_SLIT_KNOTS", "BLOCK_WAVE_KNOTS",
        "SKY_FIBER_COEF", "SKYML_META",
    }
    with fits.open(item.output, memmap=True) as hdus:
        if not required.issubset({h.name for h in hdus}) or hdus[0].header.get("SKYMETH") != "skyml-block":
            raise ValueError(f"Existing destination is not a complete block product: {item.output}")
        if read_metadata(hdus).get("cli_run", {}).get("fingerprint") != item.fingerprint:
            raise ValueError(f"Existing product has a different/absent CLI scientific fingerprint: {item.output}")
        shape = hdus["FLUX"].shape
        if any(hdus[n].shape != shape for n in ("IVAR", "MASK", "LSF", "SKY")):
            raise ValueError(f"Existing spectral array dimensions disagree: {item.output}")
        if any(h.verify_checksum() != 1 or h.verify_datasum() != 1 for h in hdus):
            raise ValueError(f"Existing FITS checksum validation failed: {item.output}")


def prepare_exposure(item, model, *, seed=None, implementation=None, on_existing="error"):
    """Resolve actual state mode and fingerprint without loading numerical models."""
    from lvmskyml.subtraction.settings import SETTINGS
    from lvmskyml.subtraction.product import file_identity

    validate_model(model)
    if on_existing not in ("error", "skip", "overwrite"):
        raise ValueError("--on-existing must be error, skip or overwrite")
    item.overwrite = on_existing == "overwrite"
    if item.output == item.input_path:
        raise ValueError("Output must not be the input")
    if item.output.exists() and on_existing == "error":
        raise FileExistsError(f"Output exists: {item.output}; use --on-existing skip or --on-existing overwrite")
    if not item.input_path.is_file():
        raise FileNotFoundError(item.input_path)
    input_stat = file_identity(item.input_path)
    item.seed = Path(seed).expanduser().resolve() if seed else None
    item.state_mode = "reuse explicitly selected state" if seed else "compute state in memory"
    state_stat = None
    ensemble_stat = None
    if item.seed is not None:
        if item.seed == item.output:
            raise ValueError("Saved state and output must differ")
        _check_state(item.seed, item, input_stat)
        state_stat = file_identity(item.seed)
    else:
        if not model.get("ensemble"):
            raise ValueError(f"--ml-model-file (alias --ensemble) is required for exposure {item.expnum} computing state anew")
        ensemble = Path(model["ensemble"]).expanduser().resolve()
        ensemble_stat = file_identity(ensemble)
    gaia_stat = None
    if item.seed is None and model.get("gaia_dir"):
        gaia = Path(model["gaia_dir"]).expanduser().resolve() / f"lvmGAIA-fibers-{item.expnum:08d}.fits"
        if gaia.is_file():
            gaia_stat = file_identity(gaia)
    scientific = {name: model[name] for name in DEFAULTS if name != "keep_preparation"}
    fingerprint = dict(input_stat=input_stat, state_stat=state_stat,
                       ensemble_stat=ensemble_stat, gaia_cache_stat=gaia_stat,
                       block_settings=scientific, settings=SETTINGS.asdict(),
                       implementation_sha256=implementation or scientific_implementation())
    if item.seed is None:  # an absent [O I] model adds no key
        fingerprint |= {f"{name}_stat": file_identity(Path(model[name]).expanduser().resolve())
                        for name in ("oi_model", "oi_model_no_field") if model.get(name)}
    if model.get("bubble_qa") is False and item.seed is None:  # the product has no flag
        fingerprint["bubble_qa"] = False
    item.fingerprint = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    if item.output.exists() and on_existing == "skip":
        verify_product(item)
        item.status = "reused"
    return item


NAME_TAG = "skyml-block"  # default tag of the final file name lvmSFrame-TAG-EXPNUM.fits


def output_name(expnum, name_tag=None):
    """Final file name lvmSFrame-TAG-EXPNUM.fits (TAG default 'skyml-block'; e.g. 'skyml-block-oi')."""
    return f"lvmSFrame-{name_tag or NAME_TAG}-{int(expnum):08d}.fits"


_VERSION_WARNED = set()


def _warn_version(catalogue, header, path):
    """Warn once per (catalogue version, header DRPVER) pair; the run goes on."""
    if (catalogue, header) not in _VERSION_WARNED:
        _VERSION_WARNED.add((catalogue, header))
        logging.getLogger(__name__).warning(
            "Catalogue version %s and CFrame DRPVER %s differ (first: %s); MJD, exposure and tile agree, continuing; "
            "not repeated for other exposures", catalogue, header, path)


def make_plan(exposures, model, *, output_dir, flat_output=False, reuse_state_dir=None,
              on_existing="error", missing_input="error", defer=False, implementation=None, name_tag=None):
    output_dir = Path(output_dir).expanduser().resolve()
    validate_model(model)
    if defer:
        for item in exposures:
            item.overwrite = on_existing == "overwrite"
        return exposures
    implementation = implementation or scientific_implementation()
    destinations = set()
    for item in exposures:
        if item.status == "skipped_input" or item.deferred:
            continue
        relative = Path() if flat_output else Path(item.tilegroup, str(item.tileid), str(item.mjd))
        item.output = output_dir / relative / output_name(item.expnum, name_tag)
        if item.output in destinations:
            raise ValueError(f"Multiple exposures map to the same output: {item.output}")
        destinations.add(item.output)
    for item in exposures:
        if item.status == "skipped_input":
            continue
        if not item.input_path.is_file():
            if missing_input == "skip":
                item.status, item.error = "skipped_input", f"Local CFrame unavailable: {item.input_path}"
                continue
            raise FileNotFoundError(item.input_path)
        actual = exposure_from_file(item.input_path)
        if not item.deferred and actual.identity[1:] != item.identity[1:]:
            raise ValueError(f"Catalogue and CFrame identity disagree: {item.input_path}")
        if not item.deferred and actual.version != item.version:  # e.g. 1.4.0-alpha CFrames carry DRPVER = '1.3.2'
            _warn_version(item.version, actual.version, item.input_path)
        if item.deferred:
            item.version, item.mjd, item.expnum, item.tileid = actual.identity
            item.tilegroup = actual.tilegroup
            relative = Path() if flat_output else Path(item.tilegroup, str(item.tileid), str(item.mjd))
            item.output = output_dir / relative / output_name(item.expnum, name_tag)
            item.deferred = False
        seed = None
        if reuse_state_dir:
            relative = Path() if flat_output else Path(item.tilegroup, str(item.tileid), str(item.mjd))
            seed = Path(reuse_state_dir).expanduser().resolve() / relative / f"lvmSFrame-skyml-preparation-{item.expnum:08d}.fits"
        prepare_exposure(item, model, seed=seed, implementation=implementation, on_existing=on_existing)
    return exposures
