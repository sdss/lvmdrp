# encoding: utf-8
#
"""Run lvmsky's machine-learning sky subtraction (SkyML) for lvmdrp.

The lvmsky code is kept as an unmodified copy in ``lvmdrp/external/lvmsky``
(see ``lvmdrp.external.sync_lvmsky``); this module is the only part of lvmdrp
that imports it.  It runs lvmsky's own sky subtraction on an lvmCFrame and
reads back what ``functions/skyMethod.py`` needs to write the SFrame.

The lvmsky data bundle and the trained model are in a sky-data directory, by
default ``<calibration directory>/sky_models/<version>/``, holding ``model.pt``
and the bundle in ``data/``.  lvmsky finds the bundle through
``LVMSKY_DATA_ROOT`` and keeps its solar-activity table (downloaded from GFZ,
refreshed weekly) in ``LVMSKY_SOLAR_ACTIVITY_DIR``, by default
``~/.cache/lvmsky/solar_activity``.

lvmsky runs as its own command (``python -m skysub.sky_subtraction``, or
``python -m skysub.sky_subtraction_block`` for the method that fits the line-spread
function on the sky fibers) in a child process, as lvmsky's command line does it: its fiber-fit workers need
one native (BLAS/OpenMP) thread each, which can only be set before numpy is
imported, and numpy is already loaded in the DRP.
"""

import hashlib
import importlib.util
import os
import pathlib
import subprocess
import sys

import numpy as np
import yaml
from astropy.io import fits

from lvmdrp import log
from lvmdrp.core.constants import get_masters_dir


LVMSKY_DIR = pathlib.Path(__file__).resolve().parent.parent / "external" / "lvmsky"
DATA_ROOT_ENV = "LVMSKY_DATA_ROOT"
SOLAR_ENV = "LVMSKY_SOLAR_ACTIVITY_DIR"
DEFAULT_SOLAR_DIR = pathlib.Path.home() / ".cache" / "lvmsky" / "solar_activity"

# lvmsky's sky-subtraction programs, by lvmdrp sky method, and the names of their products
LVMSKY_MODULES = {"skyml": "skysub.sky_subtraction", "skyml-block": "skysub.sky_subtraction_block"}
PRODUCT_NAMES = {"skyml": "lvmSFrame-skyml-{expnum:08d}.fits",
                 "skyml-block": "lvmSFrame-skyml-block-{expnum:08d}.fits"}


class XSkyError(Exception):
    """The lvmsky sky subtraction cannot run for this exposure (the caller falls back)."""


def lvmsky_source():
    """Return the provenance of the lvmsky copy, from its SOURCE file, as a dict."""
    info = {}
    source = LVMSKY_DIR / "SOURCE"
    if source.exists():
        for line in source.read_text().splitlines():
            key, sep, value = line.partition(":")
            if sep and key.strip() in ("repository", "ref", "commit", "commit date"):
                info[key.strip()] = value.strip()
    return info


def sky_data_dir(version=None, path=None):
    """Return the sky-data directory: ``path`` if given, else ``sky_models/<version>``
    in the calibration directory in use."""
    if path:
        return pathlib.Path(path).expanduser().resolve()
    if not version:
        raise XSkyError("no sky_model_version or sky_data_dir configured")
    masters = get_masters_dir()
    if not masters:
        raise XSkyError("no calibration directory (LVM_MASTER_DIR) set")
    return pathlib.Path(masters) / "sky_models" / version


def model_sha256(data_dir):
    """Return the SHA-256 of the sky-data directory's ``model.pt``, checked against its
    ``MANIFEST.yaml``.

    Raises XSkyError if the model is missing or its checksum differs from the one the
    manifest records (a version directory is never changed); without a manifest the
    checksum is only logged.
    """
    data_dir = pathlib.Path(data_dir)
    model = data_dir / "model.pt"
    if not model.is_file():
        raise XSkyError(f"no sky model {model}")
    digest = hashlib.sha256()
    with open(model, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    sha = digest.hexdigest()
    manifest = data_dir / "MANIFEST.yaml"
    if not manifest.is_file():
        log.warning(f"no {manifest}: the model's checksum {sha} cannot be checked")
        return sha
    expected = ((yaml.safe_load(manifest.read_text()) or {}).get("model") or {}).get("sha256")
    # YAML reads a checksum of digits only as a number
    expected = None if expected is None else str(expected).zfill(64)
    if expected and expected != sha:
        raise XSkyError(f"model.pt differs from the checksum MANIFEST.yaml records "
                        f"({sha[:12]}... vs {expected[:12]}...) in {data_dir}")
    if not expected:
        log.warning(f"{manifest} records no model checksum")
    return sha


THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS")


def _environment(data_root):
    """Return the environment of the lvmsky process: data bundle, solar-activity cache,
    the lvmsky copy on the path and one native thread per worker."""
    env = dict(os.environ)
    current = env.get(DATA_ROOT_ENV)
    if current and pathlib.Path(current).resolve() != data_root.resolve():
        log.warning(f"{DATA_ROOT_ENV}={current} replaced by the sky-data directory's {data_root}")
    env[DATA_ROOT_ENV] = str(data_root)
    env.setdefault(SOLAR_ENV, str(DEFAULT_SOLAR_DIR))
    pathlib.Path(env[SOLAR_ENV]).mkdir(parents=True, exist_ok=True)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(LVMSKY_DIR), env.get("PYTHONPATH")) if p)
    env.update({name: "1" for name in THREAD_ENV})
    env.setdefault("MPLBACKEND", "Agg")
    env["NO_COLOR"] = "1"  # plain text in lvmsky's messages and tracebacks
    return env


def run_skyml(in_cframe, out_product, data_dir, jobs=4, gaia_dir=None, method="skyml"):
    """Run lvmsky's sky subtraction on ``in_cframe``, writing its product to ``out_product``.

    ``method`` is "skyml" (lvmsky's ``sky_subtraction``: the R and Z line-spread function
    fitted on every Science fiber) or "skyml-block" (``sky_subtraction_block``: fitted on
    the sky fibers, per spectrograph); the product name must be ``PRODUCT_NAMES[method]``.
    An existing ``out_product`` is replaced.  Raises XSkyError when the sky-data
    directory or PyTorch is missing, or when lvmsky fails.
    """
    if method not in LVMSKY_MODULES:
        raise ValueError(f"unknown lvmsky method {method!r}; choose from {tuple(LVMSKY_MODULES)}")
    data_dir = pathlib.Path(data_dir)
    data_root, model = data_dir / "data", data_dir / "model.pt"
    if not (data_root / "bundle_manifest.json").is_file():
        raise XSkyError(f"no lvmsky data bundle in {data_root}")
    if not model.is_file():
        raise XSkyError(f"no sky model {model}")
    if importlib.util.find_spec("torch") is None:
        raise XSkyError("PyTorch is not installed")

    out_product = pathlib.Path(out_product).resolve()
    out_product.parent.mkdir(parents=True, exist_ok=True)
    out_product.unlink(missing_ok=True)  # lvmsky never overwrites
    command = [sys.executable, "-m", LVMSKY_MODULES[method], str(pathlib.Path(in_cframe).resolve()),
               "--ensemble", str(model.resolve()), "--output", str(out_product), "--jobs", str(jobs)]
    if gaia_dir:
        command += ["--gaia-dir", str(gaia_dir)]
    log.info(f"running lvmsky {lvmsky_source().get('commit', '?')[:8]} {LVMSKY_MODULES[method]} "
             f"with {data_dir} on {jobs} processes")
    result = subprocess.run(command, env=_environment(data_root), cwd=out_product.parent,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in result.stdout.splitlines():
        log.debug(f"lvmsky: {line}")
    if result.returncode != 0 or not out_product.is_file():
        last = [line for line in result.stdout.splitlines() if line.strip()][-5:]
        raise XSkyError(f"lvmsky failed (exit {result.returncode}): " + " | ".join(last))
    return out_product


def read_skyml(product):
    """Return the sky-subtracted flux, sky, IVAR and MASK of an lvmsky product."""
    with fits.open(product) as hdul:
        return {name.lower(): np.array(hdul[name].data) for name in ("FLUX", "SKY", "IVAR", "MASK")}


# the extensions of lvmsky's product that repeat the CFrame or the SFrame; the copy kept in
# ancillary/ leaves them out (about 415 of 430 MB) and keeps what is lvmsky's own: the fit details
REPEATED_EXTENSIONS = ("FLUX", "IVAR", "MASK", "WAVE", "LSF", "SKY", "FLUXCAL_STD", "FLUXCAL_SCI",
                       "FLUXCAL_MOD", "SLITMAP")


def read_fit_quality(product):
    """Return the reduced chi2 of lvmsky's median-sky fit for each telescope ({} if not recorded).

    Taken from the MED_QA table of the product: {telescope: reduced chi2}, for the fits whose
    status is 'Solved'.
    """
    with fits.open(product) as hdul:
        if "MED_QA" not in hdul:
            return {}
        qa = hdul["MED_QA"].data
        return {str(t).strip(): float(c) for t, s, c in zip(qa["telescope"], qa["fit_status"], qa["reduced_chi2"])
                if str(s).strip() == "Solved" and np.isfinite(c)}


def slim_product(product):
    """Rewrite lvmsky's product without the extensions that repeat the CFrame or SFrame.

    Returns:
        The size of the new file in bytes.
    """
    product = pathlib.Path(product)
    tmp = product.with_name(product.name + ".tmp")
    with fits.open(product) as hdul:
        kept = fits.HDUList([hdu.copy() for hdu in hdul if hdu.name not in REPEATED_EXTENSIONS])
        kept.writeto(tmp, overwrite=True)
    os.replace(tmp, product)
    return product.stat().st_size
