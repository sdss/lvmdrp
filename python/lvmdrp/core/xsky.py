# encoding: utf-8
#
"""Run lvmskyml's machine-learning sky subtraction (SkyML) for lvmdrp.

lvmdrp carries an unmodified copy of lvmskyml (https://github.com/sdss/lvmskyml) in
``external/lvmskyml`` (see ``external/sync_lvmskyml.py``).  This module runs
lvmskyml's own sky subtraction on an lvmCFrame and reads back what
``functions/skyMethod.py`` needs to write the SFrame.

The trained models, lvmskyml's data tables and the atmospheric context of the training
exposures are in a sky-data directory, by default ``<calibration
directory>/sky_models/<version>/``.  What lvmskyml downloads or computes for new
exposures goes to two caches: the Gaia cache of lvmdrp (``LVM_GAIA_CACHE_DIR``) and
``skyml_cache`` (:func:`lvmdrp.core.constants.get_skyml_cache_dir`), whose place is given to
lvmskyml as ``LVMSKY_CACHE_DIR``: its own default is inside ``sandbox/calib``.

lvmskyml runs as its own command (``python -m lvmskyml single``) in a child process: its
fiber-fit workers need one native (BLAS/OpenMP) thread each, which can only be set
before numpy is imported, and numpy is already loaded in the DRP.
"""

import hashlib
import os
import pathlib
import re
import subprocess
import sys

import numpy as np
import yaml
from astropy.io import fits

from lvmdrp import log
from lvmdrp.core import extinction, skygaia
from lvmdrp.core.constants import get_masters_dir, get_skyml_cache_dir
from lvmdrp.core.fluxcal import GaiaUnavailable


# name of lvmskyml's product (it requires this prefix)
PRODUCT_NAME = "lvmSFrame-skyml-block-{expnum:08d}.fits"
# largest relative difference allowed between the sky-telescope rows lvmskyml used and the
# ones expected from its airmass convention (they agree to float32 rounding)
AIRMASS_TOLERANCE = 1e-3


class XSkyError(Exception):
    """The lvmskyml sky subtraction cannot run for this exposure."""


def lvmskyml_source():
    """Return where the copy of lvmskyml is from, from its SOURCE file, as a dict."""
    info = {}
    source = skygaia.LVMSKYML_DIR / "SOURCE"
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


def failure_reason(output):
    """Return why an lvmskyml run failed, from what it printed, on one line.

    lvmskyml prints ordinary messages after its traceback, so the last lines need not hold the
    error.  This takes the last traceback, with those it was raised from: the first error is the
    cause and comes first, then the error lvmskyml made of it.  Without a traceback it is the
    last five lines.
    """
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", output)
    chain = []
    for part in re.split(r"^Traceback \(most recent call last\):$", text, flags=re.M)[:0:-1]:
        if chain and not re.search(r"^(The above exception was the direct cause|During handling of the above)",
                                   part, flags=re.M):
            break  # an earlier error, that lvmskyml dealt with
        error = re.search(r"^[A-Za-z_][\w.]*(?::.*)?$", part, flags=re.M)
        if error:
            chain.append(error.group().strip())
    if not chain:
        return " | ".join([line.strip() for line in text.splitlines() if line.strip()][-5:])
    cause, last = chain[-1], chain[0]
    return cause if cause == last else f"{cause} [then {last}]"


def run_skyml(in_cframe, out_product, data_dir, jobs=4, gaia_dir=None):
    """Run lvmskyml's sky subtraction on ``in_cframe``, writing its product to ``out_product``.

    The Gaia stars in the fibers are put in the Gaia cache first (:mod:`lvmdrp.core.skygaia`),
    unless ``gaia_dir`` has lvmskyml's per-fiber tables.

    The product must be named ``PRODUCT_NAME``; an existing one is replaced.  Raises
    XSkyError when lvmskyml or the sky-data directory is missing, or when lvmskyml fails.
    """
    data_dir = pathlib.Path(data_dir)
    if not (data_dir / "data" / "bundle_manifest.json").is_file():
        raise XSkyError(f"no lvmskyml data bundle in {data_dir / 'data'}")
    if not (data_dir / "model.pt").is_file():
        raise XSkyError(f"no sky model {data_dir / 'model.pt'}")
    if not gaia_dir:
        try:
            skygaia.cache_fiber_stars(in_cframe)
        except GaiaUnavailable as e:
            raise XSkyError(f"no Gaia stars for the sky subtraction; reduce this exposure again later: {e}") from e

    out_product = pathlib.Path(out_product).resolve()
    out_product.parent.mkdir(parents=True, exist_ok=True)
    out_product.unlink(missing_ok=True)  # so that a failed run cannot leave an old product
    # --sky-model takes the models, the tables and the context from this directory only
    command = [sys.executable, "-m", "lvmskyml", "--sky-model", str(data_dir.resolve()),
               "single", str(pathlib.Path(in_cframe).resolve()),
               "--output", str(out_product), "--nproc", str(jobs)]
    if gaia_dir:
        command += ["--gaia-dir", str(gaia_dir)]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(skygaia.LVMSKYML_DIR / "src"), env.get("PYTHONPATH")) if p)
    env["LVMSKY_CACHE_DIR"] = get_skyml_cache_dir()
    env.setdefault("MPLBACKEND", "Agg")
    env["NO_COLOR"] = "1"  # plain text in lvmskyml's messages and tracebacks
    log.info(f"running lvmskyml {lvmskyml_source().get('commit', '')[:8] or '(unknown commit)'} "
             f"with {data_dir} on {jobs} processes")
    result = subprocess.run(command, env=env, cwd=out_product.parent,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in result.stdout.splitlines():
        log.debug(f"lvmskyml: {line}")
    if result.returncode != 0 or not out_product.is_file():
        raise XSkyError(f"lvmskyml failed (exit {result.returncode}): {failure_reason(result.stdout)}")
    return out_product


def read_skyml(product):
    """Return the sky-subtracted flux, sky, IVAR and MASK of an lvmskyml product, and the
    airmass convention of its sky-telescope rows (``skyext``: "own" or "drp")."""
    with fits.open(product) as hdul:
        skyml = {name.lower(): np.array(hdul[name].data) for name in ("FLUX", "SKY", "IVAR", "MASK")}
        skyml["skyext"] = str(hdul[0].header.get("SKYEXT", "DRP")).strip().lower()
    return skyml


def to_science_airmass(skyml, flux, header, slitmap, wave):
    """Take lvmskyml's sky and IVAR to the units of the frame it was given.

    lvmskyml is given a frame with every row at the Science airmass.  For a model trained
    on sky-telescope rows corrected at their own airmass (``skyext`` "own"), it multiplies
    the SkyE and SkyW rows by ``10**(0.4 k (X_own - X_sci))`` before it uses them, and its
    SKY and IVAR are in those units; this takes them back.  The telluric correction is not
    changed by lvmskyml.

    That lvmskyml did use this factor is checked on its product, whose FLUX + SKY is the
    frame as it used it, so that a change of its convention cannot go unnoticed.

    Args:
        skyml: the product, as read by :func:`read_skyml`; its sky and ivar are changed.
        flux: the flux of the frame lvmskyml was given.
        header: the header of that frame.
        slitmap: the slit map.
        wave: the wavelengths in Angstroms.

    Raises:
        XSkyError: the sky-telescope rows are not in the expected units.
    """
    if skyml["skyext"] not in ("own", "drp"):
        raise XSkyError(f"unknown airmass convention SKYEXT={skyml['skyext']!r} in the lvmskyml product")
    factor = np.ones(np.shape(skyml["sky"]))
    if skyml["skyext"] == "own":
        secz = extinction.row_airmasses(header, slitmap, standards={})
        k = extinction.extinction_curve(wave)
        factor = 10 ** (0.4 * k[None, :] * (secz[:, None] - float(header["SCIAM"])))

    telescope = np.char.strip(np.asarray(slitmap["telescope"]).astype(str))
    used, expected = skyml["flux"] + skyml["sky"], flux * factor
    for tel in ("SkyE", "SkyW"):
        rows = telescope == tel
        good = rows[:, None] & np.isfinite(used) & np.isfinite(expected) & (expected > 0)
        if not good.any():
            continue
        difference = np.median(np.abs(used[good] / expected[good] - 1))
        if difference > AIRMASS_TOLERANCE:
            raise XSkyError(f"the {tel} rows lvmskyml used differ by {difference:.1%} from the airmass "
                            f"convention expected (SKYEXT={skyml['skyext'].upper()})")
    skyml["sky"] = skyml["sky"] / factor
    skyml["ivar"] = skyml["ivar"] * factor**2


# the extensions of lvmskyml's product that repeat the CFrame or the SFrame; the copy kept in
# ancillary/ leaves them out (about 415 of 430 MB) and keeps what is lvmskyml's own: the fit details
REPEATED_EXTENSIONS = ("FLUX", "IVAR", "MASK", "WAVE", "LSF", "SKY", "FLUXCAL_STD", "FLUXCAL_SCI",
                       "FLUXCAL_MOD", "SLITMAP")


def read_fit_quality(product):
    """Return the reduced chi2 of lvmskyml's median-sky fit for each telescope ({} if not recorded).

    Taken from the MED_QA table of the product: {telescope: reduced chi2}, for the fits whose
    status is 'Solved'.
    """
    with fits.open(product) as hdul:
        if "MED_QA" not in hdul:
            return {}
        qa = hdul["MED_QA"].data
        return {str(t).strip(): float(c) for t, s, c in zip(qa["telescope"], qa["fit_status"], qa["reduced_chi2"])
                if str(s).strip() == "Solved" and np.isfinite(c)}


# the quality cards of lvmskyml's product that the SFrame header repeats, with their comments
QUALITY_CARDS = {
    "SKYMLREL": "lvmskyml quality flags (bits, 0 = none)",
    "GAIAFB": "too few star-free fibers for a median",
    "BUBBLE": "plasma bubble nearby: 1 yes, 0 no, -1 unknown",
    "OI63SRC": "[O I] 6300 from oi-model[-nofield] or skyml",
    "CTXSUBS": "substitutes for missing outside data",
}


def read_quality_cards(product):
    """Return the quality cards of lvmskyml's product, {keyword: (value, comment)}, for those it has.

    ``SKYMLREL`` holds the bits of ``lvmskyml.decomposition.reliability``: values below 65536
    are errors, larger ones warnings.
    """
    header = fits.getheader(product)
    return {key: (header[key], comment) for key, comment in QUALITY_CARDS.items() if key in header}


# the errors lvmskyml can report for a prediction (bits of SKYMLREL below 65536)
ERROR_FLAGS = {4: "the predicted diffuse continuum is zero", 32: "the nearest sky telescope is not usable"}


def reported_errors(cards):
    """Return the errors lvmskyml reports for its sky in SKYMLREL, as text ('' if there are none).

    Warnings (bits from 65536 on), a product without the card and the value -1 (not determined)
    are no errors.
    """
    flags = int(cards.get("SKYMLREL", (0, ""))[0])
    if flags <= 0:
        return ""
    bits = [1 << i for i in range(16) if flags & (1 << i)]
    return "; ".join(ERROR_FLAGS.get(bit, f"error flag {bit}") for bit in bits)


def slim_product(product):
    """Rewrite lvmskyml's product without the extensions that repeat the CFrame or SFrame.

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
