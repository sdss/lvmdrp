# encoding: utf-8
#
# provenance.py
#
# Records in the header of a product which master calibrations it was made with, and with which
# code each of them was made, so that a product made from calibrations of different ages can be traced

import datetime
import functools
import hashlib
import importlib.metadata
import os
import platform
import re

from astropy.io import fits
from astropy.table import Table

# four-letter names (at most) of the kinds of master in the header keywords IN<kind><camera>
INPUT_KINDS = {
    "MASK": "pixel mask",
    "BIAS": "bias",
    "DARK": "dark",
    "PFLT": "pixel flat",
    "NLIN": "non-linearity correction",
    "CENT": "fiber centroids",
    "WIDT": "fiber widths",
    "MODL": "fiber model",
    "ACOR": "fiber aperture correction",
    "WAVE": "wavelengths",
    "LSF": "LSF",
    "FLAT": "fiber flat",
}
_INPUT_KEY = re.compile(rf"^IN({'|'.join(INPUT_KINDS)})([BRZ][123]?)$")
_INPUT_VALUE = re.compile(r"^(?P<file>.*), lvmdrp (?P<lvmdrp>\S+), lvmcore (?P<lvmcore>\S+), "
                          r"made (?P<made>\S+), datasum (?P<datasum>\S+)$")

# environment variable with the drp command, read by the processes that the command starts
COMMAND_VARIABLE = "LVMDRP_COMMAND"
MAX_COMMAND_LENGTH = 1000

# packages whose versions are recorded, if installed
PACKAGES = ("numpy", "scipy", "astropy", "torch")


def header_versions(header):
    """Returns the lvmdrp and lvmcore commits in a header, 'unknown' if it has none

    Products made before the keyword LVMDRP existed have the lvmdrp commit in COMMIT.
    """
    def _value(*keys):
        for key in keys:
            value = header.get(key)
            if isinstance(value, str) and value.strip() and value.strip() != "None":
                return value.strip()
        return "unknown"
    return _value("LVMDRP", "COMMIT"), _value("LVMCORE")


@functools.lru_cache(maxsize=None)
def _describe_file(path, mtime_ns, size):
    """Returns the header value that describes a master (cached: `mtime_ns` and `size` tell files apart)"""
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as hdus:
        header = hdus[0].header
        lvmdrp, lvmcore = header_versions(header)
        made = header.get("DRPDATE")
        # files without DRPDATE were written before the DRP wrote DATASUM: theirs, if any, is inherited
        # from the raw frame, so it is computed from the data
        datasum = (made and header.get("DATASUM")) or hdus[0].add_datasum()
    if not made:
        made = datetime.datetime.fromtimestamp(mtime_ns / 1e9, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    parts = [p for p in os.path.dirname(os.path.abspath(path)).split(os.sep) if p != "calib"]
    name = f"{parts[-1]}/{os.path.basename(path)}" if parts and parts[-1] else os.path.basename(path)
    return f"{name}, lvmdrp {lvmdrp}, lvmcore {lvmcore}, made {made}, datasum {datasum}"


def record_input(header, kind, camera, path):
    """Records in a header a master calibration that was used

    Sets the keyword IN<kind><camera>, for example INBIASB1, or INFLATB for a master of a whole
    channel. Its value names the file (with its epoch), the lvmdrp and lvmcore commits it was
    made with, when it was made, and the FITS checksum of its data (DATASUM), which shows
    whether the file was replaced since.

    Args:
        header: an astropy.io.fits.Header, changed in place.
        kind: one of INPUT_KINDS.
        camera: camera (b1) or channel (b).
        path: the file; nothing is recorded if it is None or does not exist.

    Returns:
        The same header.
    """
    if kind not in INPUT_KINDS:
        raise ValueError(f"unknown kind of master '{kind}', not in {', '.join(INPUT_KINDS)}")
    if header is None or not path or not os.path.isfile(path):
        return header
    stat = os.stat(path)
    header[f"IN{kind}{camera.upper()}"] = _describe_file(os.path.realpath(path), stat.st_mtime_ns, stat.st_size)
    return header


def read_inputs(header):
    """Returns the masters recorded in a header (:func:`record_input`)

    Returns:
        A table with one row per master and the columns kind, camera, file, lvmdrp, lvmcore,
        made and datasum.
    """
    names = ["kind", "camera", "file", "lvmdrp", "lvmcore", "made", "datasum"]
    rows = []
    for key in dict.fromkeys(header.keys()):
        match = _INPUT_KEY.match(key)
        value = _INPUT_VALUE.match(str(header[key])) if match else None
        if value:
            rows.append((list(INPUT_KINDS).index(match[1]), match[2].lower(), INPUT_KINDS[match[1]], value))
    rows.sort(key=lambda r: r[:2])
    return Table(rows=[(kind, camera, *(v[n] for n in names[2:])) for _, camera, kind, v in rows],
                 names=names, dtype=[str] * len(names))


def set_command(argv):
    """Keeps the command of this run, for the headers of what it and its child processes write"""
    argv = [os.path.basename(str(argv[0])), *map(str, argv[1:])] if argv else []
    command = " ".join(argv).encode("ascii", "replace").decode()
    command = "".join(c if c.isprintable() else " " for c in command)
    if len(command) > MAX_COMMAND_LENGTH:
        command = command[:MAX_COMMAND_LENGTH - 4] + " ..."
    os.environ[COMMAND_VARIABLE] = command


@functools.lru_cache(maxsize=None)
def software_versions():
    """Returns the versions of Python and of the main packages, for example 'python 3.12.8, numpy 2.1.3'"""
    versions = [f"python {platform.python_version()}"]
    for package in PACKAGES:
        try:
            versions.append(f"{package} {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            continue
    return ", ".join(versions)


@functools.lru_cache(maxsize=None)
def user_configuration():
    """Returns the user's own configuration file that changes lvmdrp.yaml, with its MD5, or 'none'"""
    from lvmdrp import config
    path = getattr(config, "_CONFIG_FILE", None)
    base = getattr(config, "_BASE_CONFIG_FILE", None)
    if not path or not os.path.isfile(path) or (base and os.path.isfile(base) and os.path.samefile(path, base)):
        return "none"
    with open(path, "rb") as f:
        digest = hashlib.md5(f.read()).hexdigest()
    home = os.path.expanduser("~") + os.sep
    path = os.path.abspath(path)
    return f"{path.replace(home, '~' + os.sep, 1)}, md5 {digest}"


def record_run(header):
    """Records in a header how the product was made: date, command, configuration and software versions"""
    header["DRPDATE"] = (datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"), "UTC this file was written")
    command = os.getenv(COMMAND_VARIABLE)
    if command:
        header["DRPCMD"] = command
    else:
        header.remove("DRPCMD", ignore_missing=True)
    header["USERCFG"] = user_configuration()
    header["SOFTWARE"] = software_versions()
    return header


def set_files(set_dir):
    """Returns with which code each file of a calibration set was made

    Args:
        set_dir: the calibration set, with one directory per epoch.

    Returns:
        A table with one row per FITS file and the columns epoch, kind, camera, lvmdrp, lvmcore,
        made and file. The epoch is '' for files outside of the epoch directories, and made is
        the time of the file if its header has no DRPDATE.
    """
    rows = []
    for folder in sorted(os.listdir(set_dir)):
        if not (folder.isdigit() or folder in ("fluxcal", "geocoronal", "pixelmasks")):
            continue
        for name in sorted(os.listdir(os.path.join(set_dir, folder))):
            path = os.path.join(set_dir, folder, name)
            # the list of problems of an epoch is about its masters, and not one of them
            if not name.endswith(".fits") or name.startswith("lvm-mproblems-") or not os.path.isfile(path):
                continue
            try:
                header = fits.getheader(path)
            except OSError:
                header = fits.Header()
            made = header.get("DRPDATE") or datetime.datetime.fromtimestamp(
                os.path.getmtime(path), datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
            match = re.match(r"^lvm-m(\w+)-([brz]\d?)\.fits$", name)
            kind, camera = match.groups() if match else (folder, "")
            rows.append((folder if folder.isdigit() else "", kind, camera, *header_versions(header), made, f"{folder}/{name}"))
    names = ["epoch", "kind", "camera", "lvmdrp", "lvmcore", "made", "file"]
    return Table(rows=rows or None, names=names, dtype=[str] * len(names))


def summarize_set(files):
    """Returns the commits used for each kind of file of a calibration set (:func:`set_files`)

    Returns:
        A table with one row for each kind and pair of commits, and the columns kind, lvmdrp,
        lvmcore, files, epochs, first and last (days the files were made).
    """
    groups = {}
    for row in files:
        groups.setdefault((row["kind"], row["lvmdrp"], row["lvmcore"]), []).append(row)
    rows = []
    for key, members in sorted(groups.items()):
        made = sorted(r["made"][:10] for r in members)
        rows.append((*key, len(members), len({r["epoch"] for r in members if r["epoch"]}), made[0], made[-1]))
    return Table(rows=rows or None, names=["kind", "lvmdrp", "lvmcore", "files", "epochs", "first", "last"],
                 dtype=[str, str, str, int, int, str, str])
