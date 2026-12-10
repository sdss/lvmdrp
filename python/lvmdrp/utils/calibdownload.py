# encoding: utf-8
#
# calibdownload.py
#
"""Downloading master calibrations from the Utah SAS into the calibration directory in use.

``drp get-calibs`` uses sdss_access, whose path for the masters (``lvm_calib``) is built from
$LVM_MASTER_DIR. Creating ``Access()`` sets the sdss tree up again, which resets $LVM_MASTER_DIR to
``$SAS_BASE_DIR/sdsswork/lvm/sandbox/calib``, so the download used to go to (and come from) that
directory whatever calibration directory was chosen. Here the chosen directory is set again after
``Access()`` is made, so that a calibration set such as ``sandbox/calib_2.0.0dev`` is downloaded
from the same path at Utah into the same path here.

The local copy can also be compared with Utah: an epoch folder that is here but no longer at Utah
(a removed or replaced epoch) would otherwise stay, and be chosen by reductions of later exposures.
"""

import os
import re
import shutil

from lvmdrp.core.constants import configured_calib_dir, get_masters_dir

# files outside the epoch folders that every download includes (kind, folder)
STELLAR_MODELS = (
    'odels_ambre',
    'odels_AMBRE_for_LVM_3000_11000',
    'odel_transmission_Palace_SkyModel_step0.2',
    'any_Gaia_stars_5-9_ftype_v4',
)

_EPOCH_FILE = re.compile(r'(?:^|/)(\d+)/[^/]+$')


def download_dir(calib_dir=None, config=None):
    """Returns the calibration directory to download into.

    The order is that of every ``drp`` command: `calib_dir` (``--calib-dir``), then ``calib_dir`` in
    lvmdrp.yaml, then $LVM_MASTER_DIR. The directory need not exist yet. It must be inside
    $SAS_BASE_DIR, because the files are taken from the same path below the SAS root at Utah.

    Args:
        calib_dir: the directory given on the command line, or None.
        config: the lvmdrp configuration; default: ``lvmdrp.config``.

    Returns:
        The absolute path.

    Raises:
        ValueError: if no directory is set, or if it is not inside $SAS_BASE_DIR.
    """
    target = calib_dir or configured_calib_dir(config) or get_masters_dir()
    if not target:
        raise ValueError('no calibration directory: give --calib-dir, or set calib_dir in lvmdrp.yaml '
                         'or $LVM_MASTER_DIR')
    target = os.path.abspath(os.path.expanduser(target))
    sas = os.getenv('SAS_BASE_DIR')
    if not sas or os.path.commonpath([target, os.path.abspath(sas)]) != os.path.abspath(sas):
        raise ValueError(f'calibration directory {target} is not inside $SAS_BASE_DIR ({sas}): the files are '
                         'downloaded from the same path below the SAS root at Utah')
    return target


def add_calib_files(access, calib_dir, kind='*', mjd='*', camera='*'):
    """Adds the calibration files to an sdss_access ``Access``, for `calib_dir`.

    Sets $LVM_MASTER_DIR to `calib_dir` first (``Access()`` resets it), then adds the stellar
    models, the pixel masks and flats of `camera`, and the masters of `kind`, `mjd` and `camera`.

    Args:
        access: an ``sdss_access.Access``, already set to remote.
        calib_dir: the calibration directory (from :func:`download_dir`).
        kind: the kind of master, e.g. ``bias`` (without the leading m), or ``*``.
        mjd: the epoch folder, or ``*``.
        camera: the camera, e.g. ``b1`` or ``b*``, or ``*``.
    """
    os.environ['LVM_MASTER_DIR'] = calib_dir
    for model in STELLAR_MODELS:
        access.add('lvm_calib', kind=model, mjd='stellar_models', camera='all')
    access.add('lvm_calib', kind='pix*', mjd='pixelmasks', camera=camera)
    access.add('lvm_calib', kind=kind, mjd=mjd, camera=camera)


def local_epochs(calib_dir):
    """Returns the epoch folders (names made of digits only) in `calib_dir`, as a set of strings."""
    if not os.path.isdir(calib_dir):
        return set()
    return {d for d in os.listdir(calib_dir) if d.isdigit() and os.path.isdir(os.path.join(calib_dir, d))}


def remote_epochs(locations):
    """Returns the epoch folders found in a list of remote file locations, as a set of strings.

    Args:
        locations: the ``location`` of each file of an sdss_access stream listing, e.g.
            ``lvm/sandbox/calib/60465/lvm-mbias-b1.fits``.
    """
    epochs = set()
    for loc in locations:
        m = _EPOCH_FILE.search(loc)
        if m:
            epochs.add(m.group(1))
    return epochs


def compare_epochs(calib_dir, remote):
    """Compares the epoch folders here with those at Utah.

    Args:
        calib_dir: the local calibration directory.
        remote: the epoch folders at Utah (from :func:`remote_epochs`).

    Returns:
        (only_here, only_remote): sorted lists. Folders only here are no longer at Utah; folders only
        at Utah have not been downloaded.
    """
    here = local_epochs(calib_dir)
    return sorted(here - set(remote)), sorted(set(remote) - here)


def remove_epochs(calib_dir, epochs):
    """Removes epoch folders from `calib_dir`. Only names made of digits are accepted.

    Returns:
        The paths removed.
    """
    removed = []
    for e in epochs:
        if not str(e).isdigit():
            raise ValueError(f'{e} is not an epoch folder')
        path = os.path.join(calib_dir, str(e))
        if os.path.islink(path):
            os.remove(path)
        elif os.path.isdir(path):
            shutil.rmtree(path)
        else:
            continue
        removed.append(path)
    return removed
