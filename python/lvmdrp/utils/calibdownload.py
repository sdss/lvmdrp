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

The sky-model version the reductions use (``sky_model_version`` in lvmdrp.yaml) is downloaded too:
its directory ``sky_models/<version>/`` holds a checksum list of its files (``SHA256SUMS``), which is
downloaded first, so that exactly those files are fetched and then checked.

The local copy can also be compared with Utah: an epoch folder that is here but no longer at Utah
(a removed or replaced epoch) would otherwise stay, and be chosen by reductions of later exposures.
"""

import hashlib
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

# the sky-model versions used by the lvmskyml sky subtraction: <calib dir>/sky_models/<version>/, each with a
# checksum list of its files (as written by `sha256sum`), which tells get-calibs what to download and check
SKY_MODELS = 'sky_models'
SKY_CHECKSUMS = 'SHA256SUMS'
# where sky_model_version is in the configuration (lvmdrp.yaml)
SKY_CONFIG_SECTION = ('reduction_steps', 'science_reduction')

_EPOCH_FILE = re.compile(r'(?:^|/)(\d+)/[^/]+$')


def choose_download_dir(calib_dir=None, config=None):
    """Returns the calibration directory to download into, and which setting chose it.

    The order is that of every ``drp`` command: `calib_dir` (``--calib-dir``), then ``calib_dir`` in
    the configuration (lvmdrp.yaml, or a personal configuration file), then $LVM_MASTER_DIR. The
    directory need not exist yet. It must be inside $SAS_BASE_DIR, because the files are taken from
    the same path below the SAS root at Utah.

    Args:
        calib_dir: the directory given on the command line, or None.
        config: the lvmdrp configuration; default: ``lvmdrp.config``.

    Returns:
        (the absolute path, a description of the setting that chose it).

    Raises:
        ValueError: if no directory is set, or if it is not inside $SAS_BASE_DIR.
    """
    if calib_dir:
        target, how = calib_dir, 'given by --calib-dir'
    elif configured_calib_dir(config):
        target, how = configured_calib_dir(config), f'calib_dir in {configuration_source("calib_dir", config)}'
    else:
        target, how = get_masters_dir(), '$LVM_MASTER_DIR (calib_dir is empty)'
    if not target:
        raise ValueError('no calibration directory: give --calib-dir, or set calib_dir in lvmdrp.yaml '
                         'or $LVM_MASTER_DIR')
    target = os.path.abspath(os.path.expanduser(target))
    sas = os.getenv('SAS_BASE_DIR')
    if not sas or os.path.commonpath([target, os.path.abspath(sas)]) != os.path.abspath(sas):
        raise ValueError(f'calibration directory {target} is not inside $SAS_BASE_DIR ({sas}): the files are '
                         'downloaded from the same path below the SAS root at Utah')
    return target, how


def download_dir(calib_dir=None, config=None):
    """Returns the calibration directory to download into (see :func:`choose_download_dir`)."""
    return choose_download_dir(calib_dir, config)[0]


def configuration_source(key, config=None, section=None):
    """Says where a configuration value comes from: the package's lvmdrp.yaml or a personal file.

    The configuration is lvmdrp.yaml of the package, updated by a personal configuration file if
    there is one; a value that differs from the package's came from the personal file.

    Args:
        key: the configuration key, e.g. ``calib_dir``.
        config: the lvmdrp configuration; default: ``lvmdrp.config``.
        section: the keys of the section holding `key` (e.g. :data:`SKY_CONFIG_SECTION`), or None
            for the top level.

    Returns:
        ``lvmdrp.yaml`` or ``a personal configuration file``.
    """
    import yaml
    if config is None:
        from lvmdrp import config
    package_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'etc', 'lvmdrp.yaml')
    try:
        with open(package_file) as f:
            package = yaml.safe_load(f) or {}
    except OSError:
        return 'lvmdrp.yaml'
    package, config = config_section(package, section), config_section(config, section)
    return 'lvmdrp.yaml' if package.get(key) == (config or {}).get(key) else 'a personal configuration file'


def remote_dir(source, target):
    """The URL at Utah that a calibration directory is downloaded from.

    Args:
        source: the remote root of the download (an sdss_access stream's ``source``).
        target: the local calibration directory, inside $SAS_BASE_DIR.

    Returns:
        ``<source>/<path of target below $SAS_BASE_DIR>/``.
    """
    rel = os.path.relpath(target, os.path.abspath(os.getenv('SAS_BASE_DIR', '')))
    return f'{source.rstrip("/")}/{rel}/'


def file_states(paths):
    """The size and time of each file, or None for a file that is not there."""
    states = {}
    for p in paths:
        try:
            st = os.stat(p)
            states[p] = (st.st_size, st.st_mtime)
        except OSError:
            states[p] = None
    return states


def compare_states(before, after):
    """Counts what a download did, from the states of its files before and after (:func:`file_states`).

    Returns:
        {'new': downloaded, not here before; 'updated': changed; 'unchanged': already up to date;
        'missing': listed at Utah but not here after the download}, each a sorted list of paths.
    """
    result = {'new': [], 'updated': [], 'unchanged': [], 'missing': []}
    for p, old in before.items():
        now = after.get(p)
        key = 'missing' if now is None else 'new' if old is None else 'unchanged' if now == old else 'updated'
        result[key].append(p)
    return {k: sorted(v) for k, v in result.items()}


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


def sky_model_version(config=None):
    """Returns the sky-model version the reductions use (``sky_model_version`` in lvmdrp.yaml), or None.

    Args:
        config: the lvmdrp configuration; default: ``lvmdrp.config``.
    """
    if config is None:
        from lvmdrp import config
    return config_section(config, SKY_CONFIG_SECTION).get('sky_model_version') or None


def config_section(config, section):
    """The part of a configuration at `section`, a sequence of keys (e.g. ``('reduction_steps',
    'science_reduction')``), or an empty dict if it is not there."""
    for key in section or ():
        config = (config or {}).get(key) or {}
    return config or {}


def make_dirs_writable(top):
    """Makes `top` and the folders below it writable by their owner (for the sky-model download).

    The sky-model folders at Utah are read-only, and the download (rsync -a) copies that; a
    folder made read-only here by an earlier download could not take an updated file. Folders
    that are not one's own, or that cannot be changed, are left as they are.

    Args:
        top: the local folder of a sky-model version; nothing is done if it does not exist.

    Returns:
        The number of folders changed.
    """
    import stat
    changed = 0
    if not os.path.isdir(top):
        return changed
    for root, dirs, _ in os.walk(top):
        for d in [root] + [os.path.join(root, x) for x in dirs]:
            try:
                st = os.stat(d)
                if st.st_uid == os.getuid() and not st.st_mode & stat.S_IWUSR:
                    os.chmod(d, st.st_mode | stat.S_IWUSR)
                    changed += 1
            except OSError:
                pass
    return changed


def sky_model_dir(calib_dir, version):
    """Returns the directory of a sky-model version in a calibration directory."""
    return os.path.join(calib_dir, SKY_MODELS, version)


def read_sky_checksums(version_dir):
    """Reads the checksum list of a sky-model version.

    Args:
        version_dir: the version's directory (:func:`sky_model_dir`).

    Returns:
        {relative path: SHA-256}, for every file of the version but the list itself.

    Raises:
        FileNotFoundError: if the version has no checksum list.
    """
    sums = {}
    with open(os.path.join(version_dir, SKY_CHECKSUMS)) as f:
        for line in f:
            if line.strip():
                digest, rel = line.split(maxsplit=1)
                sums[os.path.normpath(rel.strip().lstrip('*'))] = digest
    return sums


def check_sky_model(version_dir, sums=None):
    """Compares the files of a sky-model version with its checksum list.

    Args:
        version_dir: the version's directory.
        sums: the checksum list (:func:`read_sky_checksums`); default: read from `version_dir`.

    Returns:
        The relative paths of the files that are missing or whose checksum differs (empty if all agree).
    """
    sums = read_sky_checksums(version_dir) if sums is None else sums
    bad = []
    for rel, digest in sorted(sums.items()):
        path = os.path.join(version_dir, rel)
        if not os.path.isfile(path):
            bad.append(rel)
            continue
        sha = hashlib.sha256()
        with open(path, 'rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                sha.update(block)
        if sha.hexdigest() != digest:
            bad.append(rel)
    return bad


def add_geocoronal_table(access, calib_dir, name):
    """Adds the geocoronal table the reductions use to an sdss_access ``Access``, for `calib_dir`.

    The table is ``geocoronal/<name>`` in the calibration directory (``geocoronal_table`` in
    lvmdrp.yaml); it comes from the same path at Utah.

    Args:
        access: an ``sdss_access.Access``, already set to remote.
        calib_dir: the calibration directory (from :func:`download_dir`).
        name: the table's file name.

    Returns:
        The local path added.
    """
    from lvmdrp.core.geocoronal import table_path
    os.environ['LVM_MASTER_DIR'] = calib_dir
    path = table_path(name, calib_dir)
    access.add_file(path, input_type='filepath')
    return path


def fluxcal_reference_name(config=None):
    """Returns the flux-calibration reference table the reductions use (``fluxcal_reference`` in
    lvmdrp.yaml), or None.

    Args:
        config: the lvmdrp configuration; default: ``lvmdrp.config``.
    """
    if config is None:
        from lvmdrp import config
    return config_section(config, SKY_CONFIG_SECTION).get('fluxcal_reference') or None


def add_fluxcal_reference(access, calib_dir, name):
    """Adds the flux-calibration reference table to an sdss_access ``Access``, for `calib_dir`.

    The table is ``fluxcal/<name>`` in the calibration directory; it comes from the same path at Utah.

    Args:
        access: an ``sdss_access.Access``, already set to remote.
        calib_dir: the calibration directory (from :func:`download_dir`).
        name: the table's file name.

    Returns:
        The local path added.
    """
    from lvmdrp.core.fluxref import table_path
    os.environ['LVM_MASTER_DIR'] = calib_dir
    path = table_path(name, calib_dir)
    access.add_file(path, input_type='filepath')
    return path


def add_sky_model_files(access, calib_dir, version, sums=None):
    """Adds a sky-model version to an sdss_access ``Access``, for `calib_dir`.

    Without `sums`, only the version's checksum list is added (download it first); with `sums`
    (:func:`read_sky_checksums`), every file it lists. The files come from the same path at Utah.

    Args:
        access: an ``sdss_access.Access``, already set to remote.
        calib_dir: the calibration directory (from :func:`download_dir`).
        version: the sky-model version, e.g. ``drp1.3.2-v3``.
        sums: the version's checksum list, or None.

    Returns:
        The local paths added.
    """
    os.environ['LVM_MASTER_DIR'] = calib_dir
    top = sky_model_dir(calib_dir, version)
    paths = [os.path.join(top, SKY_CHECKSUMS)] if sums is None else [os.path.join(top, rel) for rel in sorted(sums)]
    for path in paths:
        access.add_file(path, input_type='filepath')
    return paths
