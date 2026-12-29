"""Every location outside the source tree, chosen by the environment variables lvmdrp uses.

The model and the tables of a sky-model version are a calibration product of the DRP::

    $LVM_MASTER_DIR/sky_models/<version>/
        model.pt               sky-transfer ensemble
        oi6300_field.pkl       [O I] 6300 model with the night field      (optional)
        oi6300_nofield.pkl     its variant for exposures outside the corpus (optional)
        data/                  tables of the decomposition, bundle_manifest.json
        context/               atmospheric context of the training corpus (optional)
        MANIFEST.yaml, SHA256SUMS

A version directory is never changed.  What grows with every night is kept in two caches that do not depend on the
calibration set, as the Gaia cache of lvmdrp (``<shared>`` is ``$SAS_BASE_DIR/sdsswork/lvm/sandbox/calib``)::

    <shared>/gaia_cache/       the Gaia cache of lvmdrp; the stars in the fibers are added to it, one file per exposure
    <shared>/skyml_cache/      context/, solar_activity/, ionosphere/ and computed solar tensors

Nothing is written to the home directory.

========================== ==================================================== =================================
variable                   meaning                                              default
========================== ==================================================== =================================
LVM_MASTER_DIR             calibration set in use (lvmdrp sets it)              (required)
LVMSKY_DATA_ROOT           ``data/`` of the sky-model version (set by lvmdrp)   sky_models/<DEFAULT_VERSION>/data
LVMSKY_IONO_TABLES         context tables                                       ``context/`` beside ``data/``
LVMSKY_MODELS              directory searched for models that are not given     the sky-model version
LVM_GAIA_CACHE_DIR         Gaia cache, the variable of lvmdrp                   <shared>/gaia_cache
LVMSKY_CACHE_DIR           cache of everything below                            <shared>/skyml_cache
LVMSKY_CONTEXT_CACHE       context tables of exposures outside the corpus       context/ in the cache
LVMSKY_SOLAR_ACTIVITY_DIR  downloaded F10.7 / Kp archive                        solar_activity/ in the cache
LVMSKY_IONEX_DIR           downloaded IONEX maps, GNSS station-days, HWM14      ionosphere/ in the cache
LVMCORE_DIR                extinction and sensitivity curves of lvmcore         (required)
========================== ==================================================== =================================

``lvmskyml --sky-model VERSION`` selects the models, the tables and the context of one version: it sets
``LVMSKY_DATA_ROOT`` and ignores ``LVMSKY_IONO_TABLES`` and ``LVMSKY_MODELS``.

``LVMSKY_STRICT_CONTEXT=1`` makes missing outside data an error also in the subtraction
(``lvmskyml.context.substitutes``).  ``LVMSKY_GAIA_SERVICE`` (default ``mast``) names the Gaia service.  The variables are read when a module that uses
them is imported.
"""

import os
from pathlib import Path

DEFAULT_VERSION = 'drp1.4.0-alpha-v1'  # drp<DRP version of the training spectra>-v<number>
MODEL, OI_FIELD, OI_NO_FIELD = 'model.pt', 'oi6300_field.pkl', 'oi6300_nofield.pkl'


def _env(name, default):
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


def calibration_dir():
    """The calibration set in use.  There is no default: each lvmdrp version has its own set."""
    directory = _env('LVM_MASTER_DIR', None)
    if directory is None:
        raise RuntimeError('No calibration directory: set LVM_MASTER_DIR to the calibration set in use '
                           '(calib_dir in lvmdrp.yaml, for example $SAS_BASE_DIR/sdsswork/lvm/sandbox/calib_2.0.0dev)')
    return directory


def _shared_cache(name, variable):
    """A cache beside the calibration sets, where lvmdrp keeps ``gaia_cache``."""
    base = _env('SAS_BASE_DIR', None)
    if base is None:
        raise RuntimeError(f'No place for {name}: set SAS_BASE_DIR (as lvmdrp needs) or {variable}')
    return base / 'sdsswork/lvm/sandbox/calib' / name


def gaia_cache_dir():
    """The Gaia cache of lvmdrp (``lvmdrp.core.constants.get_gaia_cache_dir``)."""
    return _env('LVM_GAIA_CACHE_DIR', None) or _shared_cache('gaia_cache', 'LVM_GAIA_CACHE_DIR')


def cache_dir():
    return _env('LVMSKY_CACHE_DIR', None) or _shared_cache('skyml_cache', 'LVMSKY_CACHE_DIR')


def is_shared_calib(directory):
    """Whether ``directory`` is the shared ``sandbox/calib``, which production reductions read."""
    base = _env('SAS_BASE_DIR', None)
    return base is not None and Path(directory).resolve() == (base / 'sdsswork/lvm/sandbox/calib').resolve()


def sky_model_dir(version=None):
    """Directory of a sky-model version: ``version`` (a name or a path), else the one in use."""
    if version and Path(version).expanduser().is_dir():
        return Path(version).expanduser().resolve()
    if version is None and os.environ.get('LVMSKY_DATA_ROOT'):
        return _env('LVMSKY_DATA_ROOT', None).parent
    return calibration_dir() / 'sky_models' / (version or DEFAULT_VERSION)


def data_root():
    return _env('LVMSKY_DATA_ROOT', None) or sky_model_dir() / 'data'


def context_dir():
    return _env('LVMSKY_IONO_TABLES', None) or sky_model_dir() / 'context'


def context_cache_dir():
    return _env('LVMSKY_CONTEXT_CACHE', None) or cache_dir() / 'context'


def model_dir():
    return _env('LVMSKY_MODELS', None) or sky_model_dir()


def solar_activity_dir():
    return _env('LVMSKY_SOLAR_ACTIVITY_DIR', None) or cache_dir() / 'solar_activity'


def download_dir():
    return _env('LVMSKY_IONEX_DIR', None) or cache_dir() / 'ionosphere'


def transmission_file():
    """Atmospheric transmission table, the one the flux calibration of the DRP uses."""
    return calibration_dir() / 'stellar_models' / 'lvm-model_transmission_Palace_SkyModel_step0.2-all.fits'


def check_writable_context():
    """Refuse to write context tables into a finished sky-model version."""
    directory = context_dir()
    if (directory.parent / 'SHA256SUMS').exists():
        raise SystemExit(f'{directory} belongs to a finished sky-model version, which is never changed. '
                         'Set LVMSKY_IONO_TABLES to a working copy of it (without --sky-model).')
