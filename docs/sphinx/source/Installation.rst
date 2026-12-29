Installation
============

This guide describes how to install and configure the LVM Data Reduction Pipeline (DRP).

The LVM DRP is based on a collection of routines from `Py3D <https://github.com/brandherd/Py3D>`_.

Prerequisites
-------------

.. warning::

   **Upgrading from an earlier version (before 2.0)?** Version 2.0 needs Python 3.12 and
   NumPy 2. An environment made for an earlier version (Python 3.10) cannot be upgraded in
   place: create a new environment and install the DRP into it again, following the steps
   below.

The DRP is developed and tested on Ubuntu-based systems using **Python 3.12**. We recommend
using a Python environment manager such as Anaconda to maintain a consistent Python version
and avoid conflicts with the system Python installation.

The installation compiles a small C++ extension (``fast_median``), so a C/C++ compiler is needed:
the Xcode Command Line Tools on macOS, ``gcc`` (for example from ``build-essential``) on Linux.

We assume you are a member of the `Github SDSS organization <https://github.com/sdss>`_ and
have an SSH key configured for your Github account. If not, please follow
`these instructions <https://docs.github.com/en/authentication/connecting-to-github-with-ssh/adding-a-new-ssh-key-to-your-github-account>`_
to set one up.

1. Clone and Configure LVM Core
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Download the current version of `LVM Core <https://github.com/sdss/lvmcore>`_:

.. code-block:: bash

    git clone git@github.com:sdss/lvmcore.git

Set the environment variable ``LVMCORE_DIR`` pointing to the root directory in your
``.bashrc`` (or equivalent):

.. code-block:: bash

    export LVMCORE_DIR="path/to/lvmcore"

2. Configure SAS Base Directory
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Define the ``SAS_BASE_DIR`` environment variable in your ``.bashrc`` (or equivalent) to
point to your local mirror of the SAS:

.. code-block:: bash

    export SAS_BASE_DIR="path/to/sas-root-directory"

You can download a target MJD from the SAS while preserving the directory structure:

.. code-block:: bash

    wget -X css --reject html -nH -nc -t0 -r --level=2 -E --ignore-length -x -k -p -erobots=off -np -N \
        https://data.sdss5.org/sas/sdsswork/data/lvm/lco/<mjd>/ \
        --user <user> --password <password>

.. note::

    We strongly recommend using the `sdss_access <https://github.com/sdss/sdss_access>`_
    product instead of wget for downloading data.

3. Create Python Environment
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Create a new Python environment (optional but strongly recommended):

.. code-block:: bash

    conda create -n lvmdrp python=3.12

Activate the environment:

.. code-block:: bash

    conda activate lvmdrp

Installing the DRP
------------------

If you are installing on a system other than Ubuntu (e.g., macOS), please read the
:ref:`troubleshooting` section before proceeding.

1. Clone the repository:

   .. code-block:: bash

       git clone git@github.com:sdss/lvmdrp.git

2. Change to the ``lvmdrp`` directory:

   .. code-block:: bash

       cd lvmdrp

3. Install the DRP package:

   .. code-block:: bash

       pip install .

   For development installation, see the :ref:`contributing` section below.

Testing the Installation
------------------------

Use the ``envcheck`` tool to check the environment before reducing anything:

.. code-block:: bash

    envcheck

It changes nothing and works on any machine. It answers two questions. *Is the DRP installed?*
It reports:

- which lvmdrp is used: its version, where it is imported from (with the git branch and
  commit of a checkout) and the Python environment;
- the required environment variables (``LVMCORE_DIR``, ``SAS_BASE_DIR``,
  ``LVM_MASTER_DIR``); if one is missing it says so and exits with 1. When ``lvmdrp.yaml``
  names a calibration directory (``calib_dir``), ``drp`` uses that directory instead, and
  ``LVM_MASTER_DIR`` is shown as not used;
- where the reductions will be written: the version label (``$LVMDRP_VERSION``, else
  ``drpver`` in ``lvmdrp.yaml``, else the package version) and the directory
  ``redux/<label>``, and whether it can be written;
- where the DRP reads: the raw data (``$LVM_DATA_S``), the calibrations, the Gaia cache, the
  cache of the sky subtraction and whether its wind model is compiled (see
  :ref:`install-wind-model`), the exclude list in ``$LVMCORE_DIR`` and the optional
  ``$LVM_ESOSKY_DIR``;
- whether Slurm is available for batch runs.

*Are the calibration files there?* It lists:

- the files that every exposure uses: the pixel masks and flats, the stellar models, and the
  flux-calibration reference, the sky model and the geocoronal table that ``lvmdrp.yaml`` names;
- the files that depend on the night: the calibration epochs, whether each has all the masters
  a reduction reads, and which epochs of lvmcore are not there. A night is reduced with the
  last epoch before it that is there, so a missing epoch means older calibrations. The Gaia
  stars also depend on the night: ``drp gaia-cache --check`` checks them (see :doc:`GaiaData`).

On a new installation there are no calibration files yet, and ``envcheck`` says that
``drp get-calibs`` is the next step (see below). Afterwards, run it again. If the
flux-calibration reference is missing, ``drp run`` would stop at the start, and ``envcheck``
exits with 1; it says what the other missing files would change.

Anything that looks wrong is marked with ``<--`` and counted at the end. ``envcheck --batch``
and ``envcheck --slurm`` also check batch runs with three dummy jobs (see Batch Runs in
:doc:`Overview` and :doc:`RunningAtUtah`).

Setting Up Calibration Files
----------------------------

Download the current set of calibrations from the
`SAS sandbox <https://data.sdss5.org/sas/sdsswork/lvm/sandbox/calib/>`_.

After installation, you can use the ``drp get-calibs`` command. For usage information:

.. code-block:: bash

    drp get-calibs --help

To download all calibration files for a specific MJD (e.g., 60255):

.. code-block:: bash

    drp get-calibs -m 60255

This command downloads the files using ``sdss-access`` into the calibration directory that
``drp run`` uses: ``--calib-dir`` if given, otherwise ``calib_dir`` in ``lvmdrp.yaml``,
otherwise ``$LVM_MASTER_DIR`` (see :ref:`calib-dir`). The files come from the same path
below the SAS root at Utah, so the directory must be inside ``$SAS_BASE_DIR``. By default
this is the set named in ``lvmdrp.yaml`` (``$SAS_BASE_DIR/sdsswork/lvm/sandbox/calib_<name>/``).
The directory is created if needed. It first prints the calibration directory and the setting
that chose it, the directory at Utah it downloads from, and the sky-model version; at the end
it says how many files Utah lists for the selection, how many were downloaded or updated, and
warns about any listed file that did not arrive.

To download all calibration epochs:

.. code-block:: bash

    drp get-calibs

An epoch folder that has been removed at Utah stays in your copy, and the DRP can still
choose it for later exposures. To compare your copy with Utah without downloading anything:

.. code-block:: bash

    drp get-calibs --check

This lists the epoch folders that are in your copy but no longer at Utah, and those at
Utah that you do not have yet. ``drp get-calibs --prune`` downloads as usual and then
removes the epoch folders that are no longer at Utah, after asking for confirmation
(``--yes`` skips the question). Only epoch folders are removed, never ``pixelmasks/`` or
``stellar_models/``. ``--check`` and ``--prune`` compare all epochs, so they cannot be
combined with ``-k``, ``-m`` or ``-c``.

.. note::

    When choosing which calibration epoch to use for a specific exposure, always select
    the epoch that is closest to and earlier than your exposure's MJD.

.. _install-wind-model:

Compiling the Wind Model for the Sky Subtraction
------------------------------------------------

The default sky subtraction uses a model of the winds in the upper atmosphere (HWM14), which
has to be compiled once on each computer, and again after a change of Python version. It needs
a Fortran compiler, ``gfortran`` (on a Mac ``brew install gcc``, on Ubuntu
``apt install gfortran``, on a cluster usually a module), and the network, for its source code:

.. code-block:: bash

    PYTHONPATH=$(python -c "from lvmdrp.core.skygaia import LVMSKYML_DIR; print(LVMSKYML_DIR / 'src')") \
    LVMSKY_CACHE_DIR=$(python -c "from lvmdrp.core.constants import get_skyml_cache_dir; print(get_skyml_cache_dir())") \
    python -m lvmskyml.context.thermosphere build-hwm

It takes a few seconds. ``envcheck`` then says ``sky wind model  compiled``. Without it the
reductions run, with a typical wind instead, and the header card ``CTXSUBS`` of the SFrame says
so. See :doc:`SkyMethods` for the method and the other data it needs.

Required Environment Variables
------------------------------

The following environment variables must be set:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Variable
     - Description
   * - ``LVMCORE_DIR``
     - Path to the lvmcore repository
   * - ``SAS_BASE_DIR``
     - Path to the SAS root directory

The following variables are set automatically by the pipeline:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Variable
     - Description
   * - ``LVM_MASTER_DIR``
     - Auto-set to ``$SAS_BASE_DIR/sdsswork/lvm/sandbox/calib/``

Optional environment variables:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Variable
     - Description
   * - ``LVMDRP_VERSION``
     - DRP version string for output directory naming (useful for testing); see
       :ref:`calib-dir`
   * - ``LVM_ESOSKY_DIR``
     - Path to ESO sky routines (only needed for sky module)

ESO Sky Routines (Optional)
---------------------------

.. note::

    You do not need to install the ESO sky routines to run standard science reductions.

If you plan to use the sky module, you will need to install the ESO routines first.
To install `skycorr <https://www.eso.org/sci/software/pipelines/skytools/skycorr>`_ and
the `ESO Sky Model <https://www.eso.org/sci/software/pipelines/skytools/skymodel>`_,
follow the instructions at:

- https://wiki.sdss.org/display/LVM/ESO+skycorr
- https://wiki.sdss.org/display/LVM/ESO+Sky+Model

After installation, set the following environment variable in your ``.bashrc``:

.. code-block:: bash

    export LVM_ESOSKY_DIR="path/to/eso-routines"

where ``eso-routines`` is a directory containing the root directories of both the
*skycorr* and the *ESO sky model* installations.

.. _contributing:

Contributing to Development
---------------------------

There are two ways to contribute:

- Testing the DRP and reporting bugs on Github
- Diving into the code to fix bugs and implement new features

For those contributing code, follow these steps:

1. Install the pipeline in editable (developer) mode:

   .. code-block:: bash

       pip install -e '.[dev]'

2. Before coding a new feature or bug fix, make sure your local ``dev`` branch is up to
   date (``dev`` is the development branch; ``main`` holds the released versions):

   .. code-block:: bash

       git checkout dev
       git pull origin dev

3. Create a branch with a descriptive name:

   .. code-block:: bash

       git checkout -b <feature_name>

4. Make your changes. When ready to commit:

   .. code-block:: bash

       git status  # Check what has changed
       git add <changed_files>
       git commit -m "commit message"

5. Push your updates to the remote branch:

   .. code-block:: bash

       git push

6. Run the tests (``pytest``) and the linter (``ruff check .``), then create a
   `pull request on Github <https://github.com/sdss/lvmdrp/pulls>`_ to ``dev``. Every pull
   request needs an approving review by someone other than its author. Describe the change
   in the pull request; ``CHANGELOG.rst`` is written when a version is released, not in
   pull requests.

7. To keep different DRP output versions in separate directories, set:

   .. code-block:: bash

       export LVMDRP_VERSION="my_tests"

   This will store outputs in:

   .. code-block:: bash

       $SAS_BASE_DIR/sdsswork/lvm/spectro/redux/my_tests/<tilegrp>/<tileid>/<mjd>/

.. tip::

    Use an *atomic* commit approach where each commit has a single purpose. Avoid pushing
    lots of unrelated changes in one commit.

.. _troubleshooting:

Troubleshooting
---------------

macOS users may need to perform extra steps before the standard installation.

Issue importing CSafeLoader
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Some Mac users encounter this error when importing from PyYAML (~6.0):

.. code-block:: text

    AttributeError: module 'yaml' has no attribute 'CSafeLoader'

PyYAML is installed as a dependency of PyTables. The problem can be solved by either:

- Installing PyTables from conda directly (instead of pip)
- Installing PyTables from their `master branch <https://github.com/PyTables/PyTables>`_

macOS Monterey (v12.6.2)
^^^^^^^^^^^^^^^^^^^^^^^^

Run this extra step before the DRP installation:

.. code-block:: bash

    sudo port install py38-healpy

See the `healpy documentation <https://healpy.readthedocs.io/en/latest/install.html#compilation-issues-with-mac-os>`_
for more information on this issue.

macOS Mojave (v10.14.6)
^^^^^^^^^^^^^^^^^^^^^^^

The installation of ``scipy`` (a core DRP dependency) requires OpenBLAS for compilation.
On older macOS versions:

1. Install OpenBLAS:

   .. code-block:: bash

       brew install openblas

2. Set ``$PKG_CONFIG_PATH`` to point to your OpenBLAS installation:

   .. code-block:: bash

       export PKG_CONFIG_PATH="/usr/local/opt/openblas/lib/pkgconfig"

After these steps, proceed with the standard DRP installation.
