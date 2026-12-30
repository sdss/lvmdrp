Installation
============

This guide describes how to install and configure the LVM Data Reduction Pipeline (DRP).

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

Before you begin, the computer needs:

- **A C/C++ compiler**, for a small extension (``fast_median``) that is compiled during the installation: the Xcode
  Command Line Tools on macOS, ``gcc`` (for example from ``build-essential``) on Linux.
- **A Fortran compiler**, ``gfortran``, for the atmospheric winds model of the sky subtraction, which is compiled
  after the installation (:ref:`install-wind-model`): ``brew install gcc`` on macOS, ``apt install gfortran`` on Ubuntu;
  on a cluster it is usually a module.
- **About 7 GB of disk space** for the Python environment, most of it for PyTorch, which the sky subtraction uses. A graphics
  card is not needed.
- **About 6 GB of free memory** for each exposure that is reduced at the same time.
- **A network connection**, also while reducing: the sky subtraction downloads data on the state of the upper atmosphere
  and on the stars in the field, unless they are there already (see :doc:`SkyMethods`).

The Python packages, those of the sky subtraction included, are installed with the DRP.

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

The raw data, the calibrations and the products all go below this directory, in the same places as at Utah.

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

.. _compile-documentation:

Compiling the Documentation
---------------------------

These pages are in the repository, in ``docs/sphinx/source``. To read them as web pages on your own
computer, compile them in the environment in which the DRP is installed. This needs Sphinx and its
"Read the Docs" theme. They are listed in ``setup.cfg``, but only for the documentation (``docs``) and
for developers (``dev``), so ``pip install .`` leaves them out. With a developer installation
(see :ref:`contributing`) you have them already; otherwise add them, in the ``lvmdrp`` directory:

.. code-block:: bash

    pip install '.[docs]'

Then compile the pages:

.. code-block:: bash

    cd docs/sphinx
    make html

and open ``docs/sphinx/html/index.html`` in a browser. After a change to the pages, run
``make html`` again.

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
  cache of the sky subtraction and whether its atmospheric winds model is compiled (see
  :ref:`install-wind-model`) and the exclude list in ``$LVMCORE_DIR``;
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
and ``envcheck --slurm`` also check batch runs with three dummy jobs (see
:doc:`RunningThePipeline` and :doc:`RunningAtUtah`).

.. _sdss-login:

Access to the SDSS Data
-----------------------

The raw data and the calibrations are downloaded from Utah with
`sdss_access <https://github.com/sdss/sdss_access>`_, which is installed with the DRP. It needs the user name and password
of the collaboration, in the file ``~/.netrc``::

    machine data.sdss5.org
       login <user>
       password <password>

Only you may be able to read the file:

.. code-block:: bash

    chmod 600 ~/.netrc

Setting Up Calibration Files
----------------------------

Version 2.0 uses its own set of calibrations, ``sandbox/calib_2.0``, named by ``calib_dir`` in
``lvmdrp.yaml``. The older ``sandbox/calib`` is for version 1.3.2 and earlier. Download the set with the
``drp get-calibs`` command. For usage information:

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

.. _raw-data:

Downloading Raw Data
--------------------

To reduce an exposure the DRP needs the 9 frames of the spectrographs, one for each camera, and the images of the guide
cameras of the science and the two sky telescopes, which give the positions of the fibers on the sky. If a
guide-camera image is missing, the DRP says so and uses the position in the header of the frames, which is less
accurate.

This Python script downloads them for one exposure, about 125 MB. The MJD and the exposure number are in the
:doc:`drpall file <SummaryFile>`:

.. code-block:: python

    from sdss_access import Access

    mjd, expnum = 60521, 22494

    access = Access(release='sdsswork')
    access.remote()
    access.add('lvm_raw', hemi='s', camspec='*', mjd=mjd, expnum=expnum)
    for telescope in ('sci', 'skye', 'skyw'):
        access.add('lvm_agcam_coadd', mjd=mjd, specframe=expnum, tel=telescope)
    access.set_stream()
    access.commit()

The files go where the DRP looks for them, below ``$SAS_BASE_DIR``: the frames in ``sdsswork/data/lvm/lco/<mjd>/``, the
images of the guide cameras in ``sdsswork/data/agcam/lco/<mjd>/coadds/``. There should be 12 files.

A whole night is several GB (8.8 GB for this one). ``rsync`` downloads it, and asks for the password:

.. code-block:: bash

    rsync -avR rsync://<user>@dtn.sdss.org/sdsswork/./data/lvm/lco/<mjd>/ $SAS_BASE_DIR/sdsswork/
    rsync -avR rsync://<user>@dtn.sdss.org/sdsswork/./data/agcam/lco/<mjd>/coadds/ $SAS_BASE_DIR/sdsswork/

With ``-n`` added, ``rsync`` only lists what it would download.

The calibrations of the exposure are needed too (above). Then see :ref:`running-the-pipeline`.

.. _install-wind-model:

Compiling the Atmospheric Winds Model for the Sky Subtraction
-------------------------------------------------------------

The sky subtraction takes into account the winds about 300 km up in the Earth's atmosphere, which
affect the airglow line [O I] 6300. They are not measured for each exposure, but predicted from the
date, time, place and geomagnetic activity by a standard model, HWM14. It is a small Fortran program
that has to be compiled once on each computer, and again after a change of Python version;
``drp get-calibs`` does not bring it. At Utah this has been done.

It needs the Fortran compiler (see `Prerequisites`_) and the network, as the source code is
downloaded from GitHub. The other tools it uses, ``meson`` and ``ninja``, are installed with
lvmdrp:

.. code-block:: bash

    PYTHONPATH=$(python -c "from lvmdrp.core.skygaia import LVMSKYML_DIR; print(LVMSKYML_DIR / 'src')") \
    LVMSKY_CACHE_DIR=$(python -c "from lvmdrp.core.constants import get_skyml_cache_dir; print(get_skyml_cache_dir())") \
    python -m lvmskyml.context.thermosphere build-hwm

It takes a few seconds. ``envcheck`` then says ``atmospheric winds  compiled``. Without it the
reductions run, with the same typical winds for every exposure, and the header card ``CTXSUBS`` of
the SFrame says so. See :doc:`SkyMethods` for the method and the other data it needs.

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

The following variable is set automatically by the pipeline, but not used for the calibrations of version 2.0:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Variable
     - Description
   * - ``LVM_MASTER_DIR``
     - ``$SAS_BASE_DIR/sdsswork/lvm/sandbox/calib/``, the calibrations of earlier versions. The ``drp``
       commands replace it by the directory named by ``calib_dir`` in ``lvmdrp.yaml``,
       ``sandbox/calib_2.0``; see :ref:`calib-dir`

Optional environment variables:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Variable
     - Description
   * - ``LVMDRP_VERSION``
     - DRP version string for output directory naming (useful for testing); see
       :ref:`calib-dir`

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

   If you have made several unrelated changes, such as a bug fix and a new option, commit each
   of them separately. They are then easier to review, and one can be undone without the other.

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
