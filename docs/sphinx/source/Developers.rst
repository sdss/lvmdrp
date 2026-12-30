Notes for Developers
====================

Notes for people who change the DRP code or prepare its releases. How to set up a
development installation and open a pull request is described in :doc:`Installation`.

Versions
--------

Two version strings
^^^^^^^^^^^^^^^^^^^

The DRP has two version strings:

- **The code version**: the ``version`` line in ``setup.cfg``, now ``2.0``. While a version is being
  developed it ends in ``dev``; the ``dev`` is dropped when the release is prepared (see
  :ref:`release-run`).
- **The version label**: ``$LVMDRP_VERSION`` if it is set, otherwise ``drpver`` in
  ``lvmdrp.yaml`` if that is set, otherwise the code version (see :ref:`calib-dir`). It is
  ``lvmdrp.__version__``::

      python -c "import lvmdrp; print(lvmdrp.__version__)"

The version label, not the code version, decides where the DRP writes:

- the reductions, under ``$LVM_SPECTRO_REDUX/<label>/<tilegrp>/<tileid>/<mjd>/``;
- the frames metadata, ``raw_metadata.hdf5``, in the directory of each night;
- the drpall, ``$LVM_SPECTRO_REDUX/<label>/drpall-<label>.fits`` (and ``.h5``).

It is also written into the products as the header keyword ``DRPVER``. The master
calibrations are read from the calibration directory (the set named by ``calib_dir`` in
``lvmdrp.yaml``, see :ref:`calib-dir`), which does not depend on the label.

When the code version changes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The label changes with the version: ``drpver`` in ``lvmdrp.yaml`` is changed together with the code
version (see :ref:`release-run`), and if ``drpver`` is empty, the label is the code version itself.
Unless ``$LVMDRP_VERSION`` is set, this happens without any other warning. After pulling the new code:

- new reductions go to a new directory, ``redux/<new label>``: ``redux/2.0`` for version 2.0, where
  the 1.3.2 release wrote to ``redux/1.3.2``;
- the metadata of each night is built again there the first time it is needed;
- earlier reductions, their metadata and their drpall stay in the old directory. The DRP
  does not look there, so ``--from-frame`` and similar options don't find earlier products,
  and the new drpall contains only what is reduced with the new label.

So, when the code version changes:

1. Decide where the reductions should go. For test reductions and long runs, set
   ``$LVMDRP_VERSION`` explicitly, so that a version change does not move them.
2. Check the label and the output directory before reducing anything, with ``envcheck``
   (see below).
3. Check anything that runs the DRP automatically, such as the daily run at Utah: it
   uses the label of the code it runs.

Checking the version with envcheck
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``envcheck`` shows both version strings and the directory the reductions will go to, in its
``outputs`` section. With version 2.0 and ``$LVMDRP_VERSION`` not set::

    [INFO]: outputs
    [INFO]:   version label          2.0  (from drpver in lvmdrp.yaml; LVMDRP_VERSION not set; names the redux directory)
    [INFO]:   code version           2.0  (setup.cfg; the label only when nothing else sets it)
    [INFO]:   reductions go to       <LVM_SPECTRO_REDUX>/2.0  (does not exist yet, can be created)

With ``export LVMDRP_VERSION=my_tests`` the label and the directory become ``my_tests``, whatever
the code version::

    [INFO]:   version label          my_tests  (from LVMDRP_VERSION; names the redux directory)
    [INFO]:   code version           2.0  (setup.cfg; the label only when nothing else sets it)
    [INFO]:   reductions go to       <LVM_SPECTRO_REDUX>/my_tests  (exists, writable)

If the label or the directory is not what you expect, set ``$LVMDRP_VERSION`` before
reducing anything.

Releases
^^^^^^^^

From version 2.0 on, a release is made as described in :ref:`release-run`. Releases up to 1.3.2, by
Alfredo Mejía-Narváez, were made in two commits:

1. "version bump": ``setup.cfg`` gets the release number (``1.3.2``), and the section
   ``<version>dev (unreleased)`` at the top of ``CHANGELOG.rst`` becomes the release
   section, ``<version> (<date>)``, with the changes of the release written into it. This
   commit is tagged with the release number.
2. "version bump -- new development cycle": ``setup.cfg`` gets the next development version
   (after 1.3.2 this was ``1.3.3dev``; it became ``2.0dev`` once the next release was
   planned as 2.0), and ``CHANGELOG.rst`` gets an empty ``<next version>dev (unreleased)``
   section at the top.

Pull requests don't edit ``CHANGELOG.rst``; it is written for the release.

lvmcore is tagged with the release as well, at the commit the release's calibrations and
reductions used: the one recorded in their ``LVMCORE`` header card (without ``-dirty``, so any
header fixes or epochs-file changes made for them are committed first). lvmcore holds the
calibration epochs, exposure excludes and header fixes, which change independently of lvmdrp,
so the tag names the lvmcore that goes with the release. Use the same name as the lvmdrp tag
(for example ``1.3.2``).

.. _lvmdrp-yaml:

The Configuration File, lvmdrp.yaml
-----------------------------------

``python/lvmdrp/etc/lvmdrp.yaml`` is the DRP's configuration file. It is part of the
repository, so every commit carries its own values: checking out a branch or a tag also
selects its configuration. It is read once, when ``lvmdrp`` is imported, into
``lvmdrp.config``.

A personal file can change entries without changing the repository. If
``$LVMDRP_CONFIG_PATH`` names a file, or ``~/.config/sdss/lvmdrp/lvmdrp.yml`` exists, its
entries are merged over those of ``lvmdrp.yaml`` (this is how ``sdsstools.get_config``
works). Use it for settings that belong to one computer, not to the code.

Entries
^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 18 52 30

   * - Entry
     - Meaning
     - Read by
   * - ``calib_dir``
     - The calibration directory, in place of ``$LVM_MASTER_DIR`` (same layout). A relative
       path is taken from ``$SAS_BASE_DIR/sdsswork/lvm/``, e.g. ``sandbox/calib_<version>``.
       During development it is a set of its own, ``sandbox/calib_<version>dev``. Empty:
       ``$LVM_MASTER_DIR``. See :ref:`calib-dir`.
     - Every ``drp`` command, when it starts (``--calib-dir`` takes precedence);
       ``drp get-calibs``, which downloads that directory; ``envcheck``.
   * - ``drpver``
     - The version label (``DRPVER``, the directory ``$LVM_SPECTRO_REDUX/<drpver>``), when
       ``$LVMDRP_VERSION`` is not set. Empty: the code version. See `Versions`_.
     - ``lvmdrp`` when it is imported, so every use of the DRP.
   * - ``quick``
     - Shortens fiber tracing.
     - ``drp reduce_file``, and the frame-by-frame reduction behind it.
   * - ``reduction_steps``
     - Parameters of individual steps (overscan, peak finding, tracing, extraction,
       wavelength solution, resampling), by step and, where given, by image type.
     - ``drp reduce_file`` and the frame-by-frame reduction behind it; the science
       reduction (``drp run``) and the calibration build (``drp calibrations``) set their
       parameters in the code.

Choosing the calibration directory
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The calibration set is named in ``lvmdrp.yaml``. It is now ``calib_dir: sandbox/calib_2.0``, with the
matching ``drpver: '2.0'``. While a version is being developed, the development branch names a set of
its own, ``sandbox/calib_<version>dev``, with ``drpver: <version>dev``, so that development and tests
do not read or write the set of a release, or the older ``sandbox/calib``;
``drp get-calibs`` downloads that set. To work with another calibration set, give
``--calib-dir`` to each command, or set ``calib_dir`` in a personal configuration file
(``$LVM_MASTER_DIR`` in the shell is used only when ``calib_dir`` is empty). A test of new
calibrations gets a set of its own: make it with ``drp calibrations build-calib-set`` from
the development set, copy the new masters into it with ``drp calibrations create-tag
--calib-dir <set>``, and reduce with ``--calib-dir <set>``. Tools that
use ``sdss_access`` (an ``Access`` or ``Path``) reset ``$LVM_MASTER_DIR`` to
``sandbox/calib`` for themselves and for every program they start, so a launcher that
uses ``sdss_access`` should pass ``--calib-dir`` to the ``drp`` commands it runs.

A branch that is tested with one calibration set, by several people or at Utah, can set
``calib_dir`` (and usually ``drpver``) in a commit of its own, so that checking out the
branch selects the set, ``drp get-calibs`` downloads it, and the change is easy to see and
to leave out when the branch is merged. A release can name its set the same way, e.g.
``calib_dir: sandbox/calib_<version>``, a set that is not changed once its reductions
start; ``drp calibrations check-calib-set`` compares the set with its ``MANIFEST.csv``
(see :ref:`release-run`).
Every product records the directory it was reduced with in its ``CALIBDIR`` header card.

Where the calibration directory is applied
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``calib_dir`` is applied by the ``drp`` command line, when a command starts. Python code
that calls DRP functions directly (a script calling ``run_drp`` or ``science_reduction``)
reads the calibrations from ``$LVM_MASTER_DIR``; call
``lvmdrp.core.constants.apply_configured_calib_dir()`` first to use ``calib_dir``, or
``set_masters_dir(<dir>)`` for another directory.

ESO Sky Routines
----------------

The DRP does not use the sky routines of ESO, *skycorr* and the *ESO Sky Model*, and they need not be
installed. The code still contains functions from an early version that call them (in
``functions/skyMethod.py``, ``core/sky.py`` and ``external/skycorr.py``), but no reduction reaches them.
They look for the routines in ``$LVM_ESOSKY_DIR``, which ``envcheck`` therefore still lists as optional.
