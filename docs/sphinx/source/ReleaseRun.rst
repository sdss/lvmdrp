.. _release-run:

Running a Data Release
======================

A data release is one run of a tagged version of the DRP over the data, with a calibration
set that belongs to that version and does not change while the run lasts. This page lists
what defines a release, how it is set up from the development branch, what to check before
the run, and what follows it. The mechanics of submitting and following the jobs at Utah
are in :doc:`RunningAtUtah`; how the calibrations are built is in :doc:`Calibration`.


The assumption being made here, is that between releases, one has implemented one or more
significant improvements to the lvmdrp on a development version of the pipeline, and in 
the process of doing this one has created a new set of calibration products for running the
pipeline.  

The procedure here describes how one would rename the version and configuration files in order to run 
the pipeline, and to put the files one needs for calibration in place.


What Defines a Release
----------------------

Every input of a reduction is chosen in one place and recorded in the products, so that a
release can be checked afterwards:

.. list-table::
   :header-rows: 1
   :widths: 22 46 32

   * - Input
     - Chosen by
     - Recorded in the products
   * - lvmdrp code
     - the tag checked out
     - ``LVMDRP`` (the commit)
   * - lvmcore (calibration epochs, fiber map, ...)
     - the lvmcore commit checked out
     - ``LVMCORE`` (the commit)
   * - calibration set
     - ``calib_dir`` in ``lvmdrp.yaml``: ``sandbox/calib_<version>``
     - ``CALIBDIR``
   * - version label (output directory ``redux/<version>``)
     - ``drpver`` in ``lvmdrp.yaml``; ``$LVMDRP_VERSION`` takes precedence, so it must not
       be set in the shell of a release run
     - ``DRPVER``
   * - sky model
     - ``sky_model_version`` in ``lvmdrp.yaml``, found in ``sky_models/`` of the calibration
       set
     - ``SKYMVER``, ``SKYMSHA`` (SFrame)
   * - flux-calibration reference (see :doc:`Calibration`)
     - ``fluxcal_reference`` in ``lvmdrp.yaml``, found in ``fluxcal/`` of the calibration set
     - ``FLUXREF``
   * - Gaia cache
     - shared by every version (see :ref:`gaia-data`)
     -

How each setting is applied, and the order in which the command line, a personal
configuration file and ``lvmdrp.yaml`` take precedence, is described in :ref:`calib-dir`.


Changing the Version and the Configuration
------------------------------------------

Three settings change together, in two files: the package version in ``setup.cfg``, and
the calibration set and the label in ``python/lvmdrp/etc/lvmdrp.yaml``. They have one value
on the development branch, another once the release is prepared, and a third
on the development branch once the release is made (``<next>`` is the next version):

.. list-table::
   :header-rows: 1
   :widths: 22 26 26 26

   * - Setting
     - Development, before the release is prepared
     - The release, from its preparation on
     - Development, after the release
   * - ``version`` in ``setup.cfg``
     - ``<version>dev``
     - ``<version>``
     - ``<next>dev``
   * - ``calib_dir`` in ``lvmdrp.yaml``
     - ``sandbox/calib_<version>dev``
     - ``sandbox/calib_<version>``
     - ``sandbox/calib_<next>dev``
   * - ``drpver`` in ``lvmdrp.yaml``
     - ``<version>dev``
     - ``<version>``
     - ``<next>dev``

Each calibration set named here is made with ``drp calibrations copy-calib-set``: the release
set from the development set (step 1 below), and the next development set from the release
set (step 4). Nothing changes these settings automatically; each change is a commit.


Setting Up from the Development Branch
--------------------------------------

The development branch reads and writes its own calibration set,
``sandbox/calib_<version>dev``, with the label ``<version>dev``. The calibrations of the
release are built and checked there first (:doc:`Calibration`; masters are copied into the
set with ``drp calibrations create-tag``). A release is then made in four steps.

1. **Copy the calibration set.** The release set is a copy of the development set in which
   every file is a real file, so that nothing written elsewhere later can change it::

       drp calibrations copy-calib-set --from $SAS_BASE_DIR/sdsswork/lvm/sandbox/calib_<version>dev \
           --out $SAS_BASE_DIR/sdsswork/lvm/sandbox/calib_<version> --checksum

   Links are followed, so files the development set takes from other sets are copied too.
   The only link left is ``gaia_cache``, to the shared Gaia cache. The new set gets a
   ``README.txt`` and a ``MANIFEST.csv`` with the checksum of every file. The copy stops if
   the development set differs from its own manifest (something changed underneath it).

2. **Change the version and the configuration** (the middle column of the table above), in a
   pull request to the development branch, before the last calibrations are built and the final
   tests are made, so that both are done with the settings of the release. The tag comes later
   (step 3) and changes nothing. In ``python/lvmdrp/etc/lvmdrp.yaml``::

       calib_dir: sandbox/calib_<version>
       drpver: <version>

   and in ``setup.cfg``::

       version = <version>

   ``drp get-calibs`` on any computer then downloads the release set, and every product
   names it in ``CALIBDIR``. New masters may still be copied into the release set until the
   release run starts (``drp calibrations create-tag``). The final tests write into
   ``redux/<version>`` too: move their products away before the release run starts.

3. **Finish the change log and tag the commit.** ``CHANGELOG.rst`` gets a section with the changes of the
   release and its date, and ``docs/sphinx/source/CHANGELOG.rst`` a short account of what it changed for those who use
   the spectra. Then tag the commit and check it out where the release is run, with the lvmcore commit
   chosen for the release.

4. **Move the development branch to the next version** (the last column of the table). The
   next development set starts as a copy of the release set::

       drp calibrations copy-calib-set --from $SAS_BASE_DIR/sdsswork/lvm/sandbox/calib_<version> \
           --out $SAS_BASE_DIR/sdsswork/lvm/sandbox/calib_<next>dev --checksum

   and a commit on the development branch sets ``version = <next>dev`` in ``setup.cfg`` and
   ``calib_dir: sandbox/calib_<next>dev``, ``drpver: <next>dev`` in ``lvmdrp.yaml``. New
   masters are then copied into the development set with ``create-tag``, never into the
   release set.

From then on the release set is not written: no ``create-tag``, ``tag-pixelflats`` or
``build-calib-set`` into it. A fix release keeps the set, unless its calibrations change, in
which case it gets a set of its own made the same way.


Checks Before the Run
---------------------

- ``envcheck``: the label, the calibration set and the output directory are the release's
  (see :doc:`Installation`), and the calibration set has every epoch of lvmcore and the files
  that all exposures use. Without the flux-calibration reference ``drp run`` stops at the
  start; ``envcheck`` then ends with an error.
- ``drp calibrations check-calib-set --checksum``: the release set agrees with its manifest.
  Run it again now and then during the run, and after it.
- ``drp calibrations qa-calib-masters``: the tables and checks of the masters in the set (see
  :doc:`Calibration`).
- ``drp gaia-cache --check -r <first>-<last>``: the Gaia cache holds what flux calibration
  needs for every night of the run; ``--fetch`` fills what is missing (see :ref:`gaia-data`).
- ``drp cache-sci-xp -r <first>-<last>``: makes the lists of the field stars for the ``SCI``
  calibration and gets their spectra. What is still missing in the run is asked of the Gaia
  archives by each exposure, which is slower and fails if they don't answer.
- ``drp get-calibs --check``, on another computer that reduces part of the release: its copy
  of the set agrees with Utah's.
- The outside data of the sky subtraction: ``drp gaia-cache`` also covers the Gaia stars in
  the fibers; the ionosphere and GNSS data are obtained with ``prepare-context`` of lvmskyml
  (see :ref:`Obtaining the outside data beforehand <sky-outside-data>`). What is still missing
  is obtained during the run, which takes longer.
- A small test run, written to a label of its own (``$LVMDRP_VERSION``), not to
  ``redux/<version>`` (see :doc:`RunningAtUtah`, A Small Test Run).


The Run
-------

The exposures are reduced as a batch with ``drp cluster``, through Slurm at Utah or on one
machine (see :doc:`RunningAtUtah` and :ref:`batch-runs`). The drpall,
``redux/<version>/drpall-<version>.fits``, is made at the end of the batch (see
:doc:`SummaryFile`). Every product records the commits, the calibration set and the label in
its header, so a product made with anything else stands out.


After the Run
-------------

Some products are derived from the reductions of the release itself, and are made after
the run:

- **A sky model** trained on the CFrames of the release is a new sky-data directory,
  ``sky_models/<name>``, whose name says which version it was trained on; reductions that use
  it name it in ``sky_model_version`` (see :doc:`SkyMethods`).
- **The drpall** can be made again if values derived after the run are added to it; the FITS
  headers keep the values of the reduction.

The release set and ``redux/<version>`` are then left as they are.
