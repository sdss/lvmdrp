.. _running-the-pipeline:

Running the Pipeline
====================

Running the DRP needs the environment set up as described in :doc:`Installation`,
the raw data (:ref:`raw-data`), and the master calibrations of the epochs to be reduced
(``drp get-calibs``; see :doc:`Calibration`).

Reducing Exposures
------------------

To reduce all the science exposures of a night, one exposure, or several::

    drp run -m <mjd>
    drp run -e <expnum>
    drp run -el <expnum> -el <expnum>          # a list
    drp run -er <first>-<last>                 # a range
    drp run -F <expnum_file>                   # a file with one exposure number per line

Steps already done can be skipped with the flags in the table under
:ref:`pipeline-stages`.
For example, to redo only the flux calibration, sky subtraction and summary of an
exposure already reduced::

    drp run -e <expnum> -2d -1d -wc -wr

Other useful options:

- ``-f <method>``: the flux calibration applied to the science fibers: ``MOD`` (default;
  standard stars matched to model spectra), ``STD`` (standard stars), ``SCI`` (field stars
  in the science IFU) or ``NONE``
- ``-c``, ``--clean-ancillary``: remove the intermediate products (the ``ancillary``
  folder) once the exposure is done
- ``--force-run``: also reduce exposures flagged BAD by the raw-data QA
- ``--force-excluded``: also reduce exposures listed in
  ``$LVMCORE_DIR/etc/exclude-exposures.yaml``

``drp run --help`` lists all the options.

The products are written to
``$SAS_BASE_DIR/sdsswork/lvm/spectro/redux/<drpver>/<tilegrp>/<tileid>/<mjd>/`` (see
:ref:`output-data-products` and :doc:`DirectoryStructure`). ``<drpver>`` is
``$LVMDRP_VERSION`` if it is set, otherwise the version of the installed package, so
setting it keeps test reductions apart::

    export LVMDRP_VERSION="my_tests"

.. _batch-runs:

Batch Runs
----------

``drp cluster`` runs ``drp run`` for many exposures or nights, one job each, on the current
machine with ``--local``::

    drp cluster -F <expnum_file> --local --np 8 --drp-options "<options for drp run>"

Without ``--local`` the jobs are submitted to Slurm instead, as at Utah: see
:doc:`RunningAtUtah`.

Exposures (``-e``, ``-el``, ``-er``, ``-F``) give one job per exposure, nights (``-l``,
``-r``) one job per night. ``--drp-options`` is passed to every ``drp run``, and
``--skip-drpall`` is added to each, so that the jobs don't write the drpall file at the same
time; it is made once, after all the jobs have ended (``--skip-summary`` leaves it out).
With exposures, the metadata of their nights is regenerated first, one night at a time
(``--skip-metadata`` leaves this out). ``--dry-run`` lists the jobs without running anything.

``--np`` jobs run at once (30 by default); the first ``--np`` start ``--stagger`` seconds
apart (20 by default), so that they don't all read the same calibration files at the same
moment. Each job is single-threaded (``OMP_NUM_THREADS``, ``OPENBLAS_NUM_THREADS`` and
``MKL_NUM_THREADS`` are set to 1 unless already set). ``drp cluster`` waits for all the jobs,
makes the drpall, and exits as ``drp run`` does (`Outcomes and Exit Codes`_).

``--log-dir`` (``logs`` in the current directory by default) receives ``<name>.log``, the
output of each job (``<name>`` is the exposure number or the MJD), starting with the command
it ran, and ``summary.txt``, one line per job: name, exit code, outcome, minutes and time.
Use a new log directory for each run, so that the files of different runs don't mix.

``envcheck --batch`` checks this machinery with three dummy jobs that end as done, skipped
and failed, without running the DRP (see :doc:`Installation`). A small real run is then a
good test: a few exposures in a file, plus an exposure number that does not exist (it should
end as failed)::

    drp cluster -F <expnum_file> --local --np 4 --log-dir logs_test --dry-run
    drp cluster -F <expnum_file> --local --np 4 --log-dir logs_test
    cat logs_test/summary.txt

Outcomes and Exit Codes
-----------------------

``drp run`` ends with one line counting the exposures done, skipped and failed, and exits
with:

=========  ===============================================================================
Exit code  Meaning
=========  ===============================================================================
0          every exposure was reduced
3          some exposures were skipped on purpose (listed in the exclude list, or flagged
           BAD by the raw-data QA; see ``--force-excluded`` and ``--force-run``), none failed
1          at least one exposure failed (an error, or the exposure was not found)
=========  ===============================================================================

A local ``drp cluster`` exits in the same way over all its jobs.

Checking a Reduction
--------------------

Every reduction leaves plots of its main steps in ``qa/``, and ``drp qa-science -e <expnum>`` makes a web page that
follows the reduction of an exposure step by step. Both, and the overall quality the DRP gives each exposure, are
described in :doc:`DataQuality`.
