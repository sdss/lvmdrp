Pipeline Overview
=================

This document describes the main steps of the LVM Data Reduction Pipeline (DRP),
as implemented in ``lvmdrp/main.py``.

The pipeline processes raw spectroscopic data from the Local Volume Mapper (LVM)
instrument and produces fully calibrated, sky-subtracted spectra. The main entry
point is :func:`~lvmdrp.main.run_drp`, which orchestrates the full reduction through
:func:`~lvmdrp.main.science_reduction`.

Before the Reduction
--------------------

For each exposure, :func:`~lvmdrp.main.science_reduction` first:

- updates the frames metadata of the night (``update_metadata``) and reads the exposure's
  record from it
- skips the exposure if the raw-data quality pipeline flagged it BAD (``qaqual``), unless
  ``--force-run`` is given; ``run_drp()`` also skips exposures listed in
  ``$LVMCORE_DIR/etc/exclude-exposures.yaml``, unless ``--force-excluded`` is given
- selects the master calibrations of its calibration epoch, the closest epoch at or before
  the exposure's MJD (``get_master_mjd``; the epochs are defined in
  ``$LVMCORE_DIR/calibrations/calibration-epochs.yaml``): pixel mask, pixel flat, bias,
  fiber traces (centroids, sigmas, model), wavelength and LSF, and the twilight fiberflat,
  read from the calibration directory (see :ref:`calib-dir`)

How the master calibrations are made, selected and applied is described in
:doc:`Calibration`.

Pipeline Stages
---------------

The reduction runs in the stages below. Each group of steps can be skipped with a
``drp run`` flag, e.g. to redo only the later steps of an exposure already reduced:

======================  ==========================================================
Flag                    Steps skipped
======================  ==========================================================
``-2d``                 preprocessing, detrending, astrometry, stray light
``-1d``                 fiber extraction
``-wc``                 spectrograph stacking, wavelength calibration, fiberflat,
                        thermal shift correction
``-wr``                 flux-calibration sky, wavelength resampling
``-fl``                 flux calibration and channel combination
``-sk``                 sky subtraction
``-da``                 drpall summary update
======================  ==========================================================

1. 2D Reduction
^^^^^^^^^^^^^^^

The 2D reduction stage (:func:`~lvmdrp.main.reduce_2d`) processes the raw CCD images:

**Preprocessing** (:func:`~lvmdrp.functions.imageMethod.preproc_raw_frame`):

- Overscan subtraction
- Application of pixel masks to flag bad pixels
- Replacement of flagged pixels with NaN values

**Detrending** (:func:`~lvmdrp.functions.imageMethod.detrend_frame`):

- Bias subtraction using master bias frames
- Pixel flat correction
- Cosmic ray rejection and flagging

**Astrometry** (:func:`~lvmdrp.functions.astrometryMethod.add_astrometry`):

- Adds astrometric solution to detrended frames using guide camera coadds
- Processes science, SkyE, and SkyW telescope pointings
- For each telescope, :func:`~lvmdrp.core.astrometry.set_telescope_astrometry`
  writes the ``SCIRA``/``SCIDEC``, ``SKYERA``/``SKYEDEC``, and
  ``SKYWRA``/``SKYWDEC`` keywords (plus ``ALT``/airmass via
  :func:`~lvmdrp.core.astrometry.set_altaz_params`) that the rest of the DRP
  and the drpall summary file rely on (see :doc:`SummaryFile`). These are
  derived in one of three ways, recorded in the ``<TEL>ASRC`` keyword
  (``SCIASRC``/``SKYEASRC``/``SKYWASRC``):

  - ``'GDR coadd'`` — fit independently from that telescope's own guide
    camera coadd WCS solution (used whenever the coadd has ``SOLVED=True``).
  - ``'TES position'`` — for SkyE and SkyW only, when there is no guider
    solution: the position the telescope reported (``TESKYERA``/``TESKYEDE``,
    ``TESKYWRA``/``TESKYWDE``), with the position angle from the commanded
    value.
  - ``'CMD position'`` — the *commanded* pointing from the raw header
    (``POSCIRA``/``POSKYERA``/``POSKYWRA``, etc.), when there is no guider
    solution (and, for SkyE/SkyW, no reported position). The commanded
    position is what the telescope was told to point at, so it can be wrong
    if the telescope did not move there.

- Each telescope's positions carry comments in the same words: *commanded*
  for ``PO<TEL>RA``/``PO<TEL>DE``/``PO<TEL>PA`` (for Sci the tile centre plus
  the dither offset, for SkyE/SkyW the position of the sky field),
  *reported* for ``TE<TEL>RA``/``TE<TEL>DE``, and *adopted* for
  ``<TEL>RA``/``<TEL>DEC``/``<TEL>PA``/``<TEL>ASRC``. The commanded cards are
  written at the telescope without a comment and are easily mistaken for a
  measured position; the DRP gives them and the reported cards their
  comments and leaves their values unchanged.

- The sky fields are then named from the positions the sky telescopes
  observed (:func:`~lvmdrp.core.astrometry.name_sky_fields`): with a guider
  or reported position, ``SKYENAME``/``SKYWNAME`` become the name of the sky
  field nearest that position, within 0.25°, from the list of sky fields in
  lvmcore (``etc/sky_fields.txt``). The names in the raw header are kept in
  ``SKYECNAM``/``SKYWCNAM``, and ``SKYENCHK``/``SKYWNCHK`` record the outcome:
  ``confirmed`` (the same name), ``corrected`` (another name), ``unmatched``
  (no field within 0.25°; the name is kept), or ``unchecked`` (commanded
  position, or no field list; the name is kept). The card is always written.

**Stray Light Subtraction** (:func:`~lvmdrp.functions.imageMethod.subtract_straylight`):

- Models and removes scattered light contamination
- Uses fiber centroid traces to mask fibers, then samples the remaining
  inter-fiber background in strips across the CCD
- Fits a 2D tensor-product P-spline surface to the background samples, posed
  and solved as a quadratic program (via ``osqp``) with independent
  smoothness penalties along the dispersion and cross-dispersion axes
  (:meth:`~lvmdrp.core.image.Image.fit_pspline2d`)
- Iterates with sigma-clipping to reject outlying pixels before the final fit
  (:meth:`~lvmdrp.core.image.Image.fit_pspline2d_iterative`)

2. 1D Extraction
^^^^^^^^^^^^^^^^

The 1D extraction stage converts the 2D CCD images to row-stacked spectra (RSS):

**Fiber Extraction** (:func:`~lvmdrp.functions.imageMethod.extract_spectra`):

- Extracts 1D spectra from each fiber using the fiber trace centroids
- Supports optimal extraction (default) or aperture extraction methods
- Uses pre-computed trace centroids, widths, and PSF models from master calibrations

3. Post-1D Processing
^^^^^^^^^^^^^^^^^^^^^

The post-1D stage performs spectral calibration and combination. Operations are
performed per spectral channel (b, r, z) before final combination:

**Spectrograph Stacking** (:func:`~lvmdrp.functions.rssMethod.stack_spectrographs`):

- Combines the three spectrographs (sp1, sp2, sp3) for each channel
- Produces a single RSS file per channel with all 1944 fibers (648 per spectrograph)

**Wavelength Calibration** (:func:`~lvmdrp.functions.rssMethod.create_pixel_table`):

- Applies the wavelength solution derived from arc lamp exposures
- Assigns wavelength values to each pixel in each fiber

**Fiberflat Correction** (:func:`~lvmdrp.functions.rssMethod.apply_fiberflat`):

- Corrects for fiber-to-fiber throughput variations
- Uses master fiberflat derived from twilight observations
- Spectrograph-to-spectrograph residual factors are no longer fit on the fly
  here; they are pre-measured from science exposures and baked into the
  master fiberflat ahead of time (see :ref:`fiberflat-refinement`). The IFU
  gradient fitted together with the factors is also applied, to the science
  fibers only (header keyword ``<ARM> FIBERFLAT GRADAPP``). This step warns if
  the master fiberflat has not received that correction

**Thermal Shift Correction** (:func:`~lvmdrp.functions.rssMethod.shift_wave_skylines`):

- Refines wavelength calibration using sky emission lines
- Corrects for thermal drifts since the arc lamp calibration (see :ref:`thermal-shift`)

**Flux-Calibration Sky** (:func:`~lvmdrp.functions.skyMethod.combine_skies`):

- Computes the sky subtracted from standard and field stars during flux
  calibration: the median of the science fibers at each wavelength
- Scales the sky of the standard-star fibers to their own exposure times

**Wavelength Resampling** (:func:`~lvmdrp.functions.rssMethod.resample_wavelength`):

- Resamples all spectra onto a uniform wavelength grid
- Uses 0.5 Angstrom dispersion
- Converts to spectral density units (per Angstrom)

4. Flux Calibration
^^^^^^^^^^^^^^^^^^^

Flux calibration converts instrumental counts to physical flux units.

The method is chosen with ``drp run -f``: ``MOD`` (default) uses the standard stars
matched to model spectra, ``STD`` the standard stars, ``SCI`` the field stars in the
science IFU, and ``NONE`` doesn't apply any. Sensitivities are measured for all of
them, so the choice only changes which one is applied.

**Model Selection** (:func:`~lvmdrp.functions.fluxCalMethod.model_selection`):

- Selects appropriate stellar atmosphere models for calibration stars
- Uses cached Gaia XP spectra (the Gaia cache, ``$SAS_BASE_DIR/sdsswork/lvm/sandbox/calib/gaia_cache``
  unless ``$LVM_GAIA_CACHE_DIR`` is set; see :ref:`gaia-data`) and Pollux library models
- Retrieves Gaia DR3 stellar physical parameters (:math:`T_\mathrm{eff}`,
  :math:`\log g`, [M/H]) for each standard star via
  :func:`~lvmdrp.core.fluxcal.get_stellar_params`, preferring a local
  calibration table and falling back to a live Gaia query

**Standard Star Calibration** (:func:`~lvmdrp.functions.fluxCalMethod.fluxcal_standard_stars`):

- Derives sensitivity curves from standard stars observed in the spec telescope
- Uses Gaia XP spectra as reference, retrieved and cached through the
  :class:`~lvmdrp.core.fluxcal.GaiaXPSpectra` class

**Science IFU Star Calibration** (:func:`~lvmdrp.functions.fluxCalMethod.fluxcal_sci_ifu_stars`):

- Additional flux calibration using field stars in the science IFU: the Gaia stars with an
  XP spectrum brighter than G = 14 within 16 arcsec of the center of a live science fiber,
  with no other star of at least 10 % of their flux in the fiber; the 40 brightest are used
- The background of each star is the median of the fibers around its own, leaving out those
  with another star
- Stars fainter than half the sky are not used; brighter stars have more weight, and stars
  beyond about 9 arcsec from the center of their fiber less, as some of their light can be lost
- Records in the header how well the stars measure the calibration (see
  :ref:`sci-fluxcal-quality`)
- With a reference table (``fluxcal_reference`` in ``lvmdrp.yaml``; see
  :ref:`fluxcal-reference`), the curve applied is the reference curve of the night,
  free of the atmosphere, times one factor for the three channels: each field star
  gives a factor per channel, the Gaia flux in the band over the star calibrated with the
  reference and the telluric transmission of the exposure; each channel takes the
  weighted mean of its stars, divided by the level of ``SCI`` against ``MOD`` on that night
  if the table has it, and the exposure the median of the channels measured reliably. The
  telluric transmission is applied as for ``MOD``. Without a table, each channel scales
  the fixed mean curves of lvmcore on its own
- With a reference table, each method's curve is checked against it in shape and color
  before any channel is calibrated, and a method that fails is replaced (see
  :ref:`fluxcal-reference`)

**Apply Flux Calibration** (:func:`~lvmdrp.functions.fluxCalMethod.apply_fluxcal`):

- Applies the sensitivity of the chosen method to all fibers, with a telluric correction
- Produces flux-calibrated frames (FFrame) for each channel

5. Channel Combination
^^^^^^^^^^^^^^^^^^^^^^

**Join Spectral Channels** (:func:`~lvmdrp.functions.rssMethod.join_spec_channels`):

- Stitches the b, r, z channels into a single continuous spectrum
- Handles overlap regions with weighted combination
- Produces the combined frame (CFrame)

6. Sky Subtraction
^^^^^^^^^^^^^^^^^^

**Sky Subtraction** (:func:`~lvmdrp.functions.skyMethod.quick_sky_subtraction`):

- Predicts the sky at the science field with ``lvmskyml``: the spectra of the two sky telescopes are
  described as a sum of known parts (airglow lines, moonlight, zodiacal light and continuum), and a
  trained neural network turns these, with the observing conditions, into the sky at the
  science field
- Renders that sky with the line-spread function of each fiber and subtracts it from the science
  fibers. The SkyE and SkyW fibers get the sky of their own telescope, and the standard-star fibers
  the median sky of the science fibers
- If ``lvmskyml`` cannot be used for an exposure, falls back to the method of earlier versions, which
  takes the sky directly from the spectra of the sky telescopes
- See :doc:`SkyMethods` for both methods and how to choose one
- Produces the final sky-subtracted frame (SFrame), which records the subtracted
  sky in its SKY extension (see :doc:`FrameContents`)

.. _summary-generation:

7. Summary Generation
^^^^^^^^^^^^^^^^^^^^^

**Update Summary File** (:func:`~lvmdrp.utils.metadata.update_summary_file`):

- Updates the drpall summary file with metadata from the reduction
- Includes quality metrics and observation parameters
- See :doc:`SummaryFile` for a full description of the drpall file structure
  and a table mapping each column to its source ``lvmSFrame`` header keyword
- Batch runs (``drp cluster``) skip this step in every job and make the summary once, after
  all the jobs have ended (see `Batch Runs`_); ``drp summary`` makes it by hand
- Only when sky subtraction is skipped (``-sk``), the row goes into a separate file,
  ``drpall-cframe-<drpver>`` (see :doc:`SummaryFile`)

Output Data Products
--------------------

The pipeline produces several intermediate and final data products:

**Intermediate Products** (in ``ancillary/`` directory):

- ``lvm-pobject-*.fits`` - Preprocessed frames
- ``lvm-dobject-*.fits`` - Detrended frames
- ``lvm-lobject-*.fits`` - Stray light subtracted frames
- ``lvm-xobject-*.fits`` - Extracted spectra
- ``lvm-wobject-*.fits`` - Wavelength calibrated spectra
- ``lvm-sobject-*.fits`` - Sky-interpolated spectra
- ``lvm-hobject-*.fits`` - Resampled spectra

**Final Products**:

- ``lvmFrame-{channel}-{expnum}.fits`` - Extracted, wavelength calibrated per channel
- ``lvmFFrame-{channel}-{expnum}.fits`` - Flux calibrated per channel
- ``lvmCFrame-{expnum}.fits`` - Channel combined (full wavelength coverage)
- ``lvmSFrame-{expnum}.fits`` - Sky subtracted (final science product)

.. _running-the-pipeline:

Running the Pipeline
--------------------

Running the DRP needs the environment set up as described in :doc:`Installation`, and
the master calibrations of the epochs to be reduced (``drp get-calibs``; see
:doc:`Calibration`).

To reduce all the science exposures of a night, one exposure, or several::

    drp run -m <mjd>
    drp run -e <expnum>
    drp run -el <expnum> -el <expnum>          # a list
    drp run -er <first>-<last>                 # a range
    drp run -F <expnum_file>                   # a file with one exposure number per line

Steps already done can be skipped with the flags in the table under `Pipeline Stages`_.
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
`Output Data Products`_ and :doc:`DirectoryStructure`). ``<drpver>`` is
``$LVMDRP_VERSION`` if it is set, otherwise the version of the installed package, so
setting it keeps test reductions apart::

    export LVMDRP_VERSION="my_tests"

Batch Runs
^^^^^^^^^^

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
^^^^^^^^^^^^^^^^^^^^^^^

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
