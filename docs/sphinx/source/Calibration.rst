Calibration Processes
=====================

This document describes how master calibration products are created and applied
in the LVM DRP. Calibrations are produced separately from science reduction and
are referenced by the science pipeline via a calibration dictionary.

Overview
--------

The LVM DRP distinguishes between two kinds of calibration work:

1. **Master calibration creation** — processing dedicated calibration exposures
   (bias, dome flats, arc lamps, twilights) to produce reusable reference files.
   This is orchestrated by functions in ``lvmdrp/functions/run_calseq.py`` and
   invoked via the ``drp calibrations long-term`` or ``drp calibrations nightly``
   CLI commands.

2. **Calibration application** — loading the pre-built master files and applying
   them to each science exposure during :func:`~lvmdrp.main.science_reduction`.
   No calibration is re-derived from the science frames themselves (except for a
   per-exposure thermal wavelength shift correction using sky lines; see
   :ref:`thermal-shift`).

Master calibrations are made in the reduction tree of the DRP version that
makes them::

    $SAS_BASE_DIR/sdsswork/lvm/spectro/redux/<drpver>/0011XX/11111/<epoch>/calib/

and are copied by ``drp calibrations create-tag`` into the calibration set the
science reductions read, ``<calibration directory>/<epoch>/`` (the set named by
``calib_dir`` in ``lvmdrp.yaml``; see `Running the Calibration Pipeline`_ and
:ref:`calib-dir`). They are selected at science-reduction time
by :func:`~lvmdrp.utils.paths.get_calib_paths`, which searches for the most
appropriate epoch given the science MJD.

Epoch boundaries themselves are defined in YAML files under
``$LVMCORE_DIR/calibrations/`` and are loaded with
:func:`~lvmdrp.functions.run_calseq.load_epochs_file` /
:func:`~lvmdrp.functions.run_calseq.get_epoch`. Two independent kinds of epochs
are tracked:

- ``calibration`` (``calibration-epochs.yaml``) — boundaries for the master
  calibrations described in this document (bias, traces, wave/LSF, twilight
  fiberflat).
- ``ffactor`` (``fiberflat-factor-epochs.yaml``) — boundaries for the
  fiberflat factor corrections described in :ref:`fiberflat-refinement`. These
  can be finer-grained than the calibration epochs (e.g., capped to a maximum
  number of nights) and are kept in sync with them by
  :func:`~lvmdrp.functions.run_calseq.update_fflat_epochs`.

Calibration Types and Dependencies
-----------------------------------

The pipeline defines the following master calibration products, listed in
dependency order:

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Product
     - File pattern
     - Description
   * - ``pixmask``
     - ``lvm-mpixmask-<camera>.fits``
     - Static bad-pixel mask for each detector
   * - ``pixflat``
     - ``lvm-mpixflat-<camera>.fits``
     - Pixel-level flat field (detector response)
   * - ``bias``
     - ``lvm-mbias-<camera>.fits``
     - Master bias frame (zero-level reference)
   * - ``centroids``
     - ``lvm-mcentroids-<camera>.fits``
     - Fiber centroid traces across the detector
   * - ``sigmas``
     - ``lvm-msigmas-<camera>.fits``
     - Fiber width (sigma) traces across the detector
   * - ``model``
     - ``lvm-mmodel-<camera>.fits``
     - Fiber amplitude traces (PSF model)
   * - ``wave``
     - ``lvm-mwave-<camera>.fits``
     - Wavelength solution trace (pixel → Angstrom)
   * - ``lsf``
     - ``lvm-mlsf-<camera>.fits``
     - Line Spread Function (FWHM in Å vs. wavelength)
   * - ``fiberflat_twilight``
     - ``lvm-mfiberflat_twilight-<channel>.fits``
     - Relative fiber-to-fiber throughput correction

Each calibration type depends on the products above it:

- ``bias`` requires ``pixmask``
- ``trace`` (centroids, sigmas, model) requires ``pixmask``, ``pixflat``, ``bias``
- ``wave`` / ``lsf`` require ``pixmask``, ``pixflat``, ``bias``, and all trace products
- ``fiberflat_twilight`` requires all of the above

Long-term vs. Nightly Calibrations
------------------------------------

Calibrations can be produced in two modes:

**Long-term calibrations** (default) are derived from a manually curated
reference epoch — typically one or two nights observed under photometric
conditions. They are identified by the ``lvm-m*`` filename prefix and are
reused across multiple science MJDs until conditions change significantly.

**Nightly calibrations** are derived fresh each night and use the ``lvm-n*``
prefix. They are selected when ``use_longterm_cals=False`` is passed to
:func:`~lvmdrp.main.science_reduction`, or with ``drp run --use-nightly-cals``.

Both modes produce identical calibration products; the distinction is in their
cadence and reuse policy.

Master Bias
-----------

**Function**: :func:`~lvmdrp.functions.run_calseq.create_bias`

**Inputs**: The bias exposures of the epoch's bias nights (about 100–130 per
camera; at most 200 are used, chosen at random).

**Process**:

1. Each bias frame is preprocessed (overscan subtraction, pixel masking) and
   detrended.
2. The frames are scaled to a common level (the median of each frame) and
   median-combined into a single ``lvm-mbias-<camera>.fits`` file per detector
   (9 cameras total: b1–b3, r1–r3, z1–z3). The median is taken a strip of rows
   at a time (:func:`~lvmdrp.core.image.combine_median_from_files`), so a camera
   needs about 1 GB of memory whatever the number of frames.

**Output**: Master bias frames used in subsequent detrending steps.

Fiber Traces
------------

**Functions**: :func:`~lvmdrp.functions.run_calseq.create_traces` /
:func:`~lvmdrp.functions.run_calseq.create_nightly_traces`

**Inputs**: Dome flat exposures illuminated by two different continuum lamps —
LDLS (broad-spectrum, used for b/r channels) and Quartz (used for z channel).
Typically 24 frames total (12 per lamp type) are combined.

**Process**:

1. Dome flats are 2D-reduced (preprocessed and detrended using the master bias
   and pixel flat).
2. Fiber centroids are located along the cross-dispersion axis and traced across
   the full CCD using polynomial fits (degree 4 by default).
3. Fiber widths (sigma of the cross-dispersion profile) are traced similarly
   (degree 8 polynomial).
4. A PSF amplitude model is also traced (degree 5 polynomial).

**Outputs**:

- ``lvm-mcentroids-<camera>.fits`` — fiber centroid positions vs. column
- ``lvm-msigmas-<camera>.fits`` — fiber width vs. column
- ``lvm-mmodel-<camera>.fits`` — fiber amplitude model vs. column

These traces are used during science reduction for stray light subtraction
(centroids only) and 1D spectral extraction (all three).

Wavelength Solution and LSF
----------------------------

**Functions**: :func:`~lvmdrp.functions.run_calseq.create_wavelengths`, which calls
:func:`~lvmdrp.functions.rssMethod.determine_wavelength_solution`

**Inputs**: Arc lamp exposures (typically 24 frames: 12 at 10 s exposure and
12 at 50 s) covering all three spectral channels. Multiple lamp types are used
to ensure adequate line coverage across the full wavelength range.

**Process**:

1. Arc frames are 2D-reduced and 1D-extracted using the master fiber traces.
2. A reference fiber spectrum is used to identify known arc lines from a
   pre-defined line list (pixel–wavelength maps in ``lvmdrp/etc/wavelength``).
3. For each fiber, Gaussian profiles are fitted to the arc lines. This yields
   the line centroid (in wavelength, for the wavelength solution) and the line
   FWHM (in Angstroms, for the LSF). The measurements of all arcs are combined
   per fiber and line by the median, after the shifts between the arcs are
   removed; the zero point is the median shift. An arc taken with a warm detector
   (above -80 °C) is left out. An arc that measured fewer than
   half of the lines of the arcs with the same lamps and exposure time, or is
   shifted by more than half a pixel, is left out. A fiber keeps a line only if
   it was measured in at least half of the arcs able to measure that line (the
   most arcs measuring it in any fiber), so that a line found in only one or a
   few arcs cannot pull the fit. Each line is then compared with the same line in
   the neighboring fibers: a position that does not agree with them is replaced
   by the one they give, a missing line is filled in, and a line that none of
   them measured is dropped. The header of the master counts the arcs left out
   (``<CAM> WAVE NREJECT``) and the lines replaced, filled in and dropped
   (``NREPLACE``, ``NFILL``, ``NDROP``).
4. A polynomial (default degree 6 in dispersion) is fitted per fiber to
   map CCD pixel position to wavelength. Polynomial coefficients are stored in
   a :class:`~lvmdrp.core.tracemask.TraceMask` object.
5. A separate polynomial (default degree 4) is fitted per fiber to the
   measured FWHM as a function of wavelength. This is the Line Spread Function
   (LSF) — the Gaussian width of the instrumental profile at each wavelength.
6. Coefficients for both solutions are interpolated across fibers where fitting
   failed (e.g., dead or low-S/N fibers).

**Outputs**:

- ``lvm-mwave-<camera>.fits`` — per-fiber wavelength solution as polynomial
  coefficients and evaluated pixel table
- ``lvm-mlsf-<camera>.fits`` — per-fiber LSF (FWHM in Å) as polynomial
  coefficients and evaluated pixel table

**Application to science**: During science reduction,
:func:`~lvmdrp.functions.rssMethod.create_pixel_table` loads these master files
and evaluates the polynomial coefficients at each fiber's native pixel positions
to produce a 2D array (nfibers × npixels) of wavelength and FWHM values. During
wavelength resampling, the LSF array is linearly interpolated onto the new common
wavelength grid and propagated through to the final ``lvmCFrame`` product as the
``LSF`` FITS extension.

.. _thermal-shift:

Thermal Wavelength Shift Correction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The arc-derived wavelength solution is a static calibration and does not
account for thermal drifts or mechanical flexure between the calibration epoch
and a given science exposure. A per-exposure zero-point correction is applied
during science reduction by
:func:`~lvmdrp.functions.rssMethod.shift_wave_skylines`.

The correction procedure is as follows:

1. For each fiber individually, Gaussian profiles are fitted to one or more
   known sky emission lines (e.g., [O I] 5577 Å). The difference between each
   fitted line centroid and its known vacuum wavelength gives a per-fiber,
   per-line offset in Angstroms. Fibers that are dead, belong to the Spec
   telescope, or have S/N < 10 around the sky lines are skipped.

2. The per-fiber offsets are smoothed along the slit within each spectrograph
   separately: a median filter is applied first, then a spline is fitted to the
   surviving fibers. This produces a smooth ``fiber_offset_mod`` array that
   varies continuously across the 648 fibers of each spectrograph.

3. Only the **zeroth polynomial coefficient** of the stored wavelength trace is
   adjusted (``wave_trace['COEFF'][:,0] -= fiber_offset_mod``). The higher-order
   coefficients — which encode how wavelength varies with pixel position along
   the dispersion axis — are left unchanged from the arc calibration.

The consequence is that the *shape* of the wavelength solution (spectral
sampling, relative pixel spacing) is entirely determined by the arc lamps.
The sky-line step corrects only the zero-point of each fiber's wavelength
array, accounting for any rigid shift since the arc was taken. It does not
re-derive or re-fit the full wavelength polynomial.

**Reference sky lines** (``REF_SKYLINES`` in ``core/constants.py``, current as
of this documentation):

.. list-table::
   :header-rows: 1
   :widths: 15 40 45

   * - Channel
     - Wavelengths (Å, vacuum)
     - Notes
   * - b
     - 5577.35
     - [O I]; sole bright isolated line in the blue channel
   * - r
     - 6363.78, 7358.68, 7392.21
     - [O I]; OH, OH
   * - z
     - 8399.18, 8988.38, 9552.55, 9719.84
     - OH, OH, OH, OH

Lines were hand-picked as bright, isolated (non-doublet) features in the UVES
sky atlas. The per-fiber offset is the median over all lines in the channel.

Twilight Fiberflat
------------------

**Function**: :func:`~lvmdrp.functions.run_calseq.create_twilight_fiberflats`

**Inputs**: Twilight sky exposures taken near dawn or dusk (typically 12–24
frames per epoch). Because the twilight sky is a smooth, near-featureless
continuum, it provides a clean measure of the relative throughput of each
fiber at the time of the calibration sequence.

**Process**:

1. Twilight frames are 2D-reduced, 1D-extracted, and wavelength-calibrated
   using the master traces and wave/LSF solutions described above.
2. Spectra are resampled onto the common 0.5 Å wavelength grid for each
   channel (b, r, z).
3. A reference spectrum is formed (default: the ``nanmedian`` across all
   fibers). Each fiber is divided by the reference to measure its relative
   throughput as a function of wavelength.
4. The per-fiber throughput curves are smoothed spatially (across the slit)
   using a polynomial fit and a spline or polynomial smoothing kernel to
   suppress noise while preserving real large-scale throughput gradients.
5. The gradient across the science IFU and the spectrograph factors are removed
   from each exposure before the exposures are combined: the gradient from the
   science fibers only, the factors from all fibers. The keywords
   ``<channel> TWIREM`` of the master give what was removed (median and standard
   deviation over the exposures: ``GX`` and ``GY`` in % per 10 mm, ``F1`` to
   ``F3`` in %), and the K-mirror angle, focus and temperatures of the twilights.
6. The standard-star fibers are lit one at a time, one in each twilight exposure
   (header keyword ``CALIBFIB``). The flat of each standard fiber is taken from
   the exposure in which it was lit; in the other exposures it is left out.
   A standard fiber named by ``CALIBFIB`` that received no light (below half of
   its science neighbors) is left out as well.
7. Dead or low-S/N fibers, and standard fibers without a lit exposure, are
   interpolated from their neighbors on the slit. The header keywords
   ``STDFMEAS`` and ``STDFINTP`` give the number of standard fibers measured and
   interpolated, and ``STDFMISS`` the numbers of the P1 fibers not measured.
8. Normalisation is anchored to a reference wavelength (e.g., the [O I]
   5577 Å sky line for the blue channel) to set the absolute scale.

**Outputs**:

- ``lvm-mfiberflat_twilight-<channel>.fits`` (one per channel: b, r, z)

**Application to science**: Applied by
:func:`~lvmdrp.functions.rssMethod.apply_fiberflat` to the
wavelength-calibrated science RSS to remove fiber-to-fiber throughput
variations before sky subtraction. This step simply divides the science RSS
by the master fiberflat; it no longer fits any correction factors itself
(see :ref:`fiberflat-refinement` for where those come from) and emits a
warning if the master fiberflat's ``<channel> FIBERFLAT SKYCORR`` header
keyword is not set, meaning it has not received the spectrograph-to-spectrograph
correction below.

.. _fiberflat-refinement:

Science Fiberflat Refinement
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The master twilight fiberflat corrects fiber-to-fiber throughput but can
retain residual spectrograph-to-spectrograph (sp1/sp2/sp3) offsets. These are
measured from science exposures and baked into the master fiberflat itself,
rather than being re-fit for every exposure at apply time.

**Measuring the factors** —
:func:`~lvmdrp.functions.run_calseq.measure_fiberflat_factors` inspects
wavelength-calibrated science (or twilight) frames for a given MJD/channel,
fits the ratio of each fiber's flux around a bright sky line (and a nearby
continuum region) to the group median, and records per-group correction
factors plus an optional IFU illumination-gradient term
(:class:`~lvmdrp.core.fit_profile.IFUGradient`, ``fit_gradient=True``). Factors
and gradient coefficients are written to the frame header (``FIBERFLAT
FACTOR<n>``, ``FIBERFLAT GCOEFF<n>``) and can be dumped to a CSV table
(``write_table=True``) for offline experimentation. This is exposed via the
``drp ffactors-experiment`` CLI command.

**Applying the correction** —
:func:`~lvmdrp.functions.run_calseq.create_fiberflats_corrections` resolves
the requested MJD to a ``ffactor`` epoch (:func:`~lvmdrp.functions.run_calseq.get_epoch`
with ``epochs_kind="ffactor"``), which lists the science (or twilight) MJDs to
source the correction from and the range of ``calibration`` epochs it should
be applied to. For each affected calibration epoch it undoes any previously
applied correction, re-derives the factors from the epoch's science
exposures, multiplies the master fiberflat by the resulting smooth correction
map, and sets the ``SKYCORR`` header keyword. The factors are applied to all
fibers; the IFU gradient fitted together with them is applied to the science
fibers only, normalised to unit mean over them, and recorded with the
``GRADAPP`` header keyword (flats corrected before ``GRADAPP`` existed carry the
factors only, and are undone accordingly). This is exposed via the
``drp fiberflat-corrections`` CLI command, which also accepts
``--undo-correction`` to strip a correction without recomputing one.

.. _fluxcal-reference:

Flux-Calibration Reference
--------------------------

The ``SCI`` flux calibration scales a sensitivity curve to the field stars of the
exposure. With a reference table, that curve is the reference of the night: for each
channel and night, the ``MOD`` sensitivity of a DRP version's exposures (the median of
the night, then a running median over the nights within ``--half-window`` on each side).
The running median restarts at each break, a night on which the throughput changed, and
a night takes the curve of the nearest night on its own side of the breaks. Only
exposures whose ``MOD`` sensitivity is measured on at least 8 standard stars are used.

The table is built from the FFrames of a reduced version and written into the
calibration directory as ``fluxcal/<name>``::

    drp fluxcal reference --drpver <version> --jobs 8

``--first-mjd`` and ``--last-mjd`` limit the nights, ``--breaks`` replaces the default
breaks, ``--exptime 900`` uses only the exposures of that exposure time, and
``--calib-dir`` writes into another calibration directory. An existing table of the same
name is kept as ``<name>.old.fits``. The reductions use the table named by
``fluxcal_reference`` in the ``science_reduction`` section of ``lvmdrp.yaml``; with no
name, ``SCI`` scales the fixed mean curves of lvmcore, and the sensitivity curves are not
checked. If the table named there is missing or cannot be read, ``drp run`` stops at the
start: get it with ``drp get-calibs``, or leave the name empty. The header keyword
``FLUXREF`` of the frames records the table used, or ``none``.

The table for DRP 2.0, ``lvm-fluxref-drp1.3.2-261229.fits``, is built from the FFrames of
1.3.2, whose twilight flats interpolated the standard-star fibers. This makes its ``MOD``
curves about 14% too low, alike in the three channels, on all nights before the shutdown of
August 2026. Since then these fibers get more blue light than the science fibers, so the
error depends on the wavelength. The curves of the nights from 61277 on are corrected for this,
by up to 20% at 3600 Angstrom and 3% in ``z`` (keyword ``CORRFROM`` and ``HISTORY`` in the table).

An exposure whose science telescope has no position (``SCIRA`` and ``SCIDEC`` are 0) gets no
``SCI`` calibration, because the stars in its field are not known. It is calibrated with the
standard stars if it has them; otherwise ``FLUXCAL`` is ``NONE``.

The field stars give a level that differs from that of ``MOD`` by a few percent and changes
slowly with time. It is measured in the exposures that have both, reduced with a reference
table, and added to the table::

    drp fluxcal sci-level --table <name> --drpver <version> --jobs 8

For each channel and night this is the median of 100 ln(``SCI``/``MOD``) over the exposures
within ``--half-window`` nights (30 by default; more where there are fewer than 3 exposures),
not across the breaks of the table. Only exposures calibrated with ``MOD`` whose ``SCI`` is
measured reliably are used. The reductions take the level out of ``SCI``; with a table without
it, ``SCI`` is not corrected and the log says so.

With a reference, every exposure's flux calibrations are also checked against it before
any is applied (:func:`~lvmdrp.functions.fluxCalMethod.reference_check`). For each channel
and method (``MOD``, ``STD``, ``SCI``), with the telluric transmission of the exposure
where the method's curve includes it:

- the level, 100 ln of the median ratio to the reference in a band clear of strong
  telluric absorption (b 4000–5500 Å, r 6000–6800 Å, z 8400–8900 Å), is recorded only:
  clouds change it, and the curve of the exposure is then the right one;
- the shape, the level of the upper half of the band minus that of the lower half, and
  the color, the level minus the median level of the three channels, must be within 10.

A method that fails in a channel is replaced there by the first of ``MOD``, ``SCI`` and
``STD`` that passes (``NONE`` if none does), and the frame's header says so. The values
are in the header: ``FR<M>L<C>``, ``FR<M>S<C>`` and ``FR<M>C<C>`` for method ``<M>`` in
channel ``<C>``, ``FRFAIL<C>`` the methods that fail, ``FRREFN<C>`` the night of the
reference.

.. _mod-fluxcal-quality:

Quality of the MOD Calibration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The header of the frames says how well the standard stars measure ``MOD``:

- ``MODNST<C>``: the number of standard stars used in channel ``<C>``;
- ``MODERR<C>``: the error of the calibration in percent expected from its stars, the scatter
  between them over the square root of their number (-999.9 with fewer than 3 stars). It is not
  included in the errors of the spectra;
- ``S<n>_CHI2``: chi-square per pixel of the best-fitting stellar model of standard star ``<n>``, over
  all three channels. The errors include 5 % of the model, so it tells a poor fit from a good one,
  but is not a reduced chi-square in the strict sense.

``MOD`` is applied with at least 8 stars. The expected error and the chi-square do not change
which method is applied. The error shows whether the stars agree, not whether they saw the same
conditions as the science fibers during the whole exposure.

.. _sci-fluxcal-quality:

Quality of the SCI Calibration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``SCI`` is applied when the standard stars can't be used, also when its quality is poor. There
is one exception: a mean sensitivity above 1e-12 erg / (ct cm2), more than 10 times the normal
value. If ``SCI`` is ``ok`` it is kept, since the exposure may have lost most of its light; if it
is ``unreliable``, ``STD`` is used in all three channels. The header of the frames and the
summary file say how far to trust ``SCI``, for each channel ``<C>``:

- ``SCINST<C>``: the number of field stars used;
- ``SCIERR<C>``: the error in percent expected from the scatter between the stars, their number
  and their weights (-999.9 with fewer than 3 stars);
- ``SCIFLG<C>``: ``ok`` or ``unreliable``. A channel is measured reliably with at least 3 stars
  and an expected error of at most 7.5 %. With a reference table the three channels share one
  factor, and all three are ``ok`` if at least two of them are measured reliably.

They are recorded in every exposure, also when ``SCI`` is not the method applied.

.. _lost-light:

Exposures That Lost Light
~~~~~~~~~~~~~~~~~~~~~~~~~

In a few exposures the light stopped before the end, but the spectra are divided by the whole
exposure time. ``MOD`` and ``STD`` can't correct for that: each standard star has a short exposure
of its own, one after the other, and those observed before the light stopped are normal. The
fluxes would be too low. ``SCI`` does correct for it, since the field stars are in the science
exposure itself.

Such an exposure is found by its standard stars: after a certain one, those acquired have no
light. It counts as real if ``SCI`` is reliable and is higher than ``MOD`` by at least half of the
light that is missing (in the logarithm). ``SCI`` is then applied in all three channels. The header says:

- ``LITFLAG``: ``none``; ``lost`` (``SCI`` is applied); ``suspected`` (the standards show a loss, but
  ``SCI`` is not reliable enough to tell, and the choice of the method is not changed); or
  ``unknown`` (no standard star has light);
- ``LITTIME``: how long there was light, in seconds, from the times of the standard stars. It is the
  exposure time if no loss was found. ``EXPTIME`` is not changed;
- ``LITSCI``: the ratio of the ``SCI`` and ``MOD`` sensitivities.

The fluxes of an exposure marked ``lost`` are good to about 5--10 %, and its signal-to-noise is that
of the shorter time. The fluxes of its standard-star fibers are too high, because the factor for the
missing light does not apply to them. A loss in the last 100 seconds or so is not found.

Running the Calibration Pipeline
---------------------------------

Most users download the masters instead of making them (``drp get-calibs``; see the
end of this section). Making them needs the raw calibration exposures of the epoch.

The masters are made per calibration epoch. ``--from-epochs`` takes the nights
of each calibration from ``calibration-epochs.yaml``; without it the twilight
nights default to the ``-m`` date::

    # Check the epochs file
    drp calibrations validate-epochs

    # Summarize the frames the build would choose for every epoch (one line per epoch)
    drp calibrations selection-summary

    # After a batch run: which epoch builds finished, failed or are still to run
    drp calibrations build-status --ended

    # List the exposures each master of an epoch will use, then make them
    drp calibrations long-term -m <epoch> --from-epochs --dry-run
    drp calibrations long-term -m <epoch> --from-epochs

    # Redo only some of them, e.g. only the wavelength solutions
    drp calibrations long-term -m <epoch> --from-epochs --skip-bias --skip-trace --skip-twilight

    # Twilight fiberflats on their own
    drp calibrations fiberflats -m <mjd>

    # Nightly calibrations
    drp calibrations nightly -m <mjd>

``selection-summary`` runs each step of the build as a dry run for every epoch of the epochs
file (or those given with ``-m``, ``-l`` or ``-r``), so its selection is exactly the build's,
and writes one line per epoch with the number of bias, trace, arc and twilight exposures
(``lvm-calibrations-selection.txt``; the frames themselves go into the CSV file of the same
name). Below it are listed the epochs to look at before a run: a step that found no frames or
failed, fewer than nine cameras, fewer than half the usual number of exposures, or a
calibration type with an implausible number of nights in the epochs file (more than 40, e.g. a
mistyped range such as ``61277-612780``, which is not selected). It reads the nights'
metadata as the build does, extracting them from the raw frames where missing, so it needs the
raw data and is best run where the build runs.

``build-status`` reports how the latest build of each epoch ended, from the files the build
leaves: its PROGRESS file (beside the log), the summary of the epoch and its masters. Outcomes
are *finished*; *check* (all steps done, but no summary or the frame table is not complete);
*failed* (stopped in a step, with the error); *no end* (still running, or killed, e.g. by Slurm
at its time or memory limit); *not started*; and *unknown* (a log without PROGRESS lines).
It writes ``lvm-calibrations-status.txt`` and the epochs to run again, one per line, in
``lvm-calibrations-status-rerun.txt``: failed and not-started epochs, and with ``--ended``
(the batch has ended) also those with no end line. It also prints the command to run them
again with ``drp calibrations cluster`` and ``--skip-done``, so that the masters already made are
kept. ``-d`` gives the version label (by default the current one).

Each step uses the masters before it (bias, traces, wavelength/LSF, twilight
fiberflats), so redoing one means redoing the ones after it. ``--skip-done``
skips steps already done. A full epoch takes about two days on one Utah node.

The log of a run, ``lvm-calibrations-11111-<epoch>.log`` in the epoch's folder of the
reduction tree, records every fit. To see where a run is, look at the lines that start
with ``PROGRESS``: one when the run starts, one when each step (bias, trace, wave, dome
with ``--with-dome``, twilight) starts and ends, a few at the main stages inside a step,
and one when the run ends or stops. They are also written to a small file next to the log,
``lvm-calibrations-11111-<epoch>-progress.txt``::

    grep PROGRESS lvm-calibrations-11111-<epoch>.log
    cat lvm-calibrations-11111-<epoch>-progress.txt

Each step's end line gives its duration and its peak memory, e.g.
``PROGRESS long-term 60465: step 2/4 trace done (4 h 10 min, peak memory 6.4 GB)``,
and the last line the peak memory of the whole run, which is what to allow per epoch
when several epochs are run at once. On Linux the peak is reset at the start of each
step, so each step reports its own; elsewhere (e.g. macOS) the peak of the run so far
is given, marked "so far".

Fiberflat factor corrections (see :ref:`fiberflat-refinement`) have their own
commands::

    # Experiment with fiberflat factor measurement parameters, without applying them
    drp calibrations ffactors-experiment -m <mjd> --drpver <drpver> --channel b

    # Apply the correction to the master fiberflat for a calibration epoch
    drp calibrations fiberflat-corrections -m <mjd>

    # Undo a previously applied correction
    drp calibrations fiberflat-corrections -m <mjd> --undo-correction

The masters are then copied into the calibration set that science reductions
read::

    drp calibrations create-tag -m <epoch>
    drp calibrations create-tag -m <epoch> --calib-dir $SAS_BASE_DIR/sdsswork/lvm/sandbox/calib_<name>

``create-tag`` copies the masters of the epoch (bias, traces, wavelength and LSF,
twilight flats) from the reduction tree into ``<set>/<epoch>/`` of the calibration
set in use (``--calib-dir``, else ``calib_dir`` in ``lvmdrp.yaml``), **replacing the
files of the same name there**. A symbolic link in the set is replaced by the file,
so the set it points to is not changed. The shared ``sandbox/calib`` is refused
unless ``--into-sandbox-calib`` is given. If the set has a ``MANIFEST.csv`` (made by
``build-calib-set``), ``create-tag`` first checks the set against it and stops if
anything changed underneath (``--accept-changes`` goes ahead), then updates the
manifest and adds a note to the set's ``README.txt``. ``--dry-run`` lists what
would be copied. ``drp calibrations tag-pixelflats`` copies pixel flats into
``pixelmasks/`` of the set in use in the same way. The calibration set of a release is a copy
of the development set made with ``drp calibrations copy-calib-set`` (see :ref:`release-run`).

Several epochs can be run as a batch, one job per epoch, through Slurm at Utah or on the
current machine with ``--local`` (see :doc:`RunningAtUtah` and Batch Runs in :doc:`Overview`)::

    drp calibrations cluster --routine long-term --from-epochs -r <first>-<last>
    drp calibrations cluster --routine long-term --from-epochs -r <first>-<last> --local --np 4

Each job has its log in ``--log-dir``, with one line per job in ``summary.txt``; no drpall is
made. A local run exits with 1 if any job failed. Before the jobs start, the metadata of every
night the epochs read (all calibration types, from the epochs file with ``--from-epochs``) are
regenerated, one night at a time, so that jobs sharing a night do not all build its metadata at
once; ``--skip-metadata`` leaves this out. ``--epochs-file`` is passed on to every long-term
job, so the jobs use the same epochs file as the batch (without it, the default one in
lvmcore). ``drp calibrations build-status`` then tells which epochs finished, failed or are
still to run (see above).

**Epochs that read the same nights.** Some epochs share nights in the epochs file, usually bias
nights. Two such epochs must not run at the same time: both would preprocess the same frames
into the same files, and the first to finish would delete preprocessed frames the other still
needs (the ancillary files, see :ref:`calibration-quality`). Run the later epoch only after the
earlier has completely finished, in a later batch; it then preprocesses the shared frames again,
which takes a few minutes. A local run with ``--np 1`` does this by itself, since its epochs run
one after another. Before the jobs start (and with ``--dry-run``), ``cluster`` warns of the
epochs of the run that share nights and names the nights. If the rule was not followed,
``build-status`` reports the later epoch as *check* (its frame table is not complete); its
masters are not affected.

The calibrations have their own QA commands (``drp calibrations qa-wavelengths``,
``qa-arc-sky``, ``qa-twilights``, ``qa-domes``, ``qa-fiberflats``,
``qa-pixelflats``, ``qa-raw-pixelflats``), and ``long-term`` writes QA plots into
the ``qa/`` folder next to the masters. Tables of quality values and checks of them are
described in :ref:`calibration-quality`.

Pre-built master calibrations can be downloaded from the SAS::

    drp get-calibs -m <mjd>

.. _calibration-problems:

Problems of the Calibrations
----------------------------

Each long-term build ends by writing a short list of what is wrong with its epoch, in plain
words, beside its log: ``lvm-calibrations-11111-<epoch>-problems.txt``. Look at it before the
calibrations are used. To make one list for all the epochs, the errors first::

    drp calibrations qa-calib-problems -d <drpver>          # the epochs of a build
    drp calibrations qa-calib-problems --calib-dir <dir>    # the epochs of a calibration set

The list is written to ``lvm-calibrations-problems.txt`` (``-o`` for another name). There are two
levels:

- ``ERROR``: do not use the calibration before someone has looked at it. A master is missing or
  cannot be read, the build stopped, or fewer than 8 of the 12 standard-star fibers have a measured
  twilight flat, so that the standard stars should not be used for the flux calibration.
- ``WARNING``: the calibration can be used, but not everything was as it should be. One to four
  standard-star fibers have no measured flat; a fiber named in the header of a twilight received no
  light; an arc set is incomplete; a master was made from few exposures; frames were marked bad.

A calibration set holds only the masters, so with ``--calib-dir`` only these are checked; the notes
of the build and its frame tables are read with ``-d``. The list reports problems, it does not stop
a build or leave anything out.

``create-tag`` and ``build-calib-set`` write the list of each epoch they copy masters of into the
calibration set, beside the masters: ``<epoch>/lvm-mproblems-all.fits``. The reduction of a science
exposure reads it, and sets the flag ``CALIBPROBLEM`` of the channels with an ``ERROR``; the header card
``<channel> CALIB PROBLEM`` names the calibrations. A ``WARNING`` sets no flag. Without a list the check is
not made. For a set made earlier, write the lists of all its epochs with::

    drp calibrations qa-calib-problems --calib-dir <dir> --into-set

For values that differ from those of other frames or epochs, see
:ref:`calibration-quality`.

.. _calibration-quality:

Quality of the Calibrations
---------------------------

Three commands turn a calibration build into numbers that can be checked, instead of figures
to look through (:mod:`lvmdrp.qa.calibrations`). The long-term build runs the first and the checks
of its epoch itself (below); the commands also run them by hand.

**A table of the calibration frames** of an epoch build, one row per frame and camera::

    drp calibrations qa-calib-frames -e <epoch> -d <drpver>

The values are read from the headers of each frame's files, not measured again:

- the preprocessed frame (``p``, ancillary): overscan level and scatter of each amplifier,
  gain and read noise (usually as in the raw header), image type, exposure time, lamps,
  ``QAQUAL`` (the observers' mark) and ``DRPQUAL`` (the pipeline's flags);
- the extracted frame (``x``, ancillary; arcs and twilights): the shift of the fibers from the
  master traces, and the range and mean of the fiber positions and widths;
- the per-exposure fiber flat of a twilight (``f``, ancillary): the spectrograph factors and
  the gradient across the IFU;
- the per-exposure wavelength solution of an arc (``calib``): the RMS of the dispersion and
  LSF fits.

The overscan values and fiber shifts exist only in the ancillary files, so the table must be
made before those are deleted. It is written to ``calib/lvm-qa_frames-<epoch>.fits`` in the
epoch's folder of the build (``create-tag`` copies only the masters, ``lvm-m*``).

**At the end of each epoch's build**, ``drp calibrations long-term`` writes the frame table
itself, checks the frames (and the masters, if a master table of the version already exists),
and writes the summary ``lvm-calibrations-11111-<epoch>-qa.txt`` beside the log. Each step of
the build hands over the frames it chose, and the build checks that the table holds every one of
them with all its files read. The result is in the table's header (``COMPLETE``, ``NCHOSEN``,
``NMISSING``) and on the first lines of the summary, with any missing frame listed::

    frame table complete: yes (403 frames chosen by the build, 0 missing)

**Then the build deletes the ancillary files** of the frames it chose, but only if the table is
complete. Two kinds are kept: the per-exposure fiber flats (``fflat``) and the extracted arcs
(``xarc``), which ``long-term --remeasure-arcs`` and the wavelength checks (``qa-wavelengths``,
``qa-arc-sky``) reuse; together they are a few per cent of the ancillary files. The deleted files
are listed in ``lvm-calibrations-11111-<epoch>-deleted.txt`` beside the log, and the last line
of the summary gives their number and size::

    ancillary files: <n> deleted (<size> GB, listed in lvm-calibrations-11111-<epoch>-deleted.txt), <m> kept (fiber flats, extracted arcs)

``--keep-ancillary`` keeps them all, for a build to be looked into. If the table is incomplete,
or this step fails, nothing is deleted and the summary says why; a failure is logged and does not
stop the build, and the table can then be made by hand with ``qa-calib-frames``.

**When the ancillary files are still there**, ``qa-calib-check -e <epoch> -d <drpver>`` makes
the frame table again from them before checking it, so that the table reflects the current code:
builds made before the build wrote its table can be checked, and changes to the table or the
checks can be tried on any build that still has its files. When they are gone, the saved table
is used. A saved table is never replaced by a smaller one: if the rebuilt table would lack any of
its frames (ancillary files deleted in part), the saved table is kept, and the summary says so.
A rebuilt table keeps the build's ``COMPLETE``, ``NCHOSEN`` and ``NMISSING`` and is marked
``REBUILT``. ``--no-rebuild`` uses the saved table as it is. The first line of the summary says
which table was used.

**A table of the masters**, one row per epoch, kind and camera, measured from the masters
themselves, so it works on any calibration set, including those whose ancillary files are gone::

    drp calibrations qa-calib-masters                     # the calibration set in use
    drp calibrations qa-calib-masters --calib-dir <dir>   # another calibration set
    drp calibrations qa-calib-masters -d <drpver>         # the masters in the reductions of a version

It gives the level and noise of each quadrant of the master bias, the fiber positions, spacing
and widths, the wavelength, dispersion and LSF width at the reference column, and the median,
scatter and low fibers of the twilight fiber flat, with bad pixels and fibers. It is written to
``qa/calib/masters/lvm-qa_masters.fits`` of the calibration set or the version.

**Checks of the tables**, with a short text summary of the outliers::

    drp calibrations qa-calib-check -e <epoch> -d <drpver>     # one epoch of a build
    drp calibrations qa-calib-check --masters-table <table>    # every epoch of a master table

- *Masters* are compared with those of the neighbouring epochs: the median of the three epochs
  before and, separately, of the three after. A master is an outlier if it differs from both,
  in the same direction, by more than 5 times the usual scatter between consecutive epochs and
  by more than a smallest change worth reporting (e.g. 0.3 e\ :sup:`-` for a bias level, 0.5
  pixel for the fiber positions, 0.05 Å for the LSF width). A lasting change of the instrument
  differs from one side only and is not reported. The first and last epochs have one side only;
  their outliers are marked "one-sided", since there an outlier cannot be told from a step.
- *Frames* are compared with the other frames of the same kind and camera of the epoch, and
  frames with ``DRPQUAL`` not 0 or ``QAQUAL`` not GOOD are listed. Here too a difference must
  exceed a smallest change (e.g. 10 ADU for an overscan level, which drifts by a few ADU between
  frames, and 0.3 pixel for the fiber shift).

With ``-e``, the masters of the epoch in the ``-d`` build are measured and compared with the
other epochs of a master table (by default that of the version, else that of the calibration
set; it should hold masters of the same version, or version differences show up as outliers),
the frame table of the epoch is checked, and the summary is written beside the log of the
build, as ``lvm-calibrations-11111-<epoch>-qa.txt``. Outliers are only listed: nothing is
excluded, flagged or rebuilt; whoever reviews the epoch decides what to do. Without ``-e``, every epoch of the master
table is checked and one summary is written beside it (``lvm-qa_masters-summary.txt``): the
number of outliers of each epoch, then their list. The frame check needs the epoch's frame
table, so it is run when an epoch is built; the master check needs the neighbouring epochs,
so it is most useful once all the epochs of a version are built.

**Figures.** Without ``-e``, the command also draws the master table (``--no-plots`` to skip
them; ``--label`` names the set in the titles), beside the summary:

- ``lvm-qa_masters-values.png``: the main quantities of the masters against epoch, one row of
  panels per quantity, one column per channel, one line per spectrograph (blue circles
  spectrograph 1, orange squares spectrograph 2, green triangles spectrograph 3). Fiber positions
  and wavelengths are shown as the change from the camera's median over all epochs. The outliers
  of the checks are ringed; dashed rings are the one-sided ones of the first and last epochs.
- ``lvm-qa_masters-values-<kind>.png``: every quantity measured on one kind of master (bias,
  centroids, sigmas, wave, lsf, fiberflat_twilight), as measured, laid out the same way, with
  the first and last epochs shaded.
- ``lvm-qa_masters-map.png``: where the checks fired. One panel per kind of master, one row per
  camera, one column per epoch; the colour is how far the master departs from its neighbouring
  epochs in units of the threshold (1 is the threshold), red dots are outliers, red rings the
  one-sided ones.

Making them for a calibration set takes two commands and a few minutes::

    drp calibrations qa-calib-masters --calib-dir <set> -o masters.fits
    drp calibrations qa-calib-check --masters-table masters.fits --label <name>

Using the results: the 1.3.2 calibrations as an example
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The figures below were made this way from the masters of the 44 epochs of the 1.3.2
calibrations. They show how to read the results.

.. figure:: _static/qa_calib/values_132.png
   :width: 100%

   The main quantities of the 1.3.2 masters against epoch.

**Start from the values figure, not from the list of outliers.** The checks only report what
differs from the epochs on both sides, so they see an isolated bad master but not a change that
lasts several epochs, a drift, or a state that comes and goes. Those are plain in the values
figure. In 1.3.2:

- *A state that comes and goes:* the wavelength of spectrograph 2 (orange, "Wavelength at the
  reference column") is 5–6 Å lower in all three channels for 60573–60698, in the first epoch
  and in the last, and 2–3.5 Å lower in 60465–60550, while its fiber positions do not move.
  The checks flagged only the first and last epochs. A change this large along the dispersion
  is either a real move of the spectrograph or a wrong wavelength solution; sky lines in science
  exposures of those epochs tell which.
- *Structure in a master bias:* the r1 bias (channel r, blue, "Bias: highest quadrant level")
  carries 2–6 e\ :sup:`-` of structure that the overscan does not remove, changing from epoch
  to epoch and dropping to 0 in some. A master corrects it only if it holds through its epoch.
  Its "noise" follows its level, the sign of structure rather than noise.
- *Drifts:* the fiber widths of spectrograph 2 grow over the survey (channel b, orange). The
  masters follow them, but they are worth watching.

.. figure:: _static/qa_calib/values_wave_132.png
   :width: 100%

   Every quantity of the 1.3.2 wavelength solutions, as measured.

**Use the per-kind figures to see what changed.** They show each quantity as measured, so a
change can be put in scale: here the wavelength states of spectrograph 2 are the only large
change of the wavelength solutions, and the dispersion hardly changes at all. A quantity that is
the same in every epoch (in 1.3.2, the bad fibers and the bias bad-pixel fraction) carries no
information.

.. figure:: _static/qa_calib/map_132.png
   :width: 100%

   Where the checks fired on the 1.3.2 masters.

**Use the map as an index.** A column with many marks is an epoch to look at as a whole: in 1.3.2
the last epoch, 61319, differs from 61277 in nearly every master, including all three twilight
fiber flats, as if built differently or after a change to the instrument, and its master biases
are made of 15 frames against about 95 elsewhere. A row of scattered marks is a camera whose
master varies: here the noise of the z1, z2, z3 and b3 bias quadrants, probably a few bad
frames in the combination, which the frame table of a 2.0 build can identify.

**The first and last epochs.** Their marks are one-sided: the master differs from the epochs on
one side, and nothing on the other side says whether the change lasted. The values figure shows
whether the difference is real. In 1.3.2 it is at both ends: the first epoch (60177) has a line
width about 15 % wider in channel r than every later epoch, and the last differs as described
above.

**What to do with a suspect epoch:** look at the masters themselves (e.g. with ``ds9``); for a
master bias or traces, look at the frame table of the build for frames that differ; for a
wavelength solution, compare sky lines in science exposures reduced with it; then decide whether
to rebuild the epoch, leave out frames (in the calibration epochs file), or keep it with a note.
Run the same commands on a new version and on the previous one, epoch by epoch, to see which
differences are new.

Calibration Selection During Science Reduction
------------------------------------------------

When :func:`~lvmdrp.main.science_reduction` is invoked, it calls
:func:`~lvmdrp.utils.paths.get_calib_paths` to locate the appropriate master
calibration files for the science MJD. The function searches backward in time
from the science MJD to find the most recent available calibration epoch.
Long-term calibrations are preferred by default; passing
``use_longterm_cals=False`` selects nightly calibrations instead.

The resolved calibration paths are assembled into a dictionary with the
following structure::

    calibs = {
        "pixmask":            {"b1": path, "b2": path, ..., "z3": path},
        "pixflat":            {"b1": path, ..., "z3": path},
        "bias":               {"b1": path, ..., "z3": path},
        "centroids":          {"b1": path, ..., "z3": path},
        "sigmas":             {"b1": path, ..., "z3": path},
        "model":              {"b1": path, ..., "z3": path},
        "wave":               {"b": [path_b1, path_b2, path_b3], "r": [...], "z": [...]},
        "lsf":                {"b": [path_b1, path_b2, path_b3], "r": [...], "z": [...]},
        "fiberflat_twilight": {"b": path, "r": path, "z": path},
    }

Each science exposure uses the same ``calibs`` dictionary; no per-exposure
calibrations are derived from the science frames themselves.

.. _calib-dir:

Choosing the Calibration Directory
----------------------------------

By default the DRP reads its master calibrations from the set named by
``calib_dir`` in ``lvmdrp.yaml``, or from ``$LVM_MASTER_DIR``
(``$SAS_BASE_DIR/sdsswork/lvm/sandbox/calib``) if it names none. Another directory can be used
instead, for example a copy of the calibrations, or a tree of links to them in
which some files have been replaced. It must have the same layout as
``$LVM_MASTER_DIR``: ``<mjd>/lvm-m<kind>-<camera>.fits``, ``pixelmasks/``,
``stellar_models/`` and so on.

There are three ways to choose it. The first that applies is used:

1. ``--calib-dir`` on the command line of ``drp run``::

       drp run -e 19475 --calib-dir $SAS_BASE_DIR/sdsswork/lvm/sandbox/calib_test

2. ``calib_dir`` in ``python/lvmdrp/etc/lvmdrp.yaml``, which applies to every
   ``drp`` command. A relative path is taken from ``$SAS_BASE_DIR/sdsswork/lvm/``,
   so that the same entry works on every computer::

       calib_dir: sandbox/calib_2.0.0dev

   This lets a branch carry its own calibrations: checking out the branch also
   selects them.

3. ``$LVM_MASTER_DIR``, if neither of the above is given.

The Gaia cache (the XP spectra and field-star lists used by flux calibration, and the
stars in the fibers used by the sky subtraction) is not part of the calibration
directory: every run reads
``$SAS_BASE_DIR/sdsswork/lvm/sandbox/calib/gaia_cache``, or ``$LVM_GAIA_CACHE_DIR``
if it is set, whichever calibration directory it uses. How to fill it is described in
:ref:`gaia-data`.

A directory named in ``lvmdrp.yaml`` that does not exist stops the command with
an error, rather than falling back to ``$LVM_MASTER_DIR``, which would reduce the
data with other calibrations without saying so. ``drp ... --help`` works without
the directory, and ``drp get-calibs`` creates it: it downloads the calibrations of the
directory in use from the same path at Utah (``drp get-calibs --calib-dir <dir>`` for
another one inside ``$SAS_BASE_DIR``).

The version label that names the output directory,
``$LVM_SPECTRO_REDUX/<drpver>``, can be set the same way: ``$LVMDRP_VERSION``
if it is set, otherwise ``drpver`` in ``lvmdrp.yaml``, otherwise the package
version. Every ``drp`` command logs the label and the calibration directory it
uses, and ``envcheck`` reports both before a run.

Each product records how it was made in its primary header:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Keyword
     - Content
   * - ``DRPVER``
     - the version label
   * - ``CALIBDIR``
     - the calibration directory
   * - ``LVMCORE``
     - the lvmcore commit, with ``-dirty`` if its tracked files have been changed.
       lvmcore holds the calibration epochs, the exposure excludes and the header
       fixes, which change independently of lvmdrp, so the commit is needed to
       reproduce a reduction.
   * - ``LVMDRP``
     - the lvmdrp commit of the code that wrote the file, with ``-dirty`` in the same way
   * - ``COMMIT``
     - the lvmdrp commit of the first step, the preprocessing of the raw frame
   * - ``DRPDATE``
     - when the file was written (UTC)
   * - ``DRPCMD``
     - the ``drp`` command, with its options
   * - ``USERCFG``
     - a personal configuration file that changed ``lvmdrp.yaml``, with its MD5 checksum,
       or ``none``
   * - ``SOFTWARE``
     - the versions of Python and the main packages
   * - ``IN<kind><camera>``
     - a master calibration that was used, for example ``INBIASB1``, or ``INFLATB`` for the
       twilight flat of a channel (below)

If some of the steps were done earlier with another version of lvmdrp or lvmcore, for example
when extracted arcs are used again, a ``HISTORY`` line gives those commits.

**Which calibrations were used.** The masters of a calibration set need not all be made with the
same code. Each product therefore names every master it was made with, and the code of that master::

    INBIASB1= '61277/lvm-mbias-b1.fits, lvmdrp 3db685abd4b2, lvmcore 27d5422c69da,
               made 2026-12-08T16:05:40, datasum 2559586743'

The kinds are ``MASK`` (pixel mask), ``BIAS``, ``DARK``, ``PFLT`` (pixel flat), ``NLIN``
(non-linearity), ``CENT``, ``WIDT`` and ``MODL`` (centroids, widths and model of the fibers),
``ACOR`` (aperture correction), ``WAVE``, ``LSF`` and ``FLAT``. Only masters that were used are
listed. ``datasum`` is the FITS checksum of the data of the file: if the file in the calibration
set has another one, it has been replaced since. Files with the keyword ``DRPDATE`` have it in
``DATASUM``; in older ones, ``DATASUM`` belongs to a raw frame, and the value given here is computed
from the data.

A master names in the same way the masters it was made with, and its ``FRAMES`` extension lists the
raw exposures, with the commits they were reduced with. So a product can be followed back to the raw
data, one file at a time::

    drp provenance lvmSFrame-00022199.fits    # the code, the command and the masters of a file
    drp provenance <calibration directory>    # the commits of each kind of master in a set

With ``-o <file>.csv`` the list is also written to a file; for a calibration set, it has one line
for each file. Masters made before these keywords existed show ``unknown`` for what they did not
record.
