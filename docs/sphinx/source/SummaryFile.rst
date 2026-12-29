DRPall Summary File
====================

This document describes the ``drpall`` summary file: what it is, how it is
built, and — most usefully — exactly which header keyword in the
``lvmSFrame`` files populates each column.

Overview
--------

The ``drpall`` file is a single row-per-exposure summary table, not a
collection of per-exposure tables. The output FITS file
(``drpall-<drpver>.fits``) has two HDUs:

.. list-table::
   :header-rows: 1
   :widths: 15 20 65

   * - HDU
     - Name
     - Content
   * - 0
     - ``PRIMARY``
     - Empty primary header
   * - 1
     - ``LVM``
     - One row per science exposure, one column per summarized quantity

It is built by :func:`~lvmdrp.utils.metadata.update_summary_file`
(``python/lvmdrp/utils/metadata.py``), which is called once per exposure at
the end of :func:`~lvmdrp.main.science_reduction` (see the
:ref:`Summary Generation <summary-generation>` stage of the pipeline
overview). For each exposure it:

1. Opens the ``PRIMARY`` header of that exposure's ``lvmSFrame-<expnum>.fits``
   file and extracts a fixed set of keywords via the internal helper
   ``_collect_header_data``.
2. Combines those values with a handful of columns taken from the raw
   exposure metadata database (not the header) and a few paths/values
   computed on the spot.
3. Appends the resulting row to a per-``drpver`` HDF5 file
   (``drpall-<drpver>.h5``), keyed on ``expnum``, via
   :func:`~lvmdrp.utils.metadata.safe_hdf_append`.

Once a whole DRP run has completed, :func:`~lvmdrp.main.create_drpall`
converts the accumulated HDF5 table to the final FITS file via
:func:`~lvmdrp.utils.metadata.convert_h5_to_fits`.

Column-to-Header-Keyword Mapping
---------------------------------

Unless noted otherwise, all keywords below are read from the ``PRIMARY``
header of the corresponding exposure's ``lvmSFrame`` file. Keywords written
as ``HIERARCH ...`` are long/compound FITS keywords (containing a space) and
are looked up with ``header.get("SKY SCI_ALT")`` etc.

Identification and DRP Status
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - ``drpall`` column
     - Header keyword
     - Notes
   * - ``drpver``
     - *(not from header)*
     - Set from the ``drpver`` argument passed to
       :func:`~lvmdrp.utils.metadata.update_summary_file`. The value is also
       initially read from ``DRPVER``, but is overwritten before the row is
       assembled — the final column reflects the requested reduction run, not
       necessarily the ``DRPVER`` stamped in that file's header.
   * - ``drpqual``
     - ``DRPQUAL``
     - Overwrites a same-named column already present from the raw exposure
       metadata (see :ref:`summary-non-header-columns`); the header value wins.
       The flags are listed in :ref:`summary-quality-flags`.
   * - ``qaqual``
     - ``QAQUAL``
     - Quality of the raw data: ``GOOD`` or ``BAD``. It is ``GOOD`` unless a header
       fix in ``lvmcore`` says otherwise.
   * - ``qaflag``
     - ``QAFLAG``
     - Flags of the raw data, a string of bits (e.g. ``0010``), from the header fixes
   * - ``dpos``
     - ``DPOS``
     -
   * - ``object``
     - ``OBJECT``
     - Empty values are filled with the string ``"None"``.
   * - ``obstime``
     - ``OBSTIME``
     -

.. _summary-stopped:

Exposures That Stopped
~~~~~~~~~~~~~~~~~~~~~~

An exposure whose reduction stopped has a row too, although it has no lvmSFrame:

- ``status``: 2 if the reduction finished, 4 if it stopped, 1 if it started and nothing is known of its end
  (it is running, or the process was killed)
- ``stopped``: why it stopped, ``None`` if it finished
- ``filename`` and ``location`` are ``None``, and the columns from the header -999 or ``None``

**Select** ``status == 2`` **to get the exposures that have an lvmSFrame.**

The reason comes from a record that the run writes, ``<tilegrp>/<tileid>/logs/lvm-stopped-<expnum>.json``
(:mod:`lvmdrp.utils.stopped`). It is removed when a later reduction of the exposure finishes. ``drp summary`` reads
the records as well, so the rows are there also after a run on a cluster. Exposures left out on purpose
(excluded, or marked as bad in the raw data) are not listed.

.. _summary-quality-flags:

Quality Flags
~~~~~~~~~~~~~

Each step of the reduction records what it knows went wrong, for example that a channel has no
flux calibration. The flags do not judge the finished spectra. A value is the sum of the flags
that are set:

- ``DRPQUAL`` (column ``drpqual``): the exposure
- ``DRPQUALB``, ``DRPQUALR``, ``DRPQUALZ`` (columns ``drpqual_b``, ``drpqual_r``, ``drpqual_z``): each
  channel, with the flags of all its spectrographs. If one is set, ``DRPQUAL`` says so.
- the column ``drpqual`` of the ``SLITMAP``: each fiber

**A flag that is not set means that there is no problem only if its check was made.** ``DRPCHK``,
``DRPCHKB``, ``DRPCHKR`` and ``DRPCHKZ`` (columns ``drpchk``, ``drpchk_b``, ...) have the same bits, set
where the check was made. All are -999 in the drpall for an exposure reduced before they existed.

The limits are in :mod:`lvmdrp.qa.quality`.

Exposure:

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Flag
     - Value
     - Meaning
   * - ``CHANNELB``
     - 1
     - A flag is set in channel b (DRPQUALB)
   * - ``CHANNELR``
     - 2
     - A flag is set in channel r (DRPQUALR)
   * - ``CHANNELZ``
     - 4
     - A flag is set in channel z (DRPQUALZ)
   * - ``RAWBAD``
     - 8
     - Marked as not good in the raw data (QAQUAL)
   * - ``HDRDEFAULT``
     - 16
     - A value was missing in the raw header, a default was used
   * - ``SCIPOSITION``
     - 32
     - Position of the science telescope not from its guider
   * - ``SKYEPOSITION``
     - 64
     - Position of the SkyE telescope not from its guider
   * - ``SKYWPOSITION``
     - 128
     - Position of the SkyW telescope not from its guider
   * - ``NOPOSITION``
     - 256
     - Position of a telescope missing
   * - ``FLUXCALMIXED``
     - 512
     - The channels are calibrated with different methods
   * - ``SKYINPUT``
     - 1024
     - The sky model used a substitute for missing outside data (named in the header card ``CTXSUBS``)
   * - ``SKYFALLBACK``
     - 2048
     - Another sky method was used than the one requested
   * - ``SENSBR``
     - 4096
     - The flux calibrations applied in b and r do not agree with each other to 5% (value in ``sens_br``)
   * - ``SENSRZ``
     - 8192
     - The flux calibrations applied in r and z do not agree with each other to 5% (value in ``sens_rz``)
   * - ``LIGHTLOST``
     - 16384
     - The light stopped before the end of the exposure (``light_flag`` is ``lost``). ``SCI`` is applied unless it failed its check; the
       signal-to-noise is that of the shorter time ``light_time``
   * - ``LIGHTSUSPECT``
     - 32768
     - The light may have stopped before the end of the exposure (``light_flag`` is ``suspected``); not corrected for

Channel:

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Flag
     - Value
     - Meaning
   * - ``FLUXCALNONE``
     - 1
     - Not flux calibrated
   * - ``FLUXCALFALLBACK``
     - 2
     - Another flux calibration method was used than the one requested
   * - ``FLUXCALNOREF``
     - 4
     - No reference curve to check the flux calibration against
   * - ``PWVDEFAULT``
     - 8
     - The flux calibration used the default water vapor
   * - ``FLATNONE``
     - 16
     - Not corrected for the large-scale flat-field error
   * - ``FLATMODEL``
     - 32
     - That correction is from the model only (information)
   * - ``SHIFTNONE``
     - 64
     - The fiber shifts of a camera could not be measured
   * - ``SHIFTSUBST``
     - 128
     - Several fiber blocks of a camera have a substitute shift
   * - ``WAVENONE``
     - 256
     - A spectrograph has no wavelength correction from the sky lines
   * - ``SATURATED``
     - 512
     - Many pixels of a camera are saturated
   * - ``SKYFAIL``
     - 1024
     - No sky subtracted from the science fibers
   * - ``SCIUNRELIABLE``
     - 2048
     - The SCI flux calibration was used, and is unreliable (SCIFLG)
   * - ``CALIBPROBLEM``
     - 4096
     - The calibrations used have an ``ERROR`` in the list of problems of their epoch (:ref:`calibration-problems`); not checked if the epoch has no list
   * - ``CALIBMISSING``
     - 8192
     - A camera has no bias, pixel flat, pixel mask or gain; its fibers are masked
   * - ``MODUNCERTAIN``
     - 16384
     - The MOD flux calibration was used, and the error expected from the scatter of its standard stars (``mod_err_b``, ``mod_err_r``, ``mod_err_z``) is 3% or more

Fiber:

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Flag
     - Value
     - Meaning
   * - ``SHIFTSUBSTB``
     - 1
     - Block extracted with a substitute shift, in b
   * - ``SHIFTSUBSTR``
     - 2
     - The same in r
   * - ``SHIFTSUBSTZ``
     - 4
     - The same in z
   * - ``WAVENONEB``
     - 8
     - No wavelength correction from the sky lines, in b
   * - ``WAVENONER``
     - 16
     - The same in r
   * - ``WAVENONEZ``
     - 32
     - The same in z
   * - ``NOSKYB``
     - 64
     - Good fiber without sky subtraction, in b
   * - ``NOSKYR``
     - 128
     - The same in r
   * - ``NOSKYZ``
     - 256
     - The same in z
   * - ``CALIBMISSINGB``
     - 512
     - Masked, the camera has no bias, pixel flat, pixel mask or gain, in b
   * - ``CALIBMISSINGR``
     - 1024
     - The same in r
   * - ``CALIBMISSINGZ``
     - 2048
     - The same in z

To get the names of the flags::

    from lvmdrp.utils.bitmask import ChannelQuality
    ChannelQuality(18).get_name()        # 'FLUXCALFALLBACK,FLATNONE'

Flux Calibration
~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - ``drpall`` column
     - Header keyword
     - Notes
   * - ``std_mean_senb`` / ``std_mean_senr`` / ``std_mean_senz``
     - ``STDSENMB`` / ``STDSENMR`` / ``STDSENMZ``
     - Mean sensitivity from standard stars, per channel
   * - ``sci_mean_senb`` / ``sci_mean_senr`` / ``sci_mean_senz``
     - ``SCISENMB`` / ``SCISENMR`` / ``SCISENMZ``
     - Mean sensitivity from science-IFU field stars, per channel
   * - ``mod_mean_senb`` / ``mod_mean_senr`` / ``mod_mean_senz``
     - ``MODSENMB`` / ``MODSENMR`` / ``MODSENMZ``
     - Mean sensitivity from the model sensitivity curve, per channel
   * - ``std_rms_senb`` / ``std_rms_senr`` / ``std_rms_senz``
     - ``STDSENRB`` / ``STDSENRR`` / ``STDSENRZ``
     - RMS sensitivity from standard stars, per channel
   * - ``sci_rms_senb`` / ``sci_rms_senr`` / ``sci_rms_senz``
     - ``SCISENRB`` / ``SCISENRR`` / ``SCISENRZ``
     - RMS sensitivity from science-IFU field stars, per channel
   * - ``mod_rms_senb`` / ``mod_rms_senr`` / ``mod_rms_senz``
     - ``MODSENRB`` / ``MODSENRR`` / ``MODSENRZ``
     - RMS sensitivity from the model sensitivity curve, per channel
   * - ``fluxcal``
     - ``FLUXCAL``
     - Flux calibration method of the z channel (``STD``, ``SCI``, ``MOD`` or ``NONE``)
   * - ``fluxcal_b`` / ``fluxcal_r`` / ``fluxcal_z``
     - ``FLUXCALB`` / ``FLUXCALR`` / ``FLUXCALZ``
     - Flux calibration method of each channel; empty for frames without these keywords
   * - ``mod_nstar_b`` / ``mod_nstar_r`` / ``mod_nstar_z``
     - ``MODNSTB`` / ``MODNSTR`` / ``MODNSTZ``
     - Number of standard stars used by the ``MOD`` calibration, per channel
   * - ``mod_err_b`` / ``mod_err_r`` / ``mod_err_z``
     - ``MODERRB`` / ``MODERRR`` / ``MODERRZ``
     - Error of the ``MOD`` calibration expected from its stars, in percent, per channel (see
       :ref:`mod-fluxcal-quality`)
   * - ``sci_nstar_b`` / ``sci_nstar_r`` / ``sci_nstar_z``
     - ``SCINSTB`` / ``SCINSTR`` / ``SCINSTZ``
     - Number of field stars that measure the ``SCI`` calibration, per channel
   * - ``sci_err_b`` / ``sci_err_r`` / ``sci_err_z``
     - ``SCIERRB`` / ``SCIERRR`` / ``SCIERRZ``
     - Error of the ``SCI`` calibration expected from its stars, in percent, per channel
   * - ``sci_flag_b`` / ``sci_flag_r`` / ``sci_flag_z``
     - ``SCIFLGB`` / ``SCIFLGR`` / ``SCIFLGZ``
     - ``ok`` or ``unreliable``: whether the ``SCI`` calibration can be trusted (see
       :ref:`sci-fluxcal-quality`)
   * - ``light_flag``
     - ``LITFLAG``
     - Whether the light stopped before the end of the exposure: ``none``, ``lost``, ``suspected`` or
       ``unknown`` (see :ref:`lost-light`)
   * - ``light_time``
     - ``LITTIME``
     - How long there was light, in seconds

Science Telescope (``sci``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - ``drpall`` column
     - Header keyword
     - Notes
   * - ``sci_ra`` / ``sci_dec``
     - ``SCIRA`` / ``SCIDEC``
     -
   * - ``sci_pa``
     - ``SCIPA``
     -
   * - ``sci_amass``
     - ``SCIAM``
     - Airmass
   * - ``sci_astsrc``
     - ``SCIASRC``
     - Astrometric solution source
   * - ``sci_kmpos``
     - ``TESCIKM``
     - K-mirror position
   * - ``sci_focpos``
     - ``TESCIFO``
     - Focus stage position
   * - ``sci_alt``
     - ``HIERARCH SKY SCI_ALT``
     - Altitude above horizon [deg]
   * - ``sci_sh_hght``
     - ``HIERARCH SKY SCI_SH_HGHT``
     - Height of Earth's shadow [km]
   * - ``sci_moon_sep``
     - ``HIERARCH SKY SCI_MOON_SEP``
     - Separation from the Moon [deg]

East Sky Telescope (``skye``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - ``drpall`` column
     - Header keyword
     - Notes
   * - ``skye_ra`` / ``skye_dec``
     - ``SKYERA`` / ``SKYEDEC``
     -
   * - ``skye_pa``
     - ``SKYEPA``
     -
   * - ``skye_amass``
     - ``SKYEAM``
     - Airmass
   * - ``skye_astsrc``
     - ``SKYEASRC``
     - Astrometric solution source
   * - ``skye_kmpos``
     - ``TESKYEKM``
     - K-mirror position
   * - ``skye_focpos``
     - ``TESKYEFO``
     - Focus stage position
   * - ``skye_name``
     - ``SKYENAME``
     - Name of the sky field, from the observed position (see :doc:`Overview`). Empty values are filled with the string ``"None"``.
   * - ``skye_alt``
     - ``HIERARCH SKY SKYE_ALT``
     - Altitude above horizon [deg]
   * - ``sci_skye_sep``
     - ``HIERARCH SKY SCI_SKYE_SEP``
     - Separation between Sci and SkyE pointings [deg]
   * - ``skye_sh_hght``
     - ``HIERARCH SKY SKYE_SH_HGHT``
     - Height of Earth's shadow [km]
   * - ``skye_moon_sep``
     - ``HIERARCH SKY SKYE_MOON_SEP``
     - Separation from the Moon [deg]

West Sky Telescope (``skyw``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - ``drpall`` column
     - Header keyword
     - Notes
   * - ``skyw_ra`` / ``skyw_dec``
     - ``SKYWRA`` / ``SKYWDEC``
     -
   * - ``skyw_pa``
     - ``SKYWPA``
     -
   * - ``skyw_amass``
     - ``SKYWAM``
     - Airmass
   * - ``skyw_astsrc``
     - ``SKYWASRC``
     - Astrometric solution source
   * - ``skyw_kmpos``
     - ``TESKYWKM``
     - K-mirror position
   * - ``skyw_focpos``
     - ``TESKYWFO``
     - Focus stage position
   * - ``skyw_name``
     - ``SKYWNAME``
     - Name of the sky field, from the observed position (see :doc:`Overview`). Empty values are filled with the string ``"None"``.
   * - ``skyw_alt``
     - ``HIERARCH SKY SKYW_ALT``
     - Altitude above horizon [deg]
   * - ``sci_skyw_sep``
     - ``HIERARCH SKY SCI_SKYW_SEP``
     - Separation between Sci and SkyW pointings [deg]
   * - ``skyw_sh_hght``
     - ``HIERARCH SKY SKYW_SH_HGHT``
     - Height of Earth's shadow [km]
   * - ``skyw_moon_sep``
     - ``HIERARCH SKY SKYW_MOON_SEP``
     - Separation from the Moon [deg]

Sun / Moon Geometry
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - ``drpall`` column
     - Header keyword
     - Notes
   * - ``moon_ra`` / ``moon_dec``
     - ``HIERARCH SKY MOON_RA`` / ``HIERARCH SKY MOON_DEC``
     -
   * - ``moon_phase``
     - ``HIERARCH SKY MOON_PHASE``
     - 0=new, 90=1st quarter, 180=full, 270=3rd quarter [deg]
   * - ``moon_fli``
     - ``HIERARCH SKY MOON_FLI``
     - Fraction of lunar illumination
   * - ``moon_alt``
     - ``HIERARCH SKY MOON_ALT``
     - Altitude above horizon [deg]
   * - ``sun_alt``
     - ``HIERARCH SKY SUN_ALT``
     - Altitude above horizon [deg]

Geocoronal Hα Estimate
~~~~~~~~~~~~~~~~~~~~~~

The geocoronal Hα that each telescope's spectrum contains, from a model of its
dependence on the height of the Earth's shadow ``h`` and the airmass ``X``:
``f = X^alpha (r0 (1 + h/h0)^-n + rbg)``. ``h0``, ``n`` and ``alpha`` are fixed for all
nights; ``r0`` (the geocoronal scale) and ``rbg`` (the faint level that does not fall with
the shadow height) belong to the half-night of the exposure. Each telescope gets its own
estimate, from its own shadow height (``HIERARCH SKY <T>_SH_HGHT``) and airmass (``SCIAM``,
``SKYEAM``, ``SKYWAM``); the half-night comes from ``OBSTIME``. The time of night enters
only through ``h`` and ``X``; the field observed is not part of the model. The values are
in Rayleigh. As Hα line flux
in one fiber (35.3″ across, 978.7 arcsec²), the units of the spectra, 1 R is
5.540e-15 erg/s/cm², as the header comments give it; as surface brightness it is
5.661e-18 erg/s/cm²/arcsec². The values are in the convention of the spectra:
corrected for extinction at the telescope's own airmass, as if the emission were
celestial. ``<t>`` is ``sci``, ``skye`` or ``skyw`` and ``<T>`` the same in capitals.

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - ``drpall`` column
     - Header keyword
     - Notes
   * - ``<t>_geo_best``
     - ``HIERARCH SKY <T>_GEO_BEST``
     - Best estimate [R]
   * - ``<t>_geo_flag``
     - ``HIERARCH SKY <T>_GEO_FLAG``
     - Where ``r0`` and ``rbg`` come from: 3 = fitted to the half-night's own
       measurements; 2 = median of the fitted half-nights within 2, 5 or 50 nights (the
       first window that has any); 1 = the global values; 0 = no estimate (no valid
       shadow height or airmass)
   * - ``<t>_geo_err``
     - ``HIERARCH SKY <T>_GEO_ERR``
     - Typical error: the best estimate times the typical fractional error for its
       flag (from tests that leave measurements out) [R]
   * - ``<t>_geo_glob``
     - ``HIERARCH SKY <T>_GEO_GLOB``
     - Global model, for comparison [R]
   * - ``geo_model``
     - ``HIERARCH SKY GEO_MODEL``
     - Name of the model
   * - ``geo_table``
     - ``HIERARCH SKY GEO_TABLE``
     - The table of model constants and half-night values used

The constants of the model and the values of each half-night (split at 04:30 UTC)
come from a table in the calibration directory; its header holds ``H0``, ``N``,
``ALPHA``, the global ``R0GLOB`` and ``RBGGLOB``, and the fractional errors ``ERRF1`` to
``ERRF3`` by flag. The table is ``geocoronal/<name>``, where
``<name>`` is ``geocoronal_table`` in ``lvmdrp.yaml``; ``drp get-calibs`` downloads
it. An exposure outside the nights of the table gets the global model (flag 1).
Table files are named ``lvm-geocoronal-drp<version>-<YYMMDD>.fits``: the reductions
the measurements come from, and the date the table was built.
Without a table the cards are not written and the columns are empty.

A table is built from the CFrames of one DRP version with

.. code-block:: console

   drp geocoronal build --drpver <version> --calib-dir <calibration directory> --jobs 16

It measures Hα in the sky-fiber spectra of every 900 s exposure whose SkyE or SkyW
telescope points within 1° of one of the darkest WHAM fields
(``python/lvmdrp/etc/darkest_WHAM_list.csv``, or another list with ``--wham-fields``), fits ``h0``, ``n`` and ``alpha`` for all
nights and ``r0`` and ``rbg`` for each half-night with at least six measurements (for a
half-night whose shadow heights span less than 2000 km, ``rbg`` is set to the median of the
others and only ``r0`` is fitted), and
writes the table into ``geocoronal/`` of the calibration directory. An existing table of
the same name is moved to ``<name>.old.fits``. By default the nights are 60177 to 61229,
the last night before the storm of July 2026; nights after the table's last night get
the global model. The measurements are also written to the current directory;
``--measurements <file>`` refits them, or the ``MEASUREMENTS`` extension of a table,
without measuring again. ``drp geocoronal build --help`` lists the options.

All ``HIERARCH SKY *`` values are themselves computed and written into the
``lvmSFrame`` header earlier in the pipeline by
:func:`~lvmdrp.core.sky.sky_pars_header`, which is the ultimate source if
tracing these further back is needed.

.. _summary-non-header-columns:

Columns Not Sourced From the Header
-------------------------------------

A few ``drpall`` columns are not read from the ``lvmSFrame`` header at all:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - ``drpall`` column
     - Source
   * - ``tilegrp``, ``tileid``, ``mjd``, ``expnum``, ``exptime``, ``stage``, ``status``
     - The raw exposure metadata database, via
       :func:`~lvmdrp.utils.metadata.get_metadata` — not the ``lvmSFrame``
       header.
   * - ``filename``, ``location``, ``agcam_location``
     - Constructed from ``sdss_access`` path templates for the given
       ``tileid``/``mjd``/``expnum``/``drpver``.
   * - ``calib_mjd``
     - Passed in directly as the ``master_mjd`` argument to
       :func:`~lvmdrp.utils.metadata.update_summary_file`.

Note that ``drpqual`` is present in both sources: the metadata database
supplies an initial value as part of the ``row`` selection, but it is then
overwritten by the header's ``DRPQUAL`` keyword when the two are merged, so
the header value is what ends up in the final table.

Data Product Blueprint
------------------------

The formal blueprint for this product,
``python/lvmdrp/etc/dataproducts/lvmDrpAll_bp.yaml``, is currently a stub — it
only documents the ``TILEID`` column and a placeholder description. The
authoritative column list is the one produced by the code and documented
above; the blueprint has not been kept in sync with it.

Optional: a summary of lvmCFrames without sky subtraction
---------------------------------------------------------

The drpall normally summarizes the ``lvmSFrame`` files, as described above.
Only when exposures are reduced without sky subtraction (``drp run -sk``)
is there no ``lvmSFrame``; their rows then go into a separate file,
``drpall-cframe-<drpver>.fits``, so that they never mix with the normal
summary:

- ``drp run -sk`` adds the exposure's row to that file (unless ``-da`` is given).
- ``drp summary --cframe`` builds it from all the ``lvmCFrame`` files of the
  version; after a batch run with ``--drp-options="-sk"``, run it by hand.

The columns are the same, since the ``lvmSFrame`` header is the ``lvmCFrame``
header; ``filename`` and ``location`` name the ``lvmCFrame``.
