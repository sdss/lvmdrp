
.. _changelog:

=============================
What Changed Between Versions
=============================

This page says what the main versions of the DRP changed in the spectra, and what that means for those who use them. The
complete list of changes is in the :ref:`Change Log <drp-changelog>` below.

**Do not combine spectra from different versions.** The flux calibration, the flat field and the sky subtraction differ
between them. The version is in the header (``DRPVER``) and in the name of the directory the file came from.

.. list-table::
   :header-rows: 1
   :widths: 14 18 68

   * - Version
     - Date
     - In one line
   * - 2.0
     - January 2027
     - New sky subtraction, flat field corrected for each exposure, a quality grade for every exposure
   * - 1.4.0-alpha
     - November 2026
     - The spectra of 1.3.2 with the flat field corrected afterwards. Not a version of the code
   * - 1.3.2
     - September 2026
     - New model of the stray light, new treatment of the flat field. **Has a known error in the flat field**
   * - 1.2.1
     - February 2026
     - Correction for water vapor in the atmosphere
   * - 1.2.0
     - November 2025
     - Flux calibration with models of the standard stars, better extraction of the spectra
   * - 1.1.0, 1.1.1
     - October, December 2024
     - Flux calibration with stars in the science field, better flat fields
   * - 1.0.0 to 1.0.3
     - May 2024
     - The first complete pipeline

**Use version 2.0.** Versions 1.3.0 and 1.3.1 are not used; 1.3.2 replaced them after a few days.

2.0 (January 2027)
------------------

The largest change since 1.0. Almost every step that affects the spectra was improved, and all the calibrations were made again.

- **Sky subtraction.** A new method, lvmskyml, predicts the sky of the science field from the two sky telescopes with a
  trained model. The method of all earlier versions is now only the fallback (:doc:`SkyMethods`).
- **Flat field.** Each exposure is corrected, from its own sky lines, for a tilt across the field and for steps between
  the three spectrographs. In 185 test exposures the median tilt fell from 6.9 % to 0.4 % per 10 mm in the focal plane (the science field is
  about 15 mm across), and the steps from 4–6 % to less than 0.3 % (:doc:`FlatFieldCorrection`).
- **Flux calibration.** Every calibration is checked against the normal sensitivity of that night. The one made with stars
  in the science field, used where the standard stars fail, now agrees with the standard stars to about 2 %.
  Exposures that lost light before they ended are found and corrected; in 1.3.2 their fluxes are too low by 11–43 %.
- **Extinction.** The spectra of the sky telescopes and of the standard stars are corrected for the airmass of their own telescope, and no longer
  for that of the science telescope.
- **Quality.** Each exposure and each channel has a grade, from ``GOOD`` to ``REJECT``, and flags that say why
  (:doc:`DataQuality`).
- **New in the headers and the drpall file:** the calibration method of each channel, an estimate of the geocoronal Hα, and
  the code and the calibrations with which each file was made.
- **Installation.** Python 3.12 and NumPy 2 are needed, so a new environment has to be made (:doc:`Installation`). The calibrations are
  in a directory of their own, ``calib_2.0``.
- **Files.** The lvmCFrame is less than half as large, because two extensions that nothing used, ``SKY_EAST`` and
  ``SKY_WEST``, were removed with their errors.

1.4.0-alpha (November 2026)
---------------------------

A set of data for the LVM team, not a version of the code. The error of the flat field in 1.3.2 was corrected in the finished lvmCFrames, and the
sky was subtracted again. The flux calibration and everything before it are those of 1.3.2.

1.3.2 (September 2026)
----------------------

- **Flat field.** The differences between the spectrographs are measured from the sky lines of many exposures and put into the
  flat fields, once for each period of several months. Up to 1.2.1 they were measured in each exposure.
- **Stray light.** A new model that is less disturbed by outliers and saturated pixels.
- **Gaia.** The spectra and parameters of the standard stars are obtained in a new way and kept for later use.

**Known problems.** The tilt across the field was measured but, by mistake, not corrected: the flux of a uniform source changes
by several percent from one side of the field to the other. A few exposures were calibrated with a curve that had been
rejected, and are wrong by a large factor. Both are corrected in 2.0, the first also in 1.4.0-alpha.

1.2.1 (February 2026)
---------------------

- **Telluric correction.** The absorption by water vapor in the atmosphere is measured from the standard stars and corrected. This matters
  mostly in the red part of r and in z.
- Corrections to the wavelengths, the stray light and the positions of the fibers.
- The first documentation.

1.2.0 (November 2025)
---------------------

- **Flux calibration.** The standard stars are matched to model spectra of stars. This method, ``MOD``, has been the standard one since
  then; before, the stars were compared with their Gaia spectra (``STD``).
- **Extraction.** The shape of the fibers on the detector is described by a physical model.
- **Flat field.** The twilight flats take into account the time the shutter needs to open and close, and an error of 2 % in
  the resampling was corrected.
- Better removal of cosmic rays.

1.1.0 and 1.1.1 (October and December 2024)
-------------------------------------------

- **Flux calibration** can also be made with stars in the science field (``SCI``), for exposures without good standard stars.
- **Flat field.** Much better fiber flats from the twilight.
- **Wavelengths.** Better solutions, especially in b, and shifts that may change along the slit.
- The heliocentric velocity is in the header (it is not applied, then or now).
- 1.1.1 corrects errors, and leaves out exposures that are marked bad.

1.0.0 to 1.0.3 (May 2024)
-------------------------

The first pipeline that does everything from the raw data to flux-calibrated, sky-subtracted spectra, and makes its own calibrations. It
introduced the files used today: lvmFrame, lvmFFrame, lvmCFrame and lvmSFrame. The versions 0.1 before it (2023) were a quick
reduction for the first data.

.. include:: ../../../CHANGELOG.rst
