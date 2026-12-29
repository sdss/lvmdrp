.. _drp-changelog:

==========
Change Log
==========

This document records the main changes to the drp code.

1.3.3dev (unreleased)
---------------------

- Bumped ``skycalc_cli`` to 1.5, which no longer imports the deprecated ``pkg_resources``; removes the setuptools warning on every ``drp`` call and the ``ModuleNotFoundError`` with setuptools>=81 (#257)
- Replaced lvmdrp's own ``pkg_resources.parse_version`` with ``packaging.version.parse``
- Optimal extraction is about 5x faster with identical results: ``FiberProfileCache`` now reads the two cumulative sums each pixel needs directly from the profile cache, instead of copying every oversampled row of the selected profiles for each column, which took about 80% of the extraction time (about 40% of a science reduction, and most of the arc and twilight extraction in the calibration sequence)
- Cosmic-ray rejection (``Image.reject_cosmics``) is 10-20% faster with identical results: the Laplacian of the input image, which does not change between iterations, is computed once instead of in each of the 5 iterations
- Stray-light subtraction is about 2.5x faster with identical results: its QA figure (``fit_straylight``), which took about 80% of the time, now draws about 400 rows and columns of the smooth model instead of all of them, and the per-pixel error bars of the fitted strips as one band per column
- LSF matching of the twilight and dome flats (``match_resolution``) is about 20x faster with identical results: ``convolution_matrix`` builds the sparse convolution matrix with array operations instead of a Python loop over every matrix entry, and ``flatten_lsf`` builds its Gaussian kernels in one array operation; this step took about 6 minutes of each twilight exposure in the calibration sequence
- Quality flags for the exposure (``DRPQUAL``), each channel (``DRPQUALB``, ``DRPQUALR``, ``DRPQUALZ``) and each fiber (``drpqual`` in the SLITMAP), set by the steps of the reduction, with the checks that were made in ``DRPCHK``, ``DRPCHKB``, ``DRPCHKR`` and ``DRPCHKZ``; all are in the drpall. They replace the earlier list, of which none was ever set (#124). See ``lvmdrp.qa.quality``
- ``<channel><spectrograph> WAVE SKYOFF`` is 0 for a spectrograph whose wavelengths were not corrected, instead of the mean of the few fibers measured
- An exposure whose reduction stopped has a row in the drpall, with the reason in the new column ``stopped`` and 4 in ``status``, which is now 2 for an exposure that finished; ``drp summary`` adds these rows too
- The flags ``SENSBR`` and ``SENSRZ`` say that the flux calibrations applied to two neighboring channels disagree by more than 5% with the reference curves; the values are in the headers and in the drpall (``sens_br``, ``sens_rz``)
- The flags ``LIGHTLOST`` and ``LIGHTSUSPECT`` mark exposures whose light stopped, or may have stopped, before the end (``LITFLAG``); ``SKYINPUT`` marks those whose sky model used a substitute for missing outside data (``CTXSUBS``)
- The flag ``MODUNCERTAIN`` marks a channel calibrated with MOD whose expected error (``MODERR``) is 3% or more
- A channel without flux calibration is masked in the lvmCFrame and lvmSFrame if another channel is calibrated; before, it was joined to them in electrons
- A camera without bias, pixel flat, pixel mask or gain is masked (flag ``CALIBMISSING``, card ``<camera> CALIB MISSING``) and the others are reduced; before, it was reduced with dummy values. A science exposure stops if a kind of calibration is missing for all cameras, if the header fixes can't be applied, or without the fiber table
- A calibration set has the list of problems of each epoch beside its masters (``lvm-mproblems-all.fits``, written by ``create-tag``, ``build-calib-set`` and ``qa-calib-problems --into-set``); a science reduction sets ``CALIBPROBLEM`` for the channels with an ``ERROR``
- With a masked camera MOD needs 6 standard stars instead of 8 (card ``MODMIN``), because the stars of that camera are lost in all channels
- When a standard star was left out of the MOD calibration in r or z, the water vapor of the stars after it was fitted to the spectrum of another star; corrected
- The drpall has the raw data quality ``QAQUAL`` and ``QAFLAG`` as ``qaqual`` and ``qaflag`` (#125)


1.3.2 (02-09-2026)
------------------

- Fixed ancillary cleanup so QA output paths are skipped during reduction housekeeping
- Corrected Ruff/CI configuration and lint-related defaults to match project expectations

1.3.1 (25-08-2026) [YANKED]
---------------------------

Superseded by 1.3.2. Ancillary products would leave a large footprint on disk per catchup run.
Do not use this version.

- Fixed Gaia XP cache directory during flux calibration

1.3.0 (24-08-2026) [YANKED]
---------------------------

Superseded by 1.3.1. Broken Gaia caching prevented any reduction from running.
Do not use this version.

- Improved QA plots including fiber shift, sky parameters, and layout handling
- Implemented fiber flat factor epochs and improved factor calibration routines
- Enhanced straylight subtraction with robust 2D P-Spline fitting
- Improved Gaia XP integration with better caching and stellar parameter extraction
- Implemented Voigt profile for fiber tracing with better convergence
- Performance optimizations including memory usage cleanup
- Added RMS sensitivities to summary file
- Improved outlier rejection in stray light binning and saturated strip handling
- Enhanced flux calibration with better handling of standard star selection
- Various bug fixes and stability improvements

1.2.1 (16-02-2026)
------------------

- Implemented tellurics correction
- Fixed issues with wavelength solutions
- Fixed issues with straylight subtraction
- Fixed bugs in astrometric solutions
- Added flux calibration summary to drpall
- First stab at documentation
- A few more bug fixes and improvements

1.2.0 (15-11-2025)
------------------

- Fitting routines now perform pixel integration
- Physically motivated fiber profile for fiber modeling
- Extraction using new fiber profile and speed up
- New fiber flatfielding algorithm to account for shutter timing effects
- Fixes resampling bug to get back 2% in flatfielding
- New flux calibration using template matching
- Fixes multiple stars issue in science field flux calibration
- Much improved calibrations pipeline
- Improved CR masking
- Many more bug fixes and improvements

1.1.1 (20-12-2024)
------------------

- Honor MJD exclusion list stored in LVMCORE
- Fix crash in add_astrometry if guider frame ra,dec not present (early SV data)
- Fix rare failure in fiber model parameter measurements
- Fix failure due to case change in Gaia query results
- Fix race condition due to non-unique filenames in astroquery (fixed upstream)
- Fix NaNs in SCISEN* header keywords
- Filter out QAFLAG BAD exposures and do not reduce
- Catch Error on very early guider frames with no RA, DEC keywords
- Add products documentation in header metadata with comments and physical units
- Improve fiber/wavelength thermal shift measurements in low SNR data
- Some other minor fixes and improvements

1.1.0 (30-10-2024)
------------------

- Implemented flux calibration using IFU field stars
- Improved twilight flat reduction and treatment for much improved fiberflats
- Add heliocentric velocity to headers
- More accurate resampling/rebinning code
- Improved wavelenth solution (especially in b channel) and more robust fits
- Allowing wavelength thermal shifts to vary along slit and improving wavelength/LSF fitting routines
- More robust and accurate fiber thermal shifts
- Add memory usage and execution time reporting
- Speed up pipeline across the board
- Adds a lockfile to drpall write, with 5 sec timeout, to prevent collisions during parallel writes.
- Adds `OBJECT` and `OBSTIME` header keys to the drpall summary file
- Added sky QA plots
- Improved QA plots across different routines
- Log exceptions to header COMMENT section
- Implement infrastructure for versioning for master calibration files
- Separate 2d reductions, extraction & 1d reduction, post-extraction stages, allow
  to run each individually
- More flexible CLI for cluster job submission
- Many bugfixes & stability/robustness improvements

1.0.3 (29-05-2024)
------------------

- Fixed mask propagation and RSS set to NaN by default in masked pixels
- Speeded up extraction
- Fixed Straylight bug manifesting in low SNR frames
- Fixed sky attributes propagation during channel combination

1.0.2 (28-05-2024)
------------------
- Speed up tracing by skipping model evaluation
- Fixes bug with missing astrometry headers
- Some other minor bug fixes

1.0.1 (23-05-2024)
------------------
- Fixed minor bugs in thermal shifts reports, sky QA plots, fetching of metadata, drpall product and more
- Implemented cleaning of ancillary paths
- Serial runs are default now

1.0.0 (22-05-2024)
------------------
- Retired the quick-reduction now all science reductions use drp run
- Integrated the calibration reductions with the drp
- Use of twilight flats to flatfield
- Remove the illumination gradient across the IFU in twilight exposures
- Detect and correct for the pixel shifts in raw frames
- Adjust the wavelength solutions to the sky lines in each frame
- Shift the traces to account for thermal motions in the spectrographs
- Implemented cosmic ray rejection
- Better pixel flats and bad pixel masks
- Subtract the scattered light for all reductions
- Better sky subtraction by separating sky continuum from sky lines
- Astrometry in the slitmap for each fiber, also guider astrometry in headers
- Have smaller calibration frames
- Provide new products: lvmFrame, lvmFFrame, lvmCFrame, lvmSFrame, lvmRSS
- A lot of bug fixes and small improvements

0.1.1 (11-08-2023)
------------------
- Tag of drp after new quick_reduction DRP, before changes for Utah

0.1.0 (07-13-2023)
------------------
- Initial tag for the current state of the DRP
