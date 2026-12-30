.. _drp-changelog:

==========
Change Log
==========

This document records the main changes to the drp code.

2.0 (January 2027)
------------------

**Sky subtraction**

- New default method ``skyml-block``, with the code of lvmskyml and a trained model that is a calibration file; ``farlines_nearcont`` is the fallback (#312, #339)
- Gaia stars in the fibers obtained from several services (#339)

**Flat field and calibrations**

- Each exposure corrected for the tilt and the spectrograph steps from its own sky lines, before the flux calibration (#294, #335); the gradient that 1.3.2 left out is applied (#269)
- Twilight flats: the standard-star fibers are measured, and the gradient is taken out of the science fibers only (#334)
- Wavelength and LSF masters: more arc lines in b, protection against bad arcs and lines, first epoch (60177) corrected (#264, #267, #304, #305, #324, #333)
- Pixel flats module (#262)
- Fiber blocks extracted at their own position (#336)
- Quality tables, checks and a list of problems for each calibration epoch; QA reports of the flats (#263, #296, #336)
- Calibration builds in less memory, and many epochs as one batch (#295, #297, #318)
- Each version has its own calibration set, chosen with ``--calib-dir`` or ``lvmdrp.yaml`` (#288, #307, #328)

**Flux calibration**

- Sky for the calibration stars from the median of the science fibers (#260)
- SCI: better measured stars, a reference curve for each night, a quality flag, and its level matched to MOD (#323, #338, #345)
- The curve applied is always the one named by ``FLUXCAL``; the method of each channel is recorded (#329)
- MOD: expected error and quality of the fits in the headers (#341)
- Extinction and telluric correction at the airmass of the telescope of each fiber (#319)
- Exposures that lost light before they ended are found, and calibrated with SCI (#343)
- Gaia data: one cache, several services, limits on waiting, ``drp gaia-cache`` to fetch in advance (#255, #265, #322, #330, #340)

**Quality and information in the products**

- Quality flags (``DRPQUAL`` and others) and an overall quality (``DRPGRADE``) for every exposure and channel (#348)
- ``drp qa-science``: a web page that shows the reduction of an exposure step by step
- Geocoronal Hα estimates (#326), bench temperatures (#344), corrected names of the sky fields (#325)
- Every product records the code, the command and the calibrations it was made with; ``drp provenance`` lists them (#288, #346)
- The extensions ``SKY_EAST`` and ``SKY_WEST`` and their errors removed from the lvmCFrame (#306)

**Running the DRP**

- Python 3.12 and NumPy 2 required (#299)
- Extraction, cosmic-ray rejection, stray-light QA and LSF matching faster, with identical results (#279); metadata of a night in seconds (#293)
- ``drp``, ``pix2wave`` and ``envcheck`` installed as commands (#277)
- Batch runs on one computer or through Slurm, exit codes that say whether a run worked, more checks in ``envcheck`` (#286)
- Exposures to leave out are listed in lvmcore (#266); ``drp summary --output-dir`` (#259)
- ``skycalc_cli`` 1.5, ``pkg_resources`` no longer used (#257, #261)
- Code that nothing used, and old notebooks, removed (#320, #321, #331, #337)
- Documentation revised, and prepared for Read the Docs (#284, #349)

1.3.2 (02-09-2026)
------------------

- Fixed ancillary cleanup so QA output paths are skipped during reduction housekeeping
- Corrected Ruff/CI configuration and lint-related defaults to match project expectations

1.3.1 (25-08-2026) [Not used]
-----------------------------

Superseded by 1.3.2. Ancillary products would leave a large footprint on disk per catchup run.
Do not use this version.

- Fixed Gaia XP cache directory during flux calibration

1.3.0 (24-08-2026) [Not used]
-----------------------------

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
