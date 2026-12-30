Directory Structure
===================

This document describes the directory structure used by the LVM Data Reduction
Pipeline (DRP), including both input data locations and output product organization.

Environment Variables
---------------------

The DRP uses several environment variables to locate data and store outputs.
These are set automatically based on the SDSS tree configuration.

.. list-table:: Core Environment Variables
   :header-rows: 1
   :widths: 25 75

   * - Variable
     - Description
   * - ``SAS_BASE_DIR``
     - Root directory of the Science Archive Server (SAS) mirror
   * - ``LVMCORE_DIR``
     - Path to the lvmcore repository containing configuration files
   * - ``LVM_DATA_S``
     - Raw data directory for LCO (South): ``$SAS_BASE_DIR/sdsswork/data/lvm/lco``
   * - ``LVM_SPECTRO_REDUX``
     - Reduction output directory: ``$SAS_BASE_DIR/sdsswork/lvm/spectro/redux``
   * - ``LVM_MASTER_DIR``
     - Master calibrations: for version 2.0 ``$SAS_BASE_DIR/sdsswork/lvm/sandbox/calib_2.0``, the
       directory named by ``calib_dir`` in ``lvmdrp.yaml``, which the ``drp`` commands use in place of the
       value of this variable (see :ref:`calib-dir`)
   * - ``LVM_SANDBOX``
     - Sandbox directory: ``$SAS_BASE_DIR/sdsswork/lvm/sandbox``
   * - ``LVM_GAIA_CACHE_DIR``
     - (Optional) Gaia cache for flux calibration and sky subtraction; default
       ``$SAS_BASE_DIR/sdsswork/lvm/sandbox/calib/gaia_cache`` (see :ref:`gaia-data`)
   * - ``LVMSKY_CACHE_DIR``
     - (Optional) Cache of the ``skyml-block`` sky subtraction (ionosphere maps, GNSS data,
       solar activity, atmospheric winds model); default ``$SAS_BASE_DIR/sdsswork/lvm/sandbox/skyml_cache``
       (see :ref:`its outside data <sky-outside-data>`)

Input Data Structure
--------------------

Raw Data
^^^^^^^^

Raw science and calibration frames are stored in the ``LVM_DATA_S`` directory,
organized by MJD:

.. code-block:: text

    $LVM_DATA_S/
    └── <mjd>/
        ├── sdR-s-b1-<expnum>.fits.gz
        ├── sdR-s-b2-<expnum>.fits.gz
        ├── sdR-s-b3-<expnum>.fits.gz
        ├── sdR-s-r1-<expnum>.fits.gz
        ├── sdR-s-r2-<expnum>.fits.gz
        ├── sdR-s-r3-<expnum>.fits.gz
        ├── sdR-s-z1-<expnum>.fits.gz
        ├── sdR-s-z2-<expnum>.fits.gz
        └── sdR-s-z3-<expnum>.fits.gz

Raw frame naming convention:

- ``sdR`` - SDSS Raw frame prefix
- ``s`` - Hemisphere (s = South/LCO)
- ``b1``, ``r2``, ``z3``, etc. - Camera (channel + spectrograph number)
- ``<expnum>`` - 8-digit exposure number (e.g., ``00012345``)

Master Calibrations
^^^^^^^^^^^^^^^^^^^

The master calibrations are in the calibration directory (``sandbox/calib_2.0`` for version 2.0),
organized by calibration epoch (MJD). ``drp get-calibs`` downloads them:

.. code-block:: text

    $SAS_BASE_DIR/sdsswork/lvm/sandbox/calib_2.0/
    ├── <mjd>/                          # Calibration epoch
    │   ├── lvm-mbias-b1.fits           # Master bias
    │   ├── lvm-mcentroids-b1.fits      # Fiber trace centroids
    │   ├── lvm-msigmas-b1.fits         # Fiber trace widths
    │   ├── lvm-mmodel-b1.fits          # Fiber PSF model
    │   ├── lvm-mwave-b1.fits           # Wavelength solution
    │   ├── lvm-mlsf-b1.fits            # Line spread function
    │   ├── ...                         # The same for the other cameras
    │   └── lvm-mfiberflat_twilight-b.fits  # Twilight fiberflat (per channel)
    ├── pixelmasks/                     # Used for all epochs
    │   ├── lvm-mpixmask-b1.fits        # Pixel mask
    │   ├── lvm-mpixflat-b1.fits        # Pixel flat
    │   └── ...
    ├── stellar_models/                 # Stellar atmosphere templates
    ├── fluxcal/                        # Reference for the flux calibration
    ├── geocoronal/                     # Table for the estimate of the geocoronal Hα
    ├── sky_models/<version>/           # Sky model of lvmskyml
    ├── gaia_cache                      # Link to the Gaia cache, sandbox/calib/gaia_cache, which all versions share
    ├── MANIFEST.csv                    # List of the files in the set
    └── README.txt                      # How the set was made

Calibration file naming convention:

- ``lvm-m<type>-<camera>.fits`` - Master calibration per camera
- ``lvm-m<type>-<channel>.fits`` - Master calibration per channel (b, r, z)

LVM Core
^^^^^^^^

The lvmcore repository contains essential configuration files:

.. code-block:: text

    $LVMCORE_DIR/
    ├── calibrations/                   # Calibration epochs, and the exposures each one is made from
    ├── etc/
    │   ├── exclude-exposures.yaml      # Exposures (MJD/tile/expnum) to skip during reduction
    │   ├── lco_extinction.txt          # Atmospheric extinction
    │   ├── sky_fields.txt              # Names and positions of the sky fields
    │   └── ...
    ├── hdrfix/                         # Corrections to the headers of raw frames
    ├── metrology/                      # Fiber map; gain and linearity of the detectors
    ├── sensitivity/                    # Mean sensitivity curves
    └── temperatures/                   # Temperatures of the optical bench

Output Data Structure
---------------------

Reduction outputs are organized under ``LVM_SPECTRO_REDUX`` with a hierarchical
structure based on DRP version, tile group, tile ID, and MJD.

Overview
^^^^^^^^

.. code-block:: text

    $LVM_SPECTRO_REDUX/
    └── <drpver>/                       # Version label (e.g., "2.0" or "my_tests")
        ├── drpall-<drpver>.h5          # Summary file (HDF5)
        ├── drpall-<drpver>.fits        # Summary file (FITS)
        └── <tilegrp>/                  # Tile group (e.g., "0011XX")
            └── <tileid>/               # Tile ID (e.g., "11111")
                ├── logs/               # Files that mark a reduction as started or done
                └── <mjd>/              # MJD of observation
                    ├── raw_metadata.hdf5 # Metadata of the raw frames of the night
                    ├── lvm-drp-<tileid>-<mjd>.log
                    ├── lvm-drp-<tileid>-<mjd>.json # The same log, for programs
                    ├── ancillary/      # Intermediate products
                    ├── qa/             # Plots of the main steps
                    ├── lvmFrame-*.fits # Extracted frames
                    ├── lvmFFrame-*.fits # Flux-calibrated frames
                    ├── lvmCFrame-*.fits # Channel-combined frames
                    └── lvmSFrame-*.fits # Sky-subtracted frames

Tile Groups
^^^^^^^^^^^

Tile IDs are organized into tile groups to limit the number of subdirectories.
The tile group is derived from the tile ID:

- Tile ID ``11111`` → Tile group ``0011XX``
- Tile ID ``12345`` → Tile group ``0012XX``

This is computed by taking the first 4 digits and appending ``XX``.

Ancillary Products
^^^^^^^^^^^^^^^^^^

Intermediate reduction products are stored in the ``ancillary/`` subdirectory:

.. code-block:: text

    ancillary/
    ├── lvm-pobject-<camera>-<expnum>.fits    # Preprocessed
    ├── lvm-dobject-<camera>-<expnum>.fits    # Detrended
    ├── lvm-dstray-<camera>-<expnum>.fits     # Stray light model
    ├── lvm-lobject-<camera>-<expnum>.fits    # Stray light subtracted
    ├── lvm-xobject-<camera>-<expnum>.fits    # Extracted (per camera)
    ├── lvm-xobject-<channel>-<expnum>.fits   # Extracted (stacked per channel)
    ├── lvm-wobject-<channel>-<expnum>.fits   # Wavelength calibrated
    ├── lvm-sobject-<channel>-<expnum>.fits   # Sky interpolated
    ├── lvm-hobject-<channel>-<expnum>.fits   # Wavelength resampled
    ├── lvm-skytable-brz-<expnum>.fits        # Mean spectra used for the sky, joined over the channels
    ├── lvmSFrame-skyml-block-<expnum>.fits   # lvmskyml's own product (see SkyMethods)
    └── qa/                                    # Quality assurance plots

Ancillary file prefix codes:

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Prefix
     - Description
   * - ``p``
     - Preprocessed (overscan subtracted, pixel masked)
   * - ``d``
     - Detrended (bias/dark subtracted, pixel flat corrected)
   * - ``l``
     - Stray Light subtracted
   * - ``x``
     - Extracted (1D fiber spectra)
   * - ``w``
     - Wavelength calibrated
   * - ``s``
     - Sky interpolated
   * - ``h``
     - Resampled to uniform wavelength grid

Final Data Products
^^^^^^^^^^^^^^^^^^^

The main science products are stored at the MJD level:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - File Pattern
     - Description
   * - ``lvmFrame-<channel>-<expnum>.fits``
     - Extracted, wavelength calibrated, flatfielded (in electrons)
   * - ``lvmFFrame-<channel>-<expnum>.fits``
     - Flux calibrated (in physical units)
   * - ``lvmCFrame-<expnum>.fits``
     - Channel combined (full wavelength coverage), sky not yet taken off
   * - ``lvmSFrame-<expnum>.fits``
     - Sky subtracted (final science product), with the sky taken off in ``SKY``

What each extension of the CFrame and SFrame holds is in :doc:`FrameContents`.

Where:

- ``<channel>`` is ``b``, ``r``, or ``z``
- ``<expnum>`` is the 8-digit exposure number

Guide Camera Products
^^^^^^^^^^^^^^^^^^^^^

Guide camera coadds are stored separately and used for astrometry:

.. code-block:: text

    $SAS_BASE_DIR/sdsswork/data/agcam/lco/<mjd>/coadds/
    ├── lvm.sci.coadd_s<expnum>.fits    # Science telescope
    ├── lvm.skye.coadd_s<expnum>.fits   # Sky-East telescope
    └── lvm.skyw.coadd_s<expnum>.fits   # Sky-West telescope

Camera and Channel Nomenclature
-------------------------------

The LVM instrument has three spectrographs (sp1, sp2, sp3), each with three
spectral channels (b, r, z):

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Camera
     - Channel
     - Wavelength Range (Angstrom)
   * - b1, b2, b3
     - Blue (b)
     - 3600 - 5800
   * - r1, r2, r3
     - Red (r)
     - 5775 - 7570
   * - z1, z2, z3
     - NIR (z)
     - 7520 - 9800

The number in the camera name indicates the spectrograph (1, 2, or 3).

- **Camera-level files** (e.g., ``b1``, ``r2``): Individual CCD data
- **Channel-level files** (e.g., ``b``, ``r``, ``z``): Combined from all three spectrographs

Fiber Organization
------------------

Each spectrograph has 648 fibers organized into 18 blocks of 36 fibers each.
The full instrument has 1944 fibers total (648 x 3 spectrographs).

Fibers are allocated to different telescopes:

- **Sci** - Science IFU fibers
- **SkyE** - Sky-East telescope fibers
- **SkyW** - Sky-West telescope fibers
- **Spec** - Standard star fibers

The fiber mapping is stored in the ``SLITMAP`` extension of RSS files and
is defined in the lvmcore repository.

Example Directory Layout
------------------------

An example for exposure 22494 (MJD 60521, tile 1029729), reduced with version 2.0. Its calibration
epoch is 60511, the last one before it:

.. code-block:: text

    $SAS_BASE_DIR/
    └── sdsswork/
        ├── data/
        │   ├── lvm/lco/60521/              # Raw frames
        │   │   ├── sdR-s-b1-00022494.fits.gz
        │   │   ├── sdR-s-r1-00022494.fits.gz
        │   │   └── ...
        │   └── agcam/lco/60521/coadds/     # Images of the guide cameras
        │       ├── lvm.sci.coadd_s00022494.fits
        │       └── ...
        └── lvm/
            ├── sandbox/
            │   ├── calib_2.0/
            │   │   ├── 60511/              # Calibration epoch
            │   │   │   ├── lvm-mbias-b1.fits
            │   │   │   └── ...
            │   │   └── pixelmasks/
            │   │       └── lvm-mpixmask-b1.fits
            │   └── calib/gaia_cache/       # Gaia cache of all versions
            └── spectro/
                └── redux/
                    └── 2.0/
                        ├── drpall-2.0.fits
                        └── 1029XX/
                            └── 1029729/
                                └── 60521/
                                    ├── raw_metadata.hdf5
                                    ├── ancillary/
                                    │   ├── lvm-pobject-b1-00022494.fits
                                    │   └── ...
                                    ├── lvmFrame-b-00022494.fits
                                    ├── lvmFFrame-b-00022494.fits
                                    ├── lvmCFrame-00022494.fits
                                    └── lvmSFrame-00022494.fits
