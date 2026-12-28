.. _gaia-data:

Gaia Data for Flux Calibration and Sky Subtraction
==================================================

Flux calibration uses Gaia DR3 stars as references:

- **Standard stars**, observed with the spec telescope during each exposure. Their Gaia XP
  spectra are the reference for the ``STD`` method, and, with their Gaia stellar
  parameters (:math:`T_\mathrm{eff}`, :math:`\log g`, [M/H]), select the stellar models
  used by the ``MOD`` method.
- **Field stars** in the science IFU: Gaia stars with XP spectra that fall on a science
  fiber, up to 40. Their XP spectra are the reference for the ``SCI`` method. Two lists are
  kept for each exposure: all stars in the field, ``<expnum>_field_G16.5.ecsv``, and the
  stars chosen, ``<expnum>_sci_stars.ecsv``.

Normally nothing needs to be done: ``drp run`` retrieves what an exposure needs from the
Gaia archives as it reduces it (the field-star list and stellar parameters from the ESA
Gaia archive, the XP spectra from Gaia@AIP), and stores it in the Gaia cache, where later
reductions find it. If a service does not answer, other routes are tried: for the field-star
list, the ESA archive as an asynchronous job, then Gaia@AIP; for the XP spectra, the Gaia
DR3 bulk files at ESA, of which only the part needed is read, and nothing is kept but the
spectra. Only if every route fails is the exposure stopped. The cache is ``$SAS_BASE_DIR/sdsswork/lvm/sandbox/calib/gaia_cache``,
or ``$LVM_GAIA_CACHE_DIR`` if it is set, whichever calibration directory is used;
``envcheck`` shows where it is.

.. _gaia-data-sky:

Gaia Data for Sky Subtraction
-----------------------------

The ``skyml-block`` sky method uses the G magnitudes of all the Gaia DR3 stars in each fiber,
of any brightness, to find the fibers without starlight. The sky step asks for them, after
flux calibration, and keeps them in the same cache, one file for each exposure
(``lvmGAIA-sources-<expnum>.fits``). The file is valid only for the same fiber positions. These
routes are asked in turn, each three times, until one answers; the stars are the same from each:

1. MAST;
2. the ESA archive, as an asynchronous job;
3. Gaia@AIP, as an asynchronous job;
4. the Gaia DR3 bulk files at ESA, which depend on no query service. This takes a minute or
   more for each exposure, and reads up to about 1 GB; only the stars in the fibers are kept.

If every route fails, the exposure falls back to the sky method ``farlines_nearcont`` (see
:doc:`SkyMethods`); reduce it again later to get the default sky.

``drp gaia-cache --fetch`` retrieves them in advance (below). The exact fiber positions are not
known before the reduction, so it keeps all the stars of the three fields, a little larger than
the IFUs, in ``lvmGAIA-field-<expnum>.fits``, and the sky step takes from them those in the
fibers without asking any service. Before a large reduction this is recommended: the services
refuse queries when many exposures ask at the same time.

Retrieving the Gaia Data in Advance
-----------------------------------

The Gaia archives are not always available. ``drp run`` tries each query three times; if
the data are still missing for the flux-calibration method that is applied, the exposure
stops with a message saying so, and has to be reduced again later. To avoid this, the
Gaia data can be retrieved before reducing.

The Gaia cache at Utah holds the Gaia data of the exposures reduced there, and copying
from it is quicker and more reliable than asking the Gaia archives. First download the
raw data of the nights (the command reads the raw headers to find the exposures and their
standard stars), then check what is missing:

.. code-block:: bash

    drp gaia-cache --check --mjd 60255

This changes nothing. It writes two tables in the current directory,
``gaia_cache_exposures.csv`` (one row per good science exposure: its standard stars and
field stars, how many of their spectra are missing, and whether its field-star lists and
the stars for the sky subtraction are there) and ``gaia_cache_nights.csv`` (one row per
night). To retrieve what is missing:

.. code-block:: bash

    drp gaia-cache --fetch --mjd 60255

This copies the missing files from the cache at Utah, as ``drp get-calibs`` copies the
calibrations (only the files these nights need), then asks Gaia@AIP for the spectra
still missing, reads those AIP does not give from the Gaia DR3 bulk files at ESA, asks
for the stars for the sky subtraction (:ref:`gaia-data-sky`), and checks again. Nights are given as with the other ``drp`` commands:
``--mjd 60255``, ``--mjd-list 60255,60256`` or ``--mjd-range 60255-60260`` (the nights
in the range that have raw data). Other options:

- ``--skip-utah``: with ``--fetch``, ask Gaia only, without copying from Utah;
- ``--gaia-cache-dir``: another cache than the default;
- ``--table-prefix``: the start of the names of the tables written (default ``gaia_cache``).

The cache can be anywhere, also on another disk behind a symbolic link. Field-star lists
are only ever copied, never made by this command:
a list fixes which stars an exposure is calibrated with, and is made by ``drp run`` or
by ``drp cache-sci-xp``.

Each ``--fetch`` ends with a summary, in the log and in ``gaia_cache_fetch_summary.csv``:
one row for Utah and two for Gaia (spectra, and stars for the sky), with how many files or spectra were asked for and
obtained and a status (``ok``, ``partly``, ``none``, ``failed`` with the error,
``skipped`` or ``nothing to ask``), and a last row with what is still missing. Stars
that could not be fetched from Gaia are listed, with the reason, in
``gaia_cache_fetch_failed.csv``, and exposures without stars for the sky in
``gaia_cache_fetch_sky_failed.csv``. A star that Gaia has no XP spectrum for is left out of
the calibration; it is not an error.

At Utah the cache is the one other machines copy from, so ``--fetch`` asks Gaia
directly. ``drp cache-std-xp`` and ``drp cache-sci-xp`` also retrieve Gaia data in
advance, from the Gaia archives only; ``drp cache-sci-xp`` makes the field-star lists of
new exposures.

What the Headers Record
-----------------------

The headers of the reduced frames record what Gaia data were available: ``GAIA_MOD``,
``GAIA_STD`` and ``GAIA_SCI`` are ``ok``, or ``unavailable`` with the archive that did
not answer, for each flux-calibration method, and ``GAIAPAR`` says where the parameters
of the standard stars came from. Data missing for a method that is not applied change
nothing in the result.
