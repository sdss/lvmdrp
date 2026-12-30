Sky Subtraction
===============

The last step of the science reduction subtracts the sky from the combined frame
(``lvmCFrame``) and writes the sky-subtracted frame (``lvmSFrame``).

The nebulae that LVM observes often fill the whole science field, so the sky cannot be
measured there. Two sky telescopes, SkyE and SkyW, observe other parts of the sky at the same
time. The sky is not the same there: airglow, moonlight and zodiacal light change with direction. The
sky at the science field therefore has to be derived from what the two sky telescopes see.

The DRP does this with **lvmskyml**, described first on this page. If lvmskyml cannot be used for
an exposure, the DRP falls back to the simpler method of its earlier versions, described in
:ref:`sky-fallback`.

The sky that was subtracted from each fiber is kept in the ``SKY`` extension of the SFrame, so
that ``FLUX + SKY`` gives back the CFrame's flux. :doc:`FrameContents` lists what each extension
of the two files holds, and the sky each kind of fiber gets with each method.

lvmskyml
--------

`lvmskyml <https://github.com/sdss/lvmskyml>`_ is a Python package written for LVM by Ivan Katkov
and Niv Drory. It predicts the sky at the science field with a combination of physics and machine
learning:

- *Physics:* the spectrum of each sky telescope is described as a sum of known parts: airglow
  lines, scattered moonlight, zodiacal light, and a diffuse continuum. This reduces a spectrum to
  a short list of numbers, the strengths of these parts.
- *Machine learning:* a neural network turns the strengths seen by the two sky telescopes into those
  expected at the science field. It was trained on many LVM exposures, and also uses the
  observing conditions: the pointings, the Moon and the Sun, the solar activity, and the state of
  the upper atmosphere, where the airglow comes from.

The trained network and the tables it needs are called the *sky model*. It is a calibration product with
a version of its own, and ``drp get-calibs`` downloads it. In the DRP the method is called
``skyml-block``. *Block* refers to the shape of the sky lines, which is fitted for each
spectrograph as a whole.

How it works
^^^^^^^^^^^^

For each exposure, lvmskyml:

1. selects the fibers of each telescope that are free of Gaia stars, and forms the
   median spectra of the science, SkyE and SkyW fibers;
2. decomposes each median into the physical parts of the sky;
3. predicts, with the trained model, the sky at the science field from the two sky
   telescopes and the observing conditions. The line [O I] 6300, which comes from the ionosphere and
   changes quickly, has a model of its own;
4. adjusts the strengths of the OH bands to the median of the science fibers, since nebulae do
   not emit OH;
5. renders that sky for every fiber with the fiber's line-spread function (LSF), and subtracts it.

The R and Z LSF is one smooth surface per spectrograph and channel, fitted on the
sky fibers and applied to the science fibers of that spectrograph. The science
spectra never enter the fit of the LSF. The B channel keeps each fiber's survey LSF. The sky
fibers of each telescope get that telescope's own sky.

**Airmass.** lvmskyml is given a copy of the CFrame with every fiber at the science
airmass, as the spectra its model was trained on. Before it uses the SkyE and SkyW
fibers it takes them to the extinction of their own airmass, and its sky for them is
in those units (``SKYEXT = OWN`` in its product). The DRP takes that sky back, and
checks from the product that lvmskyml did use that convention; if not, the exposure
falls back to ``farlines_nearcont``.

lvmskyml makes no sky for the standard-star fibers. The DRP gives each good one
(``fibstatus`` 0) the median of the science fibers' sky, the model sky of the
science field; the CFrame has already put every fiber in flux per second of its
own exposure, so no scaling is needed. lvmskyml also takes no sky off fibers flagged
in the ``SLITMAP`` (``fibstatus`` other than 0): their ``SKY`` is 0, or NaN for a
fiber without data.

What lvmskyml needs
^^^^^^^^^^^^^^^^^^^

**A sky-data directory.** The trained model and lvmskyml's data files are a
calibration product, kept in the calibration directory of the reduction as
``sky_models/<version>/``:

.. code-block:: text

   sky_models/<version>/
       model.pt          the trained model
       oi6300_*.pkl      the models of the [O I] 6300 line
       context/          the state of the upper atmosphere for the training exposures
       data/             lvmskyml's data files (solar spectrum, airglow and
                         moon/zodiacal tables, survey LSF, sensitivity curves)
       MANIFEST.yaml     what the version holds, with the model's SHA-256
       SHA256SUMS        the SHA-256 of every file, for downloads

The version name says which DRP version the model was trained on. A version
directory is never changed once made: a new model or new data is a new version,
so several can sit side by side. The DRP checks ``model.pt`` against the SHA-256
in ``MANIFEST.yaml`` before using it.

``drp get-calibs`` downloads the version named by ``sky_model_version`` with the
master calibrations: first its ``SHA256SUMS``, then the files listed there, which
it then checks against the list. A version without ``SHA256SUMS`` at Utah is not
downloaded. ``drp get-calibs --skip-sky-model`` leaves the sky model out.

**The lvmskyml code** is part of lvmdrp: an unmodified copy of the package, in
``python/lvmdrp/external/lvmskyml``. Its ``SOURCE`` file names the commit. Changes are made
in lvmskyml and brought over with ``python -m lvmdrp.external.sync_lvmskyml``. It includes
the steps that make a new model, described in its ``README.md``.

.. _sky-outside-data:

**Network access,** for outside data, each kept in a cache once obtained:

- Gaia DR3 stars in each fiber. The DRP retrieves them before it starts lvmskyml, and
  keeps them in its Gaia cache (``LVM_GAIA_CACHE_DIR``). It asks several services in turn
  until one answers; see :ref:`gaia-data-sky`.
- Solar activity (GFZ Potsdam), maps of the ionosphere and GNSS data. They are kept in
  ``$SAS_BASE_DIR/sdsswork/lvm/sandbox/skyml_cache``, or ``$LVMSKY_CACHE_DIR`` if it is
  set. What the model needs of them is stored with the model for the exposures it was made
  from; for these, only the GNSS data are obtained, for a warning in the header.

.. list-table::
   :header-rows: 1
   :widths: 40 25 35

   * - Data
     - Depend on
     - Kept as
   * - Solar activity
     - time
     - one table; a newer one is downloaded when an exposure is later than its end
   * - Ionosphere maps, GNSS data
     - time
     - files for each day
   * - Ionosphere and upper atmosphere in the direction of each telescope
     - time and pointing
     - calculated from the above for each exposure, which is quick; ``prepare-context``
       (below) keeps the result
   * - Gaia stars in the fibers
     - pointing
     - one file for each exposure

So another exposure of the same night needs no new ionosphere or GNSS files, and reducing an
exposure again, also with another version of the DRP, needs nothing new as long as its
pointing stays the same.

**Obtaining the outside data beforehand** is optional: ``drp run`` obtains what an exposure
lacks. Before a large reduction it saves time, and the services are not asked by many
exposures at once. ``python -m lvmskyml prepare-context`` does it. For exposures that have
CFrames, it obtains all of the above. ``cframes.txt`` lists the CFrames, one path per line:

.. code-block:: console

   export PYTHONPATH=$(python -c "from lvmdrp.core.skygaia import LVMSKYML_DIR; print(LVMSKYML_DIR / 'src')")
   export LVMSKY_CACHE_DIR=$(python -c "from lvmdrp.core.constants import get_skyml_cache_dir; print(get_skyml_cache_dir())")
   export LVM_GAIA_CACHE_DIR=$(python -c "from lvmdrp.core.constants import get_gaia_cache_dir; print(get_gaia_cache_dir())")
   python -m lvmskyml --sky-model <calibration directory>/sky_models/<version> prepare-context --input-list cframes.txt

Before the exposures are reduced, their times and pointings can be taken from the summary file
(drpall) of an earlier reduction, with the same three ``export`` lines:

.. code-block:: console

   python -m lvmskyml --sky-model <calibration directory>/sky_models/<version> prepare-context \
       --drpall <path>/drpall-<version>.fits --positions-from-drpall --mjd <first>:<last>

This obtains everything except the Gaia stars, which ``drp gaia-cache --fetch`` retrieves from
the raw data (:ref:`gaia-data-sky`). In both cases what is there already is not downloaded
again, so the command can be repeated, for example after an interruption.

``drp run`` tells lvmskyml itself where the cache is. For lvmskyml's own commands
``LVMSKY_CACHE_DIR`` has to be set, as here: their default is another directory, where the
DRP does not look. ``LVM_GAIA_CACHE_DIR`` makes sure that the Gaia stars go to the DRP's
Gaia cache.

**The atmospheric winds model** (HWM14), a small program that predicts the winds about 300 km up,
which affect the airglow line [O I] 6300. It is not needed for the exposures the sky
model was made from, whose data are stored with it. For all others it has to be compiled once on
each computer; how, and what happens without it, is described in :ref:`install-wind-model`.

**Time and memory.** With the default of 4 processes, ``skyml-block`` takes two to two and
a half minutes per exposure, and up to 6 GB of memory. Obtaining the outside data comes on
top of that, if they are not in the caches yet; it can take several minutes.

**CFrames on the DRP's wavelength grid** (0.5 Å, 3600–9800 Å), the grid lvmskyml's
data files are made for.

lvmskyml's own product
^^^^^^^^^^^^^^^^^^^^^^

The DRP keeps lvmskyml's own output file, with everything lvmskyml computed
for the exposure (the medians and their decomposition, the model's prediction, the
LSF fits and their checks, the fibers it selected, and a record of its inputs,
code and settings in the ``SKYML_META`` extension). It is written with the
ancillary files of the exposure, as ``lvmSFrame-skyml-block-<expnum>.fits``.

The SFrame takes its ``SKY`` from it, and its error and mask combine those of the
CFrame and of lvmskyml. The DRP then removes from the product the extensions that
repeat the CFrame or the SFrame (``FLUX``, ``IVAR``, ``MASK``, ``WAVE``, ``LSF``,
``SKY``, the ``FLUXCAL`` tables and ``SLITMAP``), which leaves about 14 MB per
exposure.

The version of lvmskyml
^^^^^^^^^^^^^^^^^^^^^^^

lvmdrp carries its own copy of lvmskyml (see above), so a reduction always uses the version
that belongs to the DRP version. After a newer version is brought over, test it with the
sky-model version in ``lvmdrp.yaml``. lvmskyml runs as a separate process, so that its
parallel fits can each use a single numerical thread.

.. _sky-fallback:

Fallback: the method of earlier versions
----------------------------------------

Up to version 1.3.2 the DRP made the sky directly from the spectra of the sky telescopes, without a
model of the sky. This method, ``farlines_nearcont``, is now the fallback for exposures that
lvmskyml cannot handle.

It works from the mean spectra of the science, SkyE and SkyW fibers in the CFrame's flux. Each
spectrum is split into continuum and sky lines. The sky for the science fibers is the continuum of
the sky telescope nearer to the science field, plus the sky lines of the other one, scaled to match
those in the science spectrum. All science and sky fibers get this same spectrum; the
standard-star fibers are left as they are. The method is fast, and needs nothing beyond the CFrame.

A variant, ``nearest``, takes both the continuum and the lines from the nearer sky telescope. It is
used only when asked for.

When it is used
^^^^^^^^^^^^^^^

If ``skyml-block`` cannot run for an exposure (no sky-data directory, a model
that differs from its manifest, lvmskyml missing, or an error in lvmskyml), or if
lvmskyml reports an error for the sky it made (an "error" in the list of
``SKYMLREL`` values below), the exposure is sky-subtracted with ``farlines_nearcont`` instead, with an error in the log,
and the reduction goes on. To find the exposures that fell back in a reduction, compare
``SKYMREQ`` with ``SKYMETH``, or look for ``SKYFALLB``. Some causes go away, such as a
Gaia service that did not answer: reduce the exposure again to get the default sky.
With an error that lvmskyml reports, its own product is kept with the ancillary files.

Choosing a method
-----------------

For one reduction, on the command line:

.. code-block:: console

   drp run -m 60807 --sky-method skyml-block

As a setting, in the ``reduction_steps.science_reduction`` section of
``lvmdrp.yaml``:

.. code-block:: yaml

   science_reduction:
     skymethod: skyml-block         # skyml-block (default), farlines_nearcont, nearest
     sky_model_version: <version>   # the sky-data directory sky_models/<version>
     sky_data_dir: null             # or an explicit sky-data directory (overrides the version)
     sky_jobs: 4                    # processes for lvmskyml's fits

``--sky-method`` overrides ``skymethod``. The other three settings are used only
by ``skyml-block``; ``sky_model_version`` names the model the release uses.

What the header records
-----------------------

The SFrame's primary header says how the sky was made:

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Card
     - Content
   * - ``SKYMREQ``
     - The method requested
   * - ``SKYMETH``
     - The method used
   * - ``SKYFALLB``
     - Why the requested method fell back (only when it did)
   * - ``SKYMVER``
     - The sky-data version used (lvmskyml method)
   * - ``SKYMSHA``
     - The SHA-256 of the model used (lvmskyml method)
   * - ``LVMSKYCO``
     - The lvmskyml commit of the code that ran (lvmskyml method)
   * - ``SKYMLFIL``
     - The name of lvmskyml's own product (lvmskyml method)
   * - ``SKYCHI2S``, ``SKYCHI2E``, ``SKYCHI2W``
     - The reduced chi-squared of lvmskyml's fit to the median sky of the science,
       SkyE and SkyW fibers (lvmskyml method)
   * - ``SKYNOSKY``
     - The number of fibers with no sky taken off, all of them flagged in the
       ``SLITMAP`` (lvmskyml method)
   * - ``SKYMLREL``
     - lvmskyml's quality flags, a sum of the values below; 0 if there is nothing to
       report, -1 if they could not be determined. Never an error, because the exposure
       then falls back (lvmskyml method)
   * - ``GAIAFB``
     - Whether too few fibers were free of stars for the median of any telescope, so
       that the least contaminated ones were used (lvmskyml method)
   * - ``BUBBLE``
     - Whether a plasma bubble was near one of the lines of sight: 1 yes, 0 no, -1 not
       known (lvmskyml method)
   * - ``OI63SRC``
     - Where the strength of [O I] 6300 is from: ``oi-model`` (the model that uses the
       whole night), ``oi-model-nofield`` (the model for any exposure) or ``skyml``
       (the network) (lvmskyml method)
   * - ``CTXSUBS``
     - What lvmskyml used in place of missing outside data, for example
       ``ionosphere=UQRG-2d`` for a map two days old, or ``none`` (lvmskyml method; only
       with a version of lvmskyml that has substitutes)

``SKYMLREL`` is a sum of:

.. list-table::
   :header-rows: 1
   :widths: 15 15 70

   * - Value
     - Kind
     - Meaning
   * - 4
     - error
     - The predicted diffuse continuum is zero
   * - 32
     - error
     - The sky telescope nearest to the science field could not be used
   * - 16777216
     - warning
     - Only one sky telescope could be used
   * - 33554432
     - warning
     - Too few star-free fibers for a median (``GAIAFB``)
   * - 67108864
     - warning
     - A plasma bubble near a line of sight (``BUBBLE``)
   * - 134217728
     - warning
     - Outside data were missing and a substitute was used (``CTXSUBS``)
