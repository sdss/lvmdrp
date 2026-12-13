Sky Subtraction Methods
=======================

The last step of the science reduction subtracts the sky from the combined frame
(``lvmCFrame``) and writes the sky-subtracted frame (``lvmSFrame``). The sky is
built from the spectra of the two sky telescopes, SkyE and SkyW, and the method
that builds it is chosen for each reduction. The sky that was subtracted from
each fiber is kept in the ``SKY`` extension of the SFrame, so that
``FLUX + SKY`` gives back the CFrame's flux. :doc:`FrameContents` lists what
each extension of the two files holds, and the sky each kind of fiber gets with
each method.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Method
     - What it subtracts
   * - ``skyml-block`` (default)
     - lvmsky's machine-learning sky: a sky for every fiber, predicted from the
       sky telescopes and the observing conditions; the shape of the sky lines
       (the line-spread function, LSF) in the R and Z channels is fitted on the
       sky fibers of each spectrograph and applied to its science fibers
   * - ``skyml``
     - The same sky model, with the R and Z LSF fitted on each science fiber
   * - ``farlines_nearcont``
     - One sky spectrum for all science and sky fibers: the continuum of the sky
       telescope nearer to the science field, plus the sky lines of the other one,
       scaled to the lines seen in the science fibers. Also used for any exposure
       the lvmsky methods cannot handle
   * - ``nearest``
     - The same, with both the continuum and the lines from the nearer sky
       telescope

The per-telescope methods
-------------------------

``farlines_nearcont`` and ``nearest`` work from the mean spectra of the science,
SkyE and SkyW fibers in the CFrame's flux. Each spectrum is split into continuum
and sky lines. The sky for the science fibers is a continuum plus sky lines, the
lines scaled to match those in the science spectrum. The same sky is taken off
the SkyE and SkyW fibers; the standard-star fibers are left as they are. Both
methods are fast, and need nothing beyond the CFrame.

The lvmsky methods
------------------

``skyml`` and ``skyml-block`` run the sky subtraction of
`lvmsky <https://github.com/sdss/lvmsky>`_. For each exposure, lvmsky:

1. selects the fibers of each telescope that are free of Gaia stars, and forms the
   median spectra of the science, SkyE and SkyW fibers;
2. decomposes each median into the physical parts of the sky (airglow lines,
   moonlight, zodiacal light and the continuum);
3. predicts, with a trained model, the sky at the science field from the two sky
   telescopes and the observing conditions (Moon, Sun, pointing, solar activity);
4. renders that sky for every fiber with the fiber's LSF, and subtracts it.

The two methods differ only in step 4, in where the R and Z LSF is measured:

- ``skyml`` fits it on each science fiber, against the full sky model. A fit that
  fails its checks is replaced by the survey LSF of that fiber.
- ``skyml-block`` fits one smooth LSF surface per spectrograph and channel on the
  sky fibers, and applies it to the science fibers of that spectrograph. The
  science spectra never enter the fit. It is several times faster than ``skyml``.

In both, the B channel keeps each fiber's survey LSF. The sky fibers of each
telescope get that telescope's own sky.

lvmsky makes no sky for the standard-star fibers. The DRP gives each good one
(``fibstatus`` 0) the median of the science fibers' sky, the model sky of the
science field; the CFrame has already put every fiber in flux per second of its
own exposure, so no scaling is needed. lvmsky also takes no sky off fibers flagged
in the ``SLITMAP`` (``fibstatus`` other than 0): their ``SKY`` is 0, or NaN for a
fiber without data.

Choosing a method
-----------------

For one reduction, on the command line:

.. code-block:: console

   drp run -m 60807 --sky-method skyml-block

As a setting, in the ``reduction_steps.science_reduction`` section of
``lvmdrp.yaml``:

.. code-block:: yaml

   science_reduction:
     skymethod: skyml-block         # skyml-block (default), skyml, farlines_nearcont, nearest
     sky_model_version: <version>   # the sky-data directory sky_models/<version>
     sky_data_dir: null             # or an explicit sky-data directory (overrides the version)
     sky_jobs: 4                    # processes for lvmsky's fits

``--sky-method`` overrides ``skymethod``. The other three settings are used only
by the lvmsky methods; ``sky_model_version`` names the model the release uses.

What the lvmsky methods need
----------------------------

**A sky-data directory.** The trained model and lvmsky's data files are a
calibration product, kept in the calibration directory of the reduction as
``sky_models/<version>/``:

.. code-block:: text

   sky_models/<version>/
       model.pt          the trained model
       data/             lvmsky's data files (solar spectrum, airglow and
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

**PyTorch and clarabel,** which are installed with lvmdrp.

**Network access,** for two kinds of outside data:

- Gaia DR3 stars in each fiber, queried from MAST for every exposure
  (``LVMSKY_GAIA_SERVICE`` chooses another service). lvmsky keeps the stars it
  found beside its product, in ``.skyml-gaia/``.
- The solar-activity table (F10.7 and Kp, from GFZ Potsdam), downloaded once and
  refreshed weekly into ``~/.cache/lvmsky/solar_activity``
  (``LVMSKY_SOLAR_ACTIVITY_DIR`` chooses another directory).

**Time and memory.** With 4 processes, ``skyml-block`` takes one to two minutes
per exposure and ``skyml`` several minutes; ``skyml`` needs about 6 GB of memory.

**CFrames on the DRP's wavelength grid** (0.5 Å, 3600–9800 Å), the grid lvmsky's
data files are made for.

Falling back, and what the header records
-----------------------------------------

If an lvmsky method cannot run for an exposure (no sky-data directory, a model
that differs from its manifest, PyTorch missing, or an error in lvmsky), the
exposure is sky-subtracted with ``farlines_nearcont`` instead, and the reduction
goes on. The SFrame's primary header says what happened:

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
     - The sky-data version used (lvmsky methods)
   * - ``SKYMSHA``
     - The SHA-256 of the model used (lvmsky methods)
   * - ``LVMSKYCO``
     - The lvmsky commit of the code that ran (lvmsky methods)
   * - ``SKYMLFIL``
     - The name of lvmsky's own product (lvmsky methods)
   * - ``SKYCHI2S``, ``SKYCHI2E``, ``SKYCHI2W``
     - The reduced chi-squared of lvmsky's fit to the median sky of the science,
       SkyE and SkyW fibers (lvmsky methods)
   * - ``SKYNOSKY``
     - The number of fibers with no sky taken off, all of them flagged in the
       ``SLITMAP`` (lvmsky methods)

To find the exposures that fell back in a reduction, compare ``SKYMREQ`` with
``SKYMETH``.

lvmsky's own product
--------------------

The lvmsky methods keep lvmsky's own output file, with everything lvmsky computed
for the exposure (the medians and their decomposition, the model's prediction, the
LSF fits and their checks, the fibers it selected, and a record of its inputs,
code and settings in the ``SKYML_META`` extension). It is written with the
ancillary files of the exposure:

- ``lvmSFrame-skyml-<expnum>.fits`` for ``skyml``
- ``lvmSFrame-skyml-block-<expnum>.fits`` for ``skyml-block``

The SFrame takes its ``SKY`` from it, and its error and mask combine those of the
CFrame and of lvmsky. The DRP then removes from the product the extensions that
repeat the CFrame or the SFrame (``FLUX``, ``IVAR``, ``MASK``, ``WAVE``, ``LSF``,
``SKY``, the ``FLUXCAL`` tables and ``SLITMAP``), which leaves about 14 MB per
exposure.

The lvmsky code in lvmdrp
-------------------------

lvmdrp carries a copy of the parts of lvmsky it runs, in
``python/lvmdrp/external/lvmsky/``. The copy is never edited in lvmdrp: a change
is made in lvmsky, and the copy is brought over again with

.. code-block:: console

   python -m lvmdrp.external.sync_lvmsky /path/to/lvmsky -r <tag, branch or commit>

which takes the files from that lvmsky commit and records it in
``python/lvmdrp/external/lvmsky/SOURCE``. lvmsky runs as a separate process, so
that its parallel fits can each use a single numerical thread.
