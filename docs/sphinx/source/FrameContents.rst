What the CFrame and SFrame Hold
===============================

The two final products of an exposure are the combined frame,
``lvmCFrame-<expnum>.fits``, and the sky-subtracted frame,
``lvmSFrame-<expnum>.fits``. Both hold one row for every fiber on the slit
(1944 rows, in ``fiberid`` order: the science, SkyE, SkyW and standard-star
fibers of the three spectrographs) on one common wavelength grid. The SFrame is
the CFrame with the sky taken off, plus the sky that was taken off.

The CFrame
----------

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Extension
     - Content
   * - ``PRIMARY``
     - The header of the exposure: observing conditions, pointings of the four
       telescopes, the standard stars observed (``STDnRA``, ``STDnDE``, ``STDnEXP``,
       ``STDnFIB``, ``STDnACQ``), the calibrations used and the flux-calibration
       method of each channel (``FLUXCALB``, ``FLUXCALR``, ``FLUXCALZ``; each
       channel chooses its own). ``FLUXCAL`` and ``BUNIT`` are those of the z
       channel. No data.
       The temperatures of the optical bench of the science telescope are in ``BENTEMPI``
       (inside) and ``BENTEMPO`` (outside), in °C; see :ref:`bench-temperatures`.
       ``DRPGRADE`` is the overall quality of the exposure, from ``GOOD`` to ``REJECT``; see
       :doc:`DataQuality`.
   * - ``FLUX``
     - The flux of each fiber, in erg / (Å s cm\ :sup:`2`), **sky included**: every
       fiber, science and sky alike, still holds the sky it saw. Each channel is
       calibrated with the sensitivity named by its card (``FLUXCALB``,
       ``FLUXCALR``, ``FLUXCALZ``: ``STD``, ``SCI`` or ``MOD``), corrected for
       atmospheric extinction (and, for ``MOD`` and for ``SCI`` from the reference curve, telluric absorption) at the airmass of the telescope that observed the fiber:
       ``SCIAM`` for the science fibers, ``SKYEAM`` and ``SKYWAM`` for the SkyE
       and SkyW fibers, and ``STDnAM`` for the fiber of standard star *n*
       (``EXTAMCON = ROW``; frames without that card have every fiber at the
       science airmass). It is divided by each fiber's own exposure time: the
       exposure time for the science and sky fibers, and ``STDnEXP`` for the fiber
       of standard star *n*. A channel with ``NONE`` is masked if another
       channel is calibrated; if none is, the frame is in electron / (Å s).
       Pixels flagged in ``MASK`` are NaN.
   * - ``IVAR``
     - The inverse variance of ``FLUX``.
   * - ``MASK``
     - 1 for a bad pixel, 0 for a good one.
   * - ``WAVE``
     - The wavelength of each pixel, in air, in Å: 3600–9800 Å in steps of
       0.5 Å (12401 pixels), the same for every fiber and every exposure.
   * - ``LSF``
     - The line-spread function, as a FWHM in Å, for each fiber and wavelength.
   * - ``FLUXCAL_STD``
     - The sensitivity measured on each standard star (``STDnSEN``), with their
       ``mean`` and ``rms``.
   * - ``FLUXCAL_SCI``
     - The sensitivity measured on stars in the science field (``SCInSEN``), with
       their ``mean`` and ``rms``. With a flux-calibration reference, each star's curve
       is its factor times the reference of the night, and ``mean`` is the reference
       times the factor of the exposure (header ``SCIK``; ``SCIREFN`` the night of the
       reference, ``SCIK<C>`` the factor of channel ``<C>``, ``SCILEV<C>`` the level of ``SCI``
       against ``MOD`` taken out of it, and ``SCI<n><C>K`` that of
       star ``n``), free of telluric absorption as ``FLUXCAL_MOD``.
   * - ``FLUXCAL_MOD``
     - The sensitivity from the standard stars compared with model spectra
       (``STDnSEN``), free of telluric absorption, with their ``mean`` and ``rms``.
   * - ``SLITMAP``
     - One row per fiber: ``fiberid``, ``spectrographid``, ``telescope`` (``Sci``,
       ``SkyE``, ``SkyW`` or ``Spec`` for the standard stars), ``targettype``,
       ``fibstatus``, the fiber's ``ra`` and ``dec``, its place in the IFU and
       on the slit, and ``drpqual``, its quality flags (see :ref:`summary-quality-flags`).

``fibstatus`` is 0 for a good fiber, 1 dead, 2 low throughput, 3 repaired,
4 short, and 5 for a fiber with no usable data in the exposure (its row is NaN and
masked). The standard-star fibers of stars that were never acquired have
``fibstatus`` 5.

.. _bench-temperatures:

Bench Temperatures
~~~~~~~~~~~~~~~~~~

``BENTEMPI`` and ``BENTEMPO`` come from the first of these that has a value; a recorded value is
never replaced:

1. the header of the raw frame;
2. the image of the science guide camera, which records them from MJD 60720, but not during
   twilights;
3. the telemetry record of the two sensors in ``lvmcore`` (``temperatures/bench_temperatures.csv.gz``), at
   the middle of the exposure.

``BENSRCI`` and ``BENSRCO`` say which one it was: ``frame``, ``guider``, ``record`` or ``none``. With
``none`` the temperature is not in the header. ``BENRATEI`` and ``BENRATEO`` are the changes of the two
temperatures over the hour before the exposure, always from the telemetry record.

Where the record comes from, how the table was made and how to extend it is described next to it, in
``temperatures/README.md`` of ``lvmcore``. The table ends at a certain date. For later exposures
the guide camera still gives the temperatures of the science exposures, but twilights have none
(``BENSRCI`` is ``none``) until the table is extended.

The SFrame
----------

The SFrame has the CFrame's extensions and header, with ``FLUX``, ``IVAR`` and
``MASK`` changed by the sky subtraction, and two more extensions:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Extension
     - Content
   * - ``PRIMARY``
     - The CFrame's header, plus the cards of the sky subtraction (see
       :doc:`SkyMethods`).
   * - ``FLUX``
     - The CFrame's ``FLUX`` minus ``SKY``, so that ``FLUX + SKY`` gives back the
       CFrame's flux.
   * - ``IVAR``
     - The inverse variance of ``FLUX`` (see below).
   * - ``MASK``
     - The CFrame's ``MASK``, plus the pixels where the sky could not be made.
   * - ``SKY``
     - The sky taken off each fiber, in the units of ``FLUX``.
   * - ``SKY_IVAR``
     - The inverse variance of ``SKY``; 0 where the sky has no error estimate.
   * - ``WAVE``, ``LSF``, ``FLUXCAL_STD``, ``FLUXCAL_SCI``, ``FLUXCAL_MOD``, ``SLITMAP``
     - As in the CFrame.

What ``SKY`` holds depends on the sky method (``SKYMETH`` in the header; see
:doc:`SkyMethods`) and on the kind of fiber:

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Fibers
     - ``skyml-block``
     - ``farlines_nearcont`` and ``nearest``
   * - Science (``Sci``)
     - lvmskyml's model of the sky at the science field, rendered with each fiber's
       own line-spread function, so it differs a little from fiber to fiber
     - One sky spectrum, the same in every fiber
   * - Sky (``SkyE``, ``SkyW``)
     - lvmskyml's sky of that telescope, not the science field's, rendered with each
       fiber's own line-spread function
     - The same spectrum as the science fibers
   * - Standard stars (``Spec``), ``fibstatus`` 0
     - The median of the science fibers' sky, taken to the standard's airmass
     - 0: no sky is taken off
   * - ``fibstatus`` 2 (low) and 3 (repaired)
     - 0: lvmskyml takes no sky off them
     - As for the other fibers of the telescope
   * - ``fibstatus`` 5
     - NaN (the row has no data)
     - NaN (the row has no data)

Both kinds of method compute the sky with every fiber at the science airmass,
since the sky of the science fibers comes from the sky telescopes. In frames with
``EXTAMCON = ROW`` the sky is then taken to the airmass of each fiber's telescope,
so that ``SKY`` is in the units of its own fiber: the sky of the SkyE, SkyW and
standard-star fibers differs from the science fibers' by the extinction between the
two airmasses.

**Getting the CFrame back.** ``FLUX + SKY`` in the SFrame is the CFrame's ``FLUX``, to
rounding, for every fiber (science, SkyE, SkyW and standard stars) and with every sky
method. The method only changes how the flux is divided between the two. Where no sky was
taken off, ``SKY`` is 0 and ``FLUX`` is the CFrame's; pixels without data are NaN.

**The sky fibers in the SFrame.** With ``skyml-block``, the ``FLUX`` of a SkyE or SkyW
fiber is the residual flux after its own telescope's sky is taken off: nominally the part
of the original flux that did not come from the sky, such as stars and nebular emission,
plus noise and any error of the sky model. The sky itself is in ``SKY``, and
``FLUX + SKY`` gives back what the fiber saw. With ``farlines_nearcont`` and ``nearest``,
the science field's sky is taken off instead, so ``FLUX`` also contains the difference
between the two skies.

``IVAR`` and ``SKY_IVAR`` also depend on the method. With ``skyml-block`` the
sky has no error estimate: ``SKY_IVAR`` is 0, and ``IVAR`` is the CFrame's
``IVAR`` (0 where the sky failed). With ``farlines_nearcont`` and ``nearest``,
``SKY_IVAR`` holds the error of the sky spectrum, and ``IVAR`` combines it with the
CFrame's.

The standard stars and the sky
------------------------------

The flux calibration takes its own sky off the standard stars to measure the
sensitivity (the median of the science fibers, scaled to each star's exposure
time); that sky is not kept in the CFrame. A standard-star fiber's ``FLUX`` in the CFrame is
therefore star plus sky, per second of the star's own exposure. In the SFrame, the
lvmskyml method takes the science sky off it, which is already in the same units,
since the CFrame divides every fiber by its own exposure time.
