Data Quality
============

Which exposures can be used for science? The DRP answers with one word for each exposure, its **overall
quality**, and with **flags** that say what the problem was. Both are in the headers of the ``lvmCFrame`` and
the ``lvmSFrame`` and in the :doc:`drpall file <SummaryFile>`.

.. _summary-overall-quality:

Overall Quality
---------------

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Grade
     - Meaning
     - What to do
   * - ``GOOD``
     - No problem known.
     - Use it.
   * - ``ACCEPTABLE``
     - Suitable for science. Something was not done in the best way, or could not be checked.
     - Use it. For work at the level of a few percent, look at the flags.
   * - ``PROBLEMATIC``
     - Something is wrong that can matter, or part of the data is missing.
     - Look at the flags first, and decide for your purpose.
   * - ``REJECT``
     - Not suitable for science.
     - Leave it out.

.. list-table::
   :header-rows: 1
   :widths: 25 25 50

   * - Header card
     - ``drpall`` column
     - Content
   * - ``DRPGRADE``
     - ``drpgrade``
     - Overall quality of the exposure
   * - ``DRPGRDB``, ``DRPGRDR``, ``DRPGRDZ``
     - ``drpgrade_b``, ``drpgrade_r``, ``drpgrade_z``
     - Overall quality of each channel
   * - ``DRPGRWHY``
     - ``drpgrade_why``
     - The flags that decided ``DRPGRADE``; ``none`` if it is ``GOOD``
   * - ``SENSFACB``, ``SENSFACR``, ``SENSFACZ``
     - ``sens_fac_b``, ``sens_fac_r``, ``sens_fac_z``
     - How many times less light than normal there was, see :ref:`quality-sensitivity`

**How the grade is made:**

- Each flag leads to one grade (the tables below), and the worst one counts. Several smaller problems
  do not add up to a larger one.
- A channel gets the worst grade of its own flags and of the flags of the exposure, except those that only
  compare channels (``SENSBR``, ``SENSRZ``, ``FLUXCALMIXED``).
- The exposure gets the worst grade of its flags and of its channels. **If an exposure is rejected because of one
  channel, the others may still be good:** for Hα, for example, look at ``drpgrade_r``.
- The grade follows from the flags alone, by one table in :mod:`lvmdrp.qa.quality`. It can be made again with other
  rules from the flags in the ``drpall``, without a new reduction (:func:`lvmdrp.qa.quality.grade`).

**What the grade does not say:**

- The residuals of the sky subtraction are not measured yet, so they do not count.
- A short exposure is not worse for being short. Look at ``exptime`` too.
- The grade says nothing about the target, for example a bright star in the field.
- ``drpgrade`` is ``None`` for an exposure without a product, or reduced before the grades existed.

GOOD
~~~~

No flag is set, or only ``FLATMODEL``, which is information: the flat-field correction came from the model instead
of the sky lines of the exposure.

ACCEPTABLE
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Flag
     - Concerns
     - When, and why it counts this much
   * - ``FLUXCALFALLBACK``
     - channel
     - Calibrated with another method than the one asked for, normally ``SCI`` (stars in the field) instead of ``MOD`` (standard stars), because there were too few good standards or ``MOD`` failed its check. ``SCI`` is typically good to 3%, see :ref:`sci-fluxcal-quality`.
   * - ``FLUXCALNOREF``
     - channel
     - No reference curve for the night: the flux calibration was used without being checked.
   * - ``PWVDEFAULT``
     - channel
     - The water vapor could not be measured and a default was used. Matters in the telluric bands.
   * - ``MODUNCERTAIN``
     - channel
     - The error of ``MOD`` expected from the scatter of its stars is 3% or more (typical: 0.8%).
   * - ``SHIFTSUBST``
     - channel
     - More than 3 of the 18 fiber blocks of a camera were extracted with the shift of the whole camera instead of their own.
   * - ``SENSBR``
     - exposure
     - The calibrations of b and r differ by more than 5% from their normal ratio: colors across the two channels are uncertain by that much.
   * - ``SENSRZ``
     - exposure
     - The same for r and z.
   * - ``FLUXCALMIXED``
     - exposure
     - The channels were calibrated with different methods.
   * - ``LIGHTLOST``
     - exposure
     - The light stopped before the end, see :ref:`lost-light`. The fluxes are corrected for it by ``SCI``, unless that failed, to about 5--10%; the noise is that of the shorter time. If too little light was left, ``SENSLOW`` or ``SENSPOOR`` lowers the grade.
   * - ``SKYFALLBACK``
     - exposure
     - The sky was subtracted with another method than the one asked for.
   * - ``SKYINPUT``
     - exposure
     - The sky model used a substitute for missing outside data, for example an older map of the ionosphere (card ``CTXSUBS``).
   * - ``HDRDEFAULT``
     - exposure
     - A value was missing in the raw header and a default was used.
   * - ``SCIPOSITION``
     - exposure
     - The position of the science telescope is not from its guider but the one commanded.
   * - ``SKYEPOSITION``
     - exposure
     - The same for SkyE.
   * - ``SKYWPOSITION``
     - exposure
     - The same for SkyW.

A channel is also ``ACCEPTABLE`` at best if its flux calibration or its sensitivity was not checked, for example without
a table of reference curves. ``DRPGRWHY`` then has ``NOTCHECKED``.

PROBLEMATIC
~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Flag
     - Concerns
     - When, and why it counts this much
   * - ``SENSLOW``
     - channel
     - More than 1.5 times less light than normal, for example clouds. The fluxes are corrected, the noise is not: faint lines may be lost.
   * - ``SCIUNRELIABLE``
     - channel
     - Calibrated with ``SCI``, but in at least two channels with fewer than 3 stars or an expected error above 7.5% (:ref:`sci-fluxcal-quality`).
   * - ``LIGHTSUSPECT``
     - exposure
     - The light may have stopped before the end, but this could not be confirmed. The fluxes are not corrected and may be too low.
   * - ``SATURATED``
     - channel
     - More than 1% of the pixels of a camera are saturated. They are not masked.
   * - ``SHIFTNONE``
     - channel
     - The positions of the fibers on a detector could not be measured: light may be lost or given to the neighboring fiber.
   * - ``WAVENONE``
     - channel
     - A spectrograph has no correction of its wavelengths from the sky lines. Velocities may be off.
   * - ``FLATNONE``
     - channel
     - Not corrected for the large-scale flat-field error: fluxes change across the field, typically by 7% and by up to 15%.
   * - ``CALIBMISSING``
     - channel
     - A camera had no bias, pixel flat, pixel mask or gain. Its fibers, a third of the field, are masked; the others are good.
   * - ``CALIBPROBLEM``
     - channel
     - The calibrations used have a known error (:ref:`calibration-problems`).
   * - ``NOPOSITION``
     - exposure
     - The position of a telescope is missing.

``NOTCHECKED`` leads here, too, if there is a reference curve but the sensitivity of the channel has no valid value.

REJECT
~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Flag
     - Concerns
     - When, and why it counts this much
   * - ``FLUXCALNONE``
     - channel
     - Not flux calibrated. The channel is masked if another one is calibrated.
   * - ``SENSPOOR``
     - channel
     - More than 3 times less light than normal. ``SENSLOW`` is set too.
   * - ``SENSHIGH``
     - channel
     - More than 1.5 times *more* light than normal. Nothing does that, so the flux calibration is wrong.
   * - ``SKYFAIL``
     - channel
     - No sky was subtracted from the science fibers.
   * - ``NOEXPTIME``
     - exposure
     - The exposure time is 0 or missing.
   * - ``RAWBAD``
     - exposure
     - Marked as bad in the raw data (``QAQUAL``), and reduced anyway.

.. _quality-sensitivity:

Sensitivity Against Normal
--------------------------

``SENSFACB``, ``SENSFACR`` and ``SENSFACZ`` compare the sensitivity curve applied to the channel with the reference curve
of the night: 1 is normal, 2 means that half of the light arrived. The value is the median over the channel.

- **It is per second.** The curves are made from counts divided by the exposure time, so exposures of any length can be
  compared. If the light stopped halfway through an exposure, the value is 2.
- With ``MOD``, it is measured on the standard stars, and with ``SCI`` on stars in the science field itself.
- The limits are 1.5 for ``SENSLOW`` and 3 for ``SENSPOOR``. In DRP 1.3.2, 1.4% of the exposures had a channel beyond 1.5
  and 0.7% beyond 3.
- The normal is that of the reference curves. If they come from an earlier version of the DRP, all values are shifted by
  the difference between the versions (about 1.13 for 2.0 with curves from 1.3.2).

Selecting Exposures
-------------------

.. code-block:: python

   from astropy.table import Table
   drpall = Table.read('drpall-2.0.0.fits')

   # everything suitable for science
   use = drpall[[g.strip() in ('GOOD', 'ACCEPTABLE') for g in drpall['drpgrade']]]

   # the same if only the r channel is needed
   use_r = drpall[[g.strip() in ('GOOD', 'ACCEPTABLE') for g in drpall['drpgrade_r']]]

   # why exposures were rejected
   bad = drpall[[g.strip() == 'REJECT' for g in drpall['drpgrade']]]
   print(bad['expnum', 'drpgrade_b', 'drpgrade_r', 'drpgrade_z', 'drpgrade_why'])

.. _summary-quality-flags:

The Flags
---------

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

Flags of the Exposure
~~~~~~~~~~~~~~~~~~~~~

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
   * - ``NOEXPTIME``
     - 65536
     - The exposure time is 0 or missing

Flags of a Channel
~~~~~~~~~~~~~~~~~~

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
   * - ``SENSLOW``
     - 32768
     - Low sensitivity: more than 1.5 times less light than normal (``sens_fac_b``, ``sens_fac_r``, ``sens_fac_z``)
   * - ``SENSPOOR``
     - 65536
     - Very low sensitivity: more than 3 times less light than normal; ``SENSLOW`` is set too
   * - ``SENSHIGH``
     - 131072
     - More than 1.5 times more light than normal, which is not possible: the flux calibration is wrong

Flags of a Fiber
~~~~~~~~~~~~~~~~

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
