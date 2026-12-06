.. _flatfield-correction:

Large-scale flat-field correction
=================================

The master fiber flats are made once per calibration epoch, but the large-scale flat field
across the science IFU changes from exposure to exposure: the slope of a plane across the IFU,
and the relative levels of the three spectrographs, depend on the focus of the telescope, the
K-mirror angle and time. The pipeline measures this in every science exposure and corrects it:

- **Measurement**, in every science reduction: the strength of bright airglow lines, which
  should be nearly uniform across the IFU, is fitted with a plane and three spectrograph factors,
  and the result goes into the frame header and the drpall.
- **Correction**: each exposure is divided by a *model* of that error, predicted for its
  conditions from model files fitted per epoch, and optionally by what its own sky lines still
  show (the *direct step*).

Two ways of using this are available, and are being tested against each other:

- **Flats with spectrograph factors** (the flats of the earlier releases, whose spectrograph
  factors are measured from science exposures): a normal ``drp run`` corrects the lvmCFrame with
  models fitted per ffactor epoch. This is the method of the correction applied to 1.3.2 to make
  ``redux/1.4.0-alpha``.
- **Flats from the twilights alone**: science is reduced once, the models are fitted per
  calibration epoch, and the reduction is repeated from the lvmFrames with ``--from-frame``, which
  corrects every fiber before the flux calibration (see `Flats from the twilights alone`_).

The code is in :mod:`lvmdrp.functions.flatgradient`.


What is measured
----------------

For each fitted line, the line flux :math:`z_i` of every good science fiber *i* (continuum taken
off from side bands, bright stars rejected) is fitted as

.. math::

   \frac{z_i}{\langle z \rangle} = f_{s(i)} \left( 1 + \frac{g_x x_i + g_y y_i}{1000} \right)

with :math:`x_i, y_i` the fiber position in mm, :math:`s(i)` its spectrograph, :math:`f_{1,2,3}`
the spectrograph factors and :math:`g_x, g_y` the plane in % per 10 mm. Outlying fibers are
clipped (:func:`~lvmdrp.functions.flatgradient.fit_plane`).

- **Fitted lines:** 5577 Å (b), 6364 Å (r) and 8399 Å (z).
- **Held-out lines:** four OH lines in r and six in z, summed per channel (``r_oh``, ``z_oh``).
  They are measured the same way but never used by a correction, so they show how well a
  correction worked.
- **Sky IFUs:** the spectrograph factors are also measured in the SkyE and SkyW fibers, which see
  the factors but not the plane across the science IFU.

The measurement is made on the lvmCFrame (:func:`~lvmdrp.functions.flatgradient.measure_cframe`)
and written as ``HIERARCH SKYPLANE <line> <item>`` header cards (for example
``SKYPLANE Z GX``, ``SKYPLANE ROH F2``, ``SKYPLANE SKYE B F1``), with the plane, the factors, the
residual rms per fiber and the number of fibers fitted. The drpall has the same values in its
``skyplane_*`` columns (for example ``skyplane_z_gx``), -999 where missing.


The model
---------

For each channel, each of the five quantities :math:`q \in \{f_1, f_2, f_3, g_x, g_y\}` is
modelled as

.. math::

   q = \underbrace{c_e + \sum_{n=1}^{3} d_{e,n} P_n(u)}_{\text{per epoch}}
     + \underbrace{a_1 \Delta\phi + a_2 \Delta\phi^2 + a_3 \max(0, -\Delta\phi)}_{\text{focus}}
     + \underbrace{k_1 \sin K + k_2 \cos K + k_3 \sin 2K + k_4 \cos 2K}_{\text{K-mirror}}

- **Per epoch** (``c0``, ``t1``–``t3``): a constant :math:`c_e` and a slow drift, Legendre
  polynomials :math:`P_n` of the time within the epoch (:math:`u = -1` at the first night of its
  data, :math:`+1` at the last; after the last night the value at :math:`u = +1` is used).
- **Focus:** :math:`\Delta\phi` = ``TESCIFO`` - 35.5, its square, and a hinge below 35.5.
- **K-mirror:** the K-mirror angle :math:`K` (``TESCIKM``), once and twice per turn.

The focus and K-mirror terms are shared by all epochs. All terms are fitted together, by linear
least squares, to the sky-line measurements in the drpall of a reduction
(:func:`~lvmdrp.functions.flatgradient.fit_flat_model`). Exposures used: ``DRPQUAL`` 0, at least
300 s (``--minexp``), focus and K-mirror angle known, at least 85% of the usual number of fibers
fitted, and no quantity more than 6 robust standard deviations from the median of its epoch
(:func:`~lvmdrp.functions.flatgradient.select_exposures`).

The shared terms describe how the error changes with the state of the telescope, which does not
depend on the flats, so they can be taken from an earlier fit to many exposures and held fixed
(``--shared-from``), with only the epoch terms fitted (``--epoch-terms``, e.g. ``c0,t1`` when an
epoch has only a few nights of science).


The model files
---------------

The model of each epoch and channel is a calibration file,
``lvm-mfiberflat_gradient-<channel>.fits``, in the epoch's folder of the calibration set. Its
header records an identifier of the model (:func:`~lvmdrp.functions.flatgradient.model_id`) and
the reduction and code it was fitted from. The files are made with::

    drp calibrations fit-fiberflat-gradient --drpver <label> --epochs calibration \
        --shared-from <dir with earlier model files> --epoch-terms c0,t1 --out-dir <calibration set>

which fits the drpall of the reduction ``<label>`` (or the file given with ``--drpall``) and
writes one file per epoch and channel into ``--out-dir``; ``--to-calib-dir`` writes into the
calibration directory in use instead, and ``--to-redux`` into the reduction's own calibration
folders. ``--dry-run`` fits and reports without writing.

The model epochs are of one of two kinds, and the two ways of applying the correction (below) use
different ones:

- ``--epochs calibration``: the calibration epochs, for flats made from the twilights alone; used
  by ``drp run --from-frame``.
- ``--epochs ffactor`` (the default): the ffactor epochs, for flats that include the spectrograph
  factors measured from science exposures; used by the lvmCFrame correction of a normal
  ``drp run``.


Applying the correction
-----------------------

**In a normal** ``drp run``, after the flux calibration and the joining of the channels, the
lvmCFrame is measured and then corrected with the model files of its ffactor epoch, if they exist
(:func:`~lvmdrp.functions.flatgradient.correct_cframe`): the science fibers are divided by the
predicted factors times the plane. What was applied is recorded as ``HIERARCH FLATGRAD ...`` cards;
a frame already corrected is left as it is. ``--skip-flatgrad`` leaves the correction out.

**With** ``--from-frame``, the reduction starts from the existing lvmFrames: every fiber of each
channel, including the sky and standard-star fibers, is divided by the spectrograph factors, and
the science fibers also by the plane, with the model of the exposure's calibration epoch
(:func:`~lvmdrp.functions.flatgradient.correct_frames`). The steps after the lvmFrames are then run
again: sky interpolation, resampling, flux calibration, joining and sky subtraction. The
correction is recorded as ``HIERARCH FFCORR ...`` cards in each lvmFrame, so that a rerun replaces
it rather than adding to it.

**The direct step** (``--flatgrad-direct``): after the model, what the exposure's own fitted lines
still show is divided out as well, if the b and z planes agree to within 1.5 %/10 mm (otherwise
the model alone is used); r takes the mean of the b and z planes, averaged with its own OH plane
where that agrees. For an epoch without model files, ``--from-frame --flatgrad-direct`` uses the
measured errors directly.

**With** ``--from-cframe``, the reduction starts from the existing lvmCFrame, corrects it as a
normal run does, and redoes the sky subtraction; with ``--new-cframe`` as well, the corrected
frames are written beside the originals as ``*.flatgrad.fits`` and the originals are kept.

If there is no model for an exposure, or the correction fails, this is logged and the frame is
left as it is. The drpall records what was applied to each exposure: ``ffcorr_*`` columns with the
values, the model file and its identifier, and the source of the correction.

**Checking a correction:** the planes of the held-out lines (``SKYPLANE ROH ...``,
``SKYPLANE ZOH ...`` and the ``skyplane_roh_*``, ``skyplane_zoh_*`` columns) should be close to
zero in corrected frames. The airglow itself is not perfectly uniform across the IFU, so planes of
about 0.5 %/10 mm remain even when the correction is right.


Flats from the twilights alone
------------------------------

With master flats made from the twilights alone, science is reduced twice:

1. Make the master twilight flats of each calibration epoch, from its twilight nights in the
   epochs file::

       drp calibrations fiberflats -e <epoch>

2. Put them into a calibration set (see below) and reduce the science::

       drp calibrations build-calib-set --out <set> --flats-from <label> -e <epoch>
       drp run -m <mjd> --calib-dir <set>

   This writes the sky-line measurements into the headers and the drpall; with no model files in
   the set, nothing is corrected yet, and the flux calibration still lacks the spectrograph
   factors, so these frames are not final.
3. Fit the model of each calibration epoch into the set::

       drp calibrations fit-fiberflat-gradient --drpver <label> --epochs calibration \
           --shared-from <dir> --epoch-terms c0,t1 --out-dir <set>

4. Reduce again from the lvmFrames::

       drp run -m <mjd> --calib-dir <set> --from-frame --flatgrad-direct

   This is much faster than a full reduction, since it starts from the lvmFrames.

``drp calibrations twilight-gradient`` offers another way to use the twilights: it puts the
instrument gradient measured in the twilights (a constant plane per epoch, after fitting out the
twilight sky gradient towards the Sun) into the master twilight flats, in a new calibration
directory by default (``--in-place`` changes the original flats; ``--undo`` takes the gradient
out again).


Calibration sets
----------------

Model files and new flats change the calibrations a reduction uses, so they go into a separate
calibration set rather than into the one in use::

    drp calibrations build-calib-set --out <new set> [--from <set>] [--masters-from <label>] [-e <epochs>]
    drp calibrations check-calib-set [--set <set>]

``build-calib-set`` makes a set of symbolic links to an existing one (by default
``sandbox/calib``), with the masters a reduction made (``--masters-from``, or only the twilight
flats, ``--flats-from``) copied in place of their links; the source set is never changed. Each
build writes ``MANIFEST.csv`` (what each link points to, size and time; MD5 checksums with
``--checksum``) and records the run in ``README.txt``. ``check-calib-set`` reports any file that
changed, went missing or was added since, and exits with an error if anything differs, so it can
guard a reduction script; a later build stops in that case unless ``--accept-changes``.
Reductions use a set with ``drp run --calib-dir``, or ``calib_dir`` in ``lvmdrp.yaml``.


Things to know
--------------

- The model is not extrapolated in time: after the last night of an epoch's data, the value at
  that night is used.
- An epoch needs science nights before its model can be fitted; until then, use the direct step
  alone (``--from-frame --flatgrad-direct``).
