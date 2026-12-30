.. _using-the-data:

Using the Data
==============

This page is for those who want to use the spectra, not to run the DRP. The examples need only Python with
``numpy``, ``astropy`` and ``matplotlib``; ``lvmdrp`` need not be installed.

In Short
--------

- Use the ``lvmSFrame``: one file for each exposure, flux calibrated, with the sky subtracted.
- Choose exposures by their overall quality, ``drpgrade`` in the :doc:`drpall file <SummaryFile>`.
- **Use only fibers with** ``fibstatus`` **0.**
- Bad pixels are NaN: use ``np.nanmean`` and similar functions.
- **The wavelengths are in air and are not corrected for the motion of the Earth.**

Finding the Data
----------------

An exposure of 15 minutes covers one pointing, a *tile*, with 1801 science fibers. Its files are in
``<drpver>/<tilegrp>/<tileid>/<mjd>/`` below the directory of the reductions (see :doc:`DirectoryStructure`), and are
named after its exposure number.

The drpall file, ``drpall-<drpver>.fits``, has one row for each exposure, with its position, time, conditions and quality.
Begin there. This finds the good exposures within 5 degrees of the center of the Large Magellanic Cloud:

.. code-block:: python

   import astropy.units as u
   from astropy.coordinates import SkyCoord
   from astropy.table import Table

   drpall = Table.read('drpall-2.0.fits')
   good = [grade.strip() in ('GOOD', 'ACCEPTABLE') for grade in drpall['drpgrade']]
   drpall = drpall[good]

   lmc = SkyCoord(80.9, -69.75, unit='deg')
   tiles = SkyCoord(drpall['sci_ra'], drpall['sci_dec'], unit='deg')
   near = drpall[tiles.separation(lmc) < 5 * u.deg]
   print(near['expnum', 'tileid', 'mjd', 'sci_ra', 'sci_dec', 'drpgrade'])

What the grades mean, and how to choose exposures for a single channel, is described in :doc:`DataQuality`.

Opening an lvmSFrame
--------------------

.. code-block:: python

   import numpy as np
   from astropy.io import fits
   from astropy.table import Table

   filename = 'lvmSFrame-00012231.fits'
   with fits.open(filename) as hdu:
       header = hdu['PRIMARY'].header
       wave = hdu['WAVE'].data          # wavelength in air, in Å: 12401 pixels
       flux = hdu['FLUX'].data          # erg / (s cm2 Å), sky subtracted: 1944 fibers x 12401 pixels
       ivar = hdu['IVAR'].data          # 1 / error**2
       sky = hdu['SKY'].data            # the sky that was subtracted
       lsf = hdu['LSF'].data            # width (FWHM) of an unresolved line, in Å
       fibers = Table(hdu['SLITMAP'].data)

   error = np.full(flux.shape, np.nan)
   np.divide(1, np.sqrt(ivar), out=error, where=ivar > 0)
   print(header['DRPGRADE'], header['DRPGRWHY'])

Row ``i`` of ``flux``, ``ivar``, ``sky`` and ``lsf`` belongs to row ``i`` of ``fibers``. All the extensions are
described in :doc:`FrameContents`.

Choosing Fibers
---------------

The file holds all the fibers of the instrument: 1801 for science, the others for the two sky telescopes and the
standard stars. **Use only fibers with** ``fibstatus`` **0**, and for almost all purposes only those of the science telescope:

.. code-block:: python

   use = (fibers['telescope'] == 'Sci') & (fibers['fibstatus'] == 0)
   flux, error, sky, lsf, fibers = flux[use], error[use], sky[use], lsf[use], fibers[use]

- Any other ``fibstatus`` means that the fiber should not be used: it is dead (1), has a low throughput (2), was repaired (3), is
  short (4), or has no data in this exposure (5). About 50 of the 1801 science fibers are left out in this way. Some of
  them have spectra that look normal, but the sky may not have been subtracted.
- ``fibers['ra']`` and ``fibers['dec']`` are the position of each fiber on the sky, in degrees.
- ``fibers['drpqual']`` is not 0 if something is known to be wrong with that fiber in this exposure (see
  :ref:`summary-quality-flags`).

Each fiber covers 35.3 arcsec on the sky, and neighboring fibers are 37 arcsec apart.

A Mean Spectrum
---------------

.. code-block:: python

   import matplotlib.pyplot as plt

   mean = np.nanmean(flux, axis=0)
   plt.plot(wave, mean)
   plt.xlabel('Wavelength in air (Å)')
   plt.ylabel('Mean flux of a fiber (erg / (s cm$^2$ Å))')
   plt.show()

A bad pixel is NaN in ``FLUX`` and 1 in ``MASK``. ``np.mean`` would give NaN if a single fiber has a bad pixel there,
and ``np.nanmean`` leaves it out.

A Map of a Line
---------------

This adds up the flux of Hα in every fiber, after subtracting the continuum measured on both sides of the line and of the
two [N II] lines. Set ``velocity`` to that of your object: 0 is right for most gas in the Milky Way, and about 270 km/s for the
Large Magellanic Cloud, where the line would otherwise fall outside the window.

.. code-block:: python

   velocity = 0                                                         # km/s
   rest = wave / (1 + velocity / 299792.458)
   line = (rest > 6558) & (rest < 6568)
   continuum = ((rest > 6520) & (rest < 6535)) | ((rest > 6600) & (rest < 6615))

   step = wave[1] - wave[0]                                             # 0.5 Å
   level = np.nanmedian(flux[:, continuum], axis=1)
   halpha = np.nansum(flux[:, line] - level[:, None], axis=1) * step    # erg / (s cm2), for each fiber

   low, high = np.nanpercentile(halpha, [2, 98])                        # so that a few stars do not set the colors
   plt.scatter(fibers['ra'], fibers['dec'], c=halpha, s=12, vmin=low, vmax=high)
   plt.gca().invert_xaxis()
   plt.colorbar(label='Hα flux of a fiber (erg / (s cm$^2$))')
   plt.show()

To turn the flux of a fiber into a surface brightness, divide it by the area of the fiber, for a circle of 35.3 arcsec
diameter:

.. code-block:: python

   area = np.pi * (35.3 / 2)**2         # 979 arcsec2
   brightness = halpha / area           # erg / (s cm2 arcsec2)

Velocities
----------

The wavelengths are those seen from the observatory. The motion of the Earth shifts lines by up to about 30 km/s either way in the course
of a year, which at Hα is more than a pixel, so exposures of different dates do not line up. The correction is in the header, but is
**not applied**:

.. code-block:: python

   shift = header['WAVE HELIORV_SCI']                        # km/s
   wave_helio = wave * (1 + shift / 299792.458)              # wavelength as seen from the Sun

or add ``shift`` to the velocities you measure. Two more things matter for velocities:

- The wavelengths are in **air**: compare them with air wavelengths of the lines (Hα 6562.80 Å, not the vacuum value
  6564.61 Å).
- The width of an unresolved line is in ``LSF``, for each fiber and wavelength. Subtract it in quadrature from the widths
  you measure.

What to Watch For
-----------------

- **Sky lines.** The sky subtraction leaves residuals at the bright airglow lines, mainly in the red and in z. They are not
  included in ``IVAR``. Plot ``sky`` beside your spectrum: a feature at the wavelength of a strong sky line needs
  care.
- **Hα and [O I]** are also emitted by the Earth's atmosphere, at almost the same wavelength as by nearby gas in the Milky Way. For
  faint emission the result depends on the sky subtraction (see :doc:`SkyMethods`).
- **Errors.** ``IVAR`` holds the noise. It does not hold the uncertainty of the flux calibration, which is the same for
  all fibers, nor that of the sky. Neighboring pixels are not independent, because the spectra were resampled to steps of
  0.5 Å, so the error of a sum over pixels comes out a little too small.
- **Overlaps.** The spectrum is joined from three channels, near 5790 Å (b and r) and 7545 Å (r and z). A small step
  there means that the channels are not calibrated in exactly the same way; the flags ``SENSBR`` and ``SENSRZ`` mark larger
  differences.
- **Stars.** The fibers do not avoid stars. A star in a fiber adds its continuum and its absorption lines.
- **The spectra with their sky** are in the ``lvmCFrame``, or are ``FLUX + SKY`` of the lvmSFrame.

If something looks wrong, :ref:`checking-the-data` says which plots to look at.
