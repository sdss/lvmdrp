
.. _intro:

Introduction to the LVM Data Reduction Pipeline (DRP)
=====================================================

The Local Volume Mapper (LVM) is one of the programs of the fifth phase of the Sloan
Digital Sky Survey (SDSS-V). It is:

* an optical integral-field facility: 1801 science fibers on a 16 cm telescope, each covering
  35.3 arcsec on the sky, with spectrographs that cover 3600–9800 Å at a resolution of about 4000;
* an observatory in the southern hemisphere, at Las Campanas Observatory (LCO) in Chile;
* a survey of the Milky Way, at a resolution of 1 pc or better, of the Large and Small
  Magellanic Clouds, at about 10 pc, and of a sample of nearby galaxies;
* a collaboration of scientists interested in the physics of ionized gas and of stellar feedback.

The survey has been collecting science data since July 2023, and continues today. Its motivation and
design are described by `Drory et al. (2024) <https://doi.org/10.3847/1538-3881/ad6de9>`_, and the
instrument on the `SDSS web site <https://sdss.org/instruments/lvmi/>`_.

The DRP is the software package that reduces the data, from the raw frames of the detectors to
flux-calibrated, sky-subtracted spectra. Its steps are described in :doc:`Overview`, and the files it
produces in :doc:`FrameContents`.


Contributors
------------

Many people have contributed to the development of the DRP, including:

* Alfredo Mejía-Narváez
* Guillermo A. Blanc
* Brian Cherinka
* Niv Drory
* Oleg Egorov
* Evgeniia Egorova
* Hector Ibarra-Medel
* Amy M. Jones
* Ivan Katkov
* Kathryn Kreckel
* Knox S. Long
* Ximena Paniagua Sánchez
* Eric W. Pellegrini
* Sebastián F. Sánchez
