.. role:: header_no_toc
  :class: class_header_no_toc

.. title:: LVM Data Reduction Pipeline

:tocdepth: 2

.. rubric:: :header_no_toc:`LVM Data Reduction Pipeline`

The LVM Data Reduction Pipeline (``lvmdrp``) reduces the raw data of the SDSS-V
Local Volume Mapper into calibrated, sky-subtracted spectra, and makes the master
calibrations it needs. It is based on routines from
`Py3D <https://github.com/brandherd/Py3D>`_.

To use the spectra, see :doc:`UsingTheData`. To run the pipeline, see :doc:`Installation`, and
:ref:`running-the-pipeline` for reducing the first exposure.
The code is on `GitHub <https://github.com/sdss/lvmdrp>`_.

.. toctree::
   :maxdepth: 1
   :caption: Using the Data

   intro
   UsingTheData
   DataQuality
   FrameContents
   SummaryFile

.. toctree::
   :maxdepth: 1
   :caption: Running the DRP

   Installation
   RunningThePipeline
   DirectoryStructure
   RunningAtUtah
   ReleaseRun

.. toctree::
   :maxdepth: 1
   :caption: How the DRP Works

   Overview
   Calibration
   FlatFieldCorrection
   SkyMethods
   GaiaData

.. toctree::
   :maxdepth: 1
   :caption: For Developers

   Developers
   CHANGELOG
   api

.. only:: with_api

   .. rubric:: Indices and tables

   * :ref:`genindex`
   * :ref:`modindex`
