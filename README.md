# Local Volume Mapper (LVM) Data Reduction Pipeline (DRP)

The DRP reduces the raw data of the [SDSS-V Local Volume Mapper](https://doi.org/10.3847/1538-3881/ad6de9) to
flux-calibrated, sky-subtracted spectra, and makes the master calibrations it needs. It is based on a collection of
routines from [Py3D](https://github.com/brandherd/Py3D).

## Documentation

This page is only a quick start. Everything else is in the documentation, in
[`docs/sphinx/source`](docs/sphinx/source), which can be read on GitHub:

| Page | Content |
|---|---|
| [Installation](docs/sphinx/source/Installation.rst) | Installing and checking the DRP, step by step; contributing to it |
| [Overview](docs/sphinx/source/Overview.rst) | The steps of a reduction and its products |
| [Running the pipeline](docs/sphinx/source/RunningThePipeline.rst) | Reducing exposures, the options of `drp run`, batch runs |
| [Frame contents](docs/sphinx/source/FrameContents.rst) | What the final products, the lvmCFrame and the lvmSFrame, hold |
| [Using the data](docs/sphinx/source/UsingTheData.rst) | Opening the spectra in Python, choosing fibers, maps, velocities |
| [Data quality](docs/sphinx/source/DataQuality.rst) | Which exposures can be used, and how to check them |
| [Directory structure](docs/sphinx/source/DirectoryStructure.rst) | Where the data, the calibrations and the products are |
| [Sky subtraction](docs/sphinx/source/SkyMethods.rst) | How the sky is subtracted |
| [Calibration](docs/sphinx/source/Calibration.rst) | How the master calibrations are made, and which ones a reduction uses |
| [Running at Utah](docs/sphinx/source/RunningAtUtah.rst) | Large runs on the Utah machines |

### Compiling the documentation

To read it as web pages, compile it in the environment in which the DRP is installed. The first command adds Sphinx and its
theme; leave it out with a developer installation (`pip install -e '.[dev]'`), which has them already:

```bash
pip install '.[docs]'
cd docs/sphinx
make html
```

and open `docs/sphinx/html/index.html` in a browser.

## Quick start

The DRP needs Python 3.12, a C/C++ compiler, and an SDSS account to download data. An environment made for a version
before 2.0 (Python 3.10) cannot be upgraded: make a new one.

1. Get `lvmcore` and `lvmdrp`, and install the DRP in an environment of its own:

    ```bash
    git clone git@github.com:sdss/lvmcore.git
    git clone git@github.com:sdss/lvmdrp.git
    conda create -n lvmdrp python=3.12
    conda activate lvmdrp
    cd lvmdrp
    pip install .
    ```

2. Set these two variables in your `.bashrc` (or equivalent). The data and the products go below `SAS_BASE_DIR`:

    ```bash
    export LVMCORE_DIR="path/to/lvmcore"
    export SAS_BASE_DIR="path/to/sas-root-directory"
    ```

3. Download the master calibrations, and check the installation:

    ```bash
    drp get-calibs
    envcheck
    ```

    `drp get-calibs` downloads all the calibration epochs, more than 100 GB. For a single one, give its MJD with `-m`;
    an exposure needs the last epoch before it. `envcheck` says what is still missing, and what to do about it.

4. Reduce one exposure. Its raw data have to be below `SAS_BASE_DIR`; see
   [Installation](docs/sphinx/source/Installation.rst) for how to download them:

    ```bash
    drp run -e <expnum>
    ```

The products are written to `$SAS_BASE_DIR/sdsswork/lvm/spectro/redux/<drpver>/<tilegrp>/<tileid>/<mjd>/`. The one to use
for science is `lvmSFrame-<expnum>.fits`, the flux-calibrated and sky-subtracted spectra.

## Contributing

Please report problems as [issues on GitHub](https://github.com/sdss/lvmdrp/issues). Changes to the code are made on a branch from
`dev`, the development branch, and proposed to `dev` in a pull request; see
[Contributing to Development](docs/sphinx/source/Installation.rst#contributing-to-development). `main` holds the released versions.
