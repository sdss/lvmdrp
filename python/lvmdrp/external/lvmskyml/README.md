# lvmskyml

Sky subtraction for the SDSS-V Local Volume Mapper (LVM).

LVM observes extended nebulae that often fill the Science field, so the sky cannot be measured there directly. Two
sky telescopes, SkyE and SkyW, look at other parts of the sky at the same time, where airglow, moonlight and zodiacal
light have different brightness. `lvmskyml` predicts the sky at the Science position from these two measurements and
the observing conditions, and subtracts it from every Science fiber.

The package covers the whole path: median spectra, decomposition into physical components, training, and subtraction.
Every step is a command and an importable module.

## How it works

1. **Fiber selection.** Gaia photometry finds the fibers without stars. Their median gives one clean spectrum for each
   of the three telescopes.
2. **Decomposition.** Each median is fitted with a physical model of the sky: OH, O2 and atomic airglow lines, scattered
   moonlight, zodiacal light and diffuse continuum, convolved with the line spread function (LSF). The spectrum becomes
   a short vector of coefficients.
3. **Prediction.** A neural network turns the coefficients of the two sky telescopes into those of the Science field.
   It also reads the observing geometry, solar activity and the state of the ionosphere.
4. **[O I] 6300.** This line comes from the ionosphere and changes fast in time and position. A gradient-boosting model
   predicts it separately, with other airglow lines and the ionospheric context as input.
5. **Residual correction.** What the decomposition misses in the sky telescopes is transferred to the Science field,
   except around nebular lines.
6. **Subtraction.** The LSF is measured on the sky fibers of each spectrograph. The predicted sky is rendered with the
   LSF of every Science fiber and subtracted.

In the last step the strengths of the OH bands are also adjusted to the Science median: nebulae do not emit OH.
Spectra stay on their native wavelength grid throughout.

### Decomposition of a sky spectrum

![Median SkyE spectrum with the fitted model and its components](docs/decomposition.png)

The median SkyE spectrum of one exposure with the Moon above the horizon. The sum of the components is the full model.
The residual is shifted down; the dashed lines show ±1σ of the observed flux around its zero level.

### Prediction for the Science field

![Scheme of the network, the \[O I\] 6300 model and the subtraction](docs/model.svg)

Numbers in parentheses are the coefficients in each group. The weight α between the nearer and the farther sky telescope
is learned for each group; for the Moon, zodiacal light and diffuse continuum it depends on the observing conditions.
The [O I] 6300 model has a second version without the "same night" input, for exposures outside its training set.
If neither gives a value, the network's own coefficient is used.

## Installation

```bash
pip install -e .
```

Three directories are needed:

```bash
export SAS_BASE_DIR=/path/to/sas              # data that are downloaded and shared, see "Models and data"
export LVM_MASTER_DIR=/path/to/calibrations   # models and tables
export LVMCORE_DIR=/path/to/lvmcore           # extinction and sensitivity curves
```

## Subtract the sky

One exposure:

```bash
lvmskyml single lvmCFrame-00011017.fits --nproc 4
```

The result is `lvmSFrame-skyml-block-00011017.fits` beside the input. It has the extensions of an SFrame (`FLUX`,
`IVAR`, `MASK`, `WAVE`, `LSF`, `SKY`, ...), followed by the fits, the coefficients and the quality flags behind them.

Many exposures (`batch` runs on Linux):

```bash
lvmskyml prepare-context --input-list cframes.txt --dry-run     # count what is missing
lvmskyml prepare-context --input-list cframes.txt --workers 8   # download and compute it
lvmskyml batch --input-list cframes.txt --output-dir results --flat-output --nproc 2 --cpus 16
```

Both commands also select exposures by `--expnum`, `--mjd` or `--tileid`.

`prepare-context` adds the Gaia stars and the atmospheric context of the exposures to the shared caches and skips what
is there. A new run fills in the GNSS data that were not available when an exposure was stored.
Without `prepare-context`, `single` and `batch` get the missing data themselves, one exposure at a time.

## Train a model

Each command writes files, and the next ones read them. `CORPUS` is a directory, `STEM` the name of the median stack,
`VERSION` the name of the new model.

**1. Medians.** Find the SFrames, get the Gaia photometry of their fibers and build the median Science and sky spectra.

```bash
lvmskyml medians --work-dir work scan --sframes-root /path/to/redux
lvmskyml medians --work-dir work fetch-gaia
lvmskyml medians --work-dir work build-medians --gaia-ratio-threshold 0.01 --output CORPUS/STEM.fits
```

**2. Decomposition.** Fit the sky components to every median.

```bash
lvmskyml decompose CORPUS/STEM.fits --output-dir CORPUS --n-workers 20
```

**3. Context.** Describe the upper atmosphere along the three lines of sight of every exposure. The tables go to a
working directory, which steps 4 and 5 read:

```bash
export LVMSKY_IONO_TABLES=/path/to/work/context
lvmskyml context --decomp-root CORPUS --stem STEM --workers 8
```

**4. [O I] 6300 models.** One uses the other exposures of the night, the other works for any exposure.

```bash
lvmskyml oi-model --decomp-root CORPUS --stem STEM --out models --name oi_field
lvmskyml oi-model --decomp-root CORPUS --stem STEM --out models --name oi_nofield --no-sky-field
```

**5. Network.** `network.pt.split.csv` lists the exposures used for training, validation and test.

```bash
lvmskyml train --decomp-root CORPUS --stem STEM --output models/network.pt
```

**6. Model version.** Collect the models and tables into the directory that the subtraction reads.

```bash
lvmskyml sky-model make VERSION --ensemble models/network.pt \
    --oi-model models/oi_field.pkl --oi-model-no-field models/oi_nofield.pkl \
    --data /path/to/data --context /path/to/work/context
unset LVMSKY_IONO_TABLES
```

At any point, `lvmskyml check --decomp-root CORPUS --stem STEM` shows which files exist, which are out of date and what
to run next.

## Atmospheric context

The [O I] 6300 model and the network read the state of the upper atmosphere at the time and position of each exposure.
Two commands prepare it:

| | `context` | `prepare-context` |
|---|---|---|
| Used for | training | subtraction |
| Input | a decomposed median stack | CFrames |
| Output | `LVMSKY_IONO_TABLES` | `skyml_cache/context/` |

Both build the same quantities:

1. solar and geomagnetic activity: F10.7 and Kp;
2. ionosphere: electron content, its gradients and rate of change, from IONEX maps;
3. plasma irregularities, from GNSS stations;
4. thermosphere and F layer: density, composition, temperature and winds, from the IRI, NRLMSIS and HWM14 models.

`context` then joins them with the line strengths of the decomposition, so it runs after `decompose`. Tables that exist
are kept; `context --force` rebuilds them.

The HWM14 wind model is compiled once per download directory and needs `gfortran`, and on Python 3.12 or later
also `meson` and `ninja` (`python -m pip install meson ninja`):

```bash
python -m lvmskyml.context.thermosphere build-hwm
```

When `single` or `batch` cannot get the ionosphere maps, the solar activity or the wind model for an exposure, it uses
a substitute: an earlier map, the last solar activity, or typical values (`lvmskyml.context.substitutes`). The header
card `CTXSUBS` names them and `SKYMLREL` has the bit `context_substitute`. Substitutes are not stored; run the exposure
again when the data are available. `LVMSKY_STRICT_CONTEXT=1` makes missing data an error. `context`,
`prepare-context` and training never use substitutes.

## Commands

| Command | Purpose |
|---|---|
| `medians` | median spectra of the Science and sky telescopes |
| `decompose` | coefficients of the sky components |
| `context` | solar activity, ionosphere and thermosphere of the training exposures |
| `oi-model` | train the [O I] 6300 model |
| `train` | train the network |
| `sky-model` | make or check a model version |
| `prepare-context` | download the external data of exposures to be subtracted |
| `single` | subtract the sky of one exposure |
| `batch` | subtract the sky of many exposures |
| `check` | state of the files of every step |

`lvmskyml COMMAND --help` describes all options.

## Use from Python

```python
from lvmskyml.sky_model import default_models
from lvmskyml.subtraction.block.pipeline import run

if __name__ == "__main__":  # run() starts worker processes
    network, oi_model, oi_no_field = default_models()
    run("lvmCFrame-00011017.fits", output="lvmSFrame-skyml-block-00011017.fits",
        ensemble=network, oi_model=oi_model, oi_model_no_field=oi_no_field, jobs=4)
```

Set the environment variables before the import. A pipeline can also run the subtraction as a separate process:
`python -m lvmskyml.subtraction.block CFRAME --ensemble MODEL --output SFRAME --jobs N`.

## Models and data

Models and tables are calibration data and are not part of the repository. They follow the layout of the LVM data
reduction pipeline (`lvmdrp`):

```text
$LVM_MASTER_DIR/sky_models/<version>/
    model.pt                 network
    oi6300_field.pkl         [O I] 6300 model that uses the whole night
    oi6300_nofield.pkl       [O I] 6300 model for any exposure
    data/                    line lists, templates and LSF of the decomposition
    context/                 context of the training exposures
    MANIFEST.yaml            origin and checksums of the models
    SHA256SUMS               checksums of all files
```

A finished version is never changed: a new model gets a new version. `lvmskyml --sky-model VERSION COMMAND` selects one.

Data that grow with every night are shared by all versions and kept in `$SAS_BASE_DIR/sdsswork/lvm/sandbox/calib`:

| Directory | Contents | Other location |
|---|---|---|
| `gaia_cache/` | Gaia stars in the fibers, in the Gaia cache of `lvmdrp` | `LVM_GAIA_CACHE_DIR` |
| `skyml_cache/` | context of new exposures, solar activity, ionosphere maps | `LVMSKY_CACHE_DIR` |

Missing data are downloaded once and reused. Do not run a subtraction while `prepare-context` is writing.
All locations and their variables are defined in [`paths.py`](src/lvmskyml/paths.py).

## Code structure

Each layer uses only the layers above it.

| Module | Contents |
|---|---|
| `medians/` | fiber selection and median spectra |
| `decomposition/` | physical sky model, its fit and the LSF |
| `context/` | geometry, solar activity, ionosphere, thermosphere |
| `prediction/` | network and [O I] 6300 model: training and use |
| `sky_model.py` | model versions |
| `subtraction/` | sky subtraction of one exposure and of many |
| `cli.py` | commands |

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests need `LVMCORE_DIR` and a model version in `LVM_MASTER_DIR`.

## License

BSD 3-Clause, see [LICENSE](LICENSE). `telluric.py` contains functions of `lvmdrp`
([its license](licenses/lvmdrp-LICENSE.md)).
