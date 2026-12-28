"""Shared defaults and English help; importing this module needs no fitting runtime."""
from __future__ import annotations

import math

DEFAULTS = dict(
    slit_count=4, offset_count=11, wave_count=4,
    offset_roughness=0.0, wave_roughness=0.0, slit_roughness=0.0,
    reference_prior=0.0, centered=False, keep_preparation=False, fit_sky_fibers=False,
)
HELP = {
    "fit_sky_fibers": (
        "Opt in to an individual component-coefficient QP for each selected Sky fiber, "
        "with median LSF and O2 temperature fixed. Default: reuse its telescope-median "
        "coefficients for the block LSF fit; no individual Sky-fiber decomposition."
    ),
    "ensemble": (
        "Trained ML model archive (.pt) used for ordinary sky inference, not training. "
        "Default: model.pt of the sky-model version (lvmskyml.paths), or the only .pt of LVMSKY_MODELS. "
        "A model.pt whose version has other tables than those in use is an error: select it with --sky-model. "
        "Required when there is none, unless reusing same-exposure saved state. Intermediate calculations stay "
        "in memory; no preliminary FITS is written by default. --ensemble is an alias."
    ),
    "oi_model": (
        "Saved [O I] 6300 model (.pkl written by `oi-model`, lvmskyml.prediction.oi6300_build). Its Science "
        "[O I] 6300 replaces the ML coefficient of the line and is an input of an ML model trained with it. "
        "Default: oi6300_field.pkl beside a model.pt, else the night-field model of LVMSKY_MODELS built on the "
        "stack of the ML model in its sky-extinction convention; without a file the ML coefficient is used. "
        "Ignored when saved state is reused."
    ),
    "oi_model_no_field": (
        "Saved [O I] 6300 model without the night field (.pkl of `oi-model --no-sky-field`), used for an "
        "exposure the --oi-model gives no value for (outside the corpus of its night field); where neither "
        "gives one the ML coefficient is used. Default: the no-field model found as for --oi-model."
    ),
    "name_tag": (
        "Tag of the final file name lvmSFrame-TAG-EXPNUM.fits, e.g. --name-tag skyml-block-oi. "
        "Default: skyml-block. With single it applies when --output is not given."
    ),
    "no_oi_model": (
        "Do not use the [O I] 6300 models: the line keeps the ML coefficient."
    ),
    "no_bubble_qa": (
        "Skip the plasma-bubble QA flag (GNSS ROTI). The flag never changes the sky; computing it downloads "
        "public GNSS station-days that are not cached, and each unreachable request waits for its timeout. "
        "Use it offline or for bulk runs without the cache. Ignored when saved state is reused."
    ),
    "ionex_dir": (
        "Directory of the downloads: GNSS station-days of the plasma-bubble QA (roti/), IONEX maps and the "
        "HWM14 build, the last two used only for an exposure that is in no stored corpus. Downloaded files "
        "are kept and reused. Default: LVMSKY_IONEX_DIR, else ionosphere/ in the skyml_cache. Never changes the sky."
    ),
    "gaia_dir": (
        "Direct parent of lvmGAIA-fibers-00011017.fits (eight-digit exposure), "
        "e.g. /cache/gaia/fibers, not /cache/gaia. Requires PRIMARY.EXPNUM and a FIBERS "
        "table whose fiber IDs/coordinates match SLITMAP. Unset/missing/identity-mismatched "
        "table: the stars come from the Gaia cache of lvmdrp (LVM_GAIA_CACHE_DIR, else "
        "SAS_BASE_DIR/sdsswork/lvm/sandbox/calib/gaia_cache); stars missing there are asked for at "
        "LVMSKY_GAIA_SERVICE, default mast (3 attempts), and added to it. Malformed FITS/schema is an error."
    ),
    "seed": (
        "Advanced: reuse median/decomposition/ML/correction state from an existing compact "
        "SkyML FITS for this exact CFrame. Not a random seed. Input hash, fiber IDs and "
        "wavelengths must match. A snapshot can be made with --keep-preparation. "
        "The saved ML prediction is used even if a model file is supplied. "
        "Unset: compute everything; a snapshot beside the output is not read."
    ),
    "keep_preparation": (
        "Also save newly computed median/ML/correction state beside the final product as "
        "lvmSFrame-skyml-preparation-EXPNUM.fits for later --reuse-state reruns. "
        "Off by default: ordinary runs write only the final SFrame."
    ),
    "jobs": (
        "Worker processes per exposure (alias --jobs) on parallel stages; 1 runs in the "
        "exposure process. Each process has one native numerical thread. Serial stages "
        "remain serial. Batch defaults to 1; single to 8."
    ),
    "slit_count": (
        "Cubic controls across physical fiber position within a spectrograph (integer >=4). "
        "More controls allow finer slit variation and require more Sky-fiber coverage."
    ),
    "offset_count": (
        "Cubic offset M-spline controls for R/Z profile shape (odd integer >=5). "
        "Support remains +/-2.5 Angstrom; this changes flexibility, not support width."
    ),
    "wave_count": (
        "Cubic controls for R/Z LSF variation with wavelength (integer >=4). "
        "More controls allow faster wavelength variation and add computational cost."
    ),
    "offset_roughness": (
        "Dimensionless penalty on squared second differences across offset coefficients. "
        "Larger values favor smoother profile coefficient patterns; 0 disables it. "
        "Finite >=0; scaled by mean native-IVAR data-Hessian diagonal. R/Z only."
    ),
    "wave_roughness": (
        "Dimensionless penalty on squared second differences along wavelength controls. "
        "Larger values favor smoother wavelength variation; 0 disables it. "
        "Finite >=0; scaled by mean data-Hessian diagonal. R/Z only."
    ),
    "slit_roughness": (
        "Dimensionless penalty on squared second differences along slit controls. "
        "Larger values favor smoother fiber-position variation; 0 disables it. "
        "Finite >=0; scaled by mean data-Hessian diagonal. R/Z only."
    ),
    "reference_prior": (
        "Dimensionless squared-distance penalty toward the Science-median LSF projected "
        "onto the requested basis and repeated across slit position. Larger values pull "
        "toward this reference; 0 disables this soft prior. Finite >=0; scaled by mean "
        "data-Hessian diagonal. Separate from automatic reference fallback. Data chi-square "
        "excludes all penalties."
    ),
    "centered": (
        "Constrain fitted R/Z profiles to zero first moment; default allows centroid variation. "
        "This is not a wavelength-shift fit. Unsupported blocks adopting the reference keep "
        "its centroid and record that choice in QA."
    ),
}


def validate_model(options):
    for name, minimum in (("slit_count", 4), ("wave_count", 4), ("offset_count", 5)):
        if options[name] < minimum:
            raise ValueError(f"--{name.replace('_', '-')} must be >= {minimum}")
    if options["offset_count"] % 2 != 1:
        raise ValueError("--offset-count must be odd")
    for name in ("offset_roughness", "wave_roughness", "slit_roughness", "reference_prior"):
        if not math.isfinite(options[name]) or options[name] < 0:
            raise ValueError(f"--{name.replace('_', '-')} must be finite and >= 0")
