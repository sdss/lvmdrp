"""File names and context columns of a decomposed median stack."""

from __future__ import annotations

from dataclasses import dataclass

# Default context columns of the Science and sky rows.
DEFAULT_CONTEXT_COLUMNS: tuple[str, ...] = (
    "alt",
    "az_sin",
    "az_cos",
    "airmass",
    "moon_sep",
    "moon_alt",
    "moon_az_sin",
    "moon_az_cos",
    "moon_phase_sin",
    "moon_phase_cos",
    "sun_sep",
    "sun_alt",
    "sun_az_sin",
    "sun_az_cos",
    "sci_sep",
    "vanrhijn_87km",
    "vanrhijn_95km",
    "vanrhijn_285km",
    "obstime_day_sin",
    "obstime_day_cos",
    "obstime_lunation_sin",
    "obstime_lunation_cos",
    "obstime_year_sin",
    "obstime_year_cos",
    "f107",
    "f107_81d",
    "kp",
    "ew",
)


@dataclass
class DataConfig:
    """Directory, file stem and decomposition variant of the corpus."""

    decomp_data_root: str = "."
    decomp_stem: str = ""
    factor: float = 1.0e14
    context_columns: tuple[str, ...] = DEFAULT_CONTEXT_COLUMNS

    # Suffix of the decomposition model (lvmskyml.decomposition.run.FIT_MODEL_SUFFIX);
    # prediction.fit_basis.DECOMP_SUFFIX is the same string.
    decomp_suffix: str = "_palacecorr_aijc_vnf_split_zodi_lsf_spline2d_solarblue"

    @property
    def decomp_prefix(self) -> str:
        return f"{self.decomp_data_root}/{self.decomp_stem}"

    @property
    def input_fits_meta(self) -> str:
        return f"{self.decomp_prefix}_meta_only.fits"

    @property
    def input_fits_for_basis(self) -> str:
        return f"{self.decomp_prefix}_every10.fits"

    @property
    def input_fits_flux(self) -> str:
        """Median stack with the FLUX_* arrays of every row.

        ``input_fits_for_basis`` holds every tenth row and ``input_fits_meta`` no
        flux, so a filter on the observed spectra (the Science continuum colour)
        reads this file.
        """
        return f"{self.decomp_prefix}.fits"

    def coef_fits(self, arm: str) -> str:
        return f"{self.decomp_prefix}_{arm}_meta_coef{self.decomp_suffix}.fits"

    def decomp_fits(self, arm: str) -> str:
        return f"{self.decomp_prefix}_decomp_{arm}{self.decomp_suffix}.fits"


__all__ = [
    "DEFAULT_CONTEXT_COLUMNS",
    "DataConfig",
]
