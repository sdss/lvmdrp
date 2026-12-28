"""Decomposition basis of a stack row, rebuilt from its LSF and telluric transmission."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from lvmskyml import paths


# --- the decomposition -------------------------------------------------------
# The corpus is decomposed with `lvmskyml.decomposition.solar_lsf.SkyDecompPalaceCorrSolarBlueLSF`
# (lvmskyml.decomposition.run's only fit model): PALACE VNF lines with OH grouped by
# (v_upper, N_upper, F_upper) and ridge-corrected line strengths, a continuous
# M-spline 2-D LSF whose blue channel is solar-constrained or held at the
# survey reference, and telluric absorption in the fit.  For anything that
# reconstructs a spectrum from coefficients this means:
#
# 1. The reconstruction must use the same class (`make_reconstruction_decomposer`):
#    its blue moonlight and zodiacal light are rendered through the solar
#    operator with the row's LSF state, and its LSF surfaces are 11 x 4.
# 2. Every family matrix is divided by that row's DRP transmission, so the
#    design matrix is per-row (`telluric_row_kwargs`).
#
# Integrated amplitudes A_g = c_g . v_g keep the telluric-free template
# integrals: the coefficient multiplies the physical template and the
# transmission is a per-row correction applied to it.
DECOMP_SUFFIX = '_palacecorr_aijc_vnf_split_zodi_lsf_spline2d_solarblue'
# The OH line file, `pmd_popmodel_OH{suffix}.dat`.  It must match the fit: with
# another line file the coefficients look the same and the reconstructed OH flux
# is wrong.  Equal to SKYFAR_LINEAR_RIDGE_PALACE_OH_SUFFIX of
# lvmskyml.decomposition.moon_zodi_model (tested; not imported, to keep this
# module importable without the physics model).
PALACE_OH_SUFFIX = '_skyfar_linear_ridge_0p1_v1'
# lvmskyml.decomposition.run's fallback when META.pwv_med is missing or non-positive.
DRP_DEFAULT_PWV_MM = 15.0


_TELLURIC_CALCULATOR = None


def default_telluric_calculator():
    """Process-wide TelluricCalculator.

    Constructing one loads a ~100 MB transmission model from disk, too slow to
    repeat for every row.  It is stateless for this use.
    """
    global _TELLURIC_CALCULATOR
    if _TELLURIC_CALCULATOR is None:
        from lvmskyml.telluric import TelluricCalculator
        _TELLURIC_CALCULATOR = TelluricCalculator()
    return _TELLURIC_CALCULATOR


def telluric_row_kwargs(meta, row_index, kind, wave, lsf_row,
                        telluric_calculator=None):
    """Per-row telluric constructor kwargs, mirroring lvmskyml.decomposition.run.

    Reproduces `lvmskyml.decomposition.run._telluric_decomposer` exactly, because a reconstruction
    built on a different transmission than the fit is not the same model:

    * `pwv_mm` from META.pwv_med, falling back to DRP_DEFAULT_PWV_MM when it is
      missing or non-positive (-999.9 marks a missing value).
    * `sci_airmass` always drives the DRP transmission: the DRP divides every
      fibre by the transmission along the Science line of sight.
    * `source_airmass` is this arm's own airmass, which attenuates the sky
      lines themselves; for a sky arm it is selected by the sky_near/far label,
      not by the column name, because the near/far assignment flips per
      exposure.
    """
    if telluric_calculator is None:
        telluric_calculator = default_telluric_calculator()
    from lvmskyml.decomposition.telluric_corrected_lines import calculate_drp_transmission
    _row = meta[int(row_index)]
    _names = set(meta.colnames if hasattr(meta, 'colnames') else meta.dtype.names)

    def _text(v):
        return (v.decode() if isinstance(v, bytes) else str(v)).strip()

    _pwv = float(_row['pwv_med']) if 'pwv_med' in _names else np.nan
    if not np.isfinite(_pwv) or _pwv <= 0.0:
        _pwv = DRP_DEFAULT_PWV_MM
    _sci_am = float(_row['sci_airmass'])
    if kind == 'sci':
        _src_am = _sci_am
    else:
        _label_col = 'sky_near_label' if kind in ('sky1', 'near') else 'sky_far_label'
        _label = _text(_row[_label_col]).lower()
        _am_col = {'skye': 'skye_airmass', 'skyw': 'skyw_airmass'}.get(_label)
        if _am_col is None:
            raise ValueError(f'unknown {_label_col} value: {_label!r}')
        _src_am = float(_row[_am_col])
    if not all(np.isfinite(v) and v > 0.0 for v in (_sci_am, _src_am)):
        raise ValueError(f'invalid airmass at row {row_index} ({kind}): '
                         f'sci={_sci_am!r}, source={_src_am!r}')
    _lsf = np.asarray(lsf_row, dtype=np.float64).ravel()
    _trans = np.asarray(calculate_drp_transmission(
        np.asarray(wave, dtype=np.float64), _lsf[None, :], _pwv, _sci_am,
        telluric_calculator), dtype=np.float64).ravel()
    return {'telluric_calculator': telluric_calculator, 'pwv_mm': _pwv,
            'source_airmass': _src_am, 'drp_transmission': _trans}


def telluric_representative_row(input_fits_path):
    """Row index whose sci_airmass is the median -- the basis-building row.

    The telluric design is divided by a per-row transmission, but anything that
    needs one basis for the whole corpus (the coefficient wavelengths, and the
    integrated-amplitude weights v_g) has to pick a representative row.  The
    choice is a mild one: v_g of the OH groups moves by a median 0.7% between
    the minimum- and maximum-airmass rows (up to ~20% in deep telluric bands),
    and the amplitude metrics are ratios that use the same v on both sides.
    """
    from astropy.io import fits as _fits
    from astropy.table import Table as _Table
    with _fits.open(str(input_fits_path), memmap=False) as _h:
        _am = np.asarray(_Table(_h['META'].data)['sci_airmass'], dtype=np.float64)
    _ok = np.flatnonzero(np.isfinite(_am) & (_am > 0.0))
    if _ok.size == 0:
        raise ValueError(f'{input_fits_path} has no usable sci_airmass row')
    return int(_ok[np.argsort(_am[_ok])[_ok.size // 2]])


# --- Science emission-line mask, as the decomposition applied it -------------
# lvmskyml.decomposition.run zeroes the fit weight in windows around the science
# field's nebular lines (Halpha, [NII], [SII], [OIII], ...), each window
# centred on the row's measured Halpha velocity.  Those pixels carry the
# target's emission, not sky: neither the prediction nor the decomposition
# models them, and on H II-region rows they would dominate any residual
# statistic.  Diagnostics that score sky residuals must drop the same pixels.
_SCIENCE_MASK_REFERENCE_FWHM = {}


def science_mask_reference_fwhm(input_fits_path, wave):
    """The LSF FWHM reference the decomposition sized its mask windows with.

    `lvmskyml.decomposition.run._science_mask_lsf_reference` takes the median over all
    rows of the decomposed stack, per arm, then across the three arms.  An
    ``*_every<N>`` stack is a row subset of a decomposed parent stack, so the
    parent is used when present.
    Cached per path; the LSF planes are read only inside the line windows.
    ``input_fits_path`` may also be an in-memory ``fits.HDUList`` (the one-row
    stack `lvmskyml.decomposition.run.decompose_in_process` takes); that is not cached.
    """
    import re as _re
    wave = np.asarray(wave, dtype=np.float64)
    if isinstance(input_fits_path, fits.HDUList):
        return _science_mask_reference_from_hdul(input_fits_path, wave, "<in-memory stack>")
    path = str(input_fits_path)
    parent = _re.sub(r"_every\d+(\.fits)$", r"\1", path)
    if parent != path and Path(parent).exists():
        path = parent
    if path in _SCIENCE_MASK_REFERENCE_FWHM:
        return _SCIENCE_MASK_REFERENCE_FWHM[path]
    with fits.open(path, memmap=True) as _h:
        ref = _science_mask_reference_from_hdul(_h, wave, path)
    _SCIENCE_MASK_REFERENCE_FWHM[path] = ref
    return ref


def _science_mask_reference_from_hdul(_h, wave, label):
    from lvmskyml.decomposition import run as _dp
    _w = np.asarray(_h["WAVE"].data, dtype=np.float64)
    _w = _w if _w.ndim == 1 else _w[0]
    if _w.shape != wave.shape or not np.allclose(_w, wave, rtol=0, atol=1e-6):
        raise ValueError(f"{label} is on a different wavelength grid")
    use = np.zeros(wave.size, dtype=bool)
    for _, lam in _dp.SCIENCE_EMISSION_LINES:
        use |= np.abs(wave - float(lam)) <= 25.0
    cols = np.flatnonzero(use)
    # Contiguous column blocks, so the memmap reads only what it needs.
    blocks = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
    lsf = {}
    for role, ext in (("sci", "LSF_SCI"), ("sky1", "LSF_SKY_NEAR"),
                      ("sky2", "LSF_SKY_FAR")):
        plane = np.full((_h[ext].shape[0], wave.size), np.nan)
        for b in blocks:
            plane[:, b[0]:b[-1] + 1] = np.asarray(
                _h[ext].data[:, b[0]:b[-1] + 1], dtype=np.float64)
        lsf[role] = plane
    return _dp._science_mask_lsf_reference(wave, lsf)


def science_line_mask_rows(input_fits_path, wave, flux_sci, flux_sky, *,
                          extra_lines=(), widen_if_unmeasured_km_s=0.0):
    """Per-row science-line mask, True where lvmskyml.decomposition.run zeroed the fit.

    ``flux_sci`` / ``flux_sky`` are the rows' science and near-arm spectra (any
    common scale: the velocity estimate is scale-free), shape (n, n_wave) or
    (n_wave,).  Reproduces `lvmskyml.decomposition.run._science_line_mask_for_row`:
    windows sized from the stack's reference FWHM, centred on the measured
    Halpha velocity, or at rest when the line is not measurable.

    ``extra_lines`` (``(name, air wavelength)`` pairs) adds windows of the same
    size and velocity for more lines, and ``widen_if_unmeasured_km_s`` widens
    those windows by that velocity when Halpha gives none.  The decomposition's
    own mask is unchanged by both; they exist for consumers that need a wider
    mask, such as `lvmskyml.prediction.sky_line_scaling` (its `NEBULAR_LINES_RED`).
    """
    from lvmskyml.decomposition import run as _dp
    wave = np.asarray(wave, dtype=np.float64)
    sci = np.atleast_2d(np.asarray(flux_sci, dtype=np.float64))
    sky = np.atleast_2d(np.asarray(flux_sky, dtype=np.float64))
    ref = science_mask_reference_fwhm(input_fits_path, wave)
    static, _ = _dp.science_line_mask(wave, ref)
    extra = tuple((str(n), float(l)) for n, l in extra_lines)
    out = np.empty(sci.shape, dtype=bool)
    for i in range(sci.shape[0]):
        v = _dp.measure_halpha_velocity(wave, sci[i], sky[i])
        out[i] = static if v == 0.0 else _dp.science_line_mask(
            wave, ref, centre_velocity_km_s=v)[0]
        if extra:
            out[i] |= _dp.science_line_mask(
                wave, ref, lines=extra, centre_velocity_km_s=v,
                velocity_km_s=(float(widen_if_unmeasured_km_s) if v == 0.0 else 0.0))[0]
    return out if np.ndim(flux_sci) > 1 else out[0]




def make_reconstruction_decomposer(wave, *, n_spline_knots, base_dir, telluric,
                                   n_zodi_spline_knots=3, lsf_sigma=1.0):
    """The decomposer whose basis matches how the corpus was fitted.

    `telluric` is the per-row bundle from `telluric_row_kwargs`.  The class and
    its LSF configuration mirror lvmskyml.decomposition.run's worker: the solarblue
    decomposer with 11 x 4 LSF surfaces and the ridge-corrected OH lines.

    `lsf_sigma` must be passed at construction to take effect: the design
    matrix is built in the constructor and assigning `.lsf_sigma` afterwards
    does not rebuild it.
    """
    from lvmskyml.decomposition.lsf_surface_iterative import LSFSurfaceIterativeConfig
    from lvmskyml.decomposition.solar_lsf import SkyDecompPalaceCorrSolarBlueLSF
    if not telluric:
        raise ValueError('make_reconstruction_decomposer needs the row\'s telluric bundle '
                         '(telluric_row_kwargs)')
    return SkyDecompPalaceCorrSolarBlueLSF(
        wave, lsf_sigma=lsf_sigma, n_spline_knots=int(n_spline_knots),
        n_zodi_spline_knots=int(n_zodi_spline_knots), base_dir=base_dir,
        palace_oh_suffix=PALACE_OH_SUFFIX,
        moon_smooth_lambda=0.1, moon_interline_boost=0.0,
        config=LSFSurfaceIterativeConfig(n_refinement_cycles=30, n_basis=4,
                                         roughness_fraction=0.0,
                                         fallback_prior_fraction=0.0),
        **dict(telluric))


def make_corpus_basis_decomposer(wave_ref, *, input_fits_for_basis, n_spline_knots,
                                 n_zodi_spline_knots, kind='sci', verbose=False):
    """One decomposer whose basis matches how the corpus was fitted.

    For anything that needs a single basis for a whole corpus: the coefficient
    wavelengths, the integrated-amplitude weights, the training loss's flux
    basis.  Two points matter:

    * The design is divided by a per-row transmission, so a representative row
      has to stand in for all of them. The median-airmass row is that choice;
      see `telluric_representative_row` for why it is a mild one.
    * The LSF is not a constant. `make_reconstruction_decomposer` defaults to
      `lsf_sigma=1.0` A; the real per-pixel width comes from the input stack's
      LSF plane, as FWHM, and is divided by LSF_FWHM_TO_SIGMA.

    Getting either wrong produces a basis that silently disagrees with the one
    the coefficients were fitted against.

    Returns ``(decomposer, note)``; ``note`` is a short provenance string.
    """
    from astropy.io import fits as _fits
    from astropy.table import Table as _Table
    from lvmskyml.decomposition.moon_zodi_model import LSF_FWHM_TO_SIGMA

    wave_ref = np.asarray(wave_ref, dtype=np.float64)
    wave_ref = wave_ref if wave_ref.ndim == 1 else wave_ref[0]
    _lsf_ext = {'sci': 'LSF_SCI', 'sky1': 'LSF_SKY_NEAR', 'near': 'LSF_SKY_NEAR',
                'sky2': 'LSF_SKY_FAR', 'far': 'LSF_SKY_FAR'}[str(kind)]
    with _fits.open(str(input_fits_for_basis), memmap=False) as _h:
        _meta = _Table(_h['META'].data)
        _lsf_plane = np.asarray(_h[_lsf_ext].data, dtype=np.float64)
    _rep = telluric_representative_row(input_fits_for_basis)
    _tel = telluric_row_kwargs(_meta, _rep, str(kind), wave_ref, _lsf_plane[_rep])
    _am = float(np.asarray(_meta['sci_airmass'], dtype=np.float64)[_rep])
    # Resolve the width before constructing: the design matrix is built in
    # the constructor and a later assignment does not rebuild it.
    _sigma = np.asarray(_lsf_plane[_rep], dtype=np.float64) / LSF_FWHM_TO_SIGMA
    _dec = make_reconstruction_decomposer(
        wave_ref, n_spline_knots=int(n_spline_knots),
        n_zodi_spline_knots=int(n_zodi_spline_knots),
        base_dir=paths.data_root(), telluric=_tel, lsf_sigma=_sigma)
    # A caller that wants `_assemble_refined_matrices()` (rather than the static
    # `design_matrix`) needs an LSF state.  Approximation: the nominal state is a
    # Gaussian surface at the representative row's width, not the per-row 2-D
    # M-spline surface each row was fitted with; it captures the transmission
    # and the LSF width but not the per-row LSF shape.
    _dec._set_lsf_state(_dec._nominal_state('corpus_basis_nominal_lsf'))
    _note = (f'telluric basis from representative row {_rep}, sci_airmass {_am:.3f}, '
             f'pwv {_tel["pwv_mm"]:g} mm, lsf_sigma median {float(np.nanmedian(_sigma)):.3f} A, '
             f'nominal LSF surface')
    if verbose:
        print(f'  [basis] {_note}')
    return _dec, _note
