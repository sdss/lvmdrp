"""Rows of a decomposed median stack: coefficients of the three telescopes joined with their observing context."""

from __future__ import annotations


import numpy as np
from astropy.io import fits
from astropy.table import Table

from lvmskyml.context.observing import _as_array, _build_context_matrix, _extract_obstime_mjd

def _coerce_coef_hdu_to_table(coef_hdu):
    data = coef_hdu.data
    if isinstance(coef_hdu, (fits.BinTableHDU, fits.TableHDU)):
        return Table(data)

    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f'Expected 2D COEF image, got shape={arr.shape}')

    n_coef = arr.shape[1]
    names = []
    for i in range(n_coef):
        key = f'COEF{i:04d}'
        names.append(str(coef_hdu.header.get(key, f'coef_{i:04d}')))
    return Table({name: arr[:, i] for i, name in enumerate(names)})


def _table_to_float32_matrix(tbl, value_name):
    names = list(tbl.colnames)
    cols = []
    numeric_names = []
    for name in names:
        arr = _as_array(tbl[name])
        if arr is not None:
            cols.append(arr)
            numeric_names.append(name)

    if len(cols) == 0:
        raise ValueError(f'No numeric {value_name} columns found.')

    return np.column_stack(cols).astype(np.float32), numeric_names


def _find_chi2_column(meta_tbl):
    names = {c.upper(): c for c in meta_tbl.colnames}
    for cand in ('REDUCED_CHI2', 'CHI2_REDUCED', 'CHI2', 'RCHI2'):
        if cand in names:
            return names[cand]
    raise KeyError('No chi2-like column found in decomposition META table')


def read_decomp_dataset(decomp_fits_path, input_fits_path, context_columns,
                        decomp_kind='sky1', return_chi2=False, return_err=False):
    if context_columns is None or len(context_columns) == 0:
        raise ValueError('context_columns must be a non-empty list.')

    kind = decomp_kind.lower()
    if kind not in ('sky1', 'sky2', 'sci'):
        raise ValueError("decomp_kind must be one of: 'sky1', 'sky2', 'sci'")

    with fits.open(decomp_fits_path) as hdul_dec, fits.open(input_fits_path) as hdul_in:
        coef_tbl = _coerce_coef_hdu_to_table(hdul_dec['COEF'])
        coef_mat, coef_names = _table_to_float32_matrix(coef_tbl, 'coefficient')

        # COEF_ERR is the active-set 1-sigma uncertainty on each coefficient
        # (decomposition.fit.SkyDecomp._coef_err_active_set); NaN for a file without it.
        coef_err_mat = None
        if return_err:
            if 'COEF_ERR' in hdul_dec:
                coef_err_tbl = _coerce_coef_hdu_to_table(hdul_dec['COEF_ERR'])
                coef_err_mat, coef_err_names = _table_to_float32_matrix(coef_err_tbl, 'coefficient error')
                if coef_err_names != coef_names:
                    raise ValueError('COEF_ERR column ordering does not match COEF')
            else:
                coef_err_mat = np.full_like(coef_mat, np.nan, dtype=np.float32)

        meta = Table(hdul_in['META'].data)
        ctx_mat, ctx_names = _build_context_matrix(meta, context_columns, kind)

        if coef_mat.shape[0] != ctx_mat.shape[0]:
            raise ValueError(
                f'Row count mismatch: COEF has {coef_mat.shape[0]} rows, META has {ctx_mat.shape[0]} rows'
            )

        good = np.isfinite(coef_mat).all(axis=1) & np.isfinite(ctx_mat).all(axis=1)
        coef_mat = coef_mat[good]
        ctx_mat = ctx_mat[good]
        if coef_err_mat is not None:
            coef_err_mat = coef_err_mat[good]

        if not return_chi2 and not return_err:
            return coef_mat, ctx_mat, coef_names, ctx_names

        chi2_used = None
        if return_chi2:
            dec_meta = Table(hdul_dec['META'].data)
            chi2_col = _find_chi2_column(dec_meta)
            chi2_full = np.asarray(dec_meta[chi2_col], dtype=np.float64)
            chi2_used = chi2_full[good]
            if chi2_used.shape[0] != coef_mat.shape[0]:
                raise ValueError(
                    f'Aligned chi2 rows ({chi2_used.shape[0]}) do not match coef rows ({coef_mat.shape[0]})'
                )

        result = [coef_mat, ctx_mat, coef_names, ctx_names]
        if return_chi2:
            result.append(chi2_used)
        if return_err:
            result.append(coef_err_mat)
        return tuple(result)


def _load_decomp_with_row_index(
    decomp_fits_path,
    input_fits_path,
    context_columns,
    decomp_kind,
    return_chi2=False,
    return_err=False,
):
    """Load one decomp product and keep original source-row indices after finite filtering."""
    out = read_decomp_dataset(
        decomp_fits_path=decomp_fits_path,
        input_fits_path=input_fits_path,
        context_columns=context_columns,
        decomp_kind=decomp_kind,
        return_chi2=return_chi2,
        return_err=return_err,
    )

    # Unpack in the order used by read_decomp_dataset: base, then chi2, then err.
    _it = iter(out)
    coef_mat = next(_it); ctx_mat = next(_it); coef_names = next(_it); ctx_names = next(_it)
    chi2_used = next(_it) if return_chi2 else None
    coef_err_mat = next(_it) if return_err else None

    with fits.open(decomp_fits_path) as hdul_dec, fits.open(input_fits_path) as hdul_in:
        coef_tbl_full = _coerce_coef_hdu_to_table(hdul_dec['COEF'])
        coef_full, _ = _table_to_float32_matrix(coef_tbl_full, 'coefficient')
        meta_full = Table(hdul_in['META'].data)
        ctx_full, _ = _build_context_matrix(meta_full, context_columns, decomp_kind)
        meta_upper_full = {c.upper(): c for c in meta_full.colnames}
        obstime_mjd_full = _extract_obstime_mjd(meta_full, meta_upper_full)

    if coef_full.shape[0] != ctx_full.shape[0]:
        raise ValueError(
            f'Row count mismatch while building row_index: COEF has {coef_full.shape[0]} rows, META has {ctx_full.shape[0]} rows'
        )

    good = np.isfinite(coef_full).all(axis=1) & np.isfinite(ctx_full).all(axis=1)
    row_index = np.flatnonzero(good).astype(np.int64)
    obstime_mjd = np.asarray(obstime_mjd_full[good], dtype=np.float64)

    if row_index.size != coef_mat.shape[0]:
        raise RuntimeError(
            f'Internal row-index mismatch: row_index has {row_index.size}, data has {coef_mat.shape[0]}'
        )

    result = [coef_mat, ctx_mat, coef_names, ctx_names]
    if return_chi2:
        result.append(chi2_used)
    result.extend([row_index, obstime_mjd])
    if return_err:
        result.append(coef_err_mat)
    return tuple(result)


def build_triplet_coef_dataset(
    input_fits_path,
    sky_near_decomp_fits_path,
    sky_far_decomp_fits_path,
    sci_decomp_fits_path,
    context_columns,
    return_chi2=False,
    return_err=True,
):
    """Coefficients and context of the near, far and Science telescopes, aligned by exposure.

    ``return_err=True`` (default) also pulls the per-coefficient 1-sigma
    uncertainties from the ``COEF_ERR`` HDU (see decomposition.fit.SkyDecomp._coef_err_active_set)
    and stores them as ``coef_err_near``, ``coef_err_far`` and ``coef_err_sci``.
    Decomposition files without ``COEF_ERR`` yield all-NaN arrays.
    """

    def _load(kind, path):
        return _load_decomp_with_row_index(
            decomp_fits_path=path,
            input_fits_path=input_fits_path,
            context_columns=context_columns,
            decomp_kind=kind,
            return_chi2=return_chi2,
            return_err=return_err,
        )

    near = _load('sky1', sky_near_decomp_fits_path)
    far = _load('sky2', sky_far_decomp_fits_path)
    sci = _load('sci', sci_decomp_fits_path)

    def _unpack(out):
        it = iter(out)
        coef = next(it); ctx = next(it); cnames = next(it); xnames = next(it)
        chi2 = next(it) if return_chi2 else None
        row = next(it); mjd = next(it)
        err = next(it) if return_err else None
        return coef, ctx, cnames, xnames, chi2, row, mjd, err

    coef_near, ctx_near, coef_names_n, ctx_names_n, chi2_near, row_near, mjd_near, coef_err_near = _unpack(near)
    coef_far, ctx_far, coef_names_f, ctx_names_f, chi2_far, row_far, mjd_far, coef_err_far = _unpack(far)
    coef_sci, ctx_sci, coef_names_s, ctx_names_s, chi2_sci, row_sci, mjd_sci, coef_err_sci = _unpack(sci)

    if coef_names_n != coef_names_f or coef_names_n != coef_names_s:
        raise ValueError('Coefficient name mismatch across near/far/sci decomposition products.')
    if ctx_names_n != ctx_names_f or ctx_names_n != ctx_names_s:
        raise ValueError('Context name mismatch across near/far/sci products.')

    row_common = np.intersect1d(np.intersect1d(row_near, row_far), row_sci)
    if row_common.size == 0:
        raise ValueError('No shared source rows across near/far/sci after finite filtering.')

    idx_near = np.searchsorted(row_near, row_common)
    idx_far = np.searchsorted(row_far, row_common)
    idx_sci = np.searchsorted(row_sci, row_common)

    if (not np.array_equal(row_near[idx_near], row_common)
            or not np.array_equal(row_far[idx_far], row_common)
            or not np.array_equal(row_sci[idx_sci], row_common)):
        raise RuntimeError('Row-index alignment failure while building triplet dataset.')

    mjd_stack = np.column_stack([mjd_near[idx_near], mjd_far[idx_far], mjd_sci[idx_sci]])
    obstime_mjd = np.nanmedian(mjd_stack, axis=1).astype(np.float64)

    out = {
        'coef_near': coef_near[idx_near],
        'coef_far': coef_far[idx_far],
        'coef_sci': coef_sci[idx_sci],
        'ctx_near': ctx_near[idx_near],
        'ctx_far': ctx_far[idx_far],
        'ctx_sci': ctx_sci[idx_sci],
        'coef_names': coef_names_n,
        'ctx_names': ctx_names_n,
        'row_index': row_common.astype(np.int64),
        'obstime_mjd': obstime_mjd,
        'n_rows': int(row_common.size),
    }

    if return_chi2:
        out['chi2_near'] = chi2_near[idx_near]
        out['chi2_far'] = chi2_far[idx_far]
        out['chi2_sci'] = chi2_sci[idx_sci]

    if return_err:
        out['coef_err_near'] = coef_err_near[idx_near]
        out['coef_err_far'] = coef_err_far[idx_far]
        out['coef_err_sci'] = coef_err_sci[idx_sci]

    # Attach the science-pointing RA/Dec from META so downstream filters
    # can exclude tiles by sky region (LMC/SMC exclusion in
    # prediction.row_filters.apply_triplet_filters).  Try prefixed columns first, then unprefixed.
    try:
        with fits.open(input_fits_path) as _hdul_meta:
            _meta_tbl = Table(_hdul_meta['META'].data)
        _meta_upper = {c.upper(): c for c in _meta_tbl.colnames}
        _ra_col = next((_meta_upper[k] for k in ('SCI_RA', 'RA') if k in _meta_upper), None)
        _dec_col = next((_meta_upper[k] for k in ('SCI_DEC', 'DEC') if k in _meta_upper), None)
        if _ra_col is not None and _dec_col is not None:
            out['sci_ra'] = np.asarray(_meta_tbl[_ra_col], dtype=np.float64)[row_common]
            out['sci_dec'] = np.asarray(_meta_tbl[_dec_col], dtype=np.float64)[row_common]
            out['sci_radec_source'] = (_ra_col, _dec_col)
        else:
            print('  WARNING: sci RA/Dec columns not found in META '
                  '(looked for SCI_RA/SCI_DEC then RA/DEC); '
                  'field-level exclusion in apply_triplet_filters will be skipped.')
    except Exception as _exc:
        print(f'  WARNING: could not attach sci_ra/sci_dec '
              f'({type(_exc).__name__}: {_exc}).')

    print(
        f"Triplet dataset built: n_rows={out['n_rows']}, n_coef={out['coef_near'].shape[1]}, n_ctx={out['ctx_near'].shape[1]}"
        + (f" | sci pointing from META columns ({out['sci_radec_source'][0]}, {out['sci_radec_source'][1]})"
           if 'sci_radec_source' in out else "")
    )
    return out
