"""Weighted RMSE metrics in coefficient space.

``per_column_wrmse`` and ``metric_row`` share one weight-building routine,
``_wrmse_weights_from_sigma``.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np


def _wrmse_weights_from_sigma(
    sigma: np.ndarray,
    *,
    group_indices: Mapping[str, np.ndarray] | None,
    floor_by_group: Mapping[str, float] | None,
    default_floor_rel: float = 0.05,
) -> np.ndarray:
    """Return WRMSE weights ``1/sigma_eff**2`` mean-normalised column-wise.

    ``sigma`` is (n_row, n_col).  Per-column floor is
    ``floor_rel * median_col(sigma)`` where ``floor_rel`` is looked up from
    ``floor_by_group`` when the coefficient's group is known (via
    ``group_indices``), else ``default_floor_rel``.

    Column-mean normalisation (``w /= mean_row(w)``) keeps the resulting
    WRMSE on the same scale as unweighted RMSE.
    """

    sigma = np.asarray(sigma, dtype=np.float64)
    finite = np.where(np.isfinite(sigma) & (sigma > 0.0), sigma, np.nan)
    median_col = np.nanmedian(finite, axis=0)
    median_col = np.where(np.isfinite(median_col) & (median_col > 0.0), median_col, 1.0)

    floor_rel_col = np.full(sigma.shape[1], float(default_floor_rel), dtype=np.float64)
    if group_indices is not None and floor_by_group is not None:
        for g, idx in group_indices.items():
            idx = np.asarray(idx, dtype=int)
            if idx.size:
                floor_rel_col[idx] = float(floor_by_group.get(g, default_floor_rel))
    floor_col = floor_rel_col * median_col

    sigma_eff = np.where(np.isfinite(sigma) & (sigma > 0.0), sigma, floor_col[None, :])
    sigma_eff = np.maximum(sigma_eff, floor_col[None, :])
    w = 1.0 / (sigma_eff ** 2)
    wcm = np.mean(w, axis=0)
    wcm = np.where(wcm > 0.0, wcm, 1.0)
    return w / wcm[None, :]


def per_column_wrmse(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sigma: np.ndarray,
    group_indices: Mapping[str, np.ndarray],
    floor_by_group: Mapping[str, float],
) -> tuple[np.ndarray, float]:
    """Per-column WRMSE + total (row+column pooled) WRMSE.

    Weights mirror the trainer: sigma is floored per group at
    ``floor_by_group[g] * median_col(sigma)``, per-column normalised to
    ``E[w]=1`` so the mean/median WRMSE stay on the same scale as RMSE.
    """

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    resid = y_pred - y_true
    w = _wrmse_weights_from_sigma(
        sigma, group_indices=group_indices, floor_by_group=floor_by_group,
    )
    f = np.isfinite(w) & np.isfinite(resid)
    num_col = np.sum(w * resid ** 2 * f, axis=0)
    den_col = np.sum(w * f, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_col = np.sqrt(np.where(den_col > 0.0, num_col / den_col, np.nan))
    tot_num = float(np.sum(w[f] * resid[f] ** 2))
    tot_den = float(np.sum(w[f]))
    total = float(np.sqrt(tot_num / max(tot_den, 1e-30)))
    return per_col, total


def metric_row(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    *,
    sigma: np.ndarray | None = None,
    group_indices: Mapping[str, np.ndarray] | None = None,
    floor_by_group: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Distributional summary of per-coefficient error.

    Terminology:
      * eRMSE  — per-coefficient RMSE aggregated over the ensemble of rows
        (axis=0).  ``mean_eRMSE`` / ``median_eRMSE`` are the mean / median
        across the per-coefficient RMSE vector.
      * eWRMSE — weighted counterpart (mirror of the trainer's coef_err
        weighted loss) — reported only when ``sigma`` and per-group
        floor/index info are provided.
    """

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2, axis=0))
    mae = np.mean(np.abs(y_pred - y_true), axis=0)
    corr = np.empty(y_true.shape[1], dtype=np.float64)
    for j in range(y_true.shape[1]):
        x = y_true[:, j]
        y = y_pred[:, j]
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            corr[j] = np.nan
        else:
            corr[j] = float(np.corrcoef(x, y)[0, 1])
    out: dict[str, Any] = {
        "model": model_name,
        "mean_eRMSE": float(np.nanmean(rmse)),
        "median_eRMSE": float(np.nanmedian(rmse)),
        "mean_eMAE": float(np.nanmean(mae)),
        "mean_corr": float(np.nanmean(corr)),
        "median_corr": float(np.nanmedian(corr)),
    }
    if sigma is not None and group_indices is not None and floor_by_group is not None:
        wrmse_col, total_wrmse = per_column_wrmse(
            y_true, y_pred, sigma, group_indices, floor_by_group,
        )
        out["mean_eWRMSE"] = float(np.nanmean(wrmse_col))
        out["median_eWRMSE"] = float(np.nanmedian(wrmse_col))
        out["total_eWRMSE"] = float(total_wrmse)
    return out


__all__ = [
    "per_column_wrmse",
    "metric_row",
]
