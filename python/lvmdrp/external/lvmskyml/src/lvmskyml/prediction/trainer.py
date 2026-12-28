"""Ensemble trainer and inference for the dual-encoder group-head MLP.

``Trainer`` reads every key of ``default_dual_group_config``; it rejects a
configuration with a missing key and warns about any key it does not read.

Training
--------
* Targets are per-group compressed *scores*, not raw coefficients: each group
  is transformed (``sqrt`` or, for the mesospheric coefficients, ``asinh``),
  centred and scaled.  ``compress_coefs_to_scores`` and
  ``expand_scores_to_coefs`` are the two directions.
* The loss is a per-group mean, weighted by ``group_loss_weight`` = the config
  weight over ``sqrt(n_group)``, so that a group of hundreds of coefficients
  does not swamp a group of three.  Row weights are uniform.
* The groups in ``flux_mse_groups`` are scored in flux space rather than
  coefficient space: their predicted scores are inverted through the
  compressor and the basis matrices of the group to per-pixel flux, and the
  MSE is taken there.  It replaces the coefficient-space ``smooth_l1`` for
  these groups.
* Remaining groups use ``smooth_l1`` weighted per element by
  ``1/sigma^2`` from the decomposition's own ``COEF_ERR``, with a per-group
  relative floor (``coef_err_sigma_floor_rel``) so near-zero uncertainties
  cannot dominate.
* The blend alphas train with their own learning-rate multiplier
  (``alpha_lr_mult``); at the shared rate they barely move.

Ensembling and calibration
--------------------------
``run_ensemble`` trains one member per seed on a night-disjoint,
moon-phase-stratified split.  Each member then gets a multiplicative
mean-bias correction per group (a Jensen-style lift, since the inverse
compressor transforms are convex), fitted on the training and validation rows.

Constraint-derived amplitudes
-----------------------------
On many rows one of the two continuum amplitudes is set by a constraint of the
decomposition rather than by the data.  The target is then a known function of
geometry and is derived here rather than learned:

* ``apply_zodi_ceiling_rule`` -- bright moon, where the zodi total sits on the
  upper bound of its Leinert bracket.  Clamps every valid row to that ceiling
  and snaps gated rows onto it.
* ``apply_moon_down_amplitude_rule`` -- dark time, where the upper bound of
  the moon share is ``amp_prior_floor``.  Sets the amplitude from the near
  arm's moon/zodi ratio; ``moon_down_amp_free`` makes the flux loss
  amplitude-blind on those rows so that only the shape trains.

Both rules rescale a coefficient block only, so the predicted shape survives;
both do nothing for artifacts that lack them; both are idempotent and linear,
so an ensemble mean of rule-satisfying members satisfies them too.  The zodi
rule runs first because the moon rule reads the predicted zodi amplitude.
Each prints its own calibration and a train-set comparison at fit time.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from astropy.io import fits
from lvmskyml.context import observing
from lvmskyml.prediction.compressor import (
    compress_coef_err_to_score_sigma,
    compress_coefs_to_scores,
    expand_scores_to_coefs,
    inverse_group_compressor,
)
from lvmskyml.prediction.fit_basis import make_corpus_basis_decomposer
from lvmskyml.prediction.coef_groups import airglow_geometry_scale
from lvmskyml.prediction import noise
from lvmskyml.prediction.metrics import metric_row
from lvmskyml.prediction.ml_utils import (
    RobustScaler,
    moon_phase_deg_from_ctx,
    set_reproducibility,
    split_indices_by_moon_phase,
)
from lvmskyml.prediction.model import DualEncoderGroupHeadMLPCompressed, as_head_dim

DEFAULT_COEF_ERR_SIGMA_FLOOR_BY_GROUP = {
    # Per-group floors on the relative sigma (fraction of the per-column
    # median finite sigma).  The mesospheric and atomic sigmas have very long
    # tails in compressed-score space (p99 / p50 of 10^3 and more); the higher
    # floor keeps w_p99 / w_median below ~30 per column.
    'moon': 0.05,
    'zodi': 0.05,
    'continuum': 0.05,
    'mesospheric': 0.20,
    'ionospheric': 0.05,
    'atomic': 0.20,
}


# --- Moon-down moon amplitude: derived, not learned ------------------------
# The decomposition limits the moon share of the moon + zodi continuum to
# max(amp_prior_tol * f_pred, amp_prior_floor), with f_pred from the
# physics-only model (lvmskyml.decomposition.fit).  With the moon well below
# the horizon f_pred is ~3e-5, the limit is amp_prior_floor = eps, and most
# fits sit on it:
#     A_moon = R * A_zodi,   R = eps/(1-eps) in true basis-integral units.
# The amplitude then carries no information of its own.  The loss is made
# amplitude-blind on these rows (the prediction is rescaled to the true
# integral before the pixel term, and the log-amplitude term is dropped), and
# `apply_moon_down_amplitude_rule` sets the amplitude at predict time.
MOON_DOWN_ALT_DEG = 0.0
MOON_DOWN_AMP_FREE_GROUPS = ('moon',)
_MOON_FRAC_PO_FEATURE = 'moon_frac_po'

# The rule holds where amp_prior_tol * moon_frac_po <= amp_prior_floor, i.e.
# moon_frac_po <= 0.02 / 3.  This is the gate, not moon_alt <= 0: scattered
# moonlight just below the horizon depends on phase and separation as well as
# on depth, and moon_frac_po carries all three.
MOON_DOWN_FRAC_MAX = 0.02 / 3.0


def _moon_down_mask_from_ctx(ctx_sci_phys, ctx_names,
                             alt_deg=MOON_DOWN_ALT_DEG,
                             frac_max=MOON_DOWN_FRAC_MAX, verbose=False):
    """Rows where the upper bound of the moon share is ``amp_prior_floor``.

    Uses ``moon_frac_po <= frac_max``, which is that condition; falls back to
    ``moon_alt <= alt_deg`` only when the physics-only feature is absent.  Both
    are context columns, so training and prediction use the same gate without
    an extra input.  Returns ``None`` when neither column exists; the callers
    then do nothing.
    """
    names = [str(x) for x in ctx_names]
    ctx = np.asarray(ctx_sci_phys, dtype=np.float64)
    if _MOON_FRAC_PO_FEATURE in names and frac_max is not None:
        col = ctx[:, names.index(_MOON_FRAC_PO_FEATURE)]
        # `moon_frac_po == 0` flags a row without a physics-only prediction;
        # it is excluded, not taken as "no moon".
        return np.isfinite(col) & (col > 0.0) & (col <= float(frac_max))
    if 'moon_alt' not in names:
        return None
    if verbose:
        print(f'  [moon-down] {_MOON_FRAC_PO_FEATURE} absent; falling back to '
              f'moon_alt <= {float(alt_deg):g}, which is a weaker gate.')
    col = ctx[:, names.index('moon_alt')]
    return np.isfinite(col) & (col <= float(alt_deg))


def _fit_moon_down_amp_rule(coef_sci, group_indices, flux_basis_matrices,
                            moon_down, train_idx, ctx_names,
                            alt_deg=MOON_DOWN_ALT_DEG,
                            frac_max=MOON_DOWN_FRAC_MAX,
                            coef_near=None, ratio_transfer=True, verbose=True):
    """Calibrate ``A_moon = R * A_zodi`` on moon-down training rows.

    ``R`` is a ratio of basis integrals, so it depends on the normalisation of
    the supplied ``flux_basis_matrices``; it is therefore fitted here rather
    than set to eps/(1-eps).  Returns ``None`` when anything needed is missing.
    """
    if moon_down is None:
        return None
    A_m = flux_basis_matrices.get('moon') if flux_basis_matrices else None
    A_z = flux_basis_matrices.get('zodi') if flux_basis_matrices else None
    if A_m is None or A_z is None:
        if verbose:
            print('  [moon-down rule] no moon/zodi basis supplied; rule disabled.')
        return None
    m_idx = np.asarray(group_indices['moon'], dtype=int)
    z_idx = np.asarray(group_indices['zodi'], dtype=int)
    v_m = np.asarray(A_m, dtype=np.float64).sum(axis=1)
    v_z = np.asarray(A_z, dtype=np.float64).sum(axis=1)
    if v_m.size != m_idx.size or v_z.size != z_idx.size:
        if verbose:
            print(f'  [moon-down rule] basis rows {v_m.size}/{v_z.size} do not '
                  f'match coefficient counts {m_idx.size}/{z_idx.size}; disabled.')
        return None
    c = np.asarray(coef_sci, dtype=np.float64)
    a_m = c[:, m_idx] @ v_m
    a_z = c[:, z_idx] @ v_z
    fit_rows = np.zeros(c.shape[0], dtype=bool)
    fit_rows[np.asarray(train_idx, dtype=int)] = True
    fit_rows &= moon_down & (a_m > 0.0) & (a_z > 0.0)
    if int(fit_rows.sum()) < 50:
        if verbose:
            print(f'  [moon-down rule] only {int(fit_rows.sum())} usable '
                  f'moon-down training rows; rule disabled.')
        return None
    ratio = a_m[fit_rows] / a_z[fit_rows]
    R = float(np.median(ratio))
    resid = np.log10(R * a_z[fit_rows] / a_m[fit_rows])
    # Median moon-down shape, used only when the network predicts an
    # identically zero moon block and there is nothing to rescale.
    _cm = c[fit_rows][:, m_idx]
    _shape = np.median(_cm / _cm.sum(axis=1, keepdims=True), axis=0)
    if verbose:
        print(f'  [moon-down rule] R = {R:.6g} from {int(fit_rows.sum())} '
              f'moon-down train rows; '
              f'residual log10(R*A_zodi/A_moon) MAD '
              f'{float(np.median(np.abs(resid - np.median(resid)))):.5f} dex, '
              f'|d|>0.01 on {100.0 * float(np.mean(np.abs(resid) > 0.01)):.1f}% '
              f'of them.')
    # The moon share on these rows is bimodal: most fits sit on the ceiling, a
    # few percent have no moon at all, and a constant R over-predicts the
    # latter.  The near arm is nearly always in the same mode, so its ratio is
    # transferred, limited by the ceiling:
    #     A_moon(sci) = clip(A_moon/A_zodi |near, 0, R) * A_zodi(sci)
    # The ratio transfers, not the amplitude of the near arm, and the near arm
    # alone is better than the mean of both arms, because the far arm can be in
    # the other mode.
    _ratio_stats = None
    if ratio_transfer and coef_near is not None:
        cn = np.asarray(coef_near, dtype=np.float64)
        a_m_n = cn[:, m_idx] @ v_m
        a_z_n = cn[:, z_idx] @ v_z
        _use = fit_rows & np.isfinite(a_m_n) & np.isfinite(a_z_n) & (a_z_n > 0.0)
        if _use.sum() >= 50:
            _r = np.clip(a_m_n[_use] / a_z_n[_use], 0.0, R)
            _e_flat = np.abs(R * a_z[_use] - a_m[_use])
            _e_tran = np.abs(_r * a_z[_use] - a_m[_use])
            _scale = np.maximum(a_m[_use] + a_z[_use], 1e-30)
            _ratio_stats = {
                'n': int(_use.sum()),
                'frac_gt_flat': float(np.mean(_e_tran > _e_flat)),
                'bad_flat': float(np.mean(_e_flat / _scale > 0.005)),
                'bad_tran': float(np.mean(_e_tran / _scale > 0.005)),
            }
            if verbose:
                print(f'  [moon-down rule] near-arm ratio transfer ON: on '
                      f'{_ratio_stats["n"]} train rows it is worse than flat R '
                      f'on {100.0 * _ratio_stats["frac_gt_flat"]:.2f}% of them, '
                      f'and the fraction wrong by >0.5% of moon+zodi falls '
                      f'{100.0 * _ratio_stats["bad_flat"]:.2f}% -> '
                      f'{100.0 * _ratio_stats["bad_tran"]:.2f}%')
        elif verbose:
            print('  [moon-down rule] too few usable near-arm rows for the '
                  'ratio transfer; falling back to flat R.')
    return {
        'R': R,
        'ratio_transfer': bool(ratio_transfer),
        'ratio_stats': _ratio_stats,
        'alt_deg': float(alt_deg),
        'frac_max': (None if frac_max is None else float(frac_max)),
        'moon_cols': m_idx.astype(int),
        'zodi_cols': z_idx.astype(int),
        'v_moon': v_m.astype(np.float64),
        'v_zodi': v_z.astype(np.float64),
        'shape_fallback': np.asarray(_shape, dtype=np.float64),
        'n_fit_rows': int(fit_rows.sum()),
        'resid_mad_dex': float(np.median(np.abs(resid - np.median(resid)))),
    }


def apply_moon_down_amplitude_rule(coef, ctx_sci_phys, artifacts,
                                   coef_near_phys=None):
    """Set the moon amplitude from the near arm's moon/zodi ratio.

    Rescales the moon coefficients, so the network's shape is kept and only
    the amplitude is replaced.  Does nothing when the artifacts carry no rule.

    Safe to apply more than once: after one application the constraint holds
    exactly, and because ``A`` is linear in the coefficients the ensemble mean
    of rule-satisfying members satisfies the rule too.
    """
    rule = artifacts.get('moon_down_amp_rule')
    if not rule:
        return coef
    mask = _moon_down_mask_from_ctx(ctx_sci_phys, artifacts['ctx_names'],
                                    rule['alt_deg'],
                                    rule.get('frac_max', MOON_DOWN_FRAC_MAX))
    if mask is None or not mask.any():
        return coef
    out = np.asarray(coef, dtype=np.float64).copy()
    m_idx = np.asarray(rule['moon_cols'], dtype=int)
    z_idx = np.asarray(rule['zodi_cols'], dtype=int)
    v_m = np.asarray(rule['v_moon'], dtype=np.float64)
    v_z = np.asarray(rule['v_zodi'], dtype=np.float64)
    a_moon = out[:, m_idx] @ v_m
    a_zodi = out[:, z_idx] @ v_z
    R = float(rule['R'])
    # Per-row ratio from the near arm where available, else the constant R; see
    # _fit_moon_down_amp_rule.
    ratio = np.full(out.shape[0], R, dtype=np.float64)
    if rule.get('ratio_transfer') and coef_near_phys is not None:
        cn = np.asarray(coef_near_phys, dtype=np.float64)
        if cn.shape[0] == out.shape[0]:
            a_m_n = cn[:, m_idx] @ v_m
            a_z_n = cn[:, z_idx] @ v_z
            _good = (np.isfinite(a_m_n) & np.isfinite(a_z_n) & (a_z_n > 0.0)
                     & (a_m_n >= 0.0))
            ratio = np.where(
                _good,
                np.clip(a_m_n / np.where(a_z_n > 0.0, a_z_n, 1.0), 0.0, R), R)
    want = ratio * np.clip(a_zodi, 0.0, None)
    # Rescale where there is a shape to rescale; substitute the median
    # moon-down shape where the predicted moon block is identically zero.
    live = mask & (a_moon > 0.0)
    dead = mask & ~(a_moon > 0.0)
    if live.any():
        scale = np.ones(out.shape[0], dtype=np.float64)
        scale[live] = want[live] / a_moon[live]
        out[np.ix_(np.flatnonzero(live), m_idx)] *= scale[live][:, None]
    if dead.any():
        shp = np.asarray(rule['shape_fallback'], dtype=np.float64)
        denom = float(shp @ np.asarray(rule['v_moon'], dtype=np.float64))
        if denom > 0.0:
            out[np.ix_(np.flatnonzero(dead), m_idx)] = (
                shp[None, :] * (want[dead] / denom)[:, None])
    return out.astype(np.asarray(coef).dtype)


# --- Bright-moon zodi amplitude: derived, not learned ----------------------
# The decomposition brackets the fitted zodi total around the Leinert
# prediction Z_pred, and with a bright moon most fits sit on the upper bound,
# which is a fixed multiple S of Z_pred.  The bound stops moonlight from
# leaking into the zodi component.  The rule uses it in two ways:
#
#  * Clamp, on every valid row: S * Z_pred is an upper bound of the fitted
#    zodi, so clipping a prediction to it can only move it toward the target.
#  * Snap, on gated rows: removes the residual error of the network where the
#    fit sits on the bound.
#
# Gate: about 97% of the rows with moon_frac_po > 0.6 lie within 0.01 dex of
# the ceiling.  A lower gate admits more rows away from it.
#
# The snap acts only where the network predicts at least `snap_frac` of the
# ceiling, so rows whose fit lies well inside the bracket keep the network's
# own value.  A missed row on the bound still has the clamp, so `snap_frac` is
# set high.  This test needs the amplitude learned by the network, which is why
# `zodi_ceiling_amp_free` is False by default.
#
# Needs the columns `ctx_features.ZODI_CEILING_FEATURE_NAMES` in the context.
ZODI_CEILING_GATE_FRAC = 0.6
ZODI_CEILING_SNAP_FRAC = 0.9
ZODI_CEILING_AMP_FREE_GROUPS = ('zodi',)
_ZODI_PO_FEATURE = 'zodi_po_log10'


def _zodi_ceiling_inputs_from_ctx(ctx_sci_phys, ctx_names):
    """``(log10 Z_pred, moon_frac_po, valid)`` from the ctx block, or None.

    ``moon_frac_po == 0`` is the invalid flag written by the augment: a real
    physics-only moon fraction never reaches zero, while the log has no
    impossible value to spare.
    """
    names = [str(x) for x in ctx_names]
    if _ZODI_PO_FEATURE not in names or _MOON_FRAC_PO_FEATURE not in names:
        return None
    ctx = np.asarray(ctx_sci_phys, dtype=np.float64)
    log_z = ctx[:, names.index(_ZODI_PO_FEATURE)]
    frac = ctx[:, names.index(_MOON_FRAC_PO_FEATURE)]
    valid = np.isfinite(log_z) & np.isfinite(frac) & (frac > 0.0)
    return log_z, frac, valid


def _fit_zodi_ceiling_rule(coef_sci, group_indices, flux_basis_matrices,
                           ctx_sci_phys, ctx_names, train_idx,
                           gate_frac=ZODI_CEILING_GATE_FRAC,
                           snap_frac=ZODI_CEILING_SNAP_FRAC, verbose=True):
    """Calibrate ``A_zodi = S * Z_pred`` on gated moon-up training rows.

    ``S`` is the upper bound of the zodi bracket relative to ``Z_pred`` times
    the normalisation of the supplied basis, so its value depends on the basis.
    The clamp is valid only while the printed upper-bound check stays near 0%.
    """
    got = _zodi_ceiling_inputs_from_ctx(ctx_sci_phys, ctx_names)
    if got is None:
        if verbose:
            print(f'  [zodi-ceiling] ctx has no {_ZODI_PO_FEATURE}/'
                  f'{_MOON_FRAC_PO_FEATURE}; rule disabled.  The moon-model '
                  f'augment adds them with add_zodi_ceiling=True.')
        return None
    log_z, frac, valid = got
    A_z = flux_basis_matrices.get('zodi') if flux_basis_matrices else None
    if A_z is None:
        if verbose:
            print('  [zodi-ceiling] no zodi basis supplied; rule disabled.')
        return None
    z_idx = np.asarray(group_indices['zodi'], dtype=int)
    v_z = np.asarray(A_z, dtype=np.float64).sum(axis=1)
    if v_z.size != z_idx.size:
        if verbose:
            print(f'  [zodi-ceiling] basis rows {v_z.size} != n_coef '
                  f'{z_idx.size}; rule disabled.')
        return None
    a_z = np.asarray(coef_sci, dtype=np.float64)[:, z_idx] @ v_z
    fit_rows = np.zeros(a_z.size, dtype=bool)
    fit_rows[np.asarray(train_idx, dtype=int)] = True
    fit_rows &= valid & (frac > float(gate_frac)) & (a_z > 0.0)
    if int(fit_rows.sum()) < 50:
        if verbose:
            print(f'  [zodi-ceiling] only {int(fit_rows.sum())} usable gated '
                  f'training rows; rule disabled.')
        return None
    z_pred = 10.0 ** log_z
    S = float(np.median(a_z[fit_rows] / z_pred[fit_rows]))
    resid = np.log10(S * z_pred[fit_rows] / a_z[fit_rows])
    # Check of the upper bound over every valid row, not only the gated ones.
    _all = valid & (a_z > 0.0)
    _excess = np.log10(a_z[_all] / (S * z_pred[_all]))
    if verbose:
        print(f'  [zodi-ceiling] S = {S:.6g} from {int(fit_rows.sum())} gated '
              f'train rows (moon_frac_po > {float(gate_frac):g}); on them '
              f'|log10(S*Z/A_zodi)| < 0.01 for '
              f'{100.0 * float(np.mean(np.abs(resid) < 0.01)):.1f}%, p95 '
              f'{float(np.percentile(np.abs(resid), 95)):.4f} dex')
        print(f'  [zodi-ceiling] upper-bound check over all {int(_all.sum())} '
              f'valid rows: max excess {float(_excess.max()):+.4f} dex, '
              f'{100.0 * float(np.mean(_excess > 0.002)):.2f}% above it by '
              f'>0.002 dex (should be ~0; the clamp relies on this)')
    return {
        'S': S,
        'gate_frac': float(gate_frac),
        'snap_frac': float(snap_frac),
        'zodi_cols': z_idx.astype(int),
        'v_zodi': v_z.astype(np.float64),
        'n_fit_rows': int(fit_rows.sum()),
        'resid_p95_dex': float(np.percentile(np.abs(resid), 95)),
        'max_excess_dex': float(_excess.max()),
    }


def apply_zodi_ceiling_rule(coef, ctx_sci_phys, artifacts):
    """Clamp the zodi amplitude to the anchor ceiling, and snap it where pinned.

    Two effects, both scaling the zodi coefficients so the spline shape is
    unchanged:

    * every valid row is clipped to ``S * Z_pred``, the upper bound of the
      fitted zodi;
    * gated rows whose prediction is at least ``snap_frac`` of that ceiling are
      set to it exactly.  A gated row that the network puts well below the
      ceiling keeps its own value.

    Does nothing when the artifacts carry no rule.  Idempotent, and linear in
    the coefficients, so an ensemble mean of rule-satisfying members satisfies
    it too.
    """
    rule = artifacts.get('zodi_ceiling_rule')
    if not rule:
        return coef
    got = _zodi_ceiling_inputs_from_ctx(ctx_sci_phys, artifacts['ctx_names'])
    if got is None:
        return coef
    log_z, frac, valid = got
    z_idx = np.asarray(rule['zodi_cols'], dtype=int)
    out = np.asarray(coef, dtype=np.float64).copy()
    a_z = out[:, z_idx] @ np.asarray(rule['v_zodi'], dtype=np.float64)
    ceiling = float(rule['S']) * 10.0 ** log_z
    live = valid & (a_z > 0.0) & np.isfinite(ceiling) & (ceiling > 0.0)
    over = live & (a_z > ceiling)
    snap = live & (frac > float(rule['gate_frac'])) & (
        a_z >= float(rule['snap_frac']) * ceiling)
    hit = over | snap
    if hit.any():
        scale = np.ones(out.shape[0], dtype=np.float64)
        scale[hit] = ceiling[hit] / a_z[hit]
        out[np.ix_(np.flatnonzero(hit), z_idx)] *= scale[hit][:, None]
    return out.astype(np.asarray(coef).dtype)


def train_compressed_group_mlp(
    filtered, compressors, group_indices, geom_kwargs,
    split_indices=None,
    n_epochs=50, batch_size=256, lr=7e-4,
    encoder_dims=(768, 384), ctx_dims=(96,),
    trunk_dims=(320, 160), head_dim=192,
    zodi_head_extra_dims=(32,),
    continuum_head_extra_dims=(64,),
    continuum_branch_dims=(128, 64),
    moon_zodi_coupling_dims=(64, 32),
    # Optional isolated airglow branches {group: hidden dims} and the groups whose
    # near/far scores they read (model.py); None = trunk heads only.
    isolated_branches=None,
    isolated_branch_inputs=(),
    # Optional {group: alpha} held fixed instead of learned (model.py).
    fixed_blend_alpha=None,
    # Optional isolated-branch groups that alone see the iono_* ctx columns (model.py); None = every path.
    iono_ctx_groups=None,
    # Optional trunk-head groups that also read the iono_* ctx columns directly, and the groups whose
    # SkyNear / SkyFar scores those heads read as well (model.py).
    iono_head_groups=(),
    iono_head_scores=(),
    weight_decay=1e-4, grad_clip=1.0, patience=4,
    seed=42,
    moon_group_weight=1.0,
    zodi_group_weight=1.0,
    continuum_group_weight=1.0,
    mesospheric_group_weight=1.0,
    ionospheric_group_weight=1.0,
    # Multipliers for groups without a named *_group_weight argument (e.g. the
    # IONOSPHERIC_SPLIT subgroups); a missing group keeps m_g = 1.
    group_weight_overrides=None,
    blend_init_alpha=0.7,
    # Learning-rate multiplier for the blend-alpha parameters
    # (``blend_alpha_direct`` + the ctx-alpha predictors).  At 1.0 alpha barely
    # moves from its init: the loss is nearly flat in alpha because the additive
    # head absorbs a mis-set blend, and the sigmoid damps the ctx path further.
    alpha_lr_mult=1.0,
    alpha_ctx_features=("moon_up_smooth", "ecl_beta_deg", "airmass"),
    zodi_ctx_restriction=(),
    continuum_ctx_restriction=(),
    moon_zodi_ctx_restriction=(),
    # Groups with a per-pixel flux MSE, and its log-amplitude term.
    flux_mse_groups=(),
    flux_amp_lambda=0.0,
    flux_amp_floor_frac=0.05,
    flux_pixel_weight=None,
    flux_basis_matrices=None,
    flux_geom_sc_sci=None,
    # Native-grid template integral of each coefficient; the mean-bias
    # calibration uses them to correct the flux-weighted amplitude.
    calib_amplitude_weights=None,
    # Relative floors of the coefficient sigma behind the per-element weights.
    coef_err_sigma_floor_rel=None,
    # Moon-down rule; see MOON_DOWN_ALT_DEG and MOON_DOWN_FRAC_MAX above.
    moon_down_amp_free=True,
    moon_down_amp_rule=True,
    moon_down_alt_deg=MOON_DOWN_ALT_DEG,
    moon_down_frac_max=MOON_DOWN_FRAC_MAX,
    moon_down_ratio_transfer=True,
    # Bright-moon zodi ceiling; see ZODI_CEILING_GATE_FRAC above.
    zodi_ceiling_rule=True,
    zodi_ceiling_amp_free=False,
    zodi_ceiling_gate_frac=ZODI_CEILING_GATE_FRAC,
    zodi_ceiling_snap_frac=ZODI_CEILING_SNAP_FRAC,
    # Boolean over all rows; False removes a row from the training and validation
    # sets and leaves the test set unchanged.  The compressors are not refitted.
    train_row_mask=None,
):
    """Train one seed of the compressed dual-encoder group-head MLP."""
    set_reproducibility(seed)

    ctx_near = np.asarray(filtered['ctx_near'], dtype=np.float32)
    ctx_far = np.asarray(filtered['ctx_far'], dtype=np.float32)
    ctx_sci = np.asarray(filtered['ctx_sci'], dtype=np.float32)

    if split_indices is not None:
        train_idx, val_idx, test_idx = split_indices
    else:
        _moon_phase_col = moon_phase_deg_from_ctx(filtered)
        train_idx, val_idx, test_idx = split_indices_by_moon_phase(
            filtered['obstime_mjd'], _moon_phase_col, seed=seed)
    train_idx = np.asarray(train_idx, dtype=int)
    val_idx = np.asarray(val_idx, dtype=int)
    test_idx = np.asarray(test_idx, dtype=int)
    if train_row_mask is not None:
        _m = np.asarray(train_row_mask, dtype=bool)
        _n_tr0, _n_va0 = train_idx.size, val_idx.size
        train_idx = train_idx[_m[train_idx]]
        val_idx = val_idx[_m[val_idx]]
        if train_idx.size < 100:
            raise ValueError(
                f"train_row_mask leaves only {train_idx.size} training rows")
        print(f'  [train-row-mask] train {_n_tr0} -> {train_idx.size} '
              f'(-{_n_tr0 - train_idx.size}), val {_n_va0} -> {val_idx.size}; '
              f'test untouched at {test_idx.size}')

    coef_near = np.asarray(filtered['coef_near'], dtype=np.float64)
    coef_far = np.asarray(filtered['coef_far'], dtype=np.float64)
    coef_sci = np.asarray(filtered['coef_sci'], dtype=np.float64)

    scores_near, slices_near = compress_coefs_to_scores(
        coef_near, ctx_near, compressors, geom_kwargs, group_indices)
    scores_far, slices_far = compress_coefs_to_scores(
        coef_far, ctx_far, compressors, geom_kwargs, group_indices)
    scores_sci, slices_sci = compress_coefs_to_scores(
        coef_sci, ctx_sci, compressors, geom_kwargs, group_indices)
    assert slices_near == slices_far == slices_sci, 'score slices disagree'
    score_slices = slices_near
    n_input_score = scores_near.shape[1]
    group_score_dims = {g: (hi - lo) for g, (lo, hi) in score_slices.items()}

    print(f'Compressed input dimension: {n_input_score} '
          f'(uncompressed was {coef_near.shape[1]}); per-group scores: '
          + ', '.join(f'{g}={n}' for g, n in group_score_dims.items()))

    # Per-group multiplier m_g on top of 1/sqrt(n_g_score).
    _group_multipliers = {'moon': float(moon_group_weight),
                          'zodi': float(zodi_group_weight),
                          'continuum': float(continuum_group_weight),
                          'mesospheric': float(mesospheric_group_weight),
                          'ionospheric': float(ionospheric_group_weight)}
    _group_multipliers.update({str(g): float(v) for g, v in (group_weight_overrides or {}).items()})
    group_loss_weight = {
        g: (1.0 / max(float(np.sqrt(max(int(n), 1))), 1.0))
           * _group_multipliers.get(g, 1.0)
        for g, n in group_score_dims.items()
    }
    print(f'Loss weights (moon_group_weight={float(moon_group_weight):.2f}, '
          f'zodi_group_weight={float(zodi_group_weight):.2f}, '
          f'continuum_group_weight={float(continuum_group_weight):.2f}, '
          f'mesospheric_group_weight={float(mesospheric_group_weight):.2f}, '
          f'ionospheric_group_weight={float(ionospheric_group_weight):.2f}):')
    print(f"  {'group':<14s} {'n_score':>7s} {'m_g':>6s} {'w_g':>8s} {'w_g/n':>10s}")
    for _g, _n in group_score_dims.items():
        _m = _group_multipliers.get(_g, 1.0)
        _w = group_loss_weight[_g]
        print(f'  {_g:<14s} {int(_n):>7d} {_m:>6.2f} {_w:>8.4f} {(_w / max(int(_n), 1)):>10.5f}')

    score_scaler = RobustScaler().fit(np.vstack([
        scores_near[train_idx], scores_far[train_idx], scores_sci[train_idx],
    ]).astype(np.float32))
    ctx_scaler = RobustScaler().fit(np.vstack([
        ctx_near[train_idx], ctx_far[train_idx], ctx_sci[train_idx],
    ]))

    near_s = np.clip(score_scaler.transform(scores_near.astype(np.float32)),
                     -25.0, 25.0).astype(np.float32)
    far_s = np.clip(score_scaler.transform(scores_far.astype(np.float32)),
                    -25.0, 25.0).astype(np.float32)
    sci_s = np.clip(score_scaler.transform(scores_sci.astype(np.float32)),
                    -25.0, 25.0).astype(np.float32)

    # -----------------------------------------------------------------
    # Per-element inverse-variance weights from decomposition COEF_ERR.
    # Propagate through the compressor with a first-order Jacobian, then
    # divide out the score_scaler scale so weights live in the same
    # scaled-score space as sci_s; clip to per-column floor and normalise
    # so E_train[w_pe] = 1 per column.  Missing/boundary sigmas fall
    # through to the floor.
    coef_err_sci_local = np.asarray(
        filtered.get('coef_err_sci', np.full_like(coef_sci, np.nan)),
        dtype=np.float64,
    )
    _n_finite_err = int(np.sum(np.isfinite(coef_err_sci_local)))
    _n_total_err = int(coef_err_sci_local.size)
    if _n_finite_err == 0:
        raise RuntimeError(
            'coef_err_sci is entirely non-finite; the deployed pipeline requires '
            'the pipeline COEF_ERR HDU to be present.')
    _sigma_scores_sci, _sigma_slices_sci = compress_coef_err_to_score_sigma(
        coef_sci, coef_err_sci_local, ctx_sci,
        compressors, geom_kwargs, group_indices,
    )
    assert _sigma_slices_sci == score_slices, 'sigma slices disagree with score slices'
    _scale_ = np.asarray(getattr(score_scaler, 'scale_',
                                 np.ones(n_input_score)),
                         dtype=np.float64)
    _scale_ = np.where(_scale_ > 0.0, _scale_, 1.0)
    _sigma_scaled = _sigma_scores_sci / _scale_[None, :]
    _finite = np.where(np.isfinite(_sigma_scaled) & (_sigma_scaled > 0.0),
                       _sigma_scaled, np.nan)
    _floor_col = np.nanmedian(_finite, axis=0)
    _floor_col = np.where(np.isfinite(_floor_col) & (_floor_col > 0.0),
                          _floor_col, 1.0)
    _floor_arg = coef_err_sigma_floor_rel or DEFAULT_COEF_ERR_SIGMA_FLOOR_BY_GROUP
    _floor_by_group = {str(k): float(v) for k, v in _floor_arg.items()}
    _floor_rel_col = np.ones(_floor_col.shape[0], dtype=np.float64)
    _missing_groups = []
    for _g, (_lo, _hi) in score_slices.items():
        _fr = _floor_by_group.get(_g)
        if _fr is None:
            _missing_groups.append(_g)
            _fr = 0.05
        _floor_rel_col[_lo:_hi] = _fr
    if _missing_groups:
        print(f'  warning: coef_err_sigma_floor_rel missing groups '
              f'{_missing_groups}; using fallback 0.05 for each.')
    _floor_col = _floor_rel_col * _floor_col
    _sigma_scaled = np.where(_sigma_scaled > 0.0, _sigma_scaled,
                             _floor_col[None, :])
    _sigma_scaled = np.maximum(_sigma_scaled, _floor_col[None, :])
    w_pe_np = 1.0 / (_sigma_scaled ** 2)
    _wcm = np.mean(w_pe_np[train_idx], axis=0)
    _wcm = np.where(_wcm > 0.0, _wcm, 1.0)
    w_pe_np = (w_pe_np / _wcm[None, :]).astype(np.float32)
    _floor_report = ', '.join(f'{g}={_floor_by_group.get(g, 0.05):.3g}'
                              for g in score_slices)
    print(
        f'Per-element loss weights from coef_err_sci: '
        f'finite fraction={_n_finite_err / max(_n_total_err, 1):.3f} in native space, '
        f'compressed w median={float(np.median(w_pe_np[train_idx])):.3f}, '
        f'1-99% = [{float(np.percentile(w_pe_np[train_idx], 1)):.2f}, '
        f'{float(np.percentile(w_pe_np[train_idx], 99)):.2f}]'
    )
    print(f'  per-group floor_rel: {_floor_report}')
    _resolved_floor_by_group = {g: float(_floor_by_group.get(g, 0.05))
                                for g in score_slices}

    ctx_near_n = np.clip(ctx_scaler.transform(ctx_near), -25.0, 25.0).astype(np.float32)
    ctx_far_n = np.clip(ctx_scaler.transform(ctx_far), -25.0, 25.0).astype(np.float32)
    ctx_sci_n = np.clip(ctx_scaler.transform(ctx_sci), -25.0, 25.0).astype(np.float32)

    # Row weights are uniform.
    _row_weights_np = np.ones(ctx_sci.shape[0], dtype=np.float32)

    # ------------------------------------------------------------------
    # Per-pixel flux MSE precomputation for the groups in flux_mse_groups.
    # For each group g the compressor is inverted and the geometry factor
    # applied; A_g @ c gives flux.  Loss = mean_lambda((f_pred - f_true)^2)
    # per row, scale-matched to the diagonal Huber magnitude on train rows.
    # ------------------------------------------------------------------
    _flux_mse_state_by_group = {}
    if flux_mse_groups and flux_basis_matrices is not None and flux_geom_sc_sci is not None:
        _center_ = np.asarray(getattr(score_scaler, 'center_',
                                      getattr(score_scaler, 'mean_',
                                              np.zeros(n_input_score))),
                              dtype=np.float64)
        for _g_fm in flux_mse_groups:
            if _g_fm not in score_slices:
                print(f'  [flux-mse] {_g_fm}: not in score_slices; skipping.')
                continue
            _A_np = flux_basis_matrices.get(_g_fm)
            if _A_np is None:
                print(f'  [flux-mse] {_g_fm}: no basis matrix supplied; skipping.')
                continue
            _comp_fm = compressors[_g_fm]
            _gidx_fm = np.asarray(group_indices[_g_fm], dtype=int)
            _lo_fm, _hi_fm = score_slices[_g_fm]
            _n_kept_fm = int(_hi_fm - _lo_fm)
            _n_full_fm = int(_comp_fm['basis'].shape[0])
            if _n_kept_fm != _n_full_fm:
                print(f'  [flux-mse] {_g_fm}: kept={_n_kept_fm} != full={_n_full_fm}; '
                      f'PCA-subset flux MSE not implemented, skipping.')
                continue
            if str(_comp_fm.get('kind')) != 'sqrt':
                print(f'  [flux-mse] {_g_fm}: only sqrt compressor is supported '
                      f'(got {_comp_fm.get("kind")}); skipping.')
                continue
            _A_g = np.asarray(_A_np, dtype=np.float32)
            if _A_g.shape[0] != _gidx_fm.size:
                print(f'  [flux-mse] {_g_fm}: basis rows {_A_g.shape[0]} != '
                      f'n_coef {_gidx_fm.size}; skipping.')
                continue
            _sc_fm = _scale_[_lo_fm:_hi_fm]
            _mu_fm = _center_[_lo_fm:_hi_fm]
            _sc_sci_g_np = np.asarray(flux_geom_sc_sci[:, _gidx_fm], dtype=np.float32)
            _c_true_train = coef_sci[train_idx][:, _gidx_fm].astype(np.float64)
            # The geometry factor goes inside the basis product, as in
            # `compressed_loss`: `(_em_true * _g_row) @ A`.  It matters for
            # `continuum`, which carries a van Rhijn factor; it is 1 for moon
            # and zodi.
            _flux_true_train = ((_c_true_train
                                 * _sc_sci_g_np[train_idx].astype(np.float64))
                                @ _A_g.astype(np.float64))
            # Weighted like the loss, so that the scale match is consistent
            # when the photon weights are on.
            if flux_pixel_weight is None:
                _row_flux_norm_train = np.mean(_flux_true_train ** 2, axis=1)
            else:
                # Index before widening: the other order makes a float64 copy
                # of every row.
                _row_flux_norm_train = np.mean(
                    np.asarray(flux_pixel_weight)[train_idx].astype(np.float64)
                    * _flux_true_train ** 2, axis=1)
            _fin_row = np.isfinite(_row_flux_norm_train) & (_row_flux_norm_train > 0.0)
            _median_flux_norm = (float(np.median(_row_flux_norm_train[_fin_row]))
                                 if _fin_row.any() else 1.0)
            _tr_diag_fm = np.nanmean(
                w_pe_np[train_idx, _lo_fm:_hi_fm]
                * (sci_s[train_idx, _lo_fm:_hi_fm].astype(np.float64) ** 2),
                axis=1)
            _med_diag_fm = (float(np.nanmedian(_tr_diag_fm))
                            if _tr_diag_fm.size else 1.0)
            _scale_match_fm = (_med_diag_fm / max(_median_flux_norm, 1e-30)
                               if _med_diag_fm > 0 else 1.0)
            # Floor for the log-amplitude term,
            # log((A_pred + eps)/(A_true + eps))**2 on the wavelength-integrated
            # flux: rows whose true amplitude is well below eps contribute ~0.
            # Set from the median train amplitude of the group, so it is scale
            # free.  The amplitude is the integral of the same geometry-scaled
            # flux as in the pixel term.
            _amp_true_train = _flux_true_train.sum(axis=1)
            _amp_pos = _amp_true_train[np.isfinite(_amp_true_train)
                                       & (_amp_true_train > 0.0)]
            _amp_med = float(np.median(_amp_pos)) if _amp_pos.size else 1.0
            _amp_eps_fm = float(flux_amp_floor_frac) * _amp_med
            _flux_mse_state_by_group[_g_fm] = {
                'A': _A_g,
                'basis_T': _comp_fm['basis'].T.astype(np.float32),
                'sd_vec': _comp_fm['sd_vec'].astype(np.float32),
                'mean_vec': _comp_fm['mean_vec'].astype(np.float32),
                'score_scale': _sc_fm.astype(np.float32),
                'score_center': _mu_fm.astype(np.float32),
                'g_scale_sci': _sc_sci_g_np,
                'scale_match': float(_scale_match_fm),
                'median_flux_norm': float(_median_flux_norm),
                'amp_eps': _amp_eps_fm,
                'amp_median': _amp_med,
            }
            print(f'  [flux-mse] {_g_fm}: n_coef={_gidx_fm.size}, '
                  f'n_wave_ds={_A_g.shape[1]}, '
                  f'median mean(flux^2)={_median_flux_norm:.3g}, '
                  f'scale-match={_scale_match_fm:.4g} '
                  f'(median diag={_med_diag_fm:.4g}); '
                  f'amp median={_amp_med:.4g}, amp eps={_amp_eps_fm:.4g} '
                  f'({100*float(flux_amp_floor_frac):g}% of median), '
                  f'amp lambda={flux_amp_lambda!r}.')

    # --- Consistency of the two inverse compressors --------------------------
    # The loss has its own torch implementation of the inverse compressor;
    # everything outside the loss uses `compressor.inverse_group_compressor`.
    # Compare the two on the same scores of a few training rows.  This does not
    # compare either of them with the corpus coefficients.
    if _flux_mse_state_by_group:
        _chk_rows = np.asarray(train_idx, dtype=int)[:64]
        for _g_ck, _st_ck in _flux_mse_state_by_group.items():
            _lo_ck, _hi_ck = score_slices[_g_ck]
            _comp_ck = compressors[_g_ck]
            # The same rescaling of the scores as in the loss.
            _raw_ck = (sci_s[_chk_rows][:, _lo_ck:_hi_ck].astype(np.float64)
                       * np.asarray(_st_ck['score_scale'], dtype=np.float64)
                       + np.asarray(_st_ck['score_center'], dtype=np.float64))
            # (a) the inverse used outside the loss
            _em_ref = inverse_group_compressor(_comp_ck, _raw_ck)
            # (b) the loss's own chain, in torch, on the same input
            _t = torch.from_numpy(_raw_ck.astype(np.float32))
            _z_t = (_t @ torch.from_numpy(_st_ck['basis_T'])) \
                * torch.from_numpy(_st_ck['sd_vec']) \
                + torch.from_numpy(_st_ck['mean_vec'])
            _em_t = torch.clamp(_z_t, min=0.0) ** 2
            _em_loss = _em_t.detach().cpu().numpy().astype(np.float64)
            # Compare in flux space, which is what the loss consumes.  A
            # relative difference per coefficient would be dominated by the
            # float32 rounding of tiny coefficients without flux.
            _A_ck2 = _st_ck['A'].astype(np.float64)
            _f_ref = _em_ref @ _A_ck2
            _f_loss = _em_loss @ _A_ck2
            _rel = float(np.nanmax(
                np.abs(_f_loss - _f_ref).sum(axis=1)
                / np.maximum(np.abs(_f_ref).sum(axis=1), 1e-30)))
            print(f'  [flux-recon check] {_g_ck}: in-loss torch inverse vs '
                  f'compressor.inverse_group_compressor -- max relative FLUX '
                  f'difference {_rel:.3e} over {_chk_rows.size} rows')
            if not (_rel < 1e-4):
                raise RuntimeError(
                    f"[flux-recon check] {_g_ck}: the loss's torch inverse "
                    f"disagrees with compressor.inverse_group_compressor by "
                    f"{_rel:.3e} (relative); the two implementations have drifted")

    # Device selection.
    if torch.cuda.is_available():
        device = 'cuda'
    elif getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        device = 'mps'
    else:
        device = 'cpu'

    # The training set fits in memory: move all tensors to the device once and
    # iterate with torch.randperm, without a DataLoader and its per-batch
    # transfers.
    _flux_mse_torch_by_group = {}
    for _g_fm, _st_fm in _flux_mse_state_by_group.items():
        _flux_mse_torch_by_group[_g_fm] = {
            'A':           torch.from_numpy(_st_fm['A']).to(device),
            'basis_T':     torch.from_numpy(_st_fm['basis_T']).to(device),
            'sd_vec':      torch.from_numpy(_st_fm['sd_vec']).to(device),
            'mean_vec':    torch.from_numpy(_st_fm['mean_vec']).to(device),
            'score_scale':  torch.from_numpy(_st_fm['score_scale']).to(device),
            'score_center': torch.from_numpy(_st_fm['score_center']).to(device),
            'g_scale_sci':  torch.from_numpy(_st_fm['g_scale_sci']).to(device),
            'scale_match':  float(_st_fm['scale_match']),
            'amp_eps':      float(_st_fm['amp_eps']),
        }
    # Per-pixel photon weights depend on the row and the wavelength, not on the
    # coefficient group, so they are staged once and shared by every group.
    _flux_w_pix_t = (None if flux_pixel_weight is None
                     else torch.from_numpy(
                         np.ascontiguousarray(flux_pixel_weight,
                                              dtype=np.float32)).to(device))
    _row_idx_all_np = np.arange(int(coef_sci.shape[0]), dtype=np.int64)

    def _stage_on_device(_idx):
        return (
            torch.from_numpy(near_s[_idx]).to(device),
            torch.from_numpy(far_s[_idx]).to(device),
            torch.from_numpy(ctx_near_n[_idx]).to(device),
            torch.from_numpy(ctx_far_n[_idx]).to(device),
            torch.from_numpy(ctx_sci_n[_idx]).to(device),
            torch.from_numpy(_row_weights_np[_idx]).to(device),
            torch.from_numpy(w_pe_np[_idx]).to(device),
            torch.from_numpy(sci_s[_idx]).to(device),
            torch.from_numpy(_row_idx_all_np[_idx]).to(device),
        )
    _tr_tensors = _stage_on_device(train_idx)
    _va_tensors = _stage_on_device(val_idx)
    _tr_bs = int(batch_size)
    _va_bs = 512
    _n_train = _tr_tensors[0].shape[0]
    _n_val = _va_tensors[0].shape[0]

    model = DualEncoderGroupHeadMLPCompressed(
        n_score=n_input_score, n_ctx=ctx_near_n.shape[1],
        group_score_dims=group_score_dims,
        ctx_names=[str(x) for x in filtered['ctx_names']],
        encoder_dims=tuple(int(v) for v in encoder_dims),
        ctx_dims=tuple(int(v) for v in ctx_dims),
        trunk_dims=tuple(int(v) for v in trunk_dims),
        head_dim=as_head_dim(head_dim),
        zodi_head_extra_dims=tuple(int(v) for v in zodi_head_extra_dims),
        continuum_head_extra_dims=tuple(int(v) for v in continuum_head_extra_dims),
        continuum_branch_dims=tuple(int(v) for v in continuum_branch_dims),
        moon_zodi_coupling_dims=tuple(int(v) for v in moon_zodi_coupling_dims),
        isolated_branches=isolated_branches,
        isolated_branch_inputs=tuple(isolated_branch_inputs),
        fixed_blend_alpha=fixed_blend_alpha,
        iono_ctx_groups=iono_ctx_groups,
        iono_head_groups=tuple(iono_head_groups),
        iono_head_scores=tuple(iono_head_scores),
        blend_init_alpha=(dict(blend_init_alpha) if isinstance(blend_init_alpha, Mapping)
                          else float(blend_init_alpha)),
        alpha_ctx_features=alpha_ctx_features,
        zodi_ctx_restriction=zodi_ctx_restriction,
        continuum_ctx_restriction=continuum_ctx_restriction,
        moon_zodi_ctx_restriction=moon_zodi_ctx_restriction,
    ).to(device)

    # Blend parameters (per-group alpha and the ctx-alpha predictors) get
    # weight_decay=0, their own learning rate, and -- for the direct ones --
    # clamping to [eps, 1-eps] after each optimizer step.
    blend_pnames = {f'blend_alpha_direct.{_k}' for _k in model.blend_alpha_direct}
    blend_params, other_params = [], []
    for _n, _p in model.named_parameters():
        if _n in blend_pnames or _n.startswith('alpha_predictors.'):
            blend_params.append(_p)
        else:
            other_params.append(_p)
    _alpha_lr = float(lr) * float(alpha_lr_mult)
    opt = torch.optim.AdamW(
        [{'params': other_params, 'weight_decay': float(weight_decay), 'lr': float(lr)},
         {'params': blend_params, 'weight_decay': 0.0, 'lr': _alpha_lr}],
        lr=float(lr))
    print(f"Blend optim: direct (n_blend_params={sum(p.numel() for p in blend_params)}, "
          f"alpha_lr={_alpha_lr:.2e} = {float(alpha_lr_mult):g} x lr)")

    # lambda may be a scalar (every flux group) or a per-group dict.  The term
    # helps the moon; the zodi amplitude is on most moon-up rows already set by
    # the Leinert bracket of the decomposition, and a larger weight there trades
    # colour for amplitude.
    if isinstance(flux_amp_lambda, dict):
        _amp_lambda_by_group = {str(k): float(v)
                                for k, v in flux_amp_lambda.items()}
    else:
        _amp_lambda_by_group = {str(g): float(flux_amp_lambda)
                                for g in _flux_mse_torch_by_group}
    if any(v > 0.0 for v in _amp_lambda_by_group.values()):
        print('  [flux-amp] lambda by group: '
              + ', '.join(f'{g}={_amp_lambda_by_group.get(g, 0.0):g}'
                          for g in _flux_mse_torch_by_group))

    # Moon-down rows: the moon amplitude is a constraint, not a measurement.
    _moon_down = _moon_down_mask_from_ctx(ctx_sci, filtered['ctx_names'],
                                          moon_down_alt_deg, moon_down_frac_max,
                                          verbose=True)
    if _moon_down is None:
        print('  [moon-down] ctx has neither moon_frac_po nor moon_alt; '
              'moon-down handling is disabled for this run.')
    else:
        _gate_desc = (
            f'moon_frac_po <= {float(moon_down_frac_max):g}'
            if (_MOON_FRAC_PO_FEATURE in [str(x) for x in filtered['ctx_names']]
                and moon_down_frac_max is not None)
            else f'moon_alt <= {float(moon_down_alt_deg):g}')
        print(f'  [moon-down] {int(_moon_down.sum())}/{_moon_down.size} rows '
              f'gated by {_gate_desc} '
              f'({100.0 * float(_moon_down.mean()):.1f}%); '
              f'amp_free={bool(moon_down_amp_free)}, '
              f'amp_rule={bool(moon_down_amp_rule)}.')
    _moon_down_rule = None
    if moon_down_amp_rule and _moon_down is not None:
        _moon_down_rule = _fit_moon_down_amp_rule(
            coef_sci, group_indices, flux_basis_matrices, _moon_down,
            train_idx, filtered['ctx_names'], alt_deg=moon_down_alt_deg,
            frac_max=moon_down_frac_max, coef_near=coef_near,
            ratio_transfer=bool(moon_down_ratio_transfer))
    # Bright-moon zodi: the bracket ceiling, calibrated on gated train rows.
    _zodi_ceiling = None
    if zodi_ceiling_rule:
        _zodi_ceiling = _fit_zodi_ceiling_rule(
            coef_sci, group_indices, flux_basis_matrices, ctx_sci,
            filtered['ctx_names'], train_idx,
            gate_frac=zodi_ceiling_gate_frac,
            snap_frac=zodi_ceiling_snap_frac)
    _zodi_gated = None
    if _zodi_ceiling is not None:
        _got_zc = _zodi_ceiling_inputs_from_ctx(ctx_sci, filtered['ctx_names'])
        _lz_zc, _fr_zc, _ok_zc = _got_zc
        _zodi_gated = _ok_zc & (_fr_zc > float(zodi_ceiling_gate_frac))
        print(f'  [zodi-ceiling] gate selects {int(_zodi_gated.sum())}/'
              f'{_zodi_gated.size} rows '
              f'({100.0 * float(_zodi_gated.mean()):.1f}%); '
              f'amp_free={bool(zodi_ceiling_amp_free)}, '
              f'snap_frac={float(zodi_ceiling_snap_frac):g}')

    # Per-group masks of rows whose amplitude must not enter the loss.
    _amp_free_t = {}
    if zodi_ceiling_amp_free and _zodi_gated is not None:
        for _g_zc in ZODI_CEILING_AMP_FREE_GROUPS:
            if _g_zc in _flux_mse_torch_by_group:
                _amp_free_t[_g_zc] = torch.from_numpy(
                    _zodi_gated.astype(np.bool_)).to(device)
            else:
                print(f'  [zodi-ceiling] {_g_zc} is not in flux_mse_groups, so '
                      f'amplitude masking is not available for it; skipped.')
    if moon_down_amp_free and _moon_down is not None:
        for _g_af in MOON_DOWN_AMP_FREE_GROUPS:
            if _g_af in _flux_mse_torch_by_group:
                _amp_free_t[_g_af] = torch.from_numpy(
                    _moon_down.astype(np.bool_)).to(device)
            else:
                print(f'  [moon-down] {_g_af} is not in flux_mse_groups, so its '
                      f'loss is coefficient-space only and cannot be made '
                      f'amplitude-blind; amplitude masking skipped for it.')

    def compressed_loss(pred_dict, yb, w_row, w_pe, row_idx_b):
        loss = torch.tensor(0.0, device=yb.device)
        for g, y_head in pred_dict.items():
            lo, hi = score_slices[g]
            target = yb[:, lo:hi].contiguous()
            if g in _flux_mse_torch_by_group:
                # Per-pixel flux MSE for the groups that have a basis.  Inverse
                # compressor in torch: score scale, PCA, sqrt, then geometry.
                _st_fm = _flux_mse_torch_by_group[g]
                _raw_target = target * _st_fm['score_scale'] + _st_fm['score_center']
                _raw_pred   = y_head * _st_fm['score_scale'] + _st_fm['score_center']
                _cent_true = _raw_target @ _st_fm['basis_T']
                _cent_pred = _raw_pred   @ _st_fm['basis_T']
                _z_true = _cent_true * _st_fm['sd_vec'] + _st_fm['mean_vec']
                _z_pred = _cent_pred * _st_fm['sd_vec'] + _st_fm['mean_vec']
                _em_true = torch.clamp(_z_true, min=0.0) ** 2
                _em_pred = torch.clamp(_z_pred, min=0.0) ** 2
                _g_row = _st_fm['g_scale_sci'][row_idx_b, :]
                _flux_true = (_em_true * _g_row) @ _st_fm['A']
                _flux_pred = (_em_pred * _g_row) @ _st_fm['A']
                # Amplitude-blind rows (moon-down for the moon group): rescale
                # the prediction to the true integral so the pixel term below
                # measures shape only.  The factor stays attached to the graph:
                # the rescaled prediction then has exactly the true integral,
                # so the gradient along the amplitude direction is zero.
                _af = _amp_free_t.get(g)
                _af_b = None
                if _af is not None:
                    _af_b = _af[row_idx_b]
                    if bool(_af_b.any()):
                        _a_t_af = _flux_true.sum(dim=1)
                        _a_p_af = _flux_pred.sum(dim=1)
                        _ok_af = _af_b & (_a_p_af > 0) & (_a_t_af > 0)
                        _s_af = torch.where(
                            _ok_af, _a_t_af / _a_p_af.clamp(min=1e-30),
                            torch.ones_like(_a_p_af))
                        _flux_pred = _flux_pred * _s_af[:, None]
                _d_flux_sq = (_flux_pred - _flux_true) ** 2
                if _flux_w_pix_t is None:
                    _per_row = _d_flux_sq.mean(dim=1)
                else:
                    # Inverse-variance weights from the photon-noise model
                    # (lvmskyml.prediction.noise): the throughput varies by a
                    # factor of about 4 across the b channel alone.
                    _per_row = (_d_flux_sq
                                * _flux_w_pix_t[row_idx_b, :]).mean(dim=1)
                _per_row = _per_row * float(_st_fm['scale_match'])
                _amp_lambda = _amp_lambda_by_group.get(g, 0.0)
                if _amp_lambda > 0.0:
                    # Log-amplitude term.  The flux MSE above is absolute, so
                    # it is dominated by the brightest rows and is nearly blind
                    # to a 20% brightness error on a faint one.  This term
                    # penalises the same fractional error equally at every
                    # brightness.  It is added to the pixel term, which is
                    # needed for the shape.
                    _a_true = _flux_true.sum(dim=1).clamp(min=0.0)
                    _a_pred = _flux_pred.sum(dim=1).clamp(min=0.0)
                    _eps_a = float(_st_fm['amp_eps'])
                    _d_log = torch.log((_a_pred + _eps_a) / (_a_true + _eps_a))
                    _amp_pen = _amp_lambda * _d_log ** 2
                    if _af_b is not None:
                        # These rows are already rescaled to the true integral,
                        # so _d_log is ~0; zeroing it removes the dependence on
                        # rounding.
                        _amp_pen = _amp_pen * (~_af_b).to(_amp_pen.dtype)
                    _per_row = _per_row + _amp_pen
            else:
                w_pe_g = w_pe[:, lo:hi].contiguous()
                _per_elem = F.smooth_l1_loss(y_head, target, reduction='none') * w_pe_g
                _per_row = _per_elem.mean(dim=1)
            loss = loss + float(group_loss_weight[g]) * (w_row * _per_row).mean()
        return loss / max(len(pred_dict), 1)

    # Science context of the validation rows, sliced once: the alpha snapshot
    # below runs every epoch.
    _alpha_ctx_va = _va_tensors[4][:, model.alpha_ctx_idx]

    def _snapshot_alpha():
        """Per-group near-arm blend alpha as the forward pass uses it.

        For the groups in ``model.alpha_predictors`` alpha depends on the
        context and ``blend_alpha_direct`` is not used; the median over the
        validation rows is recorded, with p16 / p84 under ``<group>_p16`` /
        ``<group>_p84``.  The other groups report ``blend_alpha_direct`` and
        have no spread keys.
        """
        out = {}
        with torch.no_grad():
            for g in group_score_dims:
                g = str(g)
                if g in model.alpha_predictors:
                    # numpy percentiles: torch.quantile is not available on
                    # every backend.
                    _a = torch.sigmoid(
                        model.alpha_predictors[g](_alpha_ctx_va)
                    ).detach().cpu().numpy().ravel()
                    _p16, _p50, _p84 = np.percentile(_a, [16.0, 50.0, 84.0])
                    out[g] = float(_p50)
                    out[f'{g}_p16'] = float(_p16)
                    out[f'{g}_p84'] = float(_p84)
                else:
                    out[g] = float(model.blend_alpha_direct[g].item())
        return out

    history = []
    blend_history = []
    _init_blend = _snapshot_alpha()
    blend_history.append({'epoch': 0, **_init_blend})
    best_val = np.inf
    best_epoch = -1
    best_state = None
    stale = 0
    for ep in range(1, int(n_epochs) + 1):
        model.train()
        tr_loss = 0.0
        tr_n = 0
        _perm = torch.randperm(_n_train, device=device)
        for _b0 in range(0, _n_train, _tr_bs):
            _sel = _perm[_b0:_b0 + _tr_bs]
            near_b, far_b, near_ctx_b, far_ctx_b, ctx_b, w_row_b, w_pe_b, yb, row_idx_b = tuple(
                t[_sel] for t in _tr_tensors)
            pred = model(near_b, far_b, near_ctx_b, far_ctx_b, ctx_b)
            loss = compressed_loss(pred, yb, w_row_b, w_pe_b, row_idx_b)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            opt.step()
            with torch.no_grad():
                _eps = float(model.blend_alpha_eps)
                for _g in group_score_dims:
                    model.blend_alpha_direct[str(_g)].clamp_(_eps, 1.0 - _eps)
            tr_loss += float(loss.item())
            tr_n += 1

        model.eval()
        va_loss = 0.0
        va_n = 0
        with torch.no_grad():
            for _b0 in range(0, _n_val, _va_bs):
                _sel = slice(_b0, _b0 + _va_bs)
                near_b, far_b, near_ctx_b, far_ctx_b, ctx_b, w_row_b, w_pe_b, yb, row_idx_b = tuple(
                    t[_sel] for t in _va_tensors)
                pred = model(near_b, far_b, near_ctx_b, far_ctx_b, ctx_b)
                loss = compressed_loss(pred, yb, w_row_b, w_pe_b, row_idx_b)
                if torch.isfinite(loss):
                    va_loss += float(loss.item())
                    va_n += 1

        tr_mean = tr_loss / max(tr_n, 1)
        va_mean = va_loss / max(va_n, 1)
        history.append({'epoch': ep, 'train_loss': tr_mean, 'val_loss': va_mean})
        blend_history.append({'epoch': ep, **_snapshot_alpha()})
        if va_mean < best_val:
            best_val = va_mean
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if ep == 1 or ep % 5 == 0 or ep == int(n_epochs):
            print(f'[compressed] epoch={ep:03d} train={tr_mean:.6f} val={va_mean:.6f}')
        if stale >= int(patience):
            print(f'Early stopping at epoch {ep} (patience={patience})')
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    _final_blend = _snapshot_alpha()
    print(f"Learned per-group near-arm blend alpha at best epoch "
          f"(ctx groups {tuple(model.alpha_predictors)}: median over val rows): "
          + '  '.join(f'{_g}={_final_blend[_g]:.3f}' for _g in group_score_dims))
    _deltas = [f'{_g}={_final_blend[_g] - _init_blend[_g]:+.3f}' for _g in group_score_dims]
    _a0_txt = ('per group' if isinstance(blend_init_alpha, Mapping)
               else f'{float(blend_init_alpha):.3f} (uniform)')
    print(f'  init alpha={_a0_txt}  |  delta alpha at best epoch: '
          + '  '.join(_deltas))

    # --- Fit per-group empirical mean-bias calibration on train + val rows ---
    # Every group gets a multiplicative lift mean_true / mean_pred, fitted on
    # training + validation rows (test excluded): the smooth_l1 loss and the
    # nonlinear transforms leave a mean bias, and the validation rows alone are
    # too few for the small groups.  Scalar lifts are stored as a uniform
    # per-coefficient array, the shape `inverse_group_compressor` accepts.
    jensen_corrections = {}
    # Which quantity each scalar lift is fitted on, and the two means behind it,
    # for the summary table.
    _calib_lift_basis = {}
    _calib_lift_means = {}
    _calib_amp_w = (np.asarray(calib_amplitude_weights, dtype=np.float64)
                    if calib_amplitude_weights is not None else None)
    if _calib_amp_w is not None and _calib_amp_w.size != int(coef_sci.shape[1]):
        raise ValueError(
            f'calib_amplitude_weights has {_calib_amp_w.size} entries but there '
            f'are {int(coef_sci.shape[1])} coefficients; it must be aligned to '
            f'coef_names or the lift would weight the wrong coefficients.')
    _calib_idx = np.concatenate([train_idx, val_idx]).astype(int)
    model.eval()
    with torch.no_grad():
        _calib_pred_dict = model(
            torch.from_numpy(near_s[_calib_idx]).to(device),
            torch.from_numpy(far_s[_calib_idx]).to(device),
            torch.from_numpy(ctx_near_n[_calib_idx]).to(device),
            torch.from_numpy(ctx_far_n[_calib_idx]).to(device),
            torch.from_numpy(ctx_sci_n[_calib_idx]).to(device),
        )
    _calib_scores_scaled = np.zeros((_calib_idx.size, n_input_score), dtype=np.float64)
    for _g, (_lo, _hi) in score_slices.items():
        _calib_scores_scaled[:, _lo:_hi] = _calib_pred_dict[_g].detach().cpu().numpy().astype(np.float64)
    _calib_pred_scores = score_scaler.inverse_transform(
        _calib_scores_scaled.astype(np.float32)).astype(np.float64)

    _calib_ctx_sci_phys = np.asarray(ctx_sci, dtype=np.float64)[_calib_idx]
    _calib_pred_phys_naive = expand_scores_to_coefs(
        _calib_pred_scores, _calib_ctx_sci_phys,
        compressors, group_indices, geom_kwargs,
        int(coef_sci.shape[1]), score_slices,
        jensen_corrections=None,
    )
    _calib_true_phys = np.asarray(coef_sci, dtype=np.float64)[_calib_idx]

    # --- Rows whose amplitude an inference-time rule replaces ----------------
    # On moon-down rows `predict_sci_coefficients_default` replaces the moon
    # amplitude, so the raw prediction there is not used and can be strongly
    # biased.  The lift is one factor per coefficient for every row, so these
    # rows are left out of the moon calibration.  The zodi ceiling only clips or
    # snaps predictions that are already close to it, so its rows stay in.
    _CALIB_MIN_RULE_FREE_ROWS = 200
    _calib_rule_free: dict[str, np.ndarray] = {}
    if _moon_down_rule is not None and _moon_down is not None:
        _keep_moon = ~np.asarray(_moon_down, dtype=bool)[_calib_idx]
        _n_keep = int(_keep_moon.sum())
        if _n_keep >= _CALIB_MIN_RULE_FREE_ROWS:
            _calib_rule_free['moon'] = _keep_moon
            print(f'Calibration: moon lift fitted on the {_n_keep}/'
                  f'{_keep_moon.size} calib rows whose amplitude the moon-down '
                  f'rule does NOT replace.')
        else:
            print(f'Calibration: only {_n_keep} moon-up calib rows '
                  f'(< {_CALIB_MIN_RULE_FREE_ROWS}); moon lift falls back to '
                  f'all rows, including rule-determined ones.')

    def _calib_rows_for(_gname, _mask=None):
        """Row mask for group ``_gname``, intersected with any rule exclusion."""
        _rf = _calib_rule_free.get(_gname)
        if _rf is None:
            return _mask
        return _rf if _mask is None else (_mask & _rf)

    _CALIB_LIFT_CLIP = (0.5, 2.0)  # sanity bounds; outside indicates a broken group
    # moon and zodi use one lift per coefficient, every other group a scalar:
    # the mean bias of these two depends on wavelength, which a scalar cannot
    # correct.  The clip range is tighter, to limit the effect of a badly
    # determined knot.
    _MOON_LIFT_CLIP = (0.7, 1.4)
    _ZODI_LIFT_CLIP = (0.7, 1.4)
    _PER_COEF_LIFT_GROUPS = ('moon', 'zodi')  # zodi: one lift per moon_alt regime (moon_up / moon_horizon / moon_down)
    _ZODI_REGIME_THR_UP = 10.0
    _ZODI_REGIME_THR_DN = -10.0
    _ZODI_REGIME_BOUNDARY_DEG = 5.0
    _ZODI_REGIME_MIN_ROWS = 30
    _ctx_names_calib = list(filtered['ctx_names'])
    _moon_alt_idx_calib = _ctx_names_calib.index('moon_alt') if 'moon_alt' in _ctx_names_calib else None
    if _moon_alt_idx_calib is not None:
        _calib_moon_alt = np.asarray(_calib_ctx_sci_phys[:, _moon_alt_idx_calib], dtype=np.float64)
    else:
        _calib_moon_alt = np.zeros(_calib_ctx_sci_phys.shape[0], dtype=np.float64)
    for _gname, _comp in compressors.items():
        _gidx = np.asarray(_comp['coef_indices'], dtype=int)
        if _gname in _PER_COEF_LIFT_GROUPS:
            _pc_clip = _MOON_LIFT_CLIP if _gname == 'moon' else _ZODI_LIFT_CLIP
            def _per_coef_lift(_mask=None, _gname=_gname):
                # Per-coef lift on the specified row mask; falls back to global
                # if mask is None.  Rows whose amplitude an inference rule
                # replaces are removed first -- see `_calib_rule_free` above.
                _mask = _calib_rows_for(_gname, _mask)
                if _mask is None:
                    _mt = np.mean(_calib_true_phys[:, _gidx], axis=0).astype(np.float64)
                    _mp = np.mean(_calib_pred_phys_naive[:, _gidx], axis=0).astype(np.float64)
                else:
                    _mt = np.mean(_calib_true_phys[_mask][:, _gidx], axis=0).astype(np.float64)
                    _mp = np.mean(_calib_pred_phys_naive[_mask][:, _gidx], axis=0).astype(np.float64)
                _rel = np.abs(_mp) / np.maximum(np.abs(_mt), 1e-30)
                _lift = np.where(
                    (_mt > 0) & (_mp > 0) & (_rel >= 0.05),
                    _mt / np.where(_mp != 0.0, _mp, 1.0),
                    1.0,
                )
                return np.clip(_lift, _pc_clip[0], _pc_clip[1]).astype(np.float64)
            if _gname == 'zodi':
                # 1D regime lift: 3 moon_alt buckets (moon_up/moon_horizon/moon_down).
                _regime_masks = {
                    'moon_up':      _calib_moon_alt > _ZODI_REGIME_THR_UP,
                    'moon_horizon': (_calib_moon_alt >= _ZODI_REGIME_THR_DN)
                                    & (_calib_moon_alt <= _ZODI_REGIME_THR_UP),
                    'moon_down':    _calib_moon_alt < _ZODI_REGIME_THR_DN,
                }
                _lift_global = _per_coef_lift(None)
                _regime_lifts = {}
                for _rname, _mask in _regime_masks.items():
                    _n_regime = int(_mask.sum())
                    if _n_regime < _ZODI_REGIME_MIN_ROWS:
                        _regime_lifts[_rname] = _lift_global.copy()
                        print(f'Calibration: zodi/{_rname} n={_n_regime} '
                              f'(< {_ZODI_REGIME_MIN_ROWS}); using global lift.')
                        continue
                    _regime_lifts[_rname] = _per_coef_lift(_mask)
                    _l = _regime_lifts[_rname]
                    print(f'Calibration: zodi/{_rname} n={_n_regime} per-coef '
                          f'lift range=[{_l.min():.3f}, {_l.max():.3f}] '
                          f'median={float(np.median(_l)):.3f}')
                jensen_corrections[_gname] = {
                    'moon_up': _regime_lifts['moon_up'],
                    'moon_horizon': _regime_lifts['moon_horizon'],
                    'moon_down': _regime_lifts['moon_down'],
                    'moon_up_threshold_deg': _ZODI_REGIME_THR_UP,
                    'moon_down_threshold_deg': _ZODI_REGIME_THR_DN,
                    'boundary_scale_deg': _ZODI_REGIME_BOUNDARY_DEG,
                }
                continue
            _lift_pc_clipped = _per_coef_lift(None)   # the helper clips internally
            jensen_corrections[_gname] = _lift_pc_clipped.astype(np.float64)
            print(f'Calibration: {_gname} per-coef lift range=[{_lift_pc_clipped.min():.3f}, '
                  f'{_lift_pc_clipped.max():.3f}] median={float(np.median(_lift_pc_clipped)):.3f} '
                  f'(clip range {_pc_clip})')
            continue
        # The scalar lift is fitted on the flux-weighted amplitude c_g . w_g
        # (w_g: template integral of each coefficient), not on the mean
        # coefficient.  The sky spectrum depends on the former.  Where the
        # integrals span many orders of magnitude, as for the OH lines, the mean
        # coefficient is dominated by lines with little flux and its lift can
        # have the wrong sign for the flux.
        #
        # Coefficients without a static basis (O2_b01, whose template is the
        # per-row VECTOR_O2) have w = 0: they do not enter the fit, but the
        # scalar of their group multiplies them too.
        _w_g = None
        if _calib_amp_w is not None:
            _w_try = np.asarray(_calib_amp_w, dtype=np.float64)[_gidx]
            if np.any(np.isfinite(_w_try) & (_w_try > 0.0)):
                _w_g = np.where(np.isfinite(_w_try), np.clip(_w_try, 0.0, None), 0.0)
        _rows = _calib_rows_for(_gname)
        _true_g = (_calib_true_phys if _rows is None else _calib_true_phys[_rows])
        _pred_g = (_calib_pred_phys_naive if _rows is None
                   else _calib_pred_phys_naive[_rows])
        if _w_g is None:
            _mean_true = float(np.mean(_true_g[:, _gidx]))
            _mean_pred = float(np.mean(_pred_g[:, _gidx]))
            _lift_basis = 'mean coefficient (no basis weights)'
        else:
            _mean_true = float(np.mean(_true_g[:, _gidx] @ _w_g))
            _mean_pred = float(np.mean(_pred_g[:, _gidx] @ _w_g))
            _lift_basis = 'flux amplitude'
        _calib_lift_basis[_gname] = _lift_basis
        _calib_lift_means[_gname] = (_mean_true, _mean_pred)
        _rel_mag = abs(_mean_pred) / max(abs(_mean_true), 1e-30)
        if (not np.isfinite(_mean_true) or not np.isfinite(_mean_pred)
                or _mean_true * _mean_pred <= 0.0
                or _rel_mag < 0.05):
            print(f'Calibration: {_gname} skipped (degenerate or near-zero '
                  f'{_lift_basis}; true={_mean_true:.4g}, '
                  f'pred_naive={_mean_pred:.4g}).')
            continue
        _raw_lift = _mean_true / _mean_pred
        _lift = float(np.clip(_raw_lift, _CALIB_LIFT_CLIP[0], _CALIB_LIFT_CLIP[1]))
        if _raw_lift != _lift:
            print(f'Calibration: {_gname} lift {_raw_lift:.4f} clipped to {_lift:.4f}.')
        jensen_corrections[_gname] = np.full(_gidx.size, _lift, dtype=np.float64)

    if jensen_corrections:
        print('Empirical per-group mean-bias calibration (train+val rows, uniform per-group scalar):')
        print(f"  {'group':<14s} {'n_g':>4s} {'mean_true':>10s} {'mean_pred_naive':>16s} "
              f"{'lift':>7s} {'delta_%':>8s}  fitted on")
        for _gname, _corr in jensen_corrections.items():
            _gidx = np.asarray(compressors[_gname]['coef_indices'], dtype=int)
            # Print the means the lift was computed from.  The per-coefficient
            # groups have none, so show the unweighted mean over the rows the
            # lift was fitted on.
            _rows_show = _calib_rows_for(_gname)
            _mean_true, _mean_pred = _calib_lift_means.get(
                _gname,
                (float(np.mean((_calib_true_phys if _rows_show is None
                                else _calib_true_phys[_rows_show])[:, _gidx])),
                 float(np.mean((_calib_pred_phys_naive if _rows_show is None
                                else _calib_pred_phys_naive[_rows_show])[:, _gidx]))))
            _basis_txt = _calib_lift_basis.get(_gname, 'per-coefficient')
            if _rows_show is not None:
                _basis_txt = f'{_basis_txt}, rule-free rows'
            # A regime lift is summarised by its moon_horizon vector.
            if isinstance(_corr, dict) and ('moon_horizon' in _corr or 'phase_q2_moon_horizon' in _corr):
                _lift_vec = np.asarray((_corr['moon_horizon'] if 'moon_horizon' in _corr else _corr['phase_q2_moon_horizon']), dtype=np.float64)
                _lift = float(np.median(_lift_vec))
                _n_show = int(_lift_vec.size)
                _delta_pct = 100.0 * (_lift - 1.0)
                print(f'  {_gname:<14s} {_n_show:>4d} {_mean_true:>10.4g} '
                      f'{_mean_pred:>16.4g} {_lift:>7.4f} {_delta_pct:>+7.2f}% '
                      f' {_basis_txt} (regime, median)')
                continue
            _lift = float(_corr[0])
            _delta_pct = 100.0 * (_lift - 1.0)
            print(f'  {_gname:<14s} {len(_corr):>4d} {_mean_true:>10.4g} '
                  f'{_mean_pred:>16.4g} {_lift:>7.4f} {_delta_pct:>+7.2f}%'
                  f'  {_basis_txt}')

    # Per-group upper cap = 3.0 x max(coef_sci_train, axis=0) per coefficient,
    # applied at inference in expand_scores_to_coefs.
    coef_upper_bound = {}
    _coef_sci_train_arr = np.asarray(coef_sci, dtype=np.float64)[train_idx]
    for _gname, _gidx_local in group_indices.items():
        _gidx_local = np.asarray(_gidx_local, dtype=int)
        if _gidx_local.size == 0:
            continue
        _max_train = np.max(_coef_sci_train_arr[:, _gidx_local], axis=0)
        coef_upper_bound[_gname] = (
            3.0 * np.maximum(_max_train, 0.0)).astype(np.float32)

    return {
        'model': model,
        'device': device,
        'score_scaler': score_scaler,
        'ctx_scaler': ctx_scaler,
        'compressors': compressors,
        'jensen_corrections': jensen_corrections,
        'coef_upper_bound': coef_upper_bound,
        'geom_kwargs': geom_kwargs,
        'group_indices': group_indices,
        'score_slices': score_slices,
        'group_score_dims': group_score_dims,
        'n_input_score': n_input_score,
        'history': history,
        'blend_history': blend_history,
        'blend_init_alpha': (dict(blend_init_alpha) if isinstance(blend_init_alpha, Mapping)
                             else float(blend_init_alpha)),
        'alpha_lr_mult': float(alpha_lr_mult),
        'best_val_loss': float(best_val),
        'best_epoch': int(best_epoch),
        'train_idx': train_idx, 'val_idx': val_idx, 'test_idx': test_idx,
        'coef_names': [str(x) for x in filtered['coef_names']],
        'ctx_names': [str(x) for x in filtered['ctx_names']],
        'zodi_correction': str(filtered.get('zodi_correction', 'none')),
        'sky_extinction': str(filtered.get('sky_extinction', 'drp')),
        'ctx_geometry_version': int(observing.CTX_GEOMETRY_VERSION),
        'moon_down_amp_rule': _moon_down_rule,
        'zodi_ceiling_rule': _zodi_ceiling,
        'config': {
            'n_epochs': int(n_epochs), 'batch_size': int(batch_size),
            'lr': float(lr), 'encoder_dims': tuple(int(v) for v in encoder_dims),
            'ctx_dims': tuple(int(v) for v in ctx_dims),
            'trunk_dims': tuple(int(v) for v in trunk_dims),
            'head_dim': as_head_dim(head_dim), 'weight_decay': float(weight_decay),
            'zodi_head_extra_dims': tuple(int(v) for v in zodi_head_extra_dims),
            'continuum_head_extra_dims': tuple(int(v) for v in continuum_head_extra_dims),
            'continuum_branch_dims': tuple(int(v) for v in continuum_branch_dims),
            'zodi_ctx_restriction': tuple(str(x) for x in zodi_ctx_restriction),
            'continuum_ctx_restriction': tuple(str(x) for x in continuum_ctx_restriction),
            'moon_zodi_ctx_restriction': tuple(str(x) for x in moon_zodi_ctx_restriction),
            'moon_zodi_coupling_dims': tuple(int(v) for v in moon_zodi_coupling_dims),
            'isolated_branches': {str(g): tuple(int(v) for v in d) for g, d in (isolated_branches or {}).items()},
            'isolated_branch_inputs': tuple(str(g) for g in isolated_branch_inputs),
            'fixed_blend_alpha': {str(g): float(a) for g, a in (fixed_blend_alpha or {}).items()},
            'iono_ctx_groups': None if iono_ctx_groups is None else tuple(str(g) for g in iono_ctx_groups),
            'iono_head_groups': tuple(str(g) for g in iono_head_groups),
            'iono_head_scores': tuple(str(g) for g in iono_head_scores),
            'alpha_ctx_features': tuple(str(x) for x in alpha_ctx_features),
            'patience': int(patience), 'seed': int(seed),
            'moon_group_weight': float(moon_group_weight),
            'zodi_group_weight': float(zodi_group_weight),
            'continuum_group_weight': float(continuum_group_weight),
            'mesospheric_group_weight': float(mesospheric_group_weight),
            'ionospheric_group_weight': float(ionospheric_group_weight),
            'group_weight_overrides': dict(group_weight_overrides or {}),
            'blend_init_alpha': (dict(blend_init_alpha) if isinstance(blend_init_alpha, Mapping)
                                 else float(blend_init_alpha)),
            'alpha_lr_mult': float(alpha_lr_mult),
            'flux_mse_groups': tuple(flux_mse_groups),
            'flux_amp_lambda': (dict(flux_amp_lambda)
                                if isinstance(flux_amp_lambda, dict)
                                else float(flux_amp_lambda)),
            'flux_amp_floor_frac': float(flux_amp_floor_frac),
            'flux_pixel_weighted': bool(flux_pixel_weight is not None),
            'coef_err_sigma_floor_rel': _resolved_floor_by_group,
            'moon_down_amp_free': bool(moon_down_amp_free),
            'moon_down_amp_rule': bool(moon_down_amp_rule),
            'moon_down_alt_deg': float(moon_down_alt_deg),
            'moon_down_ratio_transfer': bool(moon_down_ratio_transfer),
            'train_row_mask_n_dropped': (None if train_row_mask is None
                                        else int((~np.asarray(train_row_mask, bool)).sum())),
            'moon_down_frac_max': (None if moon_down_frac_max is None
                                   else float(moon_down_frac_max)),
            'zodi_ceiling_rule': bool(zodi_ceiling_rule),
            'zodi_ceiling_amp_free': bool(zodi_ceiling_amp_free),
            'zodi_ceiling_gate_frac': float(zodi_ceiling_gate_frac),
            'zodi_ceiling_snap_frac': float(zodi_ceiling_snap_frac),
        },
    }


def predict_sci_coefficients_default(artifacts, coef_near_phys, coef_far_phys,
                                     ctx_near_phys, ctx_far_phys, ctx_sci_phys):
    """Predict the science-arm coefficients from the two sky arms.

    Pipeline: physical coefficients -> divide by geometry factor ->
    per-group forward compressor (asinh / linear / sqrt + PCA rotation +
    retained components) -> encoder + fusion + trunk + heads ->
    inverse compressor -> multiply by science-pointing geometry factor ->
    non-negativity clip -> constraint-derived amplitude rules.

    When ``artifacts`` is an N-seed ensemble (``is_ensemble=True``), predicts
    with each member and returns the arithmetic mean in physical space.
    """
    if artifacts.get('is_ensemble', False):
        _preds = [predict_sci_coefficients_default(
                      m, coef_near_phys, coef_far_phys,
                      ctx_near_phys, ctx_far_phys, ctx_sci_phys)
                  for m in artifacts['members']]
        return np.mean(np.stack(_preds, axis=0), axis=0).astype(np.float32)
    model = artifacts['model']
    device = artifacts['device']
    score_scaler = artifacts['score_scaler']
    ctx_scaler = artifacts['ctx_scaler']
    compressors = artifacts['compressors']
    geom_kwargs = artifacts['geom_kwargs']
    group_indices = artifacts['group_indices']
    score_slices = artifacts['score_slices']
    n_coef = len(artifacts['coef_names'])

    scores_near, _ = compress_coefs_to_scores(
        np.asarray(coef_near_phys, dtype=np.float64),
        np.asarray(ctx_near_phys, dtype=np.float64),
        compressors, geom_kwargs, group_indices)
    scores_far, _ = compress_coefs_to_scores(
        np.asarray(coef_far_phys, dtype=np.float64),
        np.asarray(ctx_far_phys, dtype=np.float64),
        compressors, geom_kwargs, group_indices)

    near_s = np.clip(score_scaler.transform(scores_near.astype(np.float32)),
                     -25.0, 25.0).astype(np.float32)
    far_s = np.clip(score_scaler.transform(scores_far.astype(np.float32)),
                    -25.0, 25.0).astype(np.float32)
    ctx_near_n = np.clip(ctx_scaler.transform(np.asarray(ctx_near_phys, dtype=np.float32)),
                         -25.0, 25.0).astype(np.float32)
    ctx_far_n = np.clip(ctx_scaler.transform(np.asarray(ctx_far_phys, dtype=np.float32)),
                        -25.0, 25.0).astype(np.float32)
    ctx_sci_n = np.clip(ctx_scaler.transform(np.asarray(ctx_sci_phys, dtype=np.float32)),
                        -25.0, 25.0).astype(np.float32)

    with torch.no_grad():
        pred_dict = model(
            torch.from_numpy(near_s).to(device),
            torch.from_numpy(far_s).to(device),
            torch.from_numpy(ctx_near_n).to(device),
            torch.from_numpy(ctx_far_n).to(device),
            torch.from_numpy(ctx_sci_n).to(device),
        )

    n_rows = near_s.shape[0]
    n_score_total = artifacts['n_input_score']
    pred_scaled = np.zeros((n_rows, n_score_total), dtype=np.float64)
    for g, (lo, hi) in score_slices.items():
        pred_scaled[:, lo:hi] = pred_dict[g].detach().cpu().numpy().astype(np.float64)

    pred_scores = score_scaler.inverse_transform(
        pred_scaled.astype(np.float32)).astype(np.float64)

    coef_predicted = expand_scores_to_coefs(
        pred_scores, np.asarray(ctx_sci_phys, dtype=np.float64),
        compressors, group_indices, geom_kwargs, n_coef, score_slices,
        jensen_corrections=artifacts.get('jensen_corrections'),
        coef_upper_bound=artifacts.get('coef_upper_bound'))
    # Constraint-derived amplitudes; both do nothing for artifacts without a
    # rule.  They are applied per member: the amplitude is linear in the
    # coefficients, so the ensemble mean satisfies the rules too.
    #
    # The zodi ceiling runs first because the moon-down rule reads the predicted
    # zodi amplitude.
    coef_predicted = apply_zodi_ceiling_rule(
        coef_predicted, ctx_sci_phys, artifacts)
    coef_predicted = apply_moon_down_amplitude_rule(
        coef_predicted, ctx_sci_phys, artifacts,
        coef_near_phys=coef_near_phys)
    return np.asarray(coef_predicted).astype(np.float32)


# --- Default configuration; lvmskyml.prediction.train.DEPLOYED overrides part of it ---
default_dual_group_config: dict[str, Any] = {
    "name": "dual_group_mlp_compressed",
    # The training loop restores the best epoch, so patience only limits the run
    # time.  The validation loss can stall for about 100 epochs before its best
    # value; a shorter patience stops in that plateau.
    "n_epochs": 300,
    "batch_size": 512,
    "lr": 1.0e-3,
    "encoder_dims": (768, 384),
    "ctx_dims": (96,),
    "trunk_dims": (320, 160),
    "head_dim": 192,
    "zodi_head_extra_dims": (32,),
    "continuum_head_extra_dims": (64,),
    "continuum_branch_dims": (128, 64),
    "moon_zodi_coupling_dims": (64, 32),
    "blend_init_alpha": 0.7,
    "alpha_lr_mult": 1.0,
    "weight_decay": 1.0e-4,
    "patience": 100,
    "moon_group_weight": 2.0,
    "zodi_group_weight": 2.0,
    "continuum_group_weight": 1.0,
    "mesospheric_group_weight": 1.0,
    "ionospheric_group_weight": 1.0,
    "flux_mse_groups": ("moon", "zodi"),
    "flux_amp_lambda": 0.0,
    "moon_down_amp_free": True,
    "moon_down_amp_rule": True,
    "moon_down_alt_deg": MOON_DOWN_ALT_DEG,
    "moon_down_frac_max": MOON_DOWN_FRAC_MAX,
    "moon_down_ratio_transfer": True,
    "zodi_ceiling_rule": True,
    "zodi_ceiling_amp_free": False,
    "zodi_ceiling_gate_frac": ZODI_CEILING_GATE_FRAC,
    "zodi_ceiling_snap_frac": ZODI_CEILING_SNAP_FRAC,
    "flux_amp_floor_frac": 0.05,
    # Per-pixel inverse-variance weighting of the flux-space term, from the
    # photon-noise model in lvmskyml.prediction.noise (sigma = sqrt(flux * sens)).
    # Requires input_fits_flux; without it the term stays unweighted.
    "flux_pixel_weighting": True,
    "flux_pixel_weight_floor_frac": 0.05,
    "coef_err_sigma_floor_rel": dict(DEFAULT_COEF_ERR_SIGMA_FLOOR_BY_GROUP),
    "ensemble_seeds": (42, 43, 44, 45, 46, 47, 48, 49, 50, 51),
    "zodi_ctx_restriction": (
        "airmass", "vanrhijn_285km",
        "ecl_beta_deg", "ecl_lon_sin", "ecl_lon_cos",
        "zodi_log10_v", "sun_sep",
        "moon_alt", "moon_sep",
        "moon_phase_sin", "moon_phase_cos",
        "moon_fli", "moon_up_smooth",
        "moon_airmass_up", "moon_signal_proxy",
    ),
    "continuum_ctx_restriction": (
        "moon_alt", "moon_sep",
        "moon_phase_sin", "moon_phase_cos",
        "moon_fli", "airmass",
        "moon_fli_x_phase_cos",
        "moon_sig_x_lon_cos", "moon_sig_x_lon_sin",
    ),
    "moon_zodi_ctx_restriction": (
        "airmass", "vanrhijn_285km",
        "ecl_beta_deg", "ecl_lon_sin", "ecl_lon_cos",
        "zodi_log10_v", "sun_sep",
        "moon_alt", "moon_sep",
        "moon_phase_sin", "moon_phase_cos",
        "moon_fli", "moon_up_smooth",
        "moon_airmass_up", "moon_signal_proxy",
        "moon_fli_x_phase_cos",
        "moon_sig_x_lon_cos", "moon_sig_x_lon_sin",
    ),
    "alpha_ctx_features": ("moon_up_smooth", "ecl_beta_deg", "airmass"),
}

_WAVE_STRIDE_FLUX_LOSS = 1


_ENSEMBLE_SHARED: dict = {}


def _ensemble_worker_init(payload):
    """Stage the shared training inputs once per worker process."""
    global _ENSEMBLE_SHARED
    _ENSEMBLE_SHARED = payload


def _member_to_cpu(member):
    """Move a trained member off the accelerator so it can be pickled home.
    A member trained on MPS/CUDA holds device tensors, and those cannot cross
    a process boundary.  Only the top level is walked: the model and all
    tensors of a member are there.
    """
    for key, value in list(member.items()):
        if isinstance(value, torch.nn.Module):
            member[key] = value.to('cpu')
        elif torch.is_tensor(value):
            member[key] = value.detach().to('cpu')
        elif isinstance(value, dict) and value and all(
                torch.is_tensor(v) for v in value.values()):
            member[key] = {k: v.detach().to('cpu') for k, v in value.items()}
    return member


def _select_torch_device():
    """The device `train_compressed_group_mlp` would pick, same order."""
    if torch.cuda.is_available():
        return 'cuda'
    _mps = getattr(torch.backends, 'mps', None)
    if _mps is not None and _mps.is_available():
        return 'mps'
    return 'cpu'


def _member_to_device(member, device):
    """Undo `_member_to_cpu` so a worker-trained member matches a local one.

    The per-seed test metrics and the ensemble prediction stage their inputs
    on the accelerator, so the model has to be there too.
    """
    for key, value in list(member.items()):
        if isinstance(value, torch.nn.Module):
            member[key] = value.to(device)
        elif torch.is_tensor(value):
            member[key] = value.to(device)
        elif isinstance(value, dict) and value and all(
                torch.is_tensor(v) for v in value.values()):
            member[key] = {k: v.to(device) for k, v in value.items()}
    return member


def _ensemble_worker_run(seed):
    """Train one ensemble member in this worker; returns (seed, member)."""
    payload = _ENSEMBLE_SHARED
    if not payload:
        raise RuntimeError("ensemble worker was not initialised")
    member = train_compressed_group_mlp(
        payload['filtered_triplet'], payload['compressors'],
        payload['group_indices'], payload['geom_kwargs'],
        split_indices=payload['split_indices'],
        seed=int(seed),
        train_row_mask=payload['train_row_mask'],
        **payload['shared'],
    )
    return int(seed), _member_to_cpu(member)


def _precompute_flux_basis_and_geometry(
    *,
    filtered_triplet,
    compress_geom_kwargs,
    input_fits_for_basis,
    n_moon_knots,
    n_zodi_knots,
    group_indices=None,
    input_fits_flux=None,
    pixel_weight_floor_frac=0.05,
    flux_exptime_s=900.0,
    verbose=True,
):
    """Native-grid flux bases, geometry, pixel weights, and calibration weights.

    The fourth return value, ``calib_amplitude_weights``, is a length-n_coef
    vector of native-grid template integrals, one per coefficient, aligned to
    ``filtered_triplet['coef_names']`` by name.  The mean-bias calibration in
    ``train_compressed_group_mlp`` uses it to correct the flux-weighted
    amplitude rather than the mean coefficient.

    The loss and the calibration use every native pixel: no resampling,
    binning, stride, or wavelength removal is applied.
    """

    with fits.open(str(input_fits_for_basis)) as hdul:
        wave_ref = np.asarray(hdul["WAVE"].data, dtype=np.float64)
    # Build the basis the corpus was fitted with: the loss must map
    # coefficients to flux through the same basis that produced them.
    model, _basis_note = make_corpus_basis_decomposer(
        wave_ref,
        input_fits_for_basis=input_fits_for_basis,
        n_spline_knots=n_moon_knots,
        n_zodi_spline_knots=n_zodi_knots,
    )
    if verbose:
        print(f"  [flux-basis] {_basis_note}")
    # Per-coefficient native-grid template integral, keyed by name.
    # `design_names` and the rows of `design_matrix` follow the same block
    # order; the length check catches a mismatch.
    _design_names = [str(_n) for _n in getattr(model, "design_names", ())]
    _design_matrix = np.asarray(getattr(model, "design_matrix", np.empty((0, 0))),
                                dtype=np.float64)
    calib_amplitude_weights = None
    if _design_names and _design_matrix.shape[0] == len(_design_names):
        _w_by_name = dict(zip(_design_names,
                              _design_matrix.sum(axis=1).astype(np.float64)))
        _coef_names_calib = [str(_n) for _n in filtered_triplet["coef_names"]]
        _absent = [_n for _n in _coef_names_calib if _n not in _w_by_name]
        if _absent:
            print(f"  [calib-weights] {len(_absent)} coefficient(s) have no basis "
                  f"row in design_names ({_absent[:4]}); amplitude-weighted "
                  f"calibration disabled, falling back to the mean coefficient.")
        else:
            calib_amplitude_weights = np.array(
                [_w_by_name[_n] for _n in _coef_names_calib], dtype=np.float64)
            if verbose:
                _nz = int(np.sum(calib_amplitude_weights > 0))
                print(f"  [calib-weights] native-grid template integrals for "
                      f"{calib_amplitude_weights.size} coefficients "
                      f"({_nz} non-zero; a zero means no static basis, e.g. "
                      f"O2_b01 whose template is the per-row VECTOR_O2).")
    elif verbose:
        print(f"  [calib-weights] model exposes no aligned design_names / "
              f"design_matrix pair (names={len(_design_names)}, "
              f"rows={_design_matrix.shape[0]}); amplitude-weighted "
              f"calibration disabled.")

    stride = slice(None, None, int(_WAVE_STRIDE_FLUX_LOSS))
    # The stored coefficients multiply the refined matrices.  The static
    # `matrix_moon` differs from the refined one in shape and by about 17% in
    # integral, so the refined bundle is used for every family.
    _refined = model._assemble_refined_matrices()
    _names_all = [str(_n) for _n in filtered_triplet["coef_names"]]
    _sel = lambda _f: [i for i, n in enumerate(_names_all) if _f(n)]
    _BLOCKS = {
        "oh": _sel(lambda n: n.startswith("OH_")),
        "moon": _sel(lambda n: n.startswith("Moon_bs")),
        "diffuse": _sel(lambda n: n in ("HO2", "FeO", "O2Ac")),
        "orc": _sel(lambda n: n.startswith("ATOM_Orc")),
        "atom": _sel(lambda n: n.startswith("ATOM_") and not n.startswith("ATOM_Orc")),
        "o2": _sel(lambda n: n == "O2_b01"),
        "zodi": _sel(lambda n: n.startswith("Zodi_bs")),
    }
    _B_all = np.zeros((len(_names_all), wave_ref.size), dtype=np.float64)
    for _k, _idx in _BLOCKS.items():
        _M = np.asarray(_refined.get(_k, np.zeros((0, wave_ref.size))), dtype=np.float64)
        if _M.shape[0] != len(_idx):
            raise RuntimeError(
                f"refined basis {_k!r} has {_M.shape[0]} rows for {len(_idx)} "
                f"coefficient names; the flux basis would pair coefficients "
                f"with the wrong rows")
        if _idx:
            _B_all[np.asarray(_idx, int)] = _M
    if not np.isfinite(_B_all).all():
        raise RuntimeError("refined flux basis contains non-finite rows")

    def _group_basis(_g):
        """Basis rows for a group, in the order in which the loss indexes its coefs."""
        if group_indices is None or _g not in group_indices:
            return None
        _gi = np.asarray(group_indices[_g], dtype=int)
        return np.asarray(_B_all[_gi][:, stride], dtype=np.float32)

    flux_basis_matrices = {}
    _moon_basis = _group_basis("moon")
    flux_basis_matrices["moon"] = (
        np.asarray(model.matrix_moon[:, stride], dtype=np.float32)
        if _moon_basis is None else _moon_basis)
    if model.matrix_zodi.shape[0] > 0:
        _zb = _group_basis("zodi")
        flux_basis_matrices["zodi"] = (
            np.asarray(model.matrix_zodi[:, stride], dtype=np.float32)
            if _zb is None else _zb)
    # The diffuse continuum (HO2 + FeO + O2Ac) has a basis in the same layout.
    _diffuse = getattr(model, "matrix_diffuse", None)
    if _diffuse is not None and np.asarray(_diffuse).shape[0] > 0:
        # Row order is ["HO2", "FeO", "O2Ac"] from _build_diffuse(); the loss
        # indexes the group by position, so another order would pair each
        # coefficient with the wrong basis row.
        _dnames = [str(n) for n in getattr(model, "diffuse_names", ())]
        _cnames = [str(n) for n in filtered_triplet["coef_names"]]
        _seen = [n for n in _cnames if n in set(_dnames)]
        if _dnames and _seen != _dnames:
            raise RuntimeError(
                f"diffuse basis row order {_dnames} does not match the order the "
                f"same names appear in coef_names ({_seen}); the continuum flux "
                f"term would pair coefficients with the wrong basis rows.")
        _cb = _group_basis("continuum")
        flux_basis_matrices["continuum"] = (
            np.asarray(_diffuse[:, stride], dtype=np.float32) if _cb is None else _cb)
    if group_indices is not None:
        _covered = sum(int(np.asarray(group_indices[_g]).size)
                       for _g in flux_basis_matrices if _g in group_indices)
        print(f"[flux-mse prep] flux basis covers {_covered} of "
              f"{len(_names_all)} coefficients "
              f"({', '.join(sorted(flux_basis_matrices))}); the other groups "
              f"are fitted in compressed coefficient space only")
    flux_geom_sc_sci = airglow_geometry_scale(
        filtered_triplet["ctx_sci"], **compress_geom_kwargs
    ).astype(np.float32)

    # Per-pixel photon weights, on the same native grid as the basis above.  The
    # noise is set by the total observed science flux, so this reads FLUX_SCI
    # from the full stack; `input_fits_for_basis` is only a subsample that does
    # not contain all training rows.
    flux_pixel_weight = None
    if input_fits_flux:
        row_index = np.asarray(filtered_triplet["row_index"], dtype=np.int64)
        with fits.open(str(input_fits_flux), memmap=True) as hdul:
            wave_flux = np.asarray(hdul["WAVE"].data, dtype=np.float64)
            wave_flux = wave_flux if wave_flux.ndim == 1 else wave_flux[0]
            if (wave_flux.shape != wave_ref.shape
                    or not np.allclose(wave_flux, wave_ref, rtol=0.0, atol=1e-6)):
                raise RuntimeError(
                    f"{input_fits_flux} is on a different wavelength grid from "
                    f"{input_fits_for_basis}; the pixel weights would not line "
                    f"up with the flux basis")
            # Read in row blocks off the memmap: `.section[:, stride]` with a
            # strided slice on the second axis reads element by element, which
            # is very slow.
            _hd = hdul["FLUX_SCI"]
            _n_row_all = int(_hd.shape[0])
            _n_ds = len(range(0, int(_hd.shape[1]), int(_WAVE_STRIDE_FLUX_LOSS)))
            _obs_all = np.empty((_n_row_all, _n_ds), dtype=np.float32)
            for _i0 in range(0, _n_row_all, 512):
                _obs_all[_i0:_i0 + 512] = _hd.data[_i0:_i0 + 512, stride]
            obs = _obs_all[row_index].astype(np.float64)
            # Fibre count per row: it sets the effective exposure of the median
            # stack.  Without it the variance is per fibre, which leaves the
            # row-normalised weights unchanged.
            _nfib = None
            if "META" in [h.name for h in hdul]:
                _mt = hdul["META"].data
                for _c in ("fibers_sci_used", "fibers_sci"):
                    if _c in (_mt.columns.names or []):
                        _nfib = np.asarray(_mt[_c], dtype=np.float64)[row_index]
                        break
        # Absolute Poisson variance: its sensitivity curves keep the relative
        # scale of the three channels.
        sens = noise.load_absolute_sensitivity(wave_ref, verbose=verbose)[stride]
        # Native dispersion: every pixel is kept.
        _dwave = float(np.median(np.diff(wave_ref)))
        _var = noise.photon_variance_absolute(
            obs, sens, exptime=float(flux_exptime_s), dwave=_dwave,
            n_fibres=_nfib)
        flux_pixel_weight = noise.weights_from_variance(
            _var, floor_frac=float(pixel_weight_floor_frac))
        if verbose:
            _sg = np.sqrt(np.maximum(_var, 0.0))
            _fr = np.where(np.isfinite(obs) & (obs > 0) & (_sg > 0),
                           _sg / np.abs(obs), np.nan)
            print(f"  [flux-mse] absolute photon sigma/flux: p10/p50/p90 = "
                  f"{100*np.nanpercentile(_fr,10):.3f}% / "
                  f"{100*np.nanpercentile(_fr,50):.3f}% / "
                  f"{100*np.nanpercentile(_fr,90):.3f}%"
                  + ("" if _nfib is None else
                     f"; fibres/row median {np.nanmedian(_nfib):.0f}"))
        if verbose:
            _fin = flux_pixel_weight[np.isfinite(flux_pixel_weight)]
            print(f"  [flux-mse] photon pixel weights {flux_pixel_weight.shape}: "
                  f"1-99% = [{np.percentile(_fin, 1):.3g}, "
                  f"{np.percentile(_fin, 99):.3g}], variance floored at "
                  f"{pixel_weight_floor_frac:g} x the row median")
    if verbose:
        print(
            f"[flux-mse prep] wave grid: n_full={wave_ref.size}, "
            f"stride={_WAVE_STRIDE_FLUX_LOSS}, "
            f"n_ds={flux_basis_matrices['moon'].shape[1]}"
        )
        for k, m in flux_basis_matrices.items():
            print(
                f"[flux-mse prep] {k}: basis shape={m.shape}, "
                f"||A[k]|| range=[{float(np.linalg.norm(m, axis=1).min()):.3g}, "
                f"{float(np.linalg.norm(m, axis=1).max()):.3g}]"
            )
        print(
            f"[flux-mse prep] geom sc_sci: shape={flux_geom_sc_sci.shape}, "
            f"median={float(np.median(flux_geom_sc_sci)):.3g}"
        )
    return (flux_basis_matrices, flux_geom_sc_sci, flux_pixel_weight,
            calib_amplitude_weights)


@dataclass
class EnsembleArtifacts:
    """Combined artifacts of a full ensemble train run."""

    seeds: list
    members: list
    mlp_artifacts: dict
    per_seed_test_metrics: pd.DataFrame
    seed_std_rmse: float
    ensemble_stderr: float


class Trainer:
    """Orchestrates the ensemble training loop.

    Usage::

        trainer = Trainer(cfg=default_dual_group_config)
        artifacts = trainer.run_ensemble(
            filtered_triplet, compressors, group_indices, geom_kwargs,
            input_fits_for_basis=..., n_moon_knots=..., n_zodi_knots=...,
        )
    """

    #: Required config keys.  ``_shared_train_kwargs`` and ``run_ensemble`` read
    #: them.  Keep in sync when adding a key.
    _CONSUMED_CFG_KEYS = frozenset({
        "name", "ensemble_seeds",
        "n_epochs", "batch_size", "lr", "weight_decay", "patience",
        "encoder_dims", "ctx_dims", "trunk_dims", "head_dim",
        "zodi_head_extra_dims", "continuum_head_extra_dims",
        "continuum_branch_dims", "moon_zodi_coupling_dims",
        "moon_zodi_ctx_restriction", "zodi_ctx_restriction",
        "continuum_ctx_restriction", "alpha_ctx_features",
        "blend_init_alpha", "alpha_lr_mult",
        "moon_group_weight", "zodi_group_weight", "continuum_group_weight",
        "mesospheric_group_weight", "ionospheric_group_weight",
        "coef_err_sigma_floor_rel", "flux_mse_groups",
        "flux_amp_lambda", "flux_amp_floor_frac",
        "flux_pixel_weighting", "flux_pixel_weight_floor_frac",
    })

    # Keys the trainer reads but does not require: when one is absent, the
    # default of the trainer applies.
    _OPTIONAL_CFG_KEYS = frozenset({
        "ensemble_workers", "ensemble_start_method", "group_weight_overrides",
        "isolated_branches", "isolated_branch_inputs", "fixed_blend_alpha", "iono_ctx_groups",
        "iono_head_groups", "iono_head_scores",
        "moon_down_amp_free", "moon_down_amp_rule", "moon_down_alt_deg",
        "moon_down_frac_max", "moon_down_ratio_transfer",
        "zodi_ceiling_rule", "zodi_ceiling_amp_free",
        "zodi_ceiling_gate_frac", "zodi_ceiling_snap_frac",
    })

    def __init__(self, cfg=None):
        self.cfg = dict(cfg) if cfg is not None else dict(default_dual_group_config)
        # Warn about keys the Trainer does not read: editing one of them would
        # have no effect.
        _ignored = sorted(set(self.cfg) - self._CONSUMED_CFG_KEYS
                          - self._OPTIONAL_CFG_KEYS)
        if _ignored:
            print(
                f"[Trainer] WARNING: {len(_ignored)} config key(s) are NOT read by "
                f"the trainer and will have no effect on this run:\n"
                f"           {', '.join(_ignored)}\n"
                f"           Remove them, or check the spelling if you meant to "
                f"change behaviour."
            )
        _missing = sorted(self._CONSUMED_CFG_KEYS
                          - {"name", "ensemble_seeds"} - set(self.cfg))
        if _missing:
            raise KeyError(
                f"Trainer cfg is missing required key(s): {', '.join(_missing)}. "
                f"Start from lvmskyml.prediction.trainer.default_dual_group_config.")

    def _shared_train_kwargs(self, *, flux_basis_matrices, flux_geom_sc_sci,
                             flux_pixel_weight=None,
                             calib_amplitude_weights=None,
                             ):
        c = self.cfg
        return dict(
            n_epochs=int(c["n_epochs"]),
            batch_size=int(c["batch_size"]),
            lr=float(c["lr"]),
            encoder_dims=tuple(int(v) for v in c["encoder_dims"]),
            ctx_dims=tuple(int(v) for v in c["ctx_dims"]),
            trunk_dims=tuple(int(v) for v in c["trunk_dims"]),
            head_dim=as_head_dim(c["head_dim"]),
            zodi_head_extra_dims=tuple(int(v) for v in c["zodi_head_extra_dims"]),
            continuum_head_extra_dims=tuple(int(v) for v in c["continuum_head_extra_dims"]),
            continuum_branch_dims=tuple(int(v) for v in c["continuum_branch_dims"]),
            moon_zodi_ctx_restriction=c["moon_zodi_ctx_restriction"],
            moon_zodi_coupling_dims=tuple(int(v) for v in c["moon_zodi_coupling_dims"]),
            isolated_branches=c.get("isolated_branches"),
            isolated_branch_inputs=tuple(c.get("isolated_branch_inputs", ())),
            fixed_blend_alpha=c.get("fixed_blend_alpha"),
            iono_ctx_groups=c.get("iono_ctx_groups"),
            iono_head_groups=tuple(c.get("iono_head_groups", ())),
            iono_head_scores=tuple(c.get("iono_head_scores", ())),
            blend_init_alpha=(dict(c["blend_init_alpha"])
                              if isinstance(c["blend_init_alpha"], Mapping)
                              else float(c["blend_init_alpha"])),
            alpha_lr_mult=float(c["alpha_lr_mult"]),
            weight_decay=float(c["weight_decay"]),
            patience=int(c["patience"]),
            moon_group_weight=float(c["moon_group_weight"]),
            zodi_group_weight=float(c["zodi_group_weight"]),
            continuum_group_weight=float(c["continuum_group_weight"]),
            mesospheric_group_weight=float(c["mesospheric_group_weight"]),
            ionospheric_group_weight=float(c["ionospheric_group_weight"]),
            group_weight_overrides=dict(c.get("group_weight_overrides") or {}),
            coef_err_sigma_floor_rel=c["coef_err_sigma_floor_rel"],
            zodi_ctx_restriction=c["zodi_ctx_restriction"],
            continuum_ctx_restriction=c["continuum_ctx_restriction"],
            alpha_ctx_features=c["alpha_ctx_features"],
            flux_mse_groups=tuple(c.get("flux_mse_groups", ())),

            flux_amp_lambda=(dict(c["flux_amp_lambda"])
                             if isinstance(c["flux_amp_lambda"], dict)
                             else float(c["flux_amp_lambda"])),
            flux_amp_floor_frac=float(c["flux_amp_floor_frac"]),
            flux_basis_matrices=flux_basis_matrices,
            flux_geom_sc_sci=flux_geom_sc_sci,
            flux_pixel_weight=flux_pixel_weight,
            calib_amplitude_weights=calib_amplitude_weights,
            moon_down_amp_free=bool(c.get("moon_down_amp_free", True)),
            moon_down_amp_rule=bool(c.get("moon_down_amp_rule", True)),
            moon_down_alt_deg=float(c.get("moon_down_alt_deg",
                                          MOON_DOWN_ALT_DEG)),
            moon_down_frac_max=float(c.get("moon_down_frac_max",
                                           MOON_DOWN_FRAC_MAX)),
            moon_down_ratio_transfer=bool(
                c.get("moon_down_ratio_transfer", True)),
            zodi_ceiling_rule=bool(c.get("zodi_ceiling_rule", True)),
            zodi_ceiling_amp_free=bool(c.get("zodi_ceiling_amp_free", False)),
            zodi_ceiling_gate_frac=float(c.get("zodi_ceiling_gate_frac",
                                               ZODI_CEILING_GATE_FRAC)),
            zodi_ceiling_snap_frac=float(c.get("zodi_ceiling_snap_frac",
                                               ZODI_CEILING_SNAP_FRAC)),
        )

    def run_ensemble(
        self,
        filtered_triplet,
        compressors,
        group_indices,
        geom_kwargs,
        *,
        input_fits_for_basis,
        input_fits_flux=None,
        n_moon_knots,
        n_zodi_knots,
        train_row_mask=None,
        verbose=True,
    ):
        """Fit the full seed ensemble, assemble artifacts, report per-seed metrics."""

        seeds = tuple(int(s) for s in self.cfg["ensemble_seeds"])
        if verbose:
            print(
                f"=== Training compressed dual-encoder group-head MLP "
                f"({len(seeds)}-seed ensemble default) ==="
            )
            print(self.cfg)

        flux_basis_matrices = None
        flux_geom_sc_sci = None
        flux_pixel_weight = None
        calib_amplitude_weights = None
        if self.cfg.get("flux_mse_groups"):
            # Pixel weighting needs the full stack.  Without it the loss uses
            # the unweighted mean over pixels.
            _want_w = bool(self.cfg.get("flux_pixel_weighting", True))
            if _want_w and not input_fits_flux:
                print("  [flux-mse] flux_pixel_weighting is on but "
                      "input_fits_flux was not given; pixels stay unweighted "
                      "(pass input_fits_flux to enable it).")
            (flux_basis_matrices, flux_geom_sc_sci, flux_pixel_weight,
             calib_amplitude_weights) = _precompute_flux_basis_and_geometry(
                filtered_triplet=filtered_triplet,
                compress_geom_kwargs=geom_kwargs,
                input_fits_for_basis=input_fits_for_basis,
                n_moon_knots=n_moon_knots,
                n_zodi_knots=n_zodi_knots,
                group_indices=group_indices,
                input_fits_flux=(input_fits_flux if _want_w else None),
                pixel_weight_floor_frac=float(
                    self.cfg.get("flux_pixel_weight_floor_frac", 0.05)),
                verbose=verbose,
            )

        shared = self._shared_train_kwargs(
            flux_basis_matrices=flux_basis_matrices,
            flux_geom_sc_sci=flux_geom_sc_sci,
            flux_pixel_weight=flux_pixel_weight,
            calib_amplitude_weights=calib_amplitude_weights,
        )
        split_for_members = (
            filtered_triplet["compress_train_idx"],
            filtered_triplet["compress_val_idx"],
            filtered_triplet["compress_test_idx"],
        )
        # Members are independent given their seed, so they can train
        # concurrently.  On one GPU the gain is less than linear in the number
        # of workers.
        _n_workers = max(1, int(self.cfg.get("ensemble_workers", 1)))
        members = []
        if _n_workers > 1 and len(seeds) > 1:
            # Start method 'spawn': 'fork' breaks the worker once the parent
            # has used MPS or CUDA.  Spawn costs one pickle of the shared arrays
            # per worker, done once by the initializer.
            #
            # Spawn re-imports the caller's __main__, so a script needs the
            # usual `if __name__ == "__main__":` guard.
            # `ensemble_start_method` overrides the method.
            import multiprocessing as _mp
            from concurrent.futures import ProcessPoolExecutor, as_completed
            _method = str(self.cfg.get("ensemble_start_method", "spawn"))
            _payload = {
                'filtered_triplet': filtered_triplet,
                'compressors': compressors,
                'group_indices': group_indices,
                'geom_kwargs': geom_kwargs,
                'split_indices': split_for_members,
                'train_row_mask': train_row_mask,
                'shared': shared,
            }
            _n_workers = min(_n_workers, len(seeds))
            if verbose:
                print(f"\n--- Training {len(seeds)} members on {_n_workers} "
                      f"worker process(es) via {_method}; per-member logs "
                      f"interleave ---")
            _by_seed = {}
            with ProcessPoolExecutor(
                    max_workers=_n_workers,
                    mp_context=_mp.get_context(_method),
                    initializer=_ensemble_worker_init,
                    initargs=(_payload,)) as _pool:
                _futs = {_pool.submit(_ensemble_worker_run, int(s)): int(s)
                         for s in seeds}
                for _fut in as_completed(_futs):
                    try:
                        _s, _m = _fut.result()
                    except Exception as _exc:
                        raise RuntimeError(
                            f"ensemble worker failed ({type(_exc).__name__}: "
                            f"{_exc}). With start method {_method!r}: 'spawn' "
                            f"needs a script caller to guard its top level "
                            f"with `if __name__ == \"__main__\":`, and 'fork' "
                            f"breaks once the parent has touched MPS/CUDA. "
                            f"Set ensemble_workers=1 to train sequentially."
                        ) from _exc
                    _by_seed[_s] = _m
                    if verbose:
                        print(f"  [ensemble] seed {_s} done "
                              f"({len(_by_seed)}/{len(seeds)})")
            # Restore the requested order: as_completed yields by finish time,
            # and the members must stay aligned with the list of seeds.
            _dev = _select_torch_device()
            members = [_member_to_device(_by_seed[int(s)], _dev) for s in seeds]
        else:
            for seed in seeds:
                if verbose:
                    print(f"\n--- Ensemble member seed={seed} ---")
                member = train_compressed_group_mlp(
                    filtered_triplet, compressors, group_indices, geom_kwargs,
                    split_indices=split_for_members,
                    seed=int(seed),
                    train_row_mask=train_row_mask,
                    **shared,
                )
                members.append(member)

        first = members[0]
        mlp_artifacts = {
            "is_ensemble": True,
            "seeds": list(seeds),
            "members": members,
            "compressors": first["compressors"],
            "coef_upper_bound": first["coef_upper_bound"],
            "geom_kwargs": first["geom_kwargs"],
            "group_indices": first["group_indices"],
            "score_slices": first["score_slices"],
            "group_score_dims": first["group_score_dims"],
            "n_input_score": first["n_input_score"],
            "coef_names": first["coef_names"],
            "ctx_names": first["ctx_names"],
            "zodi_correction": first.get("zodi_correction", "none"),
            "sky_extinction": first.get("sky_extinction", "drp"),
            "ctx_geometry_version": int(first.get("ctx_geometry_version", 1)),
            "train_idx": first["train_idx"],
            "val_idx": first["val_idx"],
            "test_idx": first["test_idx"],
            "config": first["config"],
            "best_epochs": [int(m["best_epoch"]) for m in members],
            "best_val_losses": [float(m["best_val_loss"]) for m in members],
        }
        if verbose:
            print(
                f"\nEnsemble assembled: {len(members)} members, "
                f"best_epochs={mlp_artifacts['best_epochs']}, "
                f"best_val_losses={[f'{v:.5f}' for v in mlp_artifacts['best_val_losses']]}"
            )

        per_seed_df, seed_std, stderr = self._report_test_metrics(
            filtered_triplet, mlp_artifacts, group_indices, verbose=verbose,
        )
        return EnsembleArtifacts(
            seeds=list(seeds),
            members=members,
            mlp_artifacts=mlp_artifacts,
            per_seed_test_metrics=per_seed_df,
            seed_std_rmse=seed_std,
            ensemble_stderr=stderr,
        )

    def _report_test_metrics(self, filtered_triplet, mlp_artifacts, group_indices, verbose=True):
        test_idx = np.asarray(mlp_artifacts["test_idx"], dtype=int)
        coef_near = np.asarray(filtered_triplet["coef_near"], dtype=np.float32)
        coef_far = np.asarray(filtered_triplet["coef_far"], dtype=np.float32)
        coef_sci = np.asarray(filtered_triplet["coef_sci"], dtype=np.float32)
        ctx_near = np.asarray(filtered_triplet["ctx_near"], dtype=np.float32)
        ctx_far = np.asarray(filtered_triplet["ctx_far"], dtype=np.float32)
        ctx_sci = np.asarray(filtered_triplet["ctx_sci"], dtype=np.float32)
        coef_err_sci = np.asarray(
            filtered_triplet.get("coef_err_sci", np.full_like(coef_sci, np.nan)),
            dtype=np.float32,
        )
        y_te = coef_sci[test_idx]
        sig_te = coef_err_sci[test_idx]
        floor_te = dict(DEFAULT_COEF_ERR_SIGMA_FLOOR_BY_GROUP)

        coef_pred_det = predict_sci_coefficients_default(
            mlp_artifacts,
            coef_near_phys=coef_near[test_idx],
            coef_far_phys=coef_far[test_idx],
            ctx_near_phys=ctx_near[test_idx],
            ctx_far_phys=ctx_far[test_idx],
            ctx_sci_phys=ctx_sci[test_idx],
        ).astype(np.float32)

        rows = []
        for seed, member in zip(mlp_artifacts["seeds"], mlp_artifacts["members"]):
            pred_seed = predict_sci_coefficients_default(
                member,
                coef_near_phys=coef_near[test_idx],
                coef_far_phys=coef_far[test_idx],
                ctx_near_phys=ctx_near[test_idx],
                ctx_far_phys=ctx_far[test_idx],
                ctx_sci_phys=ctx_sci[test_idx],
            ).astype(np.float32)
            rows.append({
                "variant": f"seed={seed}",
                **metric_row(y_te, pred_seed, f"seed={seed}",
                             sigma=sig_te, group_indices=group_indices,
                             floor_by_group=floor_te),
            })
        rows.append({
            "variant": f"{len(mlp_artifacts['members'])}-seed ensemble (default)",
            **metric_row(y_te, coef_pred_det, "ensemble",
                         sigma=sig_te, group_indices=group_indices,
                         floor_by_group=floor_te),
        })
        df = pd.DataFrame(rows)
        if verbose:
            print(
                f"\nPer-seed and ensemble test metrics on the night-held-out split "
                f"(n_test = {test_idx.size} rows):"
            )
            print(df.to_string(index=False, float_format=lambda v: f"{v:.6g}"))
        per_seed_rmse = np.array([r["mean_eRMSE"] for r in rows[:len(mlp_artifacts["members"])]])
        seed_std = float(np.std(per_seed_rmse, ddof=1))
        ensemble_rmse = float(df.iloc[-1]["mean_eRMSE"])
        stderr = seed_std / (len(mlp_artifacts["members"]) ** 0.5)
        if verbose:
            print(
                f"\nSeed-to-seed test mean_eRMSE std: {seed_std:.3f}  "
                f"(single-seed noise scale on this dataset)"
            )
            print(
                f"Ensemble-mean stderr = std/sqrt(N={len(mlp_artifacts['members'])}) = "
                f"{stderr:.3f}  (~{100.0 * stderr / max(ensemble_rmse, 1e-30):.1f}% of "
                f"ensemble mean_eRMSE {ensemble_rmse:.3f})."
            )
        return df, seed_std, stderr


__all__ = [
    "DEFAULT_COEF_ERR_SIGMA_FLOOR_BY_GROUP",
    "EnsembleArtifacts",
    "Trainer",
    "default_dual_group_config",
    "predict_sci_coefficients_default",
    "train_compressed_group_mlp",
]
