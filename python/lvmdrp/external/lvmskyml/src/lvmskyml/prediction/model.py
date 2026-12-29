"""Symmetric dual-encoder group-head MLP for sky-coefficient transfer.

Maps the two sky arms' decomposition coefficients plus per-arm observing
context onto the science arm's coefficients.

Forward path
------------
1.  ``sky_encoder`` -- one shared MLP applied to each arm's ``(score, ctx)``
    concatenation, so the two arms are treated symmetrically.
2.  The two arm embeddings are combined as ``(mean, diff, |diff|)``.  ``diff``
    carries the near/far disagreement, the direct evidence of how much the sky
    varies across the field; ``|diff|`` lets the trunk use its magnitude
    without its sign.
3.  ``ctx_encoder`` embeds the science-arm context; ``trunk`` fuses all four.
4.  One head per coefficient group (moon, zodi, continuum, mesospheric, ...)
    emits signed score-space predictions from the trunk output.
5.  Each group's prediction is added to a blend of the two arms' own scores,
    ``alpha * near + (1 - alpha) * far``.  For ``moon``, ``zodi`` and
    ``continuum`` alpha is per-row, ``sigmoid`` of a linear function of a few
    context features; the other groups use a learned scalar.
6.  ``zodi`` and ``continuum`` are predicted by isolated branches fed only
    physically motivated context subsets, so that they do not depend on the
    full context vector.
7.  ``moon`` and ``zodi`` are coupled: a shared branch over the moon-scatter
    plus zodi-geometry context produces a latent, projected additively into
    both heads by zero-initialised linear maps.  It gives the moon head, which
    sits on the shared trunk, a direct view of that restricted context.
"""

from __future__ import annotations

from collections.abc import Sequence, Mapping

import numpy as np
import torch
import torch.nn as nn


def _make_mlp(in_dim: int, dims: Sequence[int]) -> nn.Module:
    layers: list[nn.Module] = []
    d0 = int(in_dim)
    for d1 in dims:
        d1 = int(d1)
        layers += [nn.Linear(d0, d1), nn.LayerNorm(d1), nn.GELU()]
        d0 = d1
    return nn.Sequential(*layers) if layers else nn.Identity()


def as_head_dim(head_dim):
    """An int for every group, or a {group: int} mapping whose 'default' covers the rest."""
    if isinstance(head_dim, Mapping):
        return {str(g): int(v) for g, v in head_dim.items()}
    return int(head_dim)


def head_dim_for(head_dim, group: str) -> int:
    if isinstance(head_dim, Mapping):
        return int(head_dim.get(group, head_dim['default']))
    return int(head_dim)


def _make_shared_head(in_dim: int, head_dim: int, n_out: int) -> nn.Module:
    """trunk_out -> head_dim -> n_out with a single GELU between."""
    return nn.Sequential(
        nn.Linear(int(in_dim), int(head_dim)),
        nn.GELU(),
        nn.Linear(int(head_dim), int(n_out)),
    )


def _make_isolated_head(in_dim: int, extra_dims: Sequence[int], n_out: int) -> nn.Module:
    """hidden_b -> [extra_dims...] -> n_out with GELU between (empty extras = plain Linear)."""
    extras = tuple(int(v) for v in extra_dims)
    if not extras:
        return nn.Linear(int(in_dim), int(n_out))
    layers: list[nn.Module] = []
    d0 = int(in_dim)
    for d1 in extras:
        layers += [nn.Linear(d0, d1), nn.GELU()]
        d0 = d1
    layers += [nn.Linear(d0, int(n_out))]
    return nn.Sequential(*layers)


def _resolve_ctx_indices(ctx_names, want, purpose):
    """Return the ordered list of ctx indices whose lowercased name is in ``want``.

    Raises if none match: the context columns then do not fit the requested
    restriction.
    """
    ctx_names_lower = [str(n).strip().lower() for n in ctx_names]
    want_lower = [str(x).strip().lower() for x in want]
    idx = [i for i, n in enumerate(ctx_names_lower) if n in want_lower]
    missing = [w for w in want_lower if w not in ctx_names_lower]
    if len(idx) == 0:
        raise ValueError(
            f"{purpose}: none of the requested features {want_lower!r} are "
            f"in ctx_names."
        )
    if missing:
        print(f"{purpose}: missing features {missing!r} (they will be skipped).")
    return idx, tuple(ctx_names_lower[i] for i in idx)


def _shared_ctx_indices(ctx_names, iono_ctx_groups, isolated_branches):
    """ctx columns the encoders, trunk and non-listed branches see: all, or all but ``iono_*`` when routed."""
    if iono_ctx_groups is None:
        return list(range(len(ctx_names)))
    shared = [i for i, n in enumerate(ctx_names) if not n.startswith("iono_")]
    if len(shared) == len(ctx_names):
        raise ValueError("iono_ctx_groups is set but ctx_names has no iono_* columns.")
    unknown = [g for g in iono_ctx_groups if g not in isolated_branches]
    if unknown:
        raise ValueError(f"iono_ctx_groups must be isolated branches; got {unknown}")
    return shared


class DualEncoderGroupHeadMLPCompressed(nn.Module):
    """Dual-encoder group-head MLP on compressed scores; the module docstring describes the forward path."""

    # Groups with context-dependent alpha.
    _ALPHA_CTX_GROUPS: tuple[str, ...] = ("moon", "zodi", "continuum")

    def __init__(
        self,
        *,
        n_score: int,
        n_ctx: int,
        group_score_dims: dict[str, int],
        ctx_names: Sequence[str],
        encoder_dims: tuple[int, ...] = (768, 384),
        ctx_dims: tuple[int, ...] = (96,),
        trunk_dims: tuple[int, ...] = (320, 160),
        head_dim: int | Mapping[str, int] = 192,
        zodi_head_extra_dims: tuple[int, ...] = (32,),
        continuum_head_extra_dims: tuple[int, ...] = (64,),
        continuum_branch_dims: tuple[int, ...] = (128, 64),
        blend_init_alpha: float | Mapping[str, float] = 0.7,
        alpha_ctx_features: Sequence[str] = ("moon_up_smooth", "ecl_beta_deg", "airmass"),
        zodi_ctx_restriction: Sequence[str] = (),
        continuum_ctx_restriction: Sequence[str] = (),
        moon_zodi_ctx_restriction: Sequence[str] = (),
        moon_zodi_coupling_dims: tuple[int, ...] = (64, 32),
        isolated_branches: Mapping[str, Sequence[int]] | None = None,
        isolated_branch_inputs: Sequence[str] = (),
        fixed_blend_alpha: Mapping[str, float] | None = None,
        iono_ctx_groups: Sequence[str] | None = None,
        iono_head_groups: Sequence[str] = (),
        iono_head_scores: Sequence[str] = (),
    ) -> None:
        super().__init__()
        if not zodi_ctx_restriction:
            raise ValueError("zodi_ctx_restriction must be non-empty for the deployed model.")
        if not continuum_ctx_restriction:
            raise ValueError("continuum_ctx_restriction must be non-empty for the deployed model.")
        if not moon_zodi_ctx_restriction:
            raise ValueError("moon_zodi_ctx_restriction must be non-empty for the deployed model.")
        if not alpha_ctx_features:
            raise ValueError("alpha_ctx_features must be non-empty for the deployed model.")

        self.ctx_names = tuple(str(n).strip().lower() for n in ctx_names)
        self.group_score_dims = dict(group_score_dims)

        # Cumulative offsets track how compress_coefs_to_scores concatenates the per-group score blocks.
        _offsets = np.cumsum([0] + [int(group_score_dims[g]) for g in group_score_dims])
        self._score_offsets = {
            g: (int(_offsets[i]), int(_offsets[i + 1]))
            for i, g in enumerate(group_score_dims)
        }

        # ---- Ionospheric-context routing (optional, off by default) -----------
        # ``iono_ctx_groups=None``: every path sees every ctx column.  A tuple of isolated-branch groups: only
        # those branches see the ``iono_*`` columns; encoders, trunk and all other branches see the rest.
        self.iono_ctx_groups = None if iono_ctx_groups is None else tuple(str(g) for g in iono_ctx_groups)
        shared_idx = _shared_ctx_indices(self.ctx_names, self.iono_ctx_groups, isolated_branches or {})
        # Not persistent: derived from ctx_names, so a state dict without it loads strictly.
        self.register_buffer("shared_ctx_idx", torch.tensor(shared_idx, dtype=torch.long), persistent=False)
        n_shared = len(shared_idx)

        # ---- Encoders + trunk -------------------------------------------------
        self.sky_encoder = _make_mlp(int(n_score) + n_shared, encoder_dims)
        sky_embed_dim = int(encoder_dims[-1])

        self.ctx_encoder = _make_mlp(n_shared, ctx_dims)
        ctx_embed_dim = int(ctx_dims[-1]) if len(ctx_dims) > 0 else n_shared

        fusion_in = 3 * sky_embed_dim + ctx_embed_dim
        self.trunk = _make_mlp(fusion_in, trunk_dims)
        trunk_out = int(trunk_dims[-1]) if len(trunk_dims) > 0 else fusion_in

        # ---- Shared-trunk heads (one per group) -------------------------------
        # Groups in ``isolated_branches`` get no trunk head (see the branch block below).
        self.isolated_branches = {str(g): tuple(int(v) for v in d) for g, d in (isolated_branches or {}).items()}
        # Direct inputs of line heads (optional, off by default).  The trunk heads of ``iono_head_groups`` read,
        # beside the trunk output, the ``iono_*`` ctx columns of the three telescopes and the SkyNear / SkyFar
        # scores of the ``iono_head_scores`` groups.
        self.iono_head_groups = tuple(str(g) for g in iono_head_groups)
        self.iono_head_scores = tuple(str(g) for g in iono_head_scores)
        iono_idx = [i for i, n in enumerate(self.ctx_names) if n.startswith("iono_")]
        bad = [g for g in self.iono_head_groups
               if g not in group_score_dims or g in self.isolated_branches or g in ("moon", "zodi", "continuum")]
        if bad or (self.iono_head_groups and (not iono_idx or self.iono_ctx_groups is not None)):
            raise ValueError(f"iono_head_groups needs iono_* ctx columns seen by every path, and trunk-head groups "
                             f"other than moon; got {self.iono_head_groups}")
        if self.iono_head_scores and (not self.iono_head_groups
                                      or any(g not in group_score_dims for g in self.iono_head_scores)):
            raise ValueError(f"iono_head_scores needs iono_head_groups and existing groups; got {self.iono_head_scores}")
        # Not persistent: derived from ctx_names, so a state dict without it loads strictly.
        self.register_buffer("iono_ctx_idx", torch.tensor(iono_idx, dtype=torch.long), persistent=False)
        n_direct = 3 * len(iono_idx) + 2 * sum(int(group_score_dims[g]) for g in self.iono_head_scores)
        self.heads = nn.ModuleDict({
            g: _make_shared_head(trunk_out + (n_direct if g in self.iono_head_groups else 0),
                                 head_dim_for(head_dim, g), int(n_g))
            for g, n_g in group_score_dims.items() if g not in self.isolated_branches
        })

        # ---- Per-group learnable blend alpha (direct parametrization) --------
        #
        # `blend_init_alpha` is a scalar for every group, or a mapping giving
        # per-group values (missing groups take the mapping's 'default', else
        # 0.7).  0.5 is the equal-weight mean of the two arms; larger values
        # favour the near arm.
        self.blend_alpha_eps = 1e-3
        _clip = lambda a: float(np.clip(float(a), self.blend_alpha_eps,
                                        1 - self.blend_alpha_eps))
        if isinstance(blend_init_alpha, Mapping):
            _dflt = _clip(blend_init_alpha.get("default", 0.7))
            _init_by_group = {str(g): _clip(blend_init_alpha.get(g, _dflt))
                              for g in group_score_dims}
        else:
            _a = _clip(blend_init_alpha)
            _init_by_group = {str(g): _a for g in group_score_dims}
        self.blend_init_alpha_by_group = dict(_init_by_group)
        _logit = lambda a: float(np.log(a / (1.0 - a)))
        self.blend_alpha_direct = nn.ParameterDict({
            str(g): nn.Parameter(torch.tensor(_init_by_group[str(g)]))
            for g in group_score_dims
        })
        # Optional fixed blend weights (off by default): the forward pass uses the
        # given alpha exactly, and the group's parameter is frozen at its clipped value.
        self.fixed_blend_alpha = {str(g): float(a) for g, a in (fixed_blend_alpha or {}).items()}
        for g, a in self.fixed_blend_alpha.items():
            with torch.no_grad():
                self.blend_alpha_direct[g].fill_(_clip(a))
            self.blend_alpha_direct[g].requires_grad_(False)

        # ---- Context-dependent alpha for the anisotropic groups --------------
        idx, self.alpha_ctx_features = _resolve_ctx_indices(
            ctx_names, alpha_ctx_features, "alpha_ctx_features")
        self.register_buffer("alpha_ctx_idx", torch.tensor(idx, dtype=torch.long))
        _alpha_groups = tuple(g for g in self._ALPHA_CTX_GROUPS if g in group_score_dims)
        self.alpha_ctx_groups = _alpha_groups
        # alpha interpolates between the scores of the two arms.  It reads the
        # science context only.
        self.alpha_predictors = nn.ModuleDict({
            g: nn.Linear(len(idx), 1) for g in _alpha_groups
        })
        # Zero the weights and set the bias so that sigmoid(bias) equals the
        # group's own init_alpha at the start of training.
        with torch.no_grad():
            for _g, _p in self.alpha_predictors.items():
                _p.weight.zero_()
                _p.bias.fill_(_logit(_init_by_group[str(_g)]))
        print(
            f"DualEncoderGroupHeadMLPCompressed: context-dependent alpha active, "
            f"features = {self.alpha_ctx_features}, groups = {self.alpha_ctx_groups}."
        )

        # ---- Isolated zodi branch --------------------------------------------
        z_idx, self.zodi_ctx_restriction = _resolve_ctx_indices(
            ctx_names, zodi_ctx_restriction, "zodi_ctx_restriction")
        self.register_buffer("zodi_ctx_idx", torch.tensor(z_idx, dtype=torch.long))
        n_zodi_score = int(group_score_dims["zodi"])
        zodi_in = 3 * len(z_idx) + 2 * n_zodi_score
        # The hidden dims are part of the state-dict layout of saved ensembles.
        _z_hidden_a, _z_hidden_b = 64, 32
        self.zodi_branch = nn.Sequential(
            nn.Linear(zodi_in, _z_hidden_a),
            nn.LayerNorm(_z_hidden_a), nn.GELU(),
            nn.Linear(_z_hidden_a, _z_hidden_b),
            nn.LayerNorm(_z_hidden_b), nn.GELU(),
        )
        self.zodi_head_isolated = _make_isolated_head(_z_hidden_b, zodi_head_extra_dims, n_zodi_score)
        print(
            f"DualEncoderGroupHeadMLPCompressed: isolated zodi branch active, "
            f"ctx features = {self.zodi_ctx_restriction}, n_score={n_zodi_score}, "
            f"head input dim={zodi_in}, zodi_head_extra_dims={tuple(zodi_head_extra_dims)}."
        )

        # ---- Isolated continuum branch ---------------------------------------
        c_idx, self.continuum_ctx_restriction = _resolve_ctx_indices(
            ctx_names, continuum_ctx_restriction, "continuum_ctx_restriction")
        self.register_buffer("continuum_ctx_idx", torch.tensor(c_idx, dtype=torch.long))
        n_c_score = int(group_score_dims["continuum"])
        c_in = 3 * len(c_idx) + 2 * n_c_score
        _cb_dims = tuple(int(v) for v in continuum_branch_dims)
        if len(_cb_dims) != 2:
            raise ValueError(f"continuum_branch_dims must be a 2-tuple; got {_cb_dims!r}.")
        _c_hidden_a, _c_hidden_b = _cb_dims
        self.continuum_branch = nn.Sequential(
            nn.Linear(c_in, _c_hidden_a),
            nn.LayerNorm(_c_hidden_a), nn.GELU(),
            nn.Linear(_c_hidden_a, _c_hidden_b),
            nn.LayerNorm(_c_hidden_b), nn.GELU(),
        )
        self.continuum_head_isolated = _make_isolated_head(
            _c_hidden_b, continuum_head_extra_dims, n_c_score)
        print(
            f"DualEncoderGroupHeadMLPCompressed: isolated continuum branch active, "
            f"ctx features = {self.continuum_ctx_restriction}, n_score={n_c_score}, "
            f"head input dim={c_in}, continuum_branch_dims={_cb_dims}, "
            f"continuum_head_extra_dims={tuple(continuum_head_extra_dims)}."
        )

        # ---- Isolated airglow branches (optional, off by default) -------------
        # One small MLP per listed group, bypassing the trunk: it reads the full
        # sci/near/far context and the near/far scores of the
        # ``isolated_branch_inputs`` groups, and its output is added to the
        # group's own alpha blend exactly like a trunk head's.
        self.isolated_branch_inputs = tuple(str(g) for g in isolated_branch_inputs)
        missing = [g for g in (*self.isolated_branches, *self.isolated_branch_inputs) if g not in group_score_dims]
        if missing or (self.isolated_branches and not self.isolated_branch_inputs):
            raise ValueError(f"isolated branches need known groups and inputs; unknown: {missing}")
        n_branch_score = sum(int(group_score_dims[g]) for g in self.isolated_branch_inputs)
        self.airglow_branches = nn.ModuleDict({
            g: nn.Sequential(_make_mlp(3 * (int(n_ctx) if self._sees_iono(g) else n_shared) + 2 * n_branch_score,
                                       dims),
                             nn.Linear(int(dims[-1]), int(group_score_dims[g])))
            for g, dims in self.isolated_branches.items()
        })

        # ---- Additive moon-zodi coupling ---------------------------------------
        mz_idx, self.moon_zodi_ctx_restriction = _resolve_ctx_indices(
            ctx_names, moon_zodi_ctx_restriction, "moon_zodi_ctx_restriction")
        self.register_buffer("moon_zodi_ctx_idx", torch.tensor(mz_idx, dtype=torch.long))
        n_m = int(group_score_dims["moon"])
        n_z = int(group_score_dims["zodi"])
        mz_in = 3 * len(mz_idx) + 2 * (n_m + n_z)
        _mzc_dims = tuple(int(v) for v in moon_zodi_coupling_dims)
        if len(_mzc_dims) != 2:
            raise ValueError(f"moon_zodi_coupling_dims must be a 2-tuple; got {_mzc_dims!r}.")
        _mzc_hidden_a, _mzc_hidden_b = _mzc_dims
        self.moon_zodi_coupling_branch = nn.Sequential(
            nn.Linear(mz_in, _mzc_hidden_a),
            nn.LayerNorm(_mzc_hidden_a), nn.GELU(),
            nn.Linear(_mzc_hidden_a, _mzc_hidden_b),
            nn.LayerNorm(_mzc_hidden_b), nn.GELU(),
        )
        self.moon_zodi_moon_projector = nn.Linear(_mzc_hidden_b, n_m)
        self.moon_zodi_zodi_projector = nn.Linear(_mzc_hidden_b, n_z)
        # Zero-init projectors: at the start of training the additive contribution is exactly zero.
        with torch.no_grad():
            for _p in (self.moon_zodi_moon_projector, self.moon_zodi_zodi_projector):
                _p.weight.zero_()
                _p.bias.zero_()
        print(
            f"DualEncoderGroupHeadMLPCompressed: additive moon-zodi coupling active, "
            f"ctx features = {self.moon_zodi_ctx_restriction}, n_moon_score={n_m}, "
            f"n_zodi_score={n_z}, branch input dim={mz_in}, coupling_dims={_mzc_dims}, "
            f"projectors zero-init."
        )

    def _sees_iono(self, g):
        return self.iono_ctx_groups is None or g in self.iono_ctx_groups

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        near_score: torch.Tensor,
        far_score: torch.Tensor,
        near_ctx: torch.Tensor,
        far_ctx: torch.Tensor,
        sci_ctx: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        s_near, s_far, s_sci = (c[:, self.shared_ctx_idx] for c in (near_ctx, far_ctx, sci_ctx))
        e_near = self.sky_encoder(torch.cat([near_score, s_near], dim=1))
        e_far = self.sky_encoder(torch.cat([far_score, s_far], dim=1))
        e_mean = 0.5 * (e_near + e_far)
        e_diff = e_near - e_far
        e_absdiff = torch.abs(e_diff)
        e_ctx = self.ctx_encoder(s_sci)

        h = self.trunk(torch.cat([e_mean, e_diff, e_absdiff, e_ctx], dim=1))

        # Additive moon-zodi latent, computed once per batch.
        mzctx_sci = sci_ctx[:, self.moon_zodi_ctx_idx]
        mzctx_near = near_ctx[:, self.moon_zodi_ctx_idx]
        mzctx_far = far_ctx[:, self.moon_zodi_ctx_idx]
        lo_m, hi_m = self._score_offsets["moon"]
        lo_z, hi_z = self._score_offsets["zodi"]
        mzin = torch.cat([
            mzctx_sci, mzctx_near, mzctx_far,
            near_score[:, lo_m:hi_m], far_score[:, lo_m:hi_m],
            near_score[:, lo_z:hi_z], far_score[:, lo_z:hi_z],
        ], dim=1)
        mz_latent = self.moon_zodi_coupling_branch(mzin)

        alpha_ctx_sci = sci_ctx[:, self.alpha_ctx_idx]
        branch_scores = [s[:, slice(*self._score_offsets[g])] for s in (near_score, far_score)
                         for g in self.isolated_branch_inputs]
        branch_in = {
            g: torch.cat(([sci_ctx, near_ctx, far_ctx] if self._sees_iono(g) else [s_sci, s_near, s_far])
                         + branch_scores, dim=1)
            for g in self.airglow_branches
        }

        if self.iono_head_groups:  # trunk output plus the direct copies: ionospheric context, listed sky scores
            h_direct = torch.cat([h] + [c[:, self.iono_ctx_idx] for c in (sci_ctx, near_ctx, far_ctx)]
                                 + [s[:, slice(*self._score_offsets[g])] for s in (near_score, far_score)
                                    for g in self.iono_head_scores], dim=1)

        out: dict[str, torch.Tensor] = {}
        for g in self.group_score_dims:
            head = self.heads[g] if g in self.heads else self.airglow_branches[g]
            lo, hi = self._score_offsets[g]
            if g in self.alpha_predictors:
                alpha = torch.sigmoid(self.alpha_predictors[g](alpha_ctx_sci))
                blend = alpha * near_score[:, lo:hi] + (1.0 - alpha) * far_score[:, lo:hi]
            else:
                alpha = self.fixed_blend_alpha.get(g, self.blend_alpha_direct[g])
                blend = alpha * near_score[:, lo:hi] + (1.0 - alpha) * far_score[:, lo:hi]

            if g == "zodi":
                zctx_sci = sci_ctx[:, self.zodi_ctx_idx]
                zctx_near = near_ctx[:, self.zodi_ctx_idx]
                zctx_far = far_ctx[:, self.zodi_ctx_idx]
                zin = torch.cat([
                    zctx_sci, zctx_near, zctx_far,
                    near_score[:, lo:hi], far_score[:, lo:hi],
                ], dim=1)
                z_out = self.zodi_head_isolated(self.zodi_branch(zin))
                z_out = z_out + self.moon_zodi_zodi_projector(mz_latent)
                out[g] = blend + z_out
            elif g == "continuum":
                cctx_sci = sci_ctx[:, self.continuum_ctx_idx]
                cctx_near = near_ctx[:, self.continuum_ctx_idx]
                cctx_far = far_ctx[:, self.continuum_ctx_idx]
                cin = torch.cat([
                    cctx_sci, cctx_near, cctx_far,
                    near_score[:, lo:hi], far_score[:, lo:hi],
                ], dim=1)
                out[g] = blend + self.continuum_head_isolated(self.continuum_branch(cin))
            elif g == "moon":
                head_out = head(h) + self.moon_zodi_moon_projector(mz_latent)
                out[g] = blend + head_out
            elif g in self.airglow_branches:
                out[g] = blend + head(branch_in[g])
            else:
                out[g] = blend + head(h_direct if g in self.iono_head_groups else h)
        return out


__all__ = [
    "DualEncoderGroupHeadMLPCompressed",
]
