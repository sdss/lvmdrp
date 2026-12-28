"""Serialize / deserialize trained ensembles for inference.

:class:`lvmskyml.prediction.trainer.Trainer` returns an ``EnsembleArtifacts``
dataclass whose ``mlp_artifacts`` dict carries the per-seed torch models, the
RobustScaler instances for scores and context, the per-group compressors, the
mean-bias calibration and the settings that inference needs.  This module
writes them to one ``.pt`` archive and reads them back in the form expected by
:func:`lvmskyml.prediction.trainer.predict_sci_coefficients_default` and
:func:`lvmskyml.prediction.inference.predict_sky_from_minimal_inputs`.

The archive also holds the training history of every member (loss and blend
alpha per epoch, best epoch, best validation loss).  The row indices of the
train / validation / test split are not stored.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Any

import torch

from lvmskyml.prediction.model import DualEncoderGroupHeadMLPCompressed, as_head_dim

# Version 2 holds the constraint-derived amplitude rules.  A version 1 file lacks them and would
# give wrong amplitudes without an error, so it is refused.
FORMAT_VERSION = 2


def _cpu_state_dict(model: torch.nn.Module) -> dict:
    """Detach + move a model state_dict to CPU tensors for portable serialisation."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def save_ensemble(ensemble_artifacts: Mapping[str, Any], out_path: str | Path) -> Path:
    """Persist an ensemble artifact to a single ``.pt`` archive.

    Parameters
    ----------
    ensemble_artifacts:
        The ``mlp_artifacts`` dict produced by :class:`~lvmskyml.prediction.trainer.Trainer`
        (equivalently ``EnsembleArtifacts.mlp_artifacts``).  Must have
        ``is_ensemble=True`` and a ``members`` list.
    out_path:
        Destination file path.  Parent directories are created automatically.

    Returns
    -------
    Path
        The absolute path to the written archive.
    """
    if not ensemble_artifacts.get("is_ensemble", False):
        raise ValueError(
            "save_ensemble expects an ensemble artifact "
            "(is_ensemble=True); got a single-seed artifact.")
    members = ensemble_artifacts["members"]
    if not members:
        raise ValueError("Ensemble has no members to save.")

    first = members[0]
    payload = {
        "format_version": FORMAT_VERSION,
        "config": dict(first["config"]),
        "seeds": list(ensemble_artifacts["seeds"]),
        "member_state_dicts": [_cpu_state_dict(m["model"]) for m in members],
        "score_scaler": first["score_scaler"],
        "ctx_scaler":   first["ctx_scaler"],
        "compressors":  ensemble_artifacts["compressors"],
        # Calibration of member 0, read when "member_jensen_corrections" is absent.
        "jensen_corrections": first["jensen_corrections"],
        # Calibration of each member, fitted from that member's own predictions.
        "member_jensen_corrections": [m["jensen_corrections"] for m in members],
        "coef_upper_bound":   ensemble_artifacts["coef_upper_bound"],
        "geom_kwargs":  ensemble_artifacts["geom_kwargs"],
        "group_indices":    ensemble_artifacts["group_indices"],
        "score_slices":     ensemble_artifacts["score_slices"],
        "group_score_dims": ensemble_artifacts["group_score_dims"],
        "n_input_score":    int(ensemble_artifacts["n_input_score"]),
        "coef_names": list(ensemble_artifacts["coef_names"]),
        "ctx_names":  list(ensemble_artifacts["ctx_names"]),
        # Constraint-derived amplitude rules: fitted objects (R, S, the basis integrals, the column
        # indices).  `config` records only whether each rule was enabled, and
        # `predict_sci_coefficients_default` skips an absent rule without an error.
        "moon_down_amp_rule": first.get("moon_down_amp_rule"),
        "zodi_ceiling_rule":  first.get("zodi_ceiling_rule"),
        # Leinert zodi correction the training targets were anchored with.  Inference must compute
        # zodi_po / moon_frac_po under the same one, or the zodi-ceiling rule uses the wrong scale.
        # Files without the key are "none".
        "zodi_correction": str(ensemble_artifacts.get("zodi_correction", "none")),
        # Extinction convention of the sky medians the ensemble was trained on (stack
        # SKYEXT): "own" = SkyE/SkyW rows at their own airmass, "drp" = at the Science
        # airmass, as the DRP leaves them.  SkyML brings the sky rows of a CFrame to the
        # same convention before the medians.  Files without the key are "drp".
        "sky_extinction": str(ensemble_artifacts.get("sky_extinction", "drp")),
        # Context-geometry version the model was trained on; see
        # lvmskyml.context.observing.CTX_GEOMETRY_VERSION.  Files without it are version 1.
        "ctx_geometry_version": int(ensemble_artifacts.get("ctx_geometry_version", 1)),
        # Training history of each member.  Optional for the loader: it does not affect predictions.
        "member_history": [list(m.get("history") or []) for m in members],
        "member_blend_history": [list(m.get("blend_history") or [])
                                 for m in members],
        # All or nothing: the loader indexes these by member position, so a partly filled list
        # would attach the best epoch of one member to another.
        "best_epochs": ([int(m["best_epoch"]) for m in members]
                        if all(m.get("best_epoch") is not None for m in members)
                        else []),
        "best_val_losses": ([float(m["best_val_loss"]) for m in members]
                            if all(m.get("best_val_loss") is not None
                                   for m in members) else []),
    }
    out_path = Path(out_path).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(out_path))
    print(f"[save_ensemble] wrote {len(members)}-member ensemble to {out_path} "
          f"(format v{FORMAT_VERSION}).")
    return out_path


def register_old_module_names() -> None:
    """Model files store the module name of pickled classes; map the name ``mlp_predictor`` to the modules here."""
    import sys
    from types import ModuleType

    from lvmskyml.prediction import ml_utils, oi6300

    for name, module in (("mlp_predictor", ModuleType("mlp_predictor")), ("mlp_predictor.ml_utils", ml_utils),
                         ("mlp_predictor.oi6300", oi6300)):
        sys.modules.setdefault(name, module)


def _pick_device(explicit: str | None = None) -> str:
    if explicit:
        return str(explicit)
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _build_model_from_config(cfg: Mapping[str, Any], *, n_input_score: int,
                             n_ctx: int, group_score_dims: Mapping[str, int],
                             ctx_names: list[str]) -> DualEncoderGroupHeadMLPCompressed:
    """Reconstruct a model instance with the architecture recorded at training time."""
    return DualEncoderGroupHeadMLPCompressed(
        n_score=int(n_input_score), n_ctx=int(n_ctx),
        group_score_dims=dict(group_score_dims),
        ctx_names=list(ctx_names),
        encoder_dims=tuple(int(v) for v in cfg["encoder_dims"]),
        ctx_dims=tuple(int(v) for v in cfg["ctx_dims"]),
        trunk_dims=tuple(int(v) for v in cfg["trunk_dims"]),
        head_dim=as_head_dim(cfg["head_dim"]),
        zodi_head_extra_dims=tuple(int(v) for v in cfg["zodi_head_extra_dims"]),
        continuum_head_extra_dims=tuple(int(v) for v in cfg["continuum_head_extra_dims"]),
        continuum_branch_dims=tuple(int(v) for v in cfg["continuum_branch_dims"]),
        moon_zodi_coupling_dims=tuple(int(v) for v in cfg["moon_zodi_coupling_dims"]),
        isolated_branches=cfg.get("isolated_branches"),
        isolated_branch_inputs=tuple(cfg.get("isolated_branch_inputs", ())),
        fixed_blend_alpha=cfg.get("fixed_blend_alpha"),
        iono_ctx_groups=cfg.get("iono_ctx_groups"),
        iono_head_groups=tuple(cfg.get("iono_head_groups", ())),
        iono_head_scores=tuple(cfg.get("iono_head_scores", ())),
        # Scalar or per-group mapping, as in training.
        blend_init_alpha=(dict(cfg["blend_init_alpha"])
                          if isinstance(cfg["blend_init_alpha"], Mapping)
                          else float(cfg["blend_init_alpha"])),
        alpha_ctx_features=cfg["alpha_ctx_features"],
        zodi_ctx_restriction=cfg["zodi_ctx_restriction"],
        continuum_ctx_restriction=cfg["continuum_ctx_restriction"],
        moon_zodi_ctx_restriction=cfg["moon_zodi_ctx_restriction"],
    )


def load_ensemble(path: str | Path, *, device: str | None = None,
                  weights_only: bool = False) -> dict:
    """Load an ensemble saved with :func:`save_ensemble`.

    Parameters
    ----------
    path:
        Path to the ``.pt`` archive.
    device:
        Torch device string ('cpu', 'cuda', 'mps').  Defaults to the best
        available device.
    weights_only:
        Passed through to ``torch.load``.  Default False because the payload
        contains custom Python objects (``RobustScaler`` instances, dicts of
        numpy arrays) that ``torch.load(weights_only=True)`` would reject.

    Returns
    -------
    dict
        An ``mlp_artifacts`` dict shaped exactly like the one that
        :class:`~lvmskyml.prediction.trainer.Trainer` returns.  Ready to hand to
        :func:`~lvmskyml.prediction.trainer.predict_sci_coefficients_default`
        or :func:`~lvmskyml.prediction.inference.predict_sky_from_minimal_inputs`.
    """
    dev = _pick_device(device)
    register_old_module_names()
    payload = torch.load(str(Path(path).expanduser()), map_location=dev,
                          weights_only=bool(weights_only))
    fv = int(payload.get("format_version", -1))
    if fv != FORMAT_VERSION:
        _extra = ""
        if fv == FORMAT_VERSION - 1:
            _extra = (
                "  Version %d files do not hold the constraint-derived amplitude "
                "rules (`moon_down_amp_rule`, `zodi_ceiling_rule`); without them "
                "the predicted moon amplitude on dark rows is wrong by a factor "
                "of about 5.  Train the ensemble again." % (FORMAT_VERSION - 1))
        raise ValueError(
            f"Unsupported format_version {fv!r}; expected {FORMAT_VERSION}.{_extra}")

    cfg = dict(payload["config"])
    ctx_names = list(payload["ctx_names"])
    from lvmskyml.context.observing import CTX_GEOMETRY_VERSION as _CGV
    _geo_v = int(payload.get("ctx_geometry_version", 1))
    if _geo_v != _CGV:
        print(f"[load_ensemble] WARNING: this ensemble was trained on context "
              f"geometry v{_geo_v}, but this code computes v{_CGV}. "
              + ("In v1 sun_sep / moon_sep are ICRS separations with the Sun and Moon "
                 "at the solar-system barycentre (moon_sep is then "
                 "180 - solar elongation), and zodi_log10_v uses a barycentric Sun "
                 "longitude. " if _geo_v == 1 else "")
              + "The network gets features that differ from those it was trained "
              "on, so its predictions differ too. Train it again.")
    group_score_dims = dict(payload["group_score_dims"])
    n_input_score = int(payload["n_input_score"])

    members: list[dict] = []
    # Calibration per member.  A file that holds only the calibration of member 0 applies it to
    # every member; its predictions then differ slightly from those of the trained ensemble.
    _n_members = len(payload["member_state_dicts"])
    _member_jc = payload.get("member_jensen_corrections")
    if _member_jc is None or len(_member_jc) != _n_members:
        if _member_jc is not None:
            print(f"[load_ensemble] WARNING: member_jensen_corrections has "
                  f"{len(_member_jc)} entries for {_n_members} members; "
                  f"falling back to the shared copy.")
        else:
            print("[load_ensemble] NOTE: this file holds only the calibration of "
                  "member 0 (`jensen_corrections`); every member will use it. "
                  "Predictions differ slightly from those of the trained "
                  "ensemble. Train it again to have one calibration per member.")
        _member_jc = [payload["jensen_corrections"]] * _n_members
    # The training history is optional and does not affect predictions.
    _hist = payload.get("member_history")
    _bhist = payload.get("member_blend_history")
    if not _hist:
        print("[load_ensemble] NOTE: this file holds no training history; "
              "per-epoch loss curves are unavailable "
              "(predictions are unaffected).")
    _hist = list(_hist) if _hist else [[]] * _n_members
    _bhist = list(_bhist) if _bhist else [[]] * _n_members
    _best_ep = list(payload.get("best_epochs") or [])
    _best_vl = list(payload.get("best_val_losses") or [])
    for _i_member, sd in enumerate(payload["member_state_dicts"]):
        model = _build_model_from_config(
            cfg,
            n_input_score=n_input_score,
            n_ctx=len(ctx_names),
            group_score_dims=group_score_dims,
            ctx_names=ctx_names,
        ).to(dev)
        model.load_state_dict(sd)
        model.eval()
        members.append({
            "model": model,
            "device": dev,
            "score_scaler": payload["score_scaler"],
            "ctx_scaler":   payload["ctx_scaler"],
            "compressors":  payload["compressors"],
            "jensen_corrections": _member_jc[_i_member],
            "moon_down_amp_rule": payload.get("moon_down_amp_rule"),
            "zodi_ceiling_rule":  payload.get("zodi_ceiling_rule"),
            "zodi_correction": str(payload.get("zodi_correction", "none")),
            "sky_extinction": str(payload.get("sky_extinction", "drp")),
            "coef_upper_bound":   payload["coef_upper_bound"],
            "geom_kwargs":  payload["geom_kwargs"],
            "group_indices":    payload["group_indices"],
            "score_slices":     payload["score_slices"],
            "group_score_dims": group_score_dims,
            "n_input_score":    n_input_score,
            "coef_names": list(payload["coef_names"]),
            "ctx_names":  ctx_names,
            "config": cfg,
            "history": _hist[_i_member] if _i_member < len(_hist) else [],
            "blend_history": _bhist[_i_member] if _i_member < len(_bhist) else [],
            "best_epoch": (_best_ep[_i_member]
                           if _i_member < len(_best_ep) else None),
            "best_val_loss": (_best_vl[_i_member]
                              if _i_member < len(_best_vl) else None),
        })

    print(f"[load_ensemble] restored {len(members)}-member ensemble from {path} "
          f"onto device={dev}.")
    return {
        "is_ensemble": True,
        "seeds": list(payload["seeds"]),
        "members": members,
        "compressors":  payload["compressors"],
        "coef_upper_bound":   payload["coef_upper_bound"],
        "geom_kwargs":  payload["geom_kwargs"],
        "group_indices":    payload["group_indices"],
        "score_slices":     payload["score_slices"],
        "group_score_dims": group_score_dims,
        "n_input_score":    n_input_score,
        "coef_names": list(payload["coef_names"]),
        "ctx_names":  ctx_names,
        "config": cfg,
        # Same keys as in the artifacts that the trainer returns.
        "best_epochs": _best_ep,
        "best_val_losses": _best_vl,
        "zodi_correction": str(payload.get("zodi_correction", "none")),
        "sky_extinction": str(payload.get("sky_extinction", "drp")),
        "ctx_geometry_version": _geo_v,
    }


def saved_sky_extinction(path: str | Path) -> str:
    """Extinction convention of the sky medians a saved ensemble was trained on: ``"own"`` or ``"drp"``.

    SkyML needs it before it builds the medians of a CFrame, so it is read without building the models.
    """
    register_old_module_names()
    payload = torch.load(str(Path(path).expanduser()), map_location="cpu", weights_only=False)
    return str(payload.get("sky_extinction", "drp"))


__all__ = ["save_ensemble", "load_ensemble", "saved_sky_extinction", "FORMAT_VERSION"]
