import math
from pathlib import Path

import joblib
import torch

from .constants import H_POINTS, PERCENTILES
from .ensemble import EnsembleSWRC
from .model import PINN_SWRC

def _model_config(cfg, n_inputs):
    return {
        "n_inputs"           : n_inputs,
        "hidden_layers"      : cfg["hidden_layers"],
        "dropout"            : cfg["dropout"],
        "activation"         : cfg["activation"],
        "n_h_points"         : int(len(H_POINTS)),
        "n_psd"              : len(cfg["psd_cols"]),
        "n_soil"             : len(cfg["soil_cols"]),
        "use_contact_angle"  : bool(cfg.get("use_contact_angle", False)),
        "contact_angle_deg"  : float(cfg.get("contact_angle_deg", 0.0)),
        "use_bimodal_physics": bool(cfg.get("use_bimodal_physics", True)),
    }

def save_checkpoints(cfg, single_model, ensemble_model, bundle, saved_model_dir):

    saved_model_dir = Path(saved_model_dir)
    saved_model_dir.mkdir(parents=True, exist_ok=True)

    common_meta = {
        "model_config": _model_config(cfg, bundle.n_inputs),
        "scaler_mean" : bundle.scaler_X.mean_,
        "scaler_std"  : bundle.scaler_X.scale_,
        "feature_cols": bundle.input_cols,
        "psd_cols"    : cfg["psd_cols"],
        "h_points"    : H_POINTS,
        "percentiles" : PERCENTILES,
        "lambda2"     : cfg["lambda2"],
    }

    single_path   = saved_model_dir / "pinn_swrc.pt"
    ensemble_path = saved_model_dir / "pinn_swrc_ensemble.pt"
    scaler_path   = saved_model_dir / "scaler_X_swrc.pkl"

    torch.save({"model_state_dict": single_model.state_dict(), **common_meta}, single_path)
    torch.save({
        "ensemble_state_dicts": [m.state_dict() for m in ensemble_model.members],
        "n_members"           : len(ensemble_model.members),

        "ensemble_weights"    : ensemble_model.weights.detach().cpu().tolist(),
        **common_meta,
    }, ensemble_path)
    joblib.dump(bundle.scaler_X, scaler_path)

    print(f"Saved: {single_path}          (member 0)")
    print(f"Saved: {ensemble_path} ({len(ensemble_model.members)} members)")
    print(f"Saved: {scaler_path}")

def _infer_hidden_layers(state_dict):

    layers, i = [], 0
    while f"backbone.{i}.linear.weight" in state_dict:
        layers.append(state_dict[f"backbone.{i}.linear.weight"].shape[0])
        i += 1
    return layers

def build_model_from_config(model_config, device="cpu", state_dict=None, psd_cols=None):

    use_contact = model_config.get("use_contact_angle", False)
    angle       = model_config.get("contact_angle_deg", 0.0)
    cos_theta   = float(math.cos(math.radians(angle))) if use_contact else 1.0

    n_inputs = model_config["n_inputs"]
    n_psd    = model_config.get("n_psd", len(psd_cols) if psd_cols is not None else 10)
    n_soil   = model_config.get("n_soil", n_inputs - n_psd)
    hidden   = (_infer_hidden_layers(state_dict) if state_dict is not None else None) \
               or model_config["hidden_layers"]

    model = PINN_SWRC(
        n_inputs      = n_inputs,
        hidden_layers = hidden,
        dropout       = model_config.get("dropout", 0.1),
        activation    = model_config.get("activation", "SiLU"),
        n_h_points    = model_config.get("n_h_points", int(len(H_POINTS))),
        n_psd         = n_psd,
        n_soil        = n_soil,
        cos_theta     = cos_theta,
        use_bimodal   = model_config.get("use_bimodal_physics", True),
    )
    return model.to(device)

def load_ensemble_model(path, device="cpu"):

    ckpt = torch.load(path, map_location=device, weights_only=False)
    mc   = ckpt["model_config"]
    psd_cols = ckpt.get("psd_cols")
    state_dicts = ckpt.get("ensemble_state_dicts") or [ckpt["model_state_dict"]]
    members = []
    for sd in state_dicts:
        m = build_model_from_config(mc, device, state_dict=sd, psd_cols=psd_cols)
        m.load_state_dict(sd)
        m.eval()
        members.append(m)
    w = ckpt.get("ensemble_weights")
    ensemble = EnsembleSWRC(members, weights=w).to(device)
    ensemble.eval()
    return ensemble, ckpt
