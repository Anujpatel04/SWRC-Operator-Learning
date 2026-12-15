from pathlib import Path

import joblib
import numpy as np
import torch

from .constants import H_POINTS, PERCENTILES
from .ensemble import EnsembleSWRC
from .model import build_model_from_config, model_config_from_cfg

def save_checkpoints(cfg, bundle, ensemble, seeds, *, saved_model_dir,
                     scaler_name="scaler_X_swrc.pkl",
                     ensemble_name="pinn_swrc_ensemble.pt", verbose=True):

    saved_model_dir = Path(saved_model_dir)
    saved_model_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "ensemble_state_dicts": ensemble.state_dicts(),
        "seeds": list(seeds),
        "n_members": len(ensemble),
        "model_config": model_config_from_cfg(cfg, bundle.n_inputs, bundle.n_h),
        "scaler_mean": bundle.scaler.mean_,
        "scaler_std": bundle.scaler.scale_,
        "feature_cols": list(bundle.input_cols),
        "psd_cols": list(cfg["psd_cols"]),
        "h_points": H_POINTS,
        "percentiles": PERCENTILES,
        "lambda2": cfg.get("lambda2", 0.5),
        "lambda_res": cfg.get("lambda_res", 0.3),
    }
    ckpt_path = saved_model_dir / ensemble_name
    torch.save(payload, ckpt_path)

    scaler_path = saved_model_dir / scaler_name
    joblib.dump(bundle.scaler, scaler_path)

    if verbose:
        print(f"    Saved: {ckpt_path}  ({len(ensemble)} members)")
        print(f"    Saved: {scaler_path}")
    return ckpt_path, scaler_path

def load_ensemble_model(path, device="cpu", verbose=True):

    path = Path(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    mc = ckpt["model_config"]

    if "ensemble_state_dicts" in ckpt:
        state_dicts = ckpt["ensemble_state_dicts"]
    elif "model_state_dict" in ckpt:
        state_dicts = [ckpt["model_state_dict"]]
    else:
        raise KeyError(
            "Checkpoint must contain 'ensemble_state_dicts' or 'model_state_dict'. "
            f"Keys found: {list(ckpt.keys())}"
        )

    members = []
    for sd in state_dicts:
        m = build_model_from_config(mc, device=device)
        m.load_state_dict(sd)
        m.eval()
        members.append(m)

    if verbose:
        print(f"    Loaded {len(members)} member(s) from {path}")
        print(f"      n_inputs={mc['n_inputs']} latent_p={mc['latent_p']} "
              f"branch={mc['branch_hidden']} trunk={mc.get('trunk_hidden')}x"
              f"{mc.get('trunk_n_layers')} act={mc['activation']} "
              f"n_fourier_h={mc.get('n_fourier_h')}")
    return EnsembleSWRC(members), ckpt

def checkpoint_scaler(ckpt):

    return (np.asarray(ckpt["scaler_mean"], dtype=np.float64),
            np.asarray(ckpt["scaler_std"], dtype=np.float64))
