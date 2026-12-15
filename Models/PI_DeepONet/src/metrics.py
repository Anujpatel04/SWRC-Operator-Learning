import numpy as np
import torch

from .constants import R2_SST_EPS, SOURCE_DISPLAY, SOURCE_ORDER

def rmse_np(pred, true):
    return float(np.sqrt(np.mean((np.asarray(pred, dtype=float).ravel()
                                  - np.asarray(true, dtype=float).ravel()) ** 2)))

def mae_np(pred, true):
    return float(np.mean(np.abs(np.asarray(pred, dtype=float).ravel()
                                - np.asarray(true, dtype=float).ravel())))

def rmsle_np(pred, true):
    p = np.clip(np.asarray(pred, dtype=float).ravel(), 0, None)
    t = np.clip(np.asarray(true, dtype=float).ravel(), 0, None)
    return float(np.sqrt(np.mean((np.log1p(p) - np.log1p(t)) ** 2)))

def r2_np(pred, true):
    t = np.asarray(true, dtype=float).ravel()
    p = np.asarray(pred, dtype=float).ravel()
    ss_res = np.sum((t - p) ** 2)
    ss_tot = np.sum((t - t.mean()) ** 2)
    if ss_tot <= R2_SST_EPS:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)

def rmse_t(pred, true):
    return torch.sqrt(torch.mean((pred - true) ** 2)).item()

def r2_t(pred, true):
    ss_res = torch.sum((true - pred) ** 2)
    ss_tot = torch.sum((true - true.mean()) ** 2)
    if float(ss_tot) <= R2_SST_EPS:
        return float("nan")
    return (1.0 - ss_res / ss_tot).item()

def compute_metrics(true, pred):

    return {
        "rmse": rmse_np(pred, true),
        "rmsle": rmsle_np(pred, true),
        "mae": mae_np(pred, true),
        "r2": r2_np(pred, true),
        "n_samples": int(np.asarray(true).shape[0]),
    }

def compute_metrics_by_group(true, pred, groups, order=SOURCE_ORDER):

    true = np.asarray(true)
    pred = np.asarray(pred)
    groups = np.asarray(groups)
    out = {}
    for label in order:
        mask = groups == label
        if not mask.any():
            continue
        out[label] = compute_metrics(true[mask], pred[mask])
    return out

def classify_soil_source(soil_id):

    sid = str(soil_id).strip().upper()
    if sid.startswith("UN"):
        return "UNSODA"
    if sid.startswith("G") and len(sid) > 1 and sid[1].isdigit():
        return "GRIZZLY"
    if sid in ("", "NAN"):
        return "OTHER"
    return "HANDFORD"

def display_source(src):

    return SOURCE_DISPLAY.get(str(src), str(src))
