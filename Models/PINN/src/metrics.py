import numpy as np
import torch

_R2_EPS = 1e-10

def rmse_np(pred, true):
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(true)) ** 2)))

def r2_np(pred, true):
    t, p = np.asarray(true, dtype=float).ravel(), np.asarray(pred, dtype=float).ravel()
    ss_res, ss_tot = np.sum((t - p) ** 2), np.sum((t - t.mean()) ** 2)
    if ss_tot <= _R2_EPS:
        return 1.0 if ss_res <= _R2_EPS else float("nan")
    return float(1 - ss_res / ss_tot)

def rmsle_np(pred, true):
    t, p = np.asarray(true, dtype=float).ravel(), np.asarray(pred, dtype=float).ravel()
    return float(np.sqrt(np.mean(
        (np.log1p(np.clip(p, 0, None)) - np.log1p(np.clip(t, 0, None))) ** 2
    )))

def rmse_t(pred, true):
    return torch.sqrt(torch.mean((pred - true) ** 2)).item()

def r2_t(pred, true):
    ss_res = torch.sum((true - pred) ** 2)
    ss_tot = torch.sum((true - true.mean()) ** 2)
    if float(ss_tot) <= _R2_EPS:
        return 1.0 if float(ss_res) <= _R2_EPS else float("nan")
    return (1 - ss_res / ss_tot).item()

def rmsle_t(pred, true):
    return torch.sqrt(torch.mean(
        (torch.log1p(pred.clamp(min=0)) - torch.log1p(true)) ** 2
    )).item()

def mae_np(pred, true):
    return float(np.mean(np.abs(np.asarray(pred) - np.asarray(true))))

def display_source(src):

    from .constants import SOURCE_DISPLAY
    return SOURCE_DISPLAY.get(str(src), str(src))

def classify_soil_source(soil_id):

    sid = str(soil_id).strip().upper()
    if sid.startswith("UN"):
        return "UNSODA"
    if sid.startswith("G") and len(sid) > 1 and sid[1].isdigit():
        return "GRIZZLY"
    if sid in ("", "NAN"):
        return "OTHER"
    return "HANDFORD"
