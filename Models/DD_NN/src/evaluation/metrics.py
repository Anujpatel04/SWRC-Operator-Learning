from typing import Dict, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ..models.ensemble import EnsembleModel

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yt = y_true.flatten()
    yp = y_pred.flatten()

    yt_log = np.log1p(np.clip(yt, 0.0, None))
    yp_log = np.log1p(np.clip(yp, 0.0, None))
    rmsle = float(np.sqrt(np.mean((yt_log - yp_log) ** 2)))
    return {
        "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
        "r2": float(r2_score(yt, yp)),
        "mae": float(mean_absolute_error(yt, yp)),
        "rmsle": rmsle,
    }

def compute_metrics_by_group(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: Sequence,
    group_order: Sequence = (),
) -> Dict[str, Dict[str, float]]:

    groups = np.asarray(groups)
    labels = list(group_order) if group_order else sorted(set(groups.tolist()))
    out: Dict[str, Dict[str, float]] = {}
    for label in labels:
        mask = groups == label
        n_samples = int(mask.sum())
        if n_samples == 0:
            continue
        m = compute_metrics(y_true[mask], y_pred[mask])
        m["n_samples"] = n_samples
        out[label] = m
    return out

def per_h_point_metrics(y_true, y_pred, h_points):

    rows = []
    for j, h in enumerate(h_points):
        m = compute_metrics(y_true[:, j], y_pred[:, j])
        rows.append({
            "pF": round(float(np.log10(h)), 3),
            "h_cm": int(h),
            "n": int(y_true.shape[0]),
            "rmse": m["rmse"],
            "mae": m["mae"],
            "r2": m["r2"],
            "rmsle": m["rmsle"],
        })
    return rows

def evaluate_model(
    model: Union[nn.Module, EnsembleModel],
    X: np.ndarray,
    y: np.ndarray,
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, Dict[str, float]]:
    if isinstance(model, EnsembleModel):
        predictions = model.predict(X, device)
    else:
        model.eval()
        with torch.no_grad():
            predictions = model(torch.FloatTensor(X).to(device)).cpu().numpy()
    return predictions, compute_metrics(y, predictions)
