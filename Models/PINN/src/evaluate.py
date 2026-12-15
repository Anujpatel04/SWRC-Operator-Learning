import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .constants import H_POINTS, SOURCE_ORDER
from .metrics import (classify_soil_source, mae_np, r2_np, rmse_np,
                      rmsle_np)

def compute_metrics(true, pred):

    return {
        "rmse": rmse_np(pred, true),
        "rmsle": rmsle_np(pred, true),
        "mae": mae_np(pred, true),
        "r2": r2_np(pred, true),
        "n_samples": int(np.asarray(true).shape[0]),
    }

def compute_metrics_by_group(true, pred, groups, order=SOURCE_ORDER):

    true, pred, groups = np.asarray(true), np.asarray(pred), np.asarray(groups)
    out = {}
    for label in order:
        mask = groups == label
        if mask.any():
            out[label] = compute_metrics(true[mask], pred[mask])
    return out

@torch.no_grad()
def predict_split(model, bundle, theta_s, split):

    model.eval()
    X_t, D_t, Xr = {
        "train": (bundle.X_tr_t, bundle.D_tr_t, bundle.Xr_train),
        "val":   (bundle.X_vl_t, bundle.D_vl_t, bundle.Xr_val),
        "test":  (bundle.X_ts_t, bundle.D_ts_t, bundle.Xr_test),
    }[split]
    ts = theta_s.compute_batch(Xr)
    pred, *_ = model(X_t, D_t, bundle.h_t, bundle.F_t, ts)
    return pred.cpu().numpy()

def per_h_point_metrics(y_true, y_pred, h_points=H_POINTS):

    rows = []
    for j, h in enumerate(h_points):
        p, t = y_pred[:, j], y_true[:, j]
        rows.append({
            "pF": round(float(np.log10(h)), 3),
            "h_cm": int(h),
            "n": int(len(t)),
            "rmse": rmse_np(p, t),
            "mae": mae_np(p, t),
            "r2": r2_np(p, t),
            "rmsle": rmsle_np(p, t),
        })
    return rows

def evaluate_model(model, bundle, theta_s, *, verbose=True):

    truths = {"train": bundle.y_train, "val": bundle.y_val, "test": bundle.y_test}
    ids = {"train": bundle.soil_train, "val": bundle.soil_val, "test": bundle.soil_test}

    results, preds = {}, {}
    for name, y_true in truths.items():
        theta = predict_split(model, bundle, theta_s, name)
        preds[name] = theta
        m = compute_metrics(y_true, theta)
        for k in ("rmse", "rmsle", "mae", "r2"):
            results[f"{name}_{k}"] = m[k]
        results[f"{name}_n"] = m["n_samples"]

    for name in ("train", "test"):
        groups = [classify_soil_source(s) for s in ids[name]]
        results[f"{name}_by_dataset"] = compute_metrics_by_group(
            truths[name], preds[name], groups
        )

    results["test_per_h_point"] = per_h_point_metrics(bundle.y_test, preds["test"])

    if verbose:
        for name in ("train", "val", "test"):
            print(f"    {name.capitalize():<6} RMSE={results[f'{name}_rmse']:.4f}  "
                  f"RMSLE={results[f'{name}_rmsle']:.4f}  "
                  f"MAE={results[f'{name}_mae']:.4f}  "
                  f"R2={results[f'{name}_r2']:.4f}   (n={results[f'{name}_n']})")
    return results, preds

def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj

def save_metrics(results, out_dir, filename="metrics.json"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    path.write_text(json.dumps(_jsonable(results), indent=2))
    return path

def generate_report(results, cfg, n_members, out_dir, filename="report.txt"):

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = [
        "",
        "PINN SWRC - RESULTS REPORT",
        "",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "Architecture:",
        "  Type:            PINN (MLP backbone + capillary-bundle physics)",
        f"  Inputs:          {len(cfg['psd_cols']) + len(cfg['soil_cols'])} "
        f"({len(cfg['psd_cols'])} PSD + {len(cfg['soil_cols'])} soil scalars)",
        f"  Hidden layers:   {cfg['hidden_layers']}",
        f"  Activation:      {cfg['activation']}",
        f"  Dropout:         {cfg['dropout']}",
        f"  h grid:          {len(H_POINTS)} points, "
        f"{H_POINTS[0]:.0f}-{H_POINTS[-1]:.0f} cm",
        f"  Ensemble:        {n_members} members",
        f"  Loss weights:    lambda2(PI)={cfg['lambda2']}, lambda_res(DD)={cfg['lambda_res']}",
        "",
        "Overall metrics:",
        f"  {'split':<8} {'n':>5}  {'RMSE':>8}  {'RMSLE':>8}  {'MAE':>8}  {'R2':>8}",
    ]
    for name in ("train", "val", "test"):
        lines.append(
            f"  {name:<8} {results[f'{name}_n']:>5d}  {results[f'{name}_rmse']:>8.4f}  "
            f"{results[f'{name}_rmsle']:>8.4f}  {results[f'{name}_mae']:>8.4f}  "
            f"{results[f'{name}_r2']:>8.4f}"
        )

    for title, key in (("Train", "train_by_dataset"), ("Test", "test_by_dataset")):
        by_ds = results.get(key, {})
        if not by_ds:
            continue
        lines += ["", f"{title} metrics per source dataset:",
                  f"  {'dataset':<10} {'n':>5}  {'RMSE':>8}  {'RMSLE':>8}  {'R2':>8}"]
        for label in SOURCE_ORDER:
            m = by_ds.get(label)
            if m is None:
                continue
            lines.append(f"  {label:<10} {m['n_samples']:>5d}  {m['rmse']:>8.4f}  "
                         f"{m['rmsle']:>8.4f}  {m['r2']:>8.4f}")

    lines += ["", "Test metrics per suction point:",
              f"  {'pF':>6} {'h (cm)':>8} {'RMSE':>8} {'MAE':>8} {'R2':>8} {'RMSLE':>8}"]
    for row in results.get("test_per_h_point", []):
        lines.append(f"  {row['pF']:>6.3f} {row['h_cm']:>8d} {row['rmse']:>8.4f} "
                     f"{row['mae']:>8.4f} {row['r2']:>8.4f} {row['rmsle']:>8.4f}")
    lines.append("")

    path = out_dir / filename
    path.write_text("\n".join(lines))
    return path

def print_per_dataset(results):
    for title, key in (("Train", "train_by_dataset"), ("Test ", "test_by_dataset")):
        by_ds = results.get(key, {})
        if not by_ds:
            continue
        print(f"    {title} per dataset:")
        print(f"      {'dataset':<10} {'n':>5}  {'RMSE':>8}  {'RMSLE':>8}  {'R2':>8}")
        for label in SOURCE_ORDER:
            m = by_ds.get(label)
            if m is None:
                continue
            print(f"      {label:<10} {m['n_samples']:>5d}  {m['rmse']:>8.4f}  "
                  f"{m['rmsle']:>8.4f}  {m['r2']:>8.4f}")
