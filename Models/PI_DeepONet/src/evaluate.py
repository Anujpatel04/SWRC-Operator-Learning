import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .constants import H_POINTS, SOURCE_ORDER
from .metrics import (classify_soil_source, compute_metrics,
                      compute_metrics_by_group, r2_np, rmse_np)

@torch.no_grad()
def predict_split(model, bundle, theta_s, split, batch_size=256):

    model.eval()
    device = bundle.cfg["device"]
    theta, phys, corr = [], [], []
    n = len(split)
    for i in range(0, n, batch_size):
        sl = slice(i, min(i + batch_size, n))
        ts = theta_s.compute(split.X_raw[sl], bundle.raw_cols, device)
        out = model(split.X_t[sl], split.D_t[sl], bundle.h_t, bundle.F_t, ts)
        theta.append(out.theta.cpu().numpy())
        phys.append(out.theta_phys.cpu().numpy())
        corr.append(out.nn_correction.cpu().numpy())
    return (np.concatenate(theta), np.concatenate(phys), np.concatenate(corr))

@torch.no_grad()
def predict_curve(model, bundle, theta_s, split, index, h_tensor=None):

    model.eval()
    device = bundle.cfg["device"]
    sl = slice(index, index + 1)
    ts = theta_s.compute(split.X_raw[sl], bundle.raw_cols, device)
    h = bundle.h_t if h_tensor is None else h_tensor
    out = model(split.X_t[sl], split.D_t[sl], h, bundle.F_t, ts)
    return out.theta.cpu().numpy().ravel()

@torch.no_grad()
def predict_from_features(model, ckpt, theta_s, df_feat, *, device,
                          h_points=None, percentiles=None, batch_size=64):

    from .constants import H_POINTS as _H, PERCENTILES as _P

    h_points = _H if h_points is None else h_points
    percentiles = _P if percentiles is None else percentiles

    feature_cols = list(ckpt["feature_cols"])
    psd_cols = list(ckpt["psd_cols"])
    n_psd = len(psd_cols)
    scaler_mean = np.asarray(ckpt["scaler_mean"], dtype=np.float64)
    scaler_std = np.asarray(ckpt["scaler_std"], dtype=np.float64)

    X_scaled = df_feat[feature_cols].values.astype(np.float32).copy()
    X_scaled[:, :n_psd] = np.log10(X_scaled[:, :n_psd] + 1.0)
    X_scaled -= scaler_mean
    X_scaled /= scaler_std
    D_vals = df_feat[psd_cols].values.astype(np.float32)

    raw_cols = [c for c in psd_cols] + ["bd", "pd", "OM", "Clay", "Silt", "Sand"]
    ts = theta_s.compute(df_feat[raw_cols].values.astype(np.float32), raw_cols, device)

    h_t = torch.tensor(np.asarray(h_points), dtype=torch.float32, device=device)
    F_t = torch.tensor(np.asarray(percentiles), dtype=torch.float32, device=device)
    X_t = torch.tensor(X_scaled, dtype=torch.float32, device=device)
    D_t = torch.tensor(D_vals, dtype=torch.float32, device=device)

    members = getattr(model, "models", [model])
    for m in members:
        m.eval()

    per_member = []
    for m in members:
        chunks = []
        for i in range(0, len(X_t), batch_size):
            sl = slice(i, i + batch_size)
            chunks.append(m(X_t[sl], D_t[sl], h_t, F_t, ts[sl]).theta.cpu().numpy())
        per_member.append(np.concatenate(chunks, axis=0))
    stack = np.stack(per_member, axis=0)
    return stack.mean(axis=0), stack.std(axis=0), ts.cpu().numpy().ravel()

def per_h_point_metrics(y_true, y_pred, h_points=H_POINTS):

    from .metrics import mae_np, rmsle_np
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

def physics_contribution(theta_phys, nn_correction):

    a_phys = np.abs(theta_phys)
    a_corr = np.abs(nn_correction)
    frac = a_phys / (a_phys + a_corr + 1e-12)
    return {
        "physics_fraction_mean": float(frac.mean()),
        "physics_fraction_median": float(np.median(frac)),
        "deeponet_fraction_mean": float(1.0 - frac.mean()),
    }

def evaluate_model(model, bundle, theta_s, *, verbose=True):

    results = {}
    preds = {}
    for name, split in bundle.splits().items():
        theta, phys, corr = predict_split(model, bundle, theta_s, split)
        preds[name] = {"theta": theta, "theta_phys": phys, "nn_correction": corr}
        m = compute_metrics(split.y, theta)
        results[f"{name}_rmse"] = m["rmse"]
        results[f"{name}_rmsle"] = m["rmsle"]
        results[f"{name}_mae"] = m["mae"]
        results[f"{name}_r2"] = m["r2"]
        results[f"{name}_n"] = m["n_samples"]

    for name in ("train", "test"):
        split = bundle.splits()[name]
        groups = [classify_soil_source(s) for s in split.soil_ids]
        results[f"{name}_by_dataset"] = compute_metrics_by_group(
            split.y, preds[name]["theta"], groups, SOURCE_ORDER
        )

    test = bundle.test
    results["test_per_h_point"] = per_h_point_metrics(test.y, preds["test"]["theta"])
    results["test_physics_only_r2"] = r2_np(preds["test"]["theta_phys"], test.y)
    results["test_physics_only_rmse"] = rmse_np(preds["test"]["theta_phys"], test.y)
    results.update(physics_contribution(preds["test"]["theta_phys"],
                                        preds["test"]["nn_correction"]))

    if verbose:
        for name in ("train", "val", "test"):
            print(f"    {name.capitalize():<6} RMSE={results[f'{name}_rmse']:.4f}  "
                  f"RMSLE={results[f'{name}_rmsle']:.4f}  "
                  f"MAE={results[f'{name}_mae']:.4f}  "
                  f"R2={results[f'{name}_r2']:.4f}   (n={results[f'{name}_n']})")
        print(f"    Physics-only test R2={results['test_physics_only_r2']:.4f}  "
              f"RMSE={results['test_physics_only_rmse']:.4f}  |  physics share "
              f"{results['physics_fraction_mean'] * 100:.1f}%")
    return results, preds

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

def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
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

def generate_report(results, cfg, ckpt_meta, out_dir, filename="report.txt"):

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mc = ckpt_meta.get("model_config", {}) if ckpt_meta else {}

    lines = [
        "",
        "PI-DeepONet SWRC - RESULTS REPORT",
        "",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "Architecture:",
        f"  Type:            {mc.get('architecture', 'DeepONet')} "
        f"(branch x trunk + capillary-bundle physics)",
        f"  Inputs:          {mc.get('n_inputs', cfg.get('n_inputs', '?'))} "
        f"({len(cfg['psd_cols'])} PSD + {len(cfg['soil_cols'])} soil scalars)",
        f"  Latent p:        {mc.get('latent_p', cfg.get('latent_p'))}",
        f"  Branch hidden:   {mc.get('branch_hidden', cfg.get('branch_hidden'))}",
        f"  Trunk:           {mc.get('trunk_hidden', cfg.get('trunk_hidden'))} x "
        f"{mc.get('trunk_n_layers', cfg.get('trunk_n_layers'))} layers",
        f"  Fourier(log10 h):{mc.get('n_fourier_h', cfg.get('n_fourier_h'))}",
        f"  Activation:      {mc.get('activation', cfg.get('activation'))}",
        f"  Dropout:         {mc.get('dropout', cfg.get('dropout'))}",
        f"  h grid:          {len(H_POINTS)} points, "
        f"{H_POINTS[0]:.0f}-{H_POINTS[-1]:.0f} cm",
        f"  Ensemble:        {ckpt_meta.get('n_members', '?')} members "
        f"(seeds {ckpt_meta.get('seeds', '?')})",
        f"  Loss weights:    lambda2(PI)={ckpt_meta.get('lambda2', cfg.get('lambda2'))}, "
        f"lambda_res(DD)={ckpt_meta.get('lambda_res', cfg.get('lambda_res'))}",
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

    lines += [
        "",
        "Physics vs learned correction (test set):",
        f"  R2   physics only : {results['test_physics_only_r2']:.4f}",
        f"  R2   full model   : {results['test_r2']:.4f}",
        f"  RMSE physics only : {results['test_physics_only_rmse']:.4f}",
        f"  RMSE full model   : {results['test_rmse']:.4f}",
        f"  Physics share of |theta| : "
        f"{results['physics_fraction_mean'] * 100:.1f}% "
        f"(median {results['physics_fraction_median'] * 100:.1f}%)",
    ]
    lines.append("")

    path = out_dir / filename
    path.write_text("\n".join(lines))
    return path
