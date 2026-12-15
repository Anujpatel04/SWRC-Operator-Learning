import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.optimize import curve_fit

from . import config
from .constants import H_POINTS, PF_POINTS, THETA_COL_NAMES

def van_genuchten(h, alpha, n, theta_r, theta_s):

    m = 1.0 - 1.0 / n
    return theta_r + (theta_s - theta_r) / (1.0 + (alpha * h) ** n) ** m

def bimodal_van_genuchten(h, alpha1, n1, alpha2, n2, w, theta_r, theta_s):

    m1 = 1.0 - 1.0 / n1
    m2 = 1.0 - 1.0 / n2
    S1 = 1.0 / (1.0 + (alpha1 * h) ** n1) ** m1
    S2 = 1.0 / (1.0 + (alpha2 * h) ** n2) ** m2
    return theta_r + (theta_s - theta_r) * (w * S1 + (1.0 - w) * S2)

def fit_vg(h_pts, theta_pts, theta_s_max=1.0):

    h_pts = np.asarray(h_pts, dtype=float)
    theta_pts = np.asarray(theta_pts, dtype=float)
    ok = np.isfinite(h_pts) & np.isfinite(theta_pts) & (h_pts > 0)
    h_pts, theta_pts = h_pts[ok], theta_pts[ok]
    if len(h_pts) < 4:
        return None
    p0 = [0.01, 1.5, theta_pts.min(), theta_pts.max()]
    bounds = ([1e-6, 1.01, 0.0, 0.0],
              [10.0, 10.0, float(theta_s_max), float(theta_s_max)])
    try:
        popt, _ = curve_fit(van_genuchten, h_pts, theta_pts, p0=p0,
                            bounds=bounds, maxfev=5000)
        return popt
    except Exception:
        return None

def _bimodal_p0_list(th_min, th_max):
    return [
        [0.01,  1.3, 0.001, 2.5, 0.5, th_min, th_max],
        [0.005, 1.1, 0.05,  3.0, 0.7, th_min, th_max],
        [0.05,  1.5, 0.005, 1.8, 0.3, th_min, th_max],
        [0.1,   1.2, 0.01,  4.0, 0.6, th_min * 0.5, th_max],
        [0.002, 2.0, 0.1,   1.2, 0.4, th_min, th_max * 1.1],
        [0.01,  1.5, 0.1,   1.5, 0.5, th_min, th_max],
    ]

def fit_bimodal_vg(h_pts, theta_pts, theta_s_max=1.0, n_starts=None):

    h_pts = np.asarray(h_pts, dtype=float)
    theta_pts = np.asarray(theta_pts, dtype=float)
    ok = np.isfinite(h_pts) & np.isfinite(theta_pts) & (h_pts > 0)
    h_pts, theta_pts = h_pts[ok], theta_pts[ok]
    if len(h_pts) < 7:
        return None
    th_min, th_max = float(theta_pts.min()), float(theta_pts.max())
    bounds = ([1e-6, 1.01, 1e-6, 1.01, 0.0, 0.0, 0.0],
              [10.0, 10.0, 10.0, 10.0, 1.0, float(theta_s_max), float(theta_s_max)])
    p0_list = _bimodal_p0_list(th_min, th_max)
    if n_starts is not None:
        p0_list = p0_list[:int(n_starts)]
    best_popt, best_ss = None, np.inf
    for p0 in p0_list:
        p0 = [max(lo, min(hi, v)) for v, lo, hi in zip(p0, bounds[0], bounds[1])]
        try:
            popt, _ = curve_fit(bimodal_van_genuchten, h_pts, theta_pts, p0=p0,
                                bounds=bounds, maxfev=10000)
            ss = np.sum((theta_pts - bimodal_van_genuchten(h_pts, *popt)) ** 2)
            if ss < best_ss:
                best_ss, best_popt = ss, popt
        except Exception:
            continue
    return best_popt

def fit_best_vg(h_pts, theta_pts, theta_s_max=1.0, vg_starts=None):

    h_pts = np.asarray(h_pts, dtype=float)
    theta_pts = np.asarray(theta_pts, dtype=float)
    ok = np.isfinite(h_pts) & np.isfinite(theta_pts) & (h_pts > 0)
    h_pts, theta_pts = h_pts[ok], theta_pts[ok]

    popt_uni = fit_vg(h_pts, theta_pts, theta_s_max)
    popt_bi = fit_bimodal_vg(h_pts, theta_pts, theta_s_max, n_starts=vg_starts)
    if popt_uni is None and popt_bi is None:
        return None, None

    def _aicc(resid, k):

        n_pts = len(resid)
        if n_pts <= k + 1:
            return np.inf
        ss = max(np.sum(resid ** 2), 1e-30)
        return n_pts * np.log(ss / n_pts) + 2 * k + 2 * k * (k + 1) / (n_pts - k - 1)

    aicc_uni = (_aicc(theta_pts - van_genuchten(h_pts, *popt_uni), 4)
                if popt_uni is not None else np.inf)
    aicc_bi = (_aicc(theta_pts - bimodal_van_genuchten(h_pts, *popt_bi), 7)
               if popt_bi is not None else np.inf)

    if aicc_bi < aicc_uni:
        return popt_bi, "bimodal"
    return popt_uni, "unimodal"

def vg_smooth_curve(h_pts, theta_pts, n_smooth=200):

    params, model_type = fit_best_vg(h_pts, theta_pts)
    if params is not None:
        h_sm = np.logspace(np.log10(np.min(h_pts)), np.log10(np.max(h_pts)), n_smooth)
        if model_type == "bimodal":
            return h_sm, bimodal_van_genuchten(h_sm, *params)
        return h_sm, van_genuchten(h_sm, *params)
    return h_pts, theta_pts

def interpolate_swrc(h_meas, theta_meas, h_points=H_POINTS,
                     pf_points=PF_POINTS, vg_starts=None):

    h_meas = np.asarray(h_meas, dtype=float)
    theta_meas = np.asarray(theta_meas, dtype=float)

    order = np.argsort(h_meas)
    h_meas, theta_meas = h_meas[order], theta_meas[order]
    theta_meas = np.clip(theta_meas, 0, 1)

    theta_s_cap = min(float(theta_meas.max()) * 1.5, 0.95)

    vg_params, model_type = fit_best_vg(h_meas, theta_meas, theta_s_max=theta_s_cap,
                                        vg_starts=vg_starts)
    if vg_params is not None:
        h_arr = np.array(h_points, dtype=float)
        targets = (bimodal_van_genuchten(h_arr, *vg_params) if model_type == "bimodal"
                   else van_genuchten(h_arr, *vg_params))
        targets = np.clip(targets, 0, theta_s_cap).astype(np.float32)
        return targets, float(targets[0])

    log_h = np.log10(h_meas + 1e-12)
    unique_logh, inv_idx = np.unique(np.round(log_h, 8), return_inverse=True)
    if len(unique_logh) < len(log_h):
        avg_theta = np.zeros(len(unique_logh))
        counts = np.zeros(len(unique_logh))
        for i, idx in enumerate(inv_idx):
            avg_theta[idx] += theta_meas[i]
            counts[idx] += 1
        avg_theta /= counts
        log_h, theta_meas = unique_logh, avg_theta

    if len(log_h) < 2:
        return None, np.nan

    try:
        interp = PchipInterpolator(log_h, theta_meas)
        targets = interp(pf_points)
        log_h_min, log_h_max = log_h[0], log_h[-1]
        theta_wet, theta_dry = float(theta_meas[0]), float(theta_meas[-1])
        for j, pf in enumerate(pf_points):
            if pf < log_h_min:
                targets[j] = theta_wet
            elif pf > log_h_max:
                targets[j] = theta_dry
        targets = np.clip(targets, 0, theta_s_cap).astype(np.float32)
        return targets, float(targets[0])
    except Exception:
        return None, np.nan

def psd_underscore_columns(df):

    out = []
    for c in df.columns:
        m = re.match(r"^D_\.(\d+)$", str(c))
        if m:
            out.append((int(m.group(1)), c))
    out.sort(key=lambda x: x[0])
    return out

def normalize_psd_columns(df, psd_cols):

    pcts_cols = psd_underscore_columns(df)
    if not pcts_cols:
        return df

    out = df.copy()
    target_pcts = []
    for name in psd_cols:
        m = re.match(r"^D(\d+)$", str(name))
        if not m:
            raise ValueError(f"Expected target name like 'D05', got {name!r}")
        target_pcts.append(int(m.group(1)))

    new_data = {}
    for tgt_name, tgt_p in zip(psd_cols, target_pcts):
        ranked = sorted(pcts_cols, key=lambda x: (abs(x[0] - tgt_p), x[0]))
        col = pd.Series(np.nan, index=out.index, dtype=float)
        for _, src_name in ranked:
            mask = col.isna()
            if not mask.any():
                break
            col.loc[mask] = pd.to_numeric(out.loc[mask, src_name], errors="coerce")
        new_data[tgt_name] = col

    out = out.drop(columns=[c for _, c in pcts_cols], errors="ignore")
    for k, v in new_data.items():
        out[k] = v
    return out

def fill_missing_om_pd(df):

    out = df.copy()
    if "OM" in out.columns:
        out["OM"] = pd.to_numeric(out["OM"], errors="coerce").fillna(0.0)
    if "pd" in out.columns:
        out["pd"] = pd.to_numeric(out["pd"], errors="coerce").fillna(2.65)
    return out

def resolve_csv_path(p, search_dirs=()):
    path = Path(p).expanduser()
    if path.is_file():
        return path
    for base in list(search_dirs) + [Path.cwd()]:
        cand = (Path(base) / p).resolve()
        if cand.is_file():
            return cand
    return path

def load_soil_features(cfg):

    dg = pd.read_csv(cfg["master_grizzly_unsoda_csv"])
    dh = pd.read_csv(cfg["master_hanford_csv"])
    psd = cfg["psd_cols"]
    dg = fill_missing_om_pd(normalize_psd_columns(dg, psd))
    dh = fill_missing_om_pd(normalize_psd_columns(dh, psd))
    cols = sorted(set(dg.columns) | set(dh.columns))
    return pd.concat(
        [dg.reindex(columns=cols), dh.reindex(columns=cols)], ignore_index=True
    )

def load_swrc_long(cfg):

    u = pd.read_csv(cfg["swrc_grizzly_unsoda_csv"]).rename(columns={
        cfg["swrc_id_col"]: "soil_id",
        cfg["swrc_h_col"]: "h",
        cfg["swrc_theta_col"]: "theta",
    })
    hf = pd.read_csv(cfg["swrc_hanford_csv"]).rename(columns={
        "Soil ID": "soil_id",
        "Suction": "h",
        "Water content": "theta",
    })
    out = pd.concat(
        [u[["soil_id", "h", "theta"]], hf[["soil_id", "h", "theta"]]],
        ignore_index=True,
    )
    out["soil_id"] = out["soil_id"].astype(str).str.strip().str.lower()
    return out

def _subsample_soils(df_swrc, max_soils):

    ids = sorted(df_swrc["soil_id"].unique())
    if max_soils is None or len(ids) <= max_soils:
        return df_swrc
    step = max(1, math.ceil(len(ids) / max_soils))
    keep = set(ids[::step][:max_soils])
    return df_swrc[df_swrc["soil_id"].isin(keep)].reset_index(drop=True)

def load_split():

    sp = pd.read_csv(config.SPLIT_CSV)
    return dict(zip(sp["soil_id"].astype(str).str.strip().str.lower(), sp["split"]))

def check_split(train_ids, val_ids, test_ids):

    split = load_split()
    for name, ids in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
        got = {str(s).strip().lower() for s in ids}
        want = {s for s, k in split.items() if k == name}
        if got != want:
            raise ValueError(f"{name} split differs from {config.SPLIT_CSV.name}: "
                             f"{len(got - want)} extra, {len(want - got)} missing soils")

def load_and_prepare(cfg, verbose=True):

    use_merged = bool(cfg.get("data_path")) and bool(cfg.get("swrc_path"))

    if use_merged:
        df_feat = pd.read_csv(resolve_csv_path(str(cfg["data_path"])))
        df_feat = fill_missing_om_pd(normalize_psd_columns(df_feat, cfg["psd_cols"]))
        df_swrc = pd.read_csv(resolve_csv_path(str(cfg["swrc_path"]))).rename(columns={
            cfg["swrc_id_col"]: "soil_id",
            cfg["swrc_h_col"]: "h",
            cfg["swrc_theta_col"]: "theta",
        })
    else:
        df_feat = load_soil_features(cfg)
        df_swrc = load_swrc_long(cfg)
        if verbose:
            print(f"    SWRC rows loaded : {df_swrc.shape[0]}")

    df_swrc["h"] = pd.to_numeric(df_swrc["h"], errors="coerce")
    df_swrc["theta"] = pd.to_numeric(df_swrc["theta"], errors="coerce")
    df_swrc = df_swrc.dropna(subset=["h", "theta"])
    df_swrc = df_swrc[df_swrc["h"] > 0]
    df_swrc["soil_id"] = df_swrc["soil_id"].astype(str).str.strip().str.lower()
    df_feat["soil_id"] = df_feat["soil_id"].astype(str).str.strip().str.lower()

    df_swrc = _subsample_soils(df_swrc, cfg.get("max_soils"))

    theta_col_names = list(THETA_COL_NAMES)
    records = []
    n_ok = n_fail = 0
    for soil_id, grp in df_swrc.groupby("soil_id"):
        h_m = grp["h"].values
        theta_m = grp["theta"].values
        targets, _ = interpolate_swrc(h_m, theta_m)
        if targets is None:
            n_fail += 1
            continue
        n_ok += 1

        rec = {"soil_id": soil_id, "h_min_meas": float(np.min(h_m))}
        for j, val in enumerate(targets):
            rec[theta_col_names[j]] = val
        records.append(rec)

    if verbose:
        print(f"    Interpolated SWRC: {n_ok} OK, {n_fail} failed")

    df = df_feat.merge(pd.DataFrame(records), on="soil_id", how="inner")

    for c in cfg["psd_cols"] + cfg["soil_cols"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "OM" in df.columns:
        df["OM"] = df["OM"].fillna(0.0)

    need = cfg["psd_cols"] + cfg["soil_cols"] + theta_col_names
    df = df.dropna(subset=need)

    if cfg.get("theta_s_pinn1_path"):
        df_ts = pd.read_csv(cfg["theta_s_pinn1_path"])
        df = df.merge(df_ts[["soil_id", "theta_s_pinn1"]], on="soil_id", how="left")
        df["theta_s_constraint"] = df["theta_s_pinn1"].fillna(
            1.0 - df[cfg["BD_col"]] / df[cfg["PD_col"]]
        )
    else:
        df["theta_s_constraint"] = 1.0 - df[cfg["BD_col"]] / df[cfg["PD_col"]]

    return df, theta_col_names, df_swrc

def all_input_cols(cfg):

    return list(cfg["psd_cols"]) + list(cfg["soil_cols"])

def theta_s_raw_cols(cfg):

    return list(cfg["psd_cols"]) + ["bd", "pd", "OM", "Clay", "Silt", "Sand"]
