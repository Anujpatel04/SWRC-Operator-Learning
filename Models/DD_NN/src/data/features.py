import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import curve_fit

from ..config import STANDARD_SUCTIONS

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
        popt, _ = curve_fit(van_genuchten, h_pts, theta_pts,
                            p0=p0, bounds=bounds, maxfev=5000)
        return popt
    except Exception:
        return None

def fit_bimodal_vg(h_pts, theta_pts, theta_s_max=1.0):
    h_pts = np.asarray(h_pts, dtype=float)
    theta_pts = np.asarray(theta_pts, dtype=float)
    ok = np.isfinite(h_pts) & np.isfinite(theta_pts) & (h_pts > 0)
    h_pts, theta_pts = h_pts[ok], theta_pts[ok]
    if len(h_pts) < 7:
        return None
    th_min, th_max = float(theta_pts.min()), float(theta_pts.max())
    bounds = ([1e-6, 1.01, 1e-6, 1.01, 0.0, 0.0, 0.0],
              [10.0, 10.0, 10.0, 10.0, 1.0, float(theta_s_max), float(theta_s_max)])
    p0_list = [
        [0.01,  1.3, 0.001, 2.5, 0.5, th_min, th_max],
        [0.005, 1.1, 0.05,  3.0, 0.7, th_min, th_max],
        [0.05,  1.5, 0.005, 1.8, 0.3, th_min, th_max],
        [0.1,   1.2, 0.01,  4.0, 0.6, th_min * 0.5, th_max],
        [0.002, 2.0, 0.1,   1.2, 0.4, th_min, th_max * 1.1],
        [0.01,  1.5, 0.1,   1.5, 0.5, th_min, th_max],
    ]
    best_popt, best_ss = None, np.inf
    for p0 in p0_list:
        p0 = [max(lo, min(hi, v)) for v, lo, hi in zip(p0, bounds[0], bounds[1])]
        try:
            popt, _ = curve_fit(bimodal_van_genuchten, h_pts, theta_pts,
                                p0=p0, bounds=bounds, maxfev=10000)
            ss = np.sum((theta_pts - bimodal_van_genuchten(h_pts, *popt)) ** 2)
            if ss < best_ss:
                best_ss, best_popt = ss, popt
        except Exception:
            continue
    return best_popt

def fit_best_vg(h_pts, theta_pts, theta_s_max=1.0):
    h_pts = np.asarray(h_pts, dtype=float)
    theta_pts = np.asarray(theta_pts, dtype=float)
    ok = np.isfinite(h_pts) & np.isfinite(theta_pts) & (h_pts > 0)
    h_pts, theta_pts = h_pts[ok], theta_pts[ok]
    popt_uni = fit_vg(h_pts, theta_pts, theta_s_max)
    popt_bi  = fit_bimodal_vg(h_pts, theta_pts, theta_s_max)
    if popt_uni is None and popt_bi is None:
        return None, None

    def _aicc(resid, k):

        n_pts = len(resid)
        if n_pts <= k + 1:
            return np.inf
        ss = max(np.sum(resid ** 2), 1e-30)
        return n_pts * np.log(ss / n_pts) + 2 * k + 2 * k * (k + 1) / (n_pts - k - 1)

    aicc_uni = _aicc(theta_pts - van_genuchten(h_pts, *popt_uni), 4) if popt_uni is not None else np.inf
    aicc_bi  = _aicc(theta_pts - bimodal_van_genuchten(h_pts, *popt_bi), 7) if popt_bi is not None else np.inf
    if aicc_bi < aicc_uni:
        return popt_bi, "bimodal"
    return popt_uni, "unimodal"

def interpolate_wrc(
    suctions: np.ndarray,
    water_contents: np.ndarray,
    standard_suctions: np.ndarray = STANDARD_SUCTIONS,
):

    h_meas = np.asarray(suctions, dtype=float)
    theta_meas = np.asarray(water_contents, dtype=float)
    ok = np.isfinite(h_meas) & np.isfinite(theta_meas) & (h_meas > 0)
    h_meas, theta_meas = h_meas[ok], theta_meas[ok]
    order = np.argsort(h_meas)
    h_meas, theta_meas = h_meas[order], theta_meas[order]
    theta_meas = np.clip(theta_meas, 0, 1)
    if len(h_meas) == 0:
        return None
    theta_s_cap = min(float(theta_meas.max()) * 1.5, 0.95)
    h_arr = np.asarray(standard_suctions, dtype=float)

    vg_params, model_type = fit_best_vg(h_meas, theta_meas, theta_s_max=theta_s_cap)
    if vg_params is not None:
        targets = (bimodal_van_genuchten(h_arr, *vg_params) if model_type == "bimodal"
                   else van_genuchten(h_arr, *vg_params))
        return np.clip(targets, 0, theta_s_cap).astype(np.float32)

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
        return None
    try:
        pf_points = np.log10(h_arr)
        targets = PchipInterpolator(log_h, theta_meas)(pf_points)
        targets[pf_points < log_h[0]] = float(theta_meas[0])
        targets[pf_points > log_h[-1]] = float(theta_meas[-1])
        return np.clip(targets, 0, theta_s_cap).astype(np.float32)
    except Exception:
        return None

def theta_at_wettest(suctions: np.ndarray, water_contents: np.ndarray) -> float:

    h = np.asarray(suctions, dtype=float)
    theta = np.asarray(water_contents, dtype=float)
    ok = np.isfinite(h) & np.isfinite(theta) & (h <= 1e6)
    h, theta = h[ok], theta[ok]
    return float(theta[np.argsort(h, kind="stable")[0]]) if len(h) else np.nan
