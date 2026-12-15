from pathlib import Path
from typing import List, Optional, Sequence

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from sklearn.metrics import mean_squared_error

from ..config import OUTPUT_DIR
from .metrics import compute_metrics

DATASET_COLORS = {
    "GRIZZLY":  "tab:blue",
    "UNSODA":   "tab:red",
    "HANDFORD": "black",
}

DATASET_MARKERS = {
    "GRIZZLY":  "o",
    "UNSODA":   "^",
    "HANDFORD": "s",
}
DATASET_ORDER = ["GRIZZLY", "UNSODA", "HANDFORD"]

DATASET_DISPLAY = {
    "GRIZZLY":  "GRIZZLY",
    "UNSODA":   "UNSODA",
    "HANDFORD": "Hanford",
}

def classify_dataset(sample_id) -> str:
    sid = str(sample_id).strip().upper()
    if sid.startswith("UN"):
        return "UNSODA"
    if sid.startswith("G") and len(sid) > 1 and sid[1].isdigit():
        return "GRIZZLY"
    return "HANDFORD"

def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot == 0:
        return float("nan")
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / ss_tot)

def setup_plot_style() -> None:
    plt.rcParams.update({
        "font.size": 13,
        "axes.labelsize": 16,
        "axes.titlesize": 19,
        "legend.fontsize": 12,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })

def _rmsle(yt: np.ndarray, yp: np.ndarray) -> float:
    return float(np.sqrt(np.mean(
        (np.log1p(np.clip(yt, 0.0, None)) - np.log1p(np.clip(yp, 0.0, None))) ** 2
    )))

def _kde_density(yt_flat: np.ndarray, yp_flat: np.ndarray) -> Optional[np.ndarray]:

    if yt_flat.size < 5:
        return None
    try:
        from scipy.stats import gaussian_kde
        xy = np.vstack([yt_flat, yp_flat])
        return gaussian_kde(xy)(xy)
    except Exception:
        return None

def _set_density_ticks(cb, step: float = 10.0) -> None:

    from matplotlib.ticker import MultipleLocator

    cb.locator = MultipleLocator(step)
    cb.update_ticks()

def _density_marker_panel(
    fig,
    ax,
    yt_flat: np.ndarray,
    yp_flat: np.ndarray,
    labels_flat: np.ndarray,
    title: str,
    *,
    lo: float = 0.0,
    hi: float = 0.85,
    add_colorbar: bool = True,
    z: Optional[np.ndarray] = None,
    norm=None,
    return_mappable: bool = False,
):

    from matplotlib.colors import Normalize

    yt_flat = np.asarray(yt_flat, dtype=float)
    yp_flat = np.asarray(yp_flat, dtype=float)
    labels_flat = np.asarray(labels_flat)

    if z is None:
        z = _kde_density(yt_flat, yp_flat)
    if norm is None and z is not None:
        norm = Normalize(vmin=float(z.min()), vmax=float(z.max()))

    mappable = None
    legend_handles: List[Line2D] = []
    for label in DATASET_ORDER:
        mask = labels_flat == label
        if not mask.any():
            continue
        marker = DATASET_MARKERS.get(label, "o")

        order = np.argsort(z[mask]) if z is not None else np.arange(mask.sum())
        xs, ys = yt_flat[mask][order], yp_flat[mask][order]
        if z is not None:
            sc = ax.scatter(xs, ys, c=z[mask][order], cmap="viridis", norm=norm,
                            marker=marker, s=26, alpha=0.75, linewidths=0.0)
            mappable = sc
        else:
            ax.scatter(xs, ys, c=DATASET_COLORS[label], marker=marker,
                       s=26, alpha=0.6, linewidths=0.0)
        m = compute_metrics(yt_flat[mask], yp_flat[mask])
        legend_handles.append(Line2D(
            [0], [0], marker=marker, color="0.35", markerfacecolor="0.55",
            markersize=8, linestyle="None",
            label=f"{DATASET_DISPLAY.get(label, label)}  (R²={m['r2']:.3f})",
        ))

    ax.plot([lo, hi], [lo, hi], "--", color="#8B0000", linewidth=3.0, zorder=5,
            label="1:1 line")

    r2 = _r2(yt_flat, yp_flat)
    rmse = float(np.sqrt(mean_squared_error(yt_flat, yp_flat)))
    rmsle = _rmsle(yt_flat, yp_flat)

    box = "\n".join(f"{name:<6}= {val:.3f}" for name, val in
                    (("R²", r2), ("RMSE", rmse), ("RMSLE", rmsle),
                     ("Slope", float(np.polyfit(yt_flat, yp_flat, 1)[0]))))
    ax.text(0.04, 0.96, box, transform=ax.transAxes, va="top", ha="left",
            fontsize=12, family="monospace", linespacing=1.5,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="white",
                      edgecolor="0.55", linewidth=1.0, alpha=0.95))

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Fitted reference water content $\\theta$ (cm³ cm⁻³)")
    ax.set_ylabel("Predicted water content $\\theta$ (cm³ cm⁻³)")
    ax.set_title(title, fontweight="bold")
    ax.grid(True, alpha=0.3, linestyle=":")

    if legend_handles:

        legend_handles.append(Line2D([0], [0], color="#8B0000", linestyle="--",
                                      linewidth=3.0, label="1:1 line"))
        ax.legend(handles=legend_handles, loc="lower right", fontsize=10,
                  title="Dataset", title_fontsize=10, framealpha=0.92,
                  markerscale=0.9, labelspacing=0.3, handletextpad=0.4,
                  borderpad=0.4)

    if add_colorbar and mappable is not None:
        cb = fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("Point density", fontsize=14)
        _set_density_ticks(cb)

    if return_mappable:
        return mappable
    return None

def plot_train_test_1to1(
    y_train_true: np.ndarray,
    y_train_pred: np.ndarray,
    ids_train: Sequence,
    y_test_true: np.ndarray,
    y_test_pred: np.ndarray,
    ids_test: Sequence,
    suptitle: str = "",
    filename: str = "swrc_train_test_1to1.png",
    output_dir: Path = OUTPUT_DIR,
) -> None:

    from matplotlib.colors import Normalize

    setup_plot_style()
    n_suctions = int(np.asarray(y_train_true).shape[1])

    def _flat(y_true, y_pred, ids):
        labels = np.repeat(np.array([classify_dataset(s) for s in ids]), n_suctions)
        return np.asarray(y_true).flatten(), np.asarray(y_pred).flatten(), labels

    ytr, ypr, ltr = _flat(y_train_true, y_train_pred, ids_train)
    yte, ype, lte = _flat(y_test_true, y_test_pred, ids_test)

    z_tr = _kde_density(ytr, ypr)
    z_te = _kde_density(yte, ype)
    zvals = [z for z in (z_tr, z_te) if z is not None]
    norm = None
    if zvals:
        vmin = min(float(z.min()) for z in zvals)
        vmax = max(float(z.max()) for z in zvals)
        norm = Normalize(vmin=vmin, vmax=vmax)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)
    m_tr = _density_marker_panel(fig, axes[0], ytr, ypr, ltr,
                                 "Training",
                                 z=z_tr, norm=norm, add_colorbar=False,
                                 return_mappable=True)
    m_te = _density_marker_panel(fig, axes[1], yte, ype, lte,
                                 "Test",
                                 z=z_te, norm=norm, add_colorbar=False,
                                 return_mappable=True)

    mappable = m_tr if m_tr is not None else m_te
    if mappable is not None:
        cb = fig.colorbar(mappable, ax=axes.tolist(), fraction=0.046, pad=0.04)
        cb.set_label("Point density", fontsize=14)
        _set_density_ticks(cb)

    if suptitle:
        fig.suptitle(suptitle, fontsize=20, fontweight="bold")

    fig.get_layout_engine().set(h_pad=0.02, hspace=0.0)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / filename)

    plt.savefig(output_dir / Path(filename).with_suffix(".svg"))
    plt.close()

    plt.close()
