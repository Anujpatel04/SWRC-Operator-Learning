from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from .constants import PUB_MARKERS, SOURCE_COLORS, SOURCE_ORDER
from .metrics import (classify_soil_source, display_source, r2_np, rmse_np,
                      rmsle_np)

def setup_style():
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

def kde_density(yt_flat, yp_flat):

    if yt_flat.size < 5:
        return None
    try:
        from scipy.stats import gaussian_kde
        return gaussian_kde(np.vstack([yt_flat, yp_flat]))(np.vstack([yt_flat, yp_flat]))
    except Exception:
        return None

def density_marker_panel(fig, ax, yt_flat, yp_flat, labels_flat, title, *,
                         lo=0.0, hi=0.85, add_colorbar=True, z=None, norm=None,
                         return_mappable=False):

    yt_flat = np.asarray(yt_flat, dtype=float)
    yp_flat = np.asarray(yp_flat, dtype=float)
    labels_flat = np.asarray(labels_flat)

    if z is None:
        z = kde_density(yt_flat, yp_flat)
    if norm is None and z is not None:
        norm = Normalize(vmin=float(z.min()), vmax=float(z.max()))

    mappable = None
    legend_handles = []
    for label in SOURCE_ORDER:
        mask = labels_flat == label
        if not mask.any():
            continue
        marker = PUB_MARKERS.get(label, "o")

        order = np.argsort(z[mask]) if z is not None else np.arange(mask.sum())
        xs, ys = yt_flat[mask][order], yp_flat[mask][order]
        if z is not None:
            mappable = ax.scatter(xs, ys, c=z[mask][order], cmap="viridis", norm=norm,
                                  marker=marker, s=26, alpha=0.75, linewidths=0.0)
        else:
            ax.scatter(xs, ys, c=SOURCE_COLORS[label], marker=marker, s=26,
                       alpha=0.6, linewidths=0.0)
        legend_handles.append(Line2D(
            [0], [0], marker=marker, color="0.35", markerfacecolor="0.55",
            markersize=8, linestyle="None",
            label=f"{display_source(label)}  (R²={r2_np(yp_flat[mask], yt_flat[mask]):.3f})",
        ))

    ax.plot([lo, hi], [lo, hi], "--", color="#8B0000", linewidth=3.0, zorder=5,
            label="1:1 line")

    box = "\n".join(f"{name:<6}= {val:.3f}" for name, val in (
        ("R²", r2_np(yp_flat, yt_flat)),
        ("RMSE", rmse_np(yp_flat, yt_flat)),
        ("RMSLE", rmsle_np(yp_flat, yt_flat)),
        ("Slope", float(np.polyfit(yt_flat, yp_flat, 1)[0])),
    ))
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
                  markerscale=0.9, labelspacing=0.3, handletextpad=0.4, borderpad=0.4)

    if add_colorbar and mappable is not None:
        fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04).set_label(
            "Point density", fontsize=14)

    return mappable if return_mappable else None

@torch.no_grad()
def plot_train_test_1to1(model, bundle, theta_s):

    model.eval()
    ts_tr = theta_s.compute_batch(bundle.Xr_train)
    ts_ts = theta_s.compute_batch(bundle.Xr_test)
    tr_pred, *_ = model(bundle.X_tr_t, bundle.D_tr_t, bundle.h_t, bundle.F_t, ts_tr)
    ts_pred, *_ = model(bundle.X_ts_t, bundle.D_ts_t, bundle.h_t, bundle.F_t, ts_ts)

    n_h = int(bundle.h_t.shape[0])
    tr_true, ts_true = bundle.y_train.flatten(), bundle.y_test.flatten()
    tr_pred = tr_pred.cpu().numpy().flatten()
    ts_pred = ts_pred.cpu().numpy().flatten()
    tr_src = np.repeat([classify_soil_source(s) for s in bundle.soil_train], n_h)
    ts_src = np.repeat([classify_soil_source(s) for s in bundle.soil_test], n_h)

    setup_style()
    z_tr = kde_density(tr_true, tr_pred)
    z_te = kde_density(ts_true, ts_pred)
    zvals = [z for z in (z_tr, z_te) if z is not None]
    norm = Normalize(vmin=min(float(z.min()) for z in zvals),
                     vmax=max(float(z.max()) for z in zvals)) if zvals else None

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), constrained_layout=True)
    m_tr = density_marker_panel(fig, axes[0], tr_true, tr_pred, tr_src, "Training",
                                z=z_tr, norm=norm, add_colorbar=False,
                                return_mappable=True)
    m_te = density_marker_panel(fig, axes[1], ts_true, ts_pred, ts_src, "Test",
                                z=z_te, norm=norm, add_colorbar=False,
                                return_mappable=True)
    mappable = m_tr if m_tr is not None else m_te
    if mappable is not None:
        fig.colorbar(mappable, ax=axes.tolist(), fraction=0.046, pad=0.04).set_label(
            "Point density", fontsize=14)

    fig.get_layout_engine().set(h_pad=0.02, hspace=0.0)
    return fig

def save_all_plots(model, bundle, theta_s, output_dir):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving plots to: {output_dir.resolve()}")

    fig = plot_train_test_1to1(model, bundle, theta_s)
    written = []
    for ext in ("png", "svg"):
        path = output_dir / f"swrc_train_test_1to1.{ext}"
        fig.savefig(path, bbox_inches="tight")
        written.append(path)
        print(f"  Saved {path}")
    plt.close(fig)
    return written
