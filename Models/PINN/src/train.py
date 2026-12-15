from copy import deepcopy

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from .losses import pinn_loss_swrc
from .metrics import r2_t, rmse_t, rmsle_t
from .model import PINN_SWRC

try:
    import optuna
except ImportError:
    optuna = None

def train_pinn_swrc(cfg, bundle, theta_s, *, verbose=True,
                    train_loader=None, val_loader=None, trial=None):

    device = cfg["device"]
    lambda2 = cfg["lambda2"]
    t_ldr = train_loader if train_loader is not None else bundle.train_loader
    v_ldr = val_loader   if val_loader   is not None else bundle.val_loader

    cos_theta = (float(np.cos(np.radians(cfg.get("contact_angle_deg", 0.0))))
                 if cfg.get("use_contact_angle", False) else 1.0)

    model = PINN_SWRC(
        n_inputs      = bundle.n_inputs,
        hidden_layers = cfg["hidden_layers"],
        dropout       = cfg["dropout"],
        activation    = cfg["activation"],
        n_h_points    = int(bundle.h_t.shape[0]),
        n_psd         = len(cfg["psd_cols"]),
        n_soil        = len(cfg["soil_cols"]),
        cos_theta     = cos_theta,
        use_bimodal   = cfg.get("use_bimodal_physics", True),
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    warmup    = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=20)
    cosine    = CosineAnnealingLR(optimizer, T_max=max(1, cfg["epochs"] - 20), eta_min=1e-6)
    scheduler = SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[20])

    history = {k: [] for k in ["train_loss", "val_loss", "train_rmse", "val_rmse", "val_r2", "val_rmsle"]}

    best_val, best_w, best_epoch, pat_cnt = float("inf"), deepcopy(model.state_dict()), 0, 0
    MIN_EPOCHS = min(100, cfg["epochs"] // 3)
    nan_count  = 0
    lambda_res = float(cfg.get("lambda_res", 0.5))

    h_t, F_t = bundle.h_t, bundle.F_t

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        tr_loss = tr_rmse = 0.0
        valid_b = 0

        for X_b, y_b, _ts_b, D_b, Xr_b, srcw_b in t_ldr:
            if X_b.shape[0] < 2:
                continue
            ts_b = theta_s.compute_batch(Xr_b, device)
            optimizer.zero_grad()
            pred, pred_raw, *_, p_corr = model(X_b, D_b, h_t, F_t, ts_b)
            loss = pinn_loss_swrc(pred, y_b, ts_b, lambda2,
                                  theta_pred_raw=pred_raw, correction=p_corr,
                                  lambda_res=lambda_res, src_w=srcw_b)
            if not torch.isfinite(loss):
                nan_count += 1
                continue
            loss.backward()
            optimizer.step()
            tr_loss += loss.item(); tr_rmse += rmse_t(pred, y_b)
            valid_b += 1

        nb = max(valid_b, 1)
        history["train_loss"].append(tr_loss / nb)
        history["train_rmse"].append(tr_rmse / nb)

        model.eval()

        vl_loss_sum = 0.0
        vl_n = 0
        vl_preds, vl_trues = [], []
        with torch.no_grad():
            for X_b, y_b, _ts_b, D_b, Xr_b, _srcw_b in v_ldr:
                if X_b.shape[0] < 1:
                    continue
                ts_b = theta_s.compute_batch(Xr_b, device)
                pred, pred_raw, *_, v_corr = model(X_b, D_b, h_t, F_t, ts_b)
                loss = pinn_loss_swrc(pred, y_b, ts_b, lambda2,
                                      theta_pred_raw=pred_raw, correction=v_corr,
                                      lambda_res=lambda_res)
                if torch.isfinite(loss):
                    n_b = X_b.shape[0]
                    vl_loss_sum += loss.item() * n_b
                    vl_n += n_b
                    vl_preds.append(pred); vl_trues.append(y_b)

        if vl_n > 0 and vl_preds:
            val_loss = vl_loss_sum / vl_n
            P = torch.cat(vl_preds); T = torch.cat(vl_trues)
            vl_rmse = rmse_t(P, T); vl_r2 = r2_t(P, T); vl_rmsle = rmsle_t(P, T)
        else:
            val_loss = float("inf")
            vl_rmse = vl_r2 = vl_rmsle = float("nan")

        history["val_loss"].append(val_loss)
        history["val_rmse"].append(vl_rmse)
        history["val_r2"].append(vl_r2)
        history["val_rmsle"].append(vl_rmsle)

        scheduler.step()

        if trial is not None and np.isfinite(vl_rmse):
            trial.report(float(vl_rmse), epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if np.isfinite(val_loss) and epoch >= MIN_EPOCHS:
            if val_loss < best_val * (1 - 1e-4):
                best_val = val_loss; best_w = deepcopy(model.state_dict())
                best_epoch = epoch; pat_cnt = 0
            else:
                pat_cnt += 1
                if pat_cnt >= cfg["patience"]:
                    if verbose:
                        print(f"  Early stop at epoch {epoch}")
                    break
        elif np.isfinite(val_loss) and val_loss < best_val:
            best_val = val_loss; best_w = deepcopy(model.state_dict()); best_epoch = epoch

        if verbose and epoch % 50 == 0:
            print(f"Epoch {epoch:4d} | Train {history['train_loss'][-1]:.5f} | "
                  f"Val {val_loss:.5f} | RMSE {vl_rmse:.5f} | R² {vl_r2:.4f}")

    if nan_count:
        print(f"NaN batches skipped: {nan_count}")
    model.load_state_dict(best_w)
    history["best_epoch"]    = best_epoch
    history["best_val_loss"] = best_val
    return model, history
