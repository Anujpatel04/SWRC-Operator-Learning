from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from .losses import masked_huber, pinn_loss_swrc, residual_loss
from .metrics import r2_t, rmse_t
from .model import build_model

HISTORY_KEYS = [
    "train_loss", "val_loss", "train_rmse", "val_rmse",
    "train_r2", "val_r2", "L_data", "L_physics",
]

def set_all_seeds(seed):

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _make_scheduler(optimizer, epochs, warmup_iters=20):

    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0,
                      total_iters=warmup_iters)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, int(epochs) - warmup_iters),
                               eta_min=1e-6)
    return SequentialLR(optimizer, schedulers=[warmup, cosine],
                        milestones=[warmup_iters])

def train_pinn_swrc(cfg, bundle, theta_s, *, lambda2=None, verbose=True,
                    train_loader=None, val_loader=None, trial=None):

    device = cfg["device"]
    t_ldr = train_loader if train_loader is not None else bundle.train_loader
    v_ldr = val_loader if val_loader is not None else bundle.val_loader
    lambda2 = cfg["lambda2"] if lambda2 is None else lambda2
    lambda_res = float(cfg.get("lambda_res", 0.0))
    raw_cols = bundle.raw_cols
    h_t, F_t = bundle.h_t, bundle.F_t

    if len(t_ldr) == 0:
        raise ValueError(
            f"Training loader is empty: {len(bundle.train)} training soils with "
            f"batch_size={cfg['batch_size']} and drop_last=True yields no batches. "
            "Lower batch_size or use more data."
        )
    if len(v_ldr) == 0:
        raise ValueError(
            f"Validation loader is empty: {len(bundle.val)} validation soils with "
            f"batch_size={cfg['batch_size']} yields no batches. Early stopping "
            "would never fire and the returned model would be untrained."
        )

    model = build_model(cfg, bundle.n_inputs, bundle.n_h)

    phys_warmup = int(cfg.get("physics_warmup_epochs", 0))
    correction_frozen = False
    if phys_warmup > 0 and model.use_physics_embedded:
        model.freeze_deeponet_correction()
        correction_frozen = True
        if verbose:
            print(f"  Physics warm-up: correction frozen for {phys_warmup} epochs")

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg["lr"], weight_decay=cfg["weight_decay"],
    )
    scheduler = _make_scheduler(optimizer, cfg["epochs"])

    input_noise_std = float(cfg.get("input_noise_std", 0.02))
    mixup_alpha = float(cfg.get("mixup_alpha", 0.4))
    use_mixup = bool(cfg.get("use_mixup", True))

    history = {k: [] for k in HISTORY_KEYS}
    best_val = float("inf")
    best_w = deepcopy(model.state_dict())
    pat_cnt = 0
    min_epochs = min(100, cfg["epochs"] // 3)
    nan_count = 0

    for epoch in range(1, cfg["epochs"] + 1):
        if correction_frozen and epoch > phys_warmup:
            model.unfreeze_deeponet_correction()
            correction_frozen = False
            optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                                         weight_decay=cfg["weight_decay"])
            scheduler = _make_scheduler(optimizer, max(11, cfg["epochs"] - epoch),
                                        warmup_iters=10)
            if verbose:
                print(f"\n  Epoch {epoch}: correction UNFROZEN - full model training\n")

        model.train()
        tr_loss = tr_rmse = tr_ld = tr_lpi = 0.0
        valid_b = 0

        for X_b, y_b, D_b, Xr_b, srcw_b, m_b in t_ldr:
            if X_b.shape[0] < 2:
                continue
            ts_b = theta_s.compute(Xr_b, raw_cols, device)

            D_aug = (D_b * (1.0 + input_noise_std * torch.randn_like(D_b))
                     if input_noise_std > 0 else D_b)

            if use_mixup and mixup_alpha > 0 and X_b.shape[0] > 1:
                lam = np.random.beta(mixup_alpha, mixup_alpha)
                idx = torch.randperm(X_b.size(0), device=X_b.device)
                X_mix = lam * X_b + (1 - lam) * X_b[idx]
                D_mix = lam * D_aug + (1 - lam) * D_aug[idx]
                y_mix = lam * y_b + (1 - lam) * y_b[idx]
                ts_mix = lam * ts_b + (1 - lam) * ts_b[idx]
                w_mix = lam * srcw_b + (1 - lam) * srcw_b[idx]

                m_mix = torch.minimum(m_b, m_b[idx])
            else:
                X_mix, D_mix, y_mix, ts_mix, w_mix, m_mix = (
                    X_b, D_aug, y_b, ts_b, srcw_b, m_b)

            optimizer.zero_grad()
            out = model(X_mix, D_mix, h_t, F_t, ts_mix)

            if model.use_physics_embedded:
                l_pi = pinn_loss_swrc(out.theta_phys, y_mix, src_w=w_mix, mask=m_mix)
            else:
                l_pi = out.theta.new_tensor(0.0)

            if lambda_res > 0 and model.use_physics_embedded:
                l_res = residual_loss(out.nn_correction, y_mix, out.theta_phys, m_mix)
            else:
                l_res = out.theta.new_tensor(0.0)

            loss = lambda2 * l_pi + lambda_res * l_res
            if not torch.isfinite(loss):
                nan_count += 1
                continue

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tr_loss += loss.item()
            tr_rmse += rmse_t(out.theta, y_mix)
            tr_ld += float(l_res.item())
            tr_lpi += float(l_pi.item())
            valid_b += 1

        nb = max(valid_b, 1)
        history["train_loss"].append(tr_loss / nb)
        history["train_rmse"].append(tr_rmse / nb)
        history["L_data"].append(tr_ld / nb)
        history["L_physics"].append(tr_lpi / nb)

        model.eval()
        vl_loss = vl_rmse = vl_r2 = 0.0
        valid_val = 0
        with torch.no_grad():
            for X_b, y_b, D_b, Xr_b, _w_b, m_b in v_ldr:
                if X_b.shape[0] < 2:
                    continue
                ts_b = theta_s.compute(Xr_b, raw_cols, device)
                pred = model(X_b, D_b, h_t, F_t, ts_b).theta
                loss = masked_huber(pred, y_b, m_b)
                if torch.isfinite(loss):
                    vl_loss += loss.item()
                    vl_rmse += rmse_t(pred, y_b)
                    vl_r2 += r2_t(pred, y_b)
                    valid_val += 1

        if valid_val > 0:
            val_loss = vl_loss / valid_val
            vl_rmse /= valid_val
            vl_r2 /= valid_val
        else:
            val_loss, vl_rmse, vl_r2 = float("inf"), float("nan"), float("nan")

        history["val_loss"].append(val_loss)
        history["val_rmse"].append(vl_rmse)
        history["val_r2"].append(vl_r2)

        with torch.no_grad():
            ts_tr = theta_s.compute(bundle.train.X_raw, raw_cols, device)
            tr_pred = model(bundle.train.X_t, bundle.train.D_t, h_t, F_t, ts_tr).theta
        history["train_r2"].append(r2_t(tr_pred, bundle.train.y_t))

        if trial is not None and np.isfinite(vl_r2):
            import optuna
            trial.report(vl_r2, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        scheduler.step()

        if np.isfinite(val_loss) and epoch >= min_epochs:
            if val_loss < best_val * (1 - 1e-4):
                best_val = val_loss
                best_w = deepcopy(model.state_dict())
                pat_cnt = 0
            else:
                pat_cnt += 1
                if pat_cnt >= cfg["patience"]:
                    if verbose:
                        print(f"  Early stop at epoch {epoch}")
                    break
        elif np.isfinite(val_loss) and val_loss < best_val:
            best_val = val_loss
            best_w = deepcopy(model.state_dict())

        if verbose and epoch % 50 == 0:
            print(f"  Epoch {epoch:4d} | train {history['train_loss'][-1]:.6f} | "
                  f"val {val_loss:.6f} | val RMSE {vl_rmse:.5f} | val R2 {vl_r2:.4f} | "
                  f"L_DD {history['L_data'][-1]:.2e} | L_PI {history['L_physics'][-1]:.2e}")

        dbg_n = int(cfg.get("physics_debug_every", 0))
        if verbose and dbg_n > 0 and epoch % dbg_n == 0 and model.use_physics_embedded:
            n_dbg = min(64, len(bundle.train))
            ts_dbg = theta_s.compute(bundle.train.X_raw[:n_dbg], raw_cols, device)
            stats = model.physics_diagnostics(
                bundle.train.X_t[:n_dbg], bundle.train.D_t[:n_dbg], h_t, F_t, ts_dbg,
                max_batch=n_dbg,
            )
            print(f"  [physics diag e{epoch}] {stats}")

    if nan_count:
        print(f"  NaN batches skipped: {nan_count}")
    model.load_state_dict(best_w)
    return model, history
