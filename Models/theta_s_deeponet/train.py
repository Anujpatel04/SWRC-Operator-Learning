#!/usr/bin/env python3

import argparse
import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

PROJECT = Path(__file__).resolve().parent
SAVED = PROJECT / "saved_model"
OUT = PROJECT / "outputs"
DEVICE = "cpu"

_spec = importlib.util.spec_from_file_location("pinn_theta_s_train", PROJECT.parent / "theta_s" / "train.py")
pinn_ts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pinn_ts)

FEATURE_COLS = pinn_ts.FEATURE_COLS
CFG = dict(pinn_ts.CFG)
CFG.update({
    "architecture": "deeponet_branch",
    "branch_hidden": 192,
    "branch_latent": 128,
    "activation": "Tanh",
    "dropout": 0.03207786033093669,
})
ACTIVATIONS = {"Tanh": nn.Tanh, "SiLU": nn.SiLU, "GELU": nn.GELU, "Mish": nn.Mish, "ReLU": nn.ReLU}

class DeepONetThetaS(nn.Module):

    def __init__(self, n_inputs, hidden=192, latent=128, dropout=0.0, activation="Tanh"):
        super().__init__()
        act = ACTIVATIONS[activation]
        self.branch = nn.Sequential(
            nn.Linear(n_inputs, hidden), act(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden, hidden), act(),
            nn.Linear(hidden, latent),
        )
        self.head = nn.Linear(latent, 1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, BD, PD):
        theta_s_physics = 1.0 - BD / PD
        return theta_s_physics + self.head(self.branch(x)), theta_s_physics

def new_model(cfg, n_inputs):
    return DeepONetThetaS(n_inputs, cfg["branch_hidden"], cfg["branch_latent"],
                          cfg["dropout"], cfg["activation"]).to(DEVICE)

def train_member(cfg, n_inputs, train_ds, val_ds):

    model = new_model(cfg, n_inputs)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=50, T_mult=2, eta_min=1e-5)
    t_ldr = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    v_ldr = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False)

    best, best_w, wait, epoch = float("inf"), None, 0, 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for X_b, y_b, BD_b, PD_b, ph_b in t_ldr:
            opt.zero_grad()
            loss = pinn_ts.pinn_loss(model(X_b, BD_b, PD_b)[0], y_b, ph_b, cfg)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val = np.mean([pinn_ts.pinn_loss(model(X_b, BD_b, PD_b)[0], y_b, ph_b, cfg).item()
                           for X_b, y_b, BD_b, PD_b, ph_b in v_ldr])
        sched.step()
        if val < best - 1e-6:
            best, best_w, wait = val, deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    model.load_state_dict(best_w)
    return model, epoch

def main(args):
    names = ["theta_s_deeponet_ensemble.pt", "scaler_X.pkl"]
    existing = [n for n in names if (SAVED / n).exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"{SAVED} already has {existing}; pass --overwrite to replace them.")

    cfg = dict(CFG)
    if args.smoke:
        cfg.update(epochs=3, n_members=2)

    df = pinn_ts.load_data()
    part = df["split"].values
    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df["theta_s"].values.astype(np.float32).reshape(-1, 1)
    BD = df["bd"].values.astype(np.float32).reshape(-1, 1)
    PD = df["pd"].values.astype(np.float32).reshape(-1, 1)

    scaler = StandardScaler().fit(X[part == "train"])
    Xs = scaler.transform(X).astype(np.float32)

    def ds(mask):
        arrs = (Xs[mask], y[mask], BD[mask], PD[mask], (1.0 - BD[mask] / PD[mask]).astype(np.float32))
        return TensorDataset(*[torch.tensor(a, dtype=torch.float32, device=DEVICE) for a in arrs])

    train_ds, val_ds = ds(part == "train"), ds(part == "val")
    members = []
    for i in range(cfg["n_members"]):
        seed = cfg["seed"] + i
        torch.manual_seed(seed); np.random.seed(seed)
        m, ep = train_member(cfg, len(FEATURE_COLS), train_ds, val_ds)
        members.append(m)
        print(f"member {i + 1}/{cfg['n_members']} (seed {seed}) stopped at epoch {ep}")

    with torch.no_grad():
        t = lambda a: torch.tensor(a, dtype=torch.float32, device=DEVICE)
        pred = torch.stack([m.eval()(t(Xs), t(BD), t(PD))[0] for m in members]).mean(0).cpu().numpy()
    prior = 1.0 - BD / PD
    res = {k: {"ensemble": pinn_ts.metrics(pred[part == k], y[part == k]),
               "porosity_prior": pinn_ts.metrics(prior[part == k], y[part == k])}
           for k in ("train", "val", "test")}
    for k, v in res.items():
        e, p = v["ensemble"], v["porosity_prior"]
        print(f"{k:5s} n={e['n']:4d} | DeepONet_theta_s R2={e['r2']:.4f} RMSE={e['rmse']:.4f} | "
              f"1-BD/PD R2={p['r2']:.4f} RMSE={p['rmse']:.4f}")

    model_config = {"architecture": cfg["architecture"], "n_inputs": len(FEATURE_COLS),
                    "branch_hidden": cfg["branch_hidden"], "branch_latent": cfg["branch_latent"],
                    "dropout": cfg["dropout"], "activation": cfg["activation"]}
    SAVED.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"ensemble_state_dicts": [m.state_dict() for m in members],
                "model_config": model_config,
                "scaler_mean": scaler.mean_, "scaler_std": scaler.scale_,
                "feature_cols": FEATURE_COLS,
                "lambda1": cfg["lambda1"], "lambda2": cfg["lambda2"],
                "lambda3": cfg["lambda3"], "phys_margin": cfg["phys_margin"]},
               SAVED / "theta_s_deeponet_ensemble.pt")
    joblib.dump(scaler, SAVED / "scaler_X.pkl")
    (OUT / "metrics.json").write_text(json.dumps({"config": cfg, "metrics": res}, indent=2))
    lines = ["DeepONet_theta_s (theta_s model of PI-DeepONet) — 10-member ensemble on the shared split.csv",
             f"soils: {len(df)}  train/val/test: "
             + "/".join(str(int((part == k).sum())) for k in ("train", "val", "test")), ""]
    lines += [f"{k:5s}  R2 {v['ensemble']['r2']:.4f}  RMSE {v['ensemble']['rmse']:.4f}  "
              f"MAE {v['ensemble']['mae']:.4f}   (1-BD/PD: R2 {v['porosity_prior']['r2']:.4f})"
              for k, v in res.items()]
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"saved -> {SAVED}")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train the DeepONet-branch theta_s model on the shared split")
    p.add_argument("--overwrite", action="store_true", help="Replace existing checkpoints")
    p.add_argument("--smoke", action="store_true", help="3 epochs, 2 members (wiring check)")
    main(p.parse_args())
