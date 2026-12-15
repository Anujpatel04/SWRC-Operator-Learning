#!/usr/bin/env python3

import argparse
import json
from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

PROJECT = Path(__file__).resolve().parent
DATA_DIR = PROJECT.parent / "Traning_DATA" / "model_inputs"
SAVED = PROJECT / "saved_model"
OUT = PROJECT / "outputs"

FEATURE_COLS = ["Clay", "Silt", "Sand", "bd", "pd",
                "theta_s_physics", "Clay_x_bd", "Sand_x_bd", "Silt_x_bd",
                "Clay_Sand", "log_Clay_Sand", "bd_pd_ratio"]

CFG = {
    "hidden_layers": [512, 512, 512],
    "dropout":       0.1278809533070481,
    "activation":    "GELU",
    "lr":            0.002293235358509566,
    "weight_decay":  2.274424282108902e-06,
    "batch_size":    16,
    "lambda1":       2.2481569621713864,
    "lambda2":       1.9921038559145439,
    "lambda3":       0.08927205036922325,
    "phys_margin":   0.1442807515968182,
    "epochs":        1000,
    "patience":      80,
    "n_members":     10,
    "seed":          42,
}
DEVICE = "cpu"

def load_data():
    gu = pd.read_csv(DATA_DIR / "MASTER_GRIZZLY_UNSODA.csv")
    hf = pd.read_csv(DATA_DIR / "MASTER_HANFORD.csv").rename(columns={"O_s": "theta_s"})
    cols = ["soil_id", "bd", "pd", "Clay", "Silt", "Sand", "theta_s"]
    df = pd.concat([gu[cols], hf[cols]], ignore_index=True)
    df["soil_id"] = df["soil_id"].astype(str).str.strip().str.lower()

    split = pd.read_csv(DATA_DIR / "split.csv")
    split["soil_id"] = split["soil_id"].astype(str).str.strip().str.lower()
    df = split.merge(df.drop_duplicates("soil_id"), on="soil_id", how="left")
    for c in cols[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if df[["bd", "pd", "Clay", "Silt", "Sand"]].isna().any().any():
        raise SystemExit("split.csv soil without bd/pd/texture in the MASTER tables")

    df["theta_s_physics"] = 1.0 - df["bd"] / df["pd"]
    n_fill = int(df["theta_s"].isna().sum())
    df["theta_s"] = df["theta_s"].fillna(df["theta_s_physics"])
    df["Clay_x_bd"] = df["Clay"] * df["bd"]
    df["Sand_x_bd"] = df["Sand"] * df["bd"]
    df["Silt_x_bd"] = df["Silt"] * df["bd"]
    df["Clay_Sand"] = df["Clay"] / (df["Sand"] + 1e-6)
    df["log_Clay_Sand"] = np.log1p(df["Clay_Sand"])
    df["bd_pd_ratio"] = df["bd"] / df["pd"]
    print(f"soils: {len(df)} | target filled with porosity: {n_fill} | "
          f"split: {df['split'].value_counts().to_dict()}")
    return df

class _ResidualBlock(nn.Module):
    def __init__(self, dim, expansion=2, dropout=0.1, act_fn_cls=nn.GELU):
        super().__init__()
        hidden = dim * expansion
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = act_fn_cls()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        h = self.norm(x)
        h = self.fc2(self.drop(self.act(self.fc1(h))))
        return x + h

class PINN_ThetaS(nn.Module):

    def __init__(self, n_inputs, hidden_layers, dropout=0.1, activation="GELU"):
        super().__init__()
        act_cls = {"Tanh": nn.Tanh, "ReLU": nn.ReLU, "SiLU": nn.SiLU, "GELU": nn.GELU}[activation]
        hidden_dim = hidden_layers[0]
        self.input_proj = nn.Sequential(
            nn.Linear(n_inputs, hidden_dim), nn.LayerNorm(hidden_dim), act_cls(), nn.Dropout(dropout))
        self.blocks = nn.Sequential(*[
            _ResidualBlock(hidden_dim, expansion=2, dropout=dropout, act_fn_cls=act_cls)
            for _ in hidden_layers])
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if activation in ("GELU", "SiLU", "ReLU"):
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                else:
                    nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, BD, PD):
        theta_s_physics = 1.0 - BD / PD
        h = self.output_norm(self.blocks(self.input_proj(x)))
        return theta_s_physics + self.head(h), theta_s_physics

def pinn_loss(pred, true, phys, cfg):

    L_data = torch.mean((pred - true) ** 2)
    L_con = (torch.mean(torch.relu(-pred) ** 2)
             + torch.mean(torch.relu(pred - 1.0) ** 2)
             + torch.mean(torch.relu(pred - (phys + cfg["phys_margin"])) ** 2))
    L_prior = torch.mean((pred - phys) ** 2)
    return cfg["lambda1"] * L_data + cfg["lambda2"] * L_con + cfg["lambda3"] * L_prior

def train_member(cfg, n_inputs, train_ds, val_ds):
    model = PINN_ThetaS(n_inputs, cfg["hidden_layers"], cfg["dropout"], cfg["activation"]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=50, T_mult=2, eta_min=1e-5)
    t_ldr = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    v_ldr = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False)

    best, best_w, wait, epoch = float("inf"), None, 0, 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        for X_b, y_b, BD_b, PD_b, ph_b in t_ldr:
            opt.zero_grad()
            loss = pinn_loss(model(X_b, BD_b, PD_b)[0], y_b, ph_b, cfg)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val = np.mean([pinn_loss(model(X_b, BD_b, PD_b)[0], y_b, ph_b, cfg).item()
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

def metrics(pred, true):
    pred, true = np.asarray(pred).ravel(), np.asarray(true).ravel()
    ss_res = np.sum((true - pred) ** 2)
    ss_tot = np.sum((true - true.mean()) ** 2)
    return {"n": int(len(true)), "rmse": float(np.sqrt(np.mean((pred - true) ** 2))),
            "mae": float(np.mean(np.abs(pred - true))), "r2": float(1 - ss_res / ss_tot)}

def main(args):
    names = ["pinn_theta_s_ensemble.pt", "scaler_X.pkl"]
    existing = [n for n in names if (SAVED / n).exists()]
    if existing and not args.overwrite:
        raise SystemExit(f"{SAVED} already has {existing}; pass --overwrite to replace them.")

    cfg = dict(CFG)
    if args.smoke:
        cfg.update(epochs=3, n_members=2)

    df = load_data()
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
    res = {k: {"ensemble": metrics(pred[part == k], y[part == k]),
               "porosity_prior": metrics(prior[part == k], y[part == k])}
           for k in ("train", "val", "test")}
    for k, v in res.items():
        e, p = v["ensemble"], v["porosity_prior"]
        print(f"{k:5s} n={e['n']:4d} | PINN_theta_s R2={e['r2']:.4f} RMSE={e['rmse']:.4f} | "
              f"1-BD/PD R2={p['r2']:.4f} RMSE={p['rmse']:.4f}")

    model_config = {"n_inputs": len(FEATURE_COLS), "hidden_layers": cfg["hidden_layers"],
                    "dropout": cfg["dropout"], "activation": cfg["activation"]}
    SAVED.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"ensemble_state_dicts": [m.state_dict() for m in members],
                "model_config": model_config,
                "scaler_mean": scaler.mean_, "scaler_std": scaler.scale_,
                "feature_cols": FEATURE_COLS,
                "lambda1": cfg["lambda1"], "lambda2": cfg["lambda2"],
                "lambda3": cfg["lambda3"], "phys_margin": cfg["phys_margin"]},
               SAVED / "pinn_theta_s_ensemble.pt")
    joblib.dump(scaler, SAVED / "scaler_X.pkl")
    (OUT / "metrics.json").write_text(json.dumps({"config": cfg, "metrics": res}, indent=2))
    lines = ["PINN_theta_s (theta_s) — 10-member ensemble on the shared split.csv",
             f"soils: {len(df)}  train/val/test: "
             + "/".join(str(int((part == k).sum())) for k in ("train", "val", "test")), ""]
    lines += [f"{k:5s}  R2 {v['ensemble']['r2']:.4f}  RMSE {v['ensemble']['rmse']:.4f}  "
              f"MAE {v['ensemble']['mae']:.4f}   (1-BD/PD: R2 {v['porosity_prior']['r2']:.4f})"
              for k, v in res.items()]
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"saved -> {SAVED}")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train PINN_theta_s (theta_s) on the shared split")
    p.add_argument("--overwrite", action="store_true", help="Replace existing checkpoints")
    p.add_argument("--smoke", action="store_true", help="3 epochs, 2 members (wiring check)")
    main(p.parse_args())
