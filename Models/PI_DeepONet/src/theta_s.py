import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

_DEFAULT_FEATURE_COLS = [
    "Clay", "Silt", "Sand", "bd", "pd", "theta_s_physics",
    "Clay_x_bd", "Sand_x_bd", "Silt_x_bd", "Clay_Sand",
    "log_Clay_Sand", "bd_pd_ratio",
]

THETA_S_CLAMP = (0.05, 0.80)

class DeepONetThetaSNet(nn.Module):

    def __init__(self, n_inputs, hidden=192, latent=128, dropout=0.0, activation="Tanh"):
        super().__init__()
        act = {"Tanh": nn.Tanh, "SiLU": nn.SiLU, "GELU": nn.GELU,
               "Mish": nn.Mish, "ReLU": nn.ReLU}[activation]
        self.branch = nn.Sequential(
            nn.Linear(n_inputs, hidden), act(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden, hidden), act(),
            nn.Linear(hidden, latent),
        )
        self.head = nn.Linear(latent, 1)

    def forward(self, x, bd, pd_):
        theta_s_physics = 1.0 - bd / pd_
        return theta_s_physics + self.head(self.branch(x)), theta_s_physics

def build_theta_s_features(raw_df, feature_cols):

    d = raw_df.copy()
    d["theta_s_physics"] = 1.0 - d["bd"] / d["pd"]
    d["Clay_x_bd"] = d["Clay"] * d["bd"]
    d["Sand_x_bd"] = d["Sand"] * d["bd"]
    d["Silt_x_bd"] = d["Silt"] * d["bd"]
    d["Clay_Sand"] = d["Clay"] / (d["Sand"] + 1e-6)
    d["log_Clay_Sand"] = np.log1p(d["Clay_Sand"])
    d["bd_pd_ratio"] = d["bd"] / d["pd"]
    return d[feature_cols].values.astype(np.float32)

class ThetaSModel:

    def __init__(self, members, scaler, feature_cols, device):
        self.members = members
        self.scaler = scaler
        self.feature_cols = list(feature_cols)
        self.device = device

    @classmethod
    def load(cls, cfg, verbose=True):
        device = cfg["device"]
        scaler = joblib.load(cfg["theta_s_scaler_path"])
        ckpt = torch.load(cfg["theta_s_checkpoint"], map_location="cpu",
                          weights_only=False)
        ts_cfg = ckpt["model_config"]
        if ts_cfg.get("architecture") != "deeponet_branch":
            raise ValueError(
                f"{cfg['theta_s_checkpoint']} is not a DeepONet_theta_s checkpoint "
                f"(architecture={ts_cfg.get('architecture')!r}); train it with "
                "theta_s_deeponet/train.py.")

        def _new():
            return DeepONetThetaSNet(
                n_inputs=ts_cfg["n_inputs"], hidden=ts_cfg["branch_hidden"],
                latent=ts_cfg["branch_latent"], dropout=ts_cfg.get("dropout", 0.0),
                activation=ts_cfg.get("activation", "Tanh"))

        members = []
        if "model_state_dict" in ckpt:
            m = _new()
            m.load_state_dict(ckpt["model_state_dict"])
            members.append(m)
        elif ckpt.get("ensemble_state_dicts"):
            for sd in ckpt["ensemble_state_dicts"]:
                m = _new()
                m.load_state_dict(sd)
                members.append(m)
        else:
            raise KeyError(
                "theta_s checkpoint must contain 'model_state_dict' or a non-empty "
                f"'ensemble_state_dicts'. Keys found: {list(ckpt.keys())}"
            )

        for m in members:
            m.eval()
            for p in m.parameters():
                p.requires_grad = False
            m.to(device)

        feature_cols = ckpt.get("feature_cols", _DEFAULT_FEATURE_COLS)
        if verbose:
            print(f"    DeepONet_theta_s: {len(members)} member(s), n_inputs={ts_cfg['n_inputs']}")
        return cls(members, scaler, feature_cols, device)

    def compute(self, raw, columns, device=None):

        device = device or self.device
        if isinstance(raw, torch.Tensor):
            raw = raw.detach().cpu().numpy()
        raw = np.asarray(raw, dtype=np.float32)
        raw_df = pd.DataFrame(raw, columns=list(columns))

        feat_sc = self.scaler.transform(build_theta_s_features(raw_df, self.feature_cols))
        feat_t = torch.tensor(feat_sc, dtype=torch.float32, device=device)
        bd_t = torch.tensor(raw_df["bd"].values.astype(np.float32).reshape(-1, 1),
                            dtype=torch.float32, device=device)
        pd_t = torch.tensor(raw_df["pd"].values.astype(np.float32).reshape(-1, 1),
                            dtype=torch.float32, device=device)
        with torch.no_grad():
            preds = [m(feat_t, bd_t, pd_t)[0] for m in self.members]
            theta_s = torch.stack(preds, dim=0).mean(dim=0)
        return torch.clamp(theta_s, *THETA_S_CLAMP)
