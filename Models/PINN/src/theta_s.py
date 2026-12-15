import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

_DEFAULT_FEAT_COLS = [
    "Clay", "Silt", "Sand", "bd", "pd", "theta_s_physics",
    "Clay_x_bd", "Sand_x_bd", "Silt_x_bd", "Clay_Sand", "log_Clay_Sand", "bd_pd_ratio",
]

class _ResidualBlock(nn.Module):
    def __init__(self, dim, expansion=2, dropout=0.1, act_fn_cls=nn.GELU):
        super().__init__()
        hidden = dim * expansion
        self.norm = nn.LayerNorm(dim)
        self.fc1  = nn.Linear(dim, hidden)
        self.act  = act_fn_cls()
        self.drop = nn.Dropout(dropout)
        self.fc2  = nn.Linear(hidden, dim)

    def forward(self, x):
        h = self.norm(x)
        h = self.fc2(self.drop(self.act(self.fc1(h))))
        return x + h

class _ThetaSWrapper(nn.Module):
    def __init__(self, n_inputs, hidden_layers, dropout=0.1, activation="GELU"):
        super().__init__()
        act_cls    = {"Tanh": nn.Tanh, "ReLU": nn.ReLU, "SiLU": nn.SiLU, "GELU": nn.GELU}[activation]
        hidden_dim = hidden_layers[0]
        n_blocks   = len(hidden_layers)
        self.input_proj = nn.Sequential(
            nn.Linear(n_inputs, hidden_dim),
            nn.LayerNorm(hidden_dim),
            act_cls(),
            nn.Dropout(dropout),
        )
        self.blocks      = nn.Sequential(*[_ResidualBlock(hidden_dim, dropout=dropout, act_fn_cls=act_cls) for _ in range(n_blocks)])
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.head        = nn.Linear(hidden_dim, 1)

    def forward(self, x, BD, PD):
        theta_s_physics = 1.0 - BD / PD
        h = self.output_norm(self.blocks(self.input_proj(x)))
        return theta_s_physics + self.head(h), theta_s_physics

class ThetaSModel:

    def __init__(self, models, scaler, feat_cols, psd_cols, device):
        self.models    = models
        self.scaler    = scaler
        self.feat_cols = feat_cols
        self.psd_cols  = list(psd_cols)
        self.device    = device
        self.raw_cols  = self.psd_cols + ["bd", "pd", "OM", "Clay", "Silt", "Sand"]

    @classmethod
    def load(cls, cfg):
        scaler = joblib.load(cfg["theta_s_scaler_path"])
        ckpt   = torch.load(cfg["theta_s_checkpoint"], map_location="cpu", weights_only=False)
        ts_cfg = ckpt["model_config"]
        feat_cols = ckpt.get("feature_cols", _DEFAULT_FEAT_COLS)

        if ckpt.get("ensemble_state_dicts"):
            state_dicts = list(ckpt["ensemble_state_dicts"])
        elif "model_state_dict" in ckpt:
            state_dicts = [ckpt["model_state_dict"]]
        else:
            raise KeyError(f"θ_s checkpoint missing state dicts. Keys: {list(ckpt.keys())}")

        device = cfg["device"]
        models = []
        for sd in state_dicts:
            m = _ThetaSWrapper(
                n_inputs      = ts_cfg["n_inputs"],
                hidden_layers = ts_cfg["hidden_layers"],
                dropout       = ts_cfg.get("dropout", 0.1),
                activation    = ts_cfg.get("activation", "GELU"),
            )
            m.load_state_dict(sd)
            m.eval()
            for p in m.parameters():
                p.requires_grad = False
            m.to(device)
            models.append(m)

        print(f"θ_s PINN_theta_s: {len(models)} ensemble member(s) loaded")
        return cls(models, scaler, feat_cols, cfg["psd_cols"], device)

    def _build_features(self, raw_df):
        d = raw_df.copy()
        d["theta_s_physics"] = 1.0 - d["bd"] / d["pd"]
        d["Clay_x_bd"]       = d["Clay"] * d["bd"]
        d["Sand_x_bd"]       = d["Sand"] * d["bd"]
        d["Silt_x_bd"]       = d["Silt"] * d["bd"]
        d["Clay_Sand"]       = d["Clay"] / (d["Sand"] + 1e-6)
        d["log_Clay_Sand"]   = np.log1p(d["Clay_Sand"])
        d["bd_pd_ratio"]     = d["bd"] / d["pd"]
        return d[self.feat_cols].values.astype(np.float32)

    def compute_batch(self, raw_np, device=None):

        device = device or self.device
        if torch.is_tensor(raw_np):
            raw_np = raw_np.detach().cpu().numpy()
        raw_df  = pd.DataFrame(raw_np, columns=self.raw_cols)
        feat_sc = self.scaler.transform(self._build_features(raw_df))
        feat_t  = torch.tensor(feat_sc, dtype=torch.float32, device=device)
        bd_t    = torch.tensor(raw_df["bd"].values.astype(np.float32).reshape(-1, 1), dtype=torch.float32, device=device)
        pd_t    = torch.tensor(raw_df["pd"].values.astype(np.float32).reshape(-1, 1), dtype=torch.float32, device=device)
        with torch.no_grad():
            preds = [m(feat_t, bd_t, pd_t)[0] for m in self.models]
            theta_s = torch.stack(preds, dim=0).mean(dim=0)
        return torch.clamp(theta_s, 0.05, 0.80)
