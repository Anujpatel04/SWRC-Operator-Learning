from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn

from .constants import H_CONST, H_POINTS, PERCENTILES
from .physics import compute_swrc_physics, log10_h_fourier_features

ACTIVATIONS = {
    "Tanh": nn.Tanh, "SiLU": nn.SiLU, "ReLU": nn.ReLU,
    "GELU": nn.GELU, "Mish": nn.Mish,
}

def activation_cls(name):
    return ACTIVATIONS.get(name, nn.SiLU)

class SWRCOutput(NamedTuple):

    theta: torch.Tensor
    theta_phys: torch.Tensor
    nn_correction: torch.Tensor

class BranchPSD(nn.Module):

    def __init__(self, n_psd=10, hidden=128, latent=32, act_fn_cls=nn.SiLU, dropout=0.0):
        super().__init__()
        self.n_psd = n_psd
        self.conv1 = nn.Conv1d(2, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.act = act_fn_cls()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.mlp = nn.Sequential(
            nn.Linear(64 * n_psd, hidden),
            act_fn_cls(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden, latent),
        )

    def forward(self, log_D, p_pos):
        if p_pos.dim() == 1:
            p_pos = p_pos.unsqueeze(0).expand_as(log_D)
        x = torch.stack([log_D, p_pos], dim=1)
        x = self.act(self.conv1(x))
        x = self.dropout(self.act(self.conv2(x)))
        return self.mlp(x.flatten(1))

class BranchScalar(nn.Module):

    def __init__(self, n_soil=6, hidden=64, latent=32, act_fn_cls=nn.SiLU, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_soil, hidden),
            act_fn_cls(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden, hidden),
            act_fn_cls(),
            nn.Linear(hidden, latent),
        )

    def forward(self, x):
        return self.net(x)

class SWRCSoilEncoder(nn.Module):

    def __init__(self, n_psd=10, n_soil=6, latent_p=64, branch_hidden=128,
                 activation="SiLU", dropout=0.0):
        super().__init__()
        act_fn_cls = activation_cls(activation)
        self.n_psd = n_psd
        self.n_soil = n_soil
        self.latent_p = int(latent_p)

        pct = (PERCENTILES if n_psd == len(PERCENTILES)
               else np.linspace(0.05, 0.95, n_psd).astype(np.float32))
        self.register_buffer("psd_pct", torch.tensor(pct, dtype=torch.float32))

        psd_lat = max(self.latent_p // 2, 16)
        soil_lat = max(self.latent_p // 2, 16)

        self.branch_psd = BranchPSD(
            n_psd=n_psd, hidden=branch_hidden, latent=psd_lat,
            act_fn_cls=act_fn_cls, dropout=dropout,
        )
        self.branch_soil = BranchScalar(
            n_soil=n_soil, hidden=max(branch_hidden // 2, 32), latent=soil_lat,
            act_fn_cls=act_fn_cls, dropout=dropout,
        )
        self.combine = nn.Sequential(
            nn.Linear(psd_lat + soil_lat, branch_hidden),
            act_fn_cls(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(branch_hidden, self.latent_p),
        )

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(self, x, D):
        log_D = torch.log10(D.clamp(min=1e-6))
        log_D = log_D - log_D.mean(dim=1, keepdim=True)
        psd_lat = self.branch_psd(log_D, self.psd_pct)
        soil_lat = self.branch_soil(x[:, -self.n_soil:])
        return self.combine(torch.cat([psd_lat, soil_lat], dim=1))

class TrunkNet(nn.Module):

    def __init__(self, coord_dim, latent_p, hidden=128, n_layers=3,
                 act_fn_cls=nn.SiLU, dropout=0.05):
        super().__init__()
        layers = [nn.Linear(coord_dim, hidden), nn.LayerNorm(hidden), act_fn_cls()]
        for _ in range(max(1, n_layers - 1)):
            layers += [nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
                       act_fn_cls(), nn.Dropout(dropout)]
        layers.append(nn.Linear(hidden, latent_p))
        self.net = nn.Sequential(*layers)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, coord_feat):
        return self.net(coord_feat)

class PhysicsParameterHead(nn.Module):

    def __init__(self, latent_p, hidden=48, dropout=0.0):
        super().__init__()
        d = dropout if dropout and dropout > 0 else 0.0
        self.net = nn.Sequential(
            nn.Linear(int(latent_p), hidden),
            nn.SiLU(),
            nn.Dropout(d) if d > 0 else nn.Identity(),
            nn.Linear(hidden, 7),
        )
        nn.init.xavier_uniform_(self.net[-1].weight, gain=0.5)
        nn.init.zeros_(self.net[-1].bias)
        for idx, val in enumerate([-0.43, 0.54, -0.43, 1.21, 0.0, 0.54, 0.54]):
            nn.init.constant_(self.net[-1].bias[idx], val)

    def forward(self, beta):
        raw = self.net(beta)
        sp = torch.nn.functional.softplus
        return (
            sp(raw[:, 0:1]) + 1e-3,
            sp(raw[:, 1:2]) + 1e-3,
            sp(raw[:, 2:3]) + 1e-3,
            sp(raw[:, 3:4]) + 1e-3,
            torch.sigmoid(raw[:, 4:5]),
            sp(raw[:, 5:6]) + 1e-3,
            sp(raw[:, 6:7]) + 1e-3,
        )

class DeepONetSWRC(nn.Module):

    def __init__(self, n_inputs, dropout=0.0, activation="SiLU", n_h_points=None,
                 n_psd=10, n_soil=6, latent_p=64, branch_hidden=128,
                 trunk_hidden=128, trunk_n_layers=3, n_fourier_h=4,
                 use_physics_embedded=True, capillary_kappa_cm=H_CONST,
                 physics_cutoff_sharpness=40.0, physics_pore_weight_power=3.0,
                 physics_normalize_pdfs=True):
        super().__init__()
        self.n_inputs = int(n_inputs)
        self.n_h = int(n_h_points) if n_h_points is not None else len(H_POINTS)
        self.n_psd = int(n_psd)
        self.n_soil = int(n_soil)
        self.latent_p = int(latent_p)
        self.use_physics_embedded = bool(use_physics_embedded)
        self.capillary_kappa_cm = float(capillary_kappa_cm)

        self.physics_cutoff_sharpness = float(physics_cutoff_sharpness)
        self.physics_pore_weight_power = float(physics_pore_weight_power)
        self.physics_normalize_pdfs = bool(physics_normalize_pdfs)

        act_fn_cls = activation_cls(activation)

        nf = int(n_fourier_h)
        self.n_fourier_h = nf
        if nf > 0:
            self.register_buffer(
                "coord_freqs",
                torch.tensor([0.5 * (2 ** i) for i in range(nf)], dtype=torch.float32),
            )
            coord_dim = 1 + 2 * nf
        else:
            self.coord_freqs = None
            coord_dim = 1

        self.encoder = SWRCSoilEncoder(
            n_psd=n_psd, n_soil=n_soil, latent_p=self.latent_p,
            branch_hidden=branch_hidden, activation=activation, dropout=dropout,
        )
        self.trunk = TrunkNet(
            coord_dim=coord_dim, latent_p=self.latent_p, hidden=trunk_hidden,
            n_layers=trunk_n_layers, act_fn_cls=act_fn_cls, dropout=dropout,
        )

        self.branch_norm = nn.LayerNorm(self.latent_p)
        self.trunk_norm = nn.LayerNorm(self.latent_p)
        self.output_proj = nn.Sequential(
            nn.Linear(self.latent_p, self.latent_p),
            act_fn_cls(),
            nn.Linear(self.latent_p, 1),
        )
        self.deeponet_bias = nn.Parameter(torch.zeros(1))

        if self.use_physics_embedded:
            self.physics_param_head = PhysicsParameterHead(
                self.latent_p,
                hidden=max(32, self.latent_p // 2),
                dropout=float(dropout) if dropout and dropout > 0 else 0.0,
            )

        self._correction_frozen = False

    def freeze_deeponet_correction(self):

        self._correction_frozen = True
        for module in (self.trunk, self.trunk_norm, self.branch_norm, self.output_proj):
            for p in module.parameters():
                p.requires_grad = False
        self.deeponet_bias.requires_grad = False

    def unfreeze_deeponet_correction(self):
        self._correction_frozen = False
        for module in (self.trunk, self.trunk_norm, self.branch_norm, self.output_proj):
            for p in module.parameters():
                p.requires_grad = True
        self.deeponet_bias.requires_grad = True

    def coord_features(self, h_tensor):
        log10_h = torch.log10(h_tensor.reshape(-1).clamp(min=1e-12))
        return log10_h_fourier_features(log10_h, self.coord_freqs)

    def forward(self, x, D, h_tensor, F_tensor, theta_s):
        beta = self.encoder.encode(x, D)

        trunk_out = self.trunk(self.coord_features(h_tensor))
        b_n = self.branch_norm(beta)
        t_n = self.trunk_norm(trunk_out)
        interaction = b_n.unsqueeze(1) * t_n.unsqueeze(0)
        nn_correction = self.output_proj(interaction).squeeze(-1) + self.deeponet_bias
        if self._correction_frozen:
            nn_correction = torch.zeros_like(nn_correction)

        if self.use_physics_embedded:
            a1, b1, a2, b2, w, s, sf = self.physics_param_head(beta)
            theta_phys, _ = compute_swrc_physics(
                a1, b1, a2, b2, w, s, theta_s, D,
                torch.as_tensor(h_tensor, dtype=D.dtype, device=D.device),
                F_tensor, sharpness_factor=sf, kappa=self.capillary_kappa_cm,
            )
            theta_final = theta_phys + nn_correction
        else:
            theta_phys = nn_correction
            theta_final = nn_correction

        return SWRCOutput(theta_final, theta_phys, nn_correction)

    @torch.no_grad()
    def physics_diagnostics(self, x, D, h_tensor, F_tensor, theta_s, max_batch=64):

        if not self.use_physics_embedded:
            return {}
        was_train = self.training
        self.eval()
        try:
            x, D, theta_s = x[:max_batch], D[:max_batch], theta_s[:max_batch]
            beta = self.encoder.encode(x, D)
            a1, b1, a2, b2, w, s, sf = self.physics_param_head(beta)
            theta_phys, _ = compute_swrc_physics(
                a1, b1, a2, b2, w, s, theta_s, D, h_tensor, F_tensor,
                sharpness_factor=sf, kappa=self.capillary_kappa_cm,
            )
            trunk_out = self.trunk(self.coord_features(h_tensor))
            interaction = self.branch_norm(beta).unsqueeze(1) * self.trunk_norm(trunk_out).unsqueeze(0)
            corr = self.output_proj(interaction).squeeze(-1) + self.deeponet_bias
            return {
                "var_theta_phys_across_h": float(theta_phys.var(dim=1, unbiased=False).mean()),
                "mean_span_theta_phys": float(
                    (theta_phys.max(dim=1).values - theta_phys.min(dim=1).values).mean()),
                "theta_phys_mean": float(theta_phys.mean()),
                "nn_correction_mean": float(corr.mean()),
                "nn_correction_std_h": float(corr.std(dim=1, unbiased=False).mean()),
                "a1_mean": float(a1.mean()), "a2_mean": float(a2.mean()),
                "b1_mean": float(b1.mean()), "b2_mean": float(b2.mean()),
                "w_mean": float(w.mean()), "s_mean": float(s.mean()),
                "sf_mean": float(sf.mean()),
            }
        finally:
            self.train(was_train)

def model_config_from_cfg(cfg, n_inputs, n_h_points):

    return {
        "architecture": "DeepONet",
        "n_inputs": int(n_inputs),
        "n_fourier_h": int(cfg.get("n_fourier_h", 4)),
        "latent_p": int(cfg.get("latent_p", 64)),
        "branch_hidden": int(cfg.get("branch_hidden", 128)),
        "trunk_hidden": int(cfg.get("trunk_hidden", 128)),
        "trunk_n_layers": int(cfg.get("trunk_n_layers", 3)),
        "dropout": float(cfg.get("dropout", 0.0)),
        "activation": cfg.get("activation", "SiLU"),
        "n_h_points": int(n_h_points),
        "n_psd": len(cfg["psd_cols"]),
        "n_soil": len(cfg["soil_cols"]),
        "use_physics_embedded": bool(cfg.get("use_physics_embedded", True)),
        "physics_cutoff_sharpness": float(cfg.get("physics_cutoff_sharpness", 40.0)),
        "physics_capillary_kappa_cm": float(cfg.get("physics_capillary_kappa_cm", H_CONST)),
        "physics_pore_weight_power": float(cfg.get("physics_pore_weight_power", 3.0)),
        "physics_normalize_pdfs": bool(cfg.get("physics_normalize_pdfs", True)),
    }

def build_model_from_config(model_config, device="cpu"):

    mc = model_config
    return DeepONetSWRC(
        n_inputs=mc["n_inputs"],
        dropout=mc.get("dropout", 0.0),
        activation=mc.get("activation", "SiLU"),
        n_h_points=mc.get("n_h_points", len(H_POINTS)),
        n_psd=mc.get("n_psd", 10),
        n_soil=mc.get("n_soil", 6),
        latent_p=mc.get("latent_p", 64),
        branch_hidden=mc.get("branch_hidden", 128),
        trunk_hidden=mc.get("trunk_hidden", 128),
        trunk_n_layers=mc.get("trunk_n_layers", 3),
        n_fourier_h=mc.get("n_fourier_h", 4),
        use_physics_embedded=bool(mc.get("use_physics_embedded", True)),
        capillary_kappa_cm=mc.get("physics_capillary_kappa_cm", H_CONST),
        physics_cutoff_sharpness=mc.get("physics_cutoff_sharpness", 40.0),
        physics_pore_weight_power=mc.get("physics_pore_weight_power", 3.0),
        physics_normalize_pdfs=bool(mc.get("physics_normalize_pdfs", True)),
    ).to(device)

def build_model(cfg, n_inputs, n_h_points):

    return build_model_from_config(
        model_config_from_cfg(cfg, n_inputs, n_h_points), device=cfg["device"]
    )
