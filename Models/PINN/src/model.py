import numpy as np
import torch
import torch.nn as nn

from .constants import H_POINTS
from .physics import compute_swrc_physics

class FeatureInteraction(nn.Module):

    def __init__(self, d_psd=10, d_soil=5, d_hidden=64, n_heads=4):
        super().__init__()
        self.d_psd   = d_psd
        self.d_soil  = d_soil
        self.psd_proj   = nn.Linear(d_psd,  d_hidden)
        self.soil_proj  = nn.Linear(d_soil, d_hidden)
        self.cross_attn = nn.MultiheadAttention(d_hidden, num_heads=n_heads, batch_first=True)
        self.norm       = nn.LayerNorm(d_hidden)
        self.out_proj   = nn.Linear(2 * d_hidden, d_hidden)

    def forward(self, x):
        psd_emb  = self.psd_proj(x[:, :self.d_psd]).unsqueeze(1)
        soil_emb = self.soil_proj(x[:, self.d_psd:]).unsqueeze(1)
        combined = torch.cat([psd_emb, soil_emb], dim=1)
        attn_out, _ = self.cross_attn(combined, combined, combined)
        attn_out = self.norm(attn_out + combined)
        return self.out_proj(attn_out.flatten(1))

class ResidualBlock(nn.Module):
    def __init__(self, in_dim, out_dim, act_fn, dropout=0.0):
        super().__init__()
        self.linear   = nn.Linear(in_dim, out_dim)
        self.bn       = nn.BatchNorm1d(out_dim)
        self.act      = act_fn()
        self.dropout  = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.use_skip = (in_dim == out_dim)

    def forward(self, x):
        out = self.dropout(self.act(self.bn(self.linear(x))))
        return out + x if self.use_skip else out

class PINN_SWRC(nn.Module):

    def __init__(self, n_inputs, hidden_layers, dropout=0.1, activation="SiLU",
                 n_h_points=None, n_psd=10, n_soil=5, cos_theta=1.0, use_bimodal=True):
        super().__init__()
        self.n_h         = n_h_points if n_h_points is not None else len(H_POINTS)
        self.cos_theta   = cos_theta
        self.use_bimodal = use_bimodal
        act_fn           = {"Tanh": nn.Tanh, "SiLU": nn.SiLU, "ReLU": nn.ReLU, "GELU": nn.GELU}[activation]

        interaction_dim = 64
        self.feature_interaction = FeatureInteraction(d_psd=n_psd, d_soil=n_soil,
                                                       d_hidden=interaction_dim, n_heads=4)

        backbone_layers, in_dim = [], n_inputs + interaction_dim
        for h in hidden_layers:
            backbone_layers.append(ResidualBlock(in_dim, h, act_fn, dropout))
            in_dim = h
        self.backbone = nn.Sequential(*backbone_layers)

        self.head_log_a1    = nn.Linear(in_dim, 1)
        self.head_b1        = nn.Linear(in_dim, 1)
        self.head_da        = nn.Linear(in_dim, 1)
        self.head_db        = nn.Linear(in_dim, 1)
        self.head_w         = nn.Linear(in_dim, 1)
        self.head_s         = nn.Linear(in_dim, 1)
        self.head_sharpness = nn.Linear(in_dim, 1)
        self.softplus       = nn.Softplus()

        self.latent_p    = 64
        self.n_fourier   = 4
        self.branch_proj = nn.Linear(in_dim, self.latent_p)

        trunk_hidden = 64
        coord_dim    = 1 + 2 * self.n_fourier
        self.trunk = nn.Sequential(
            nn.Linear(coord_dim, trunk_hidden), nn.LayerNorm(trunk_hidden), act_fn(),
            nn.Linear(trunk_hidden, trunk_hidden), nn.LayerNorm(trunk_hidden), act_fn(),
            nn.Linear(trunk_hidden, self.latent_p),
        )
        self.correction_bias = nn.Parameter(torch.zeros(1))

        freqs = torch.tensor([0.5 * (2.0 ** i) for i in range(self.n_fourier)], dtype=torch.float32)
        self.register_buffer("fourier_freqs", freqs)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

        nn.init.constant_(self.head_log_a1.bias, -0.7)
        nn.init.constant_(self.head_b1.bias,      1.18)
        nn.init.constant_(self.head_da.bias,       0.0)
        nn.init.constant_(self.head_db.bias,       0.0)
        nn.init.constant_(self.head_w.bias,        0.0)
        nn.init.constant_(self.head_s.bias,        0.0)
        nn.init.constant_(self.head_sharpness.bias, 0.0)

        with torch.no_grad():
            self.trunk[-1].weight.mul_(0.1)
            self.trunk[-1].bias.mul_(0.1)
            self.branch_proj.weight.mul_(0.1)
            self.branch_proj.bias.mul_(0.0)

    def _physics_knobs(self, feat):
        log_a1 = torch.clamp(self.head_log_a1(feat), -6.0, 4.0)
        a1     = torch.exp(log_a1)
        b1     = torch.clamp(nn.functional.softplus(self.head_b1(feat)) + 0.05, 0.05, 2.5)

        da     = nn.functional.softplus(self.head_da(feat))
        log_a2 = torch.clamp(log_a1 - da, -6.0, 4.0)
        a2     = torch.exp(log_a2)
        db     = nn.functional.softplus(self.head_db(feat))
        b2     = torch.clamp(b1 + db, 0.05, 3.0)

        w  = 0.05 + 0.90 * torch.sigmoid(self.head_w(feat))
        s  = torch.clamp(self.softplus(self.head_s(feat)) + 1e-6, 0.01, 2.0)
        sf = 0.2 + 4.8 * torch.sigmoid(self.head_sharpness(feat))

        if not self.use_bimodal:
            a2, b2, w = a1, b1, torch.ones_like(w)

        return a1, b1, a2, b2, w, s, sf

    def physics_knobs(self, x):
        feat = self.backbone(torch.cat([x, self.feature_interaction(x)], dim=1))
        return self._physics_knobs(feat)

    def forward(self, x, D, h_tensor, F_tensor, theta_s):
        feat = self.backbone(torch.cat([x, self.feature_interaction(x)], dim=1))
        a1, b1, a2, b2, w, s, sf = self._physics_knobs(feat)

        theta_phys, theta_raw = compute_swrc_physics(
            a1, b1, a2, b2, w, s, theta_s, D, h_tensor, F_tensor,
            sharpness_factor=sf, cos_theta=self.cos_theta,
        )

        beta       = self.branch_proj(feat)
        log_h      = torch.log10(h_tensor.clamp(min=1e-6)).view(-1, 1)
        xfm        = log_h * self.fourier_freqs.view(1, -1) * (2.0 * np.pi)
        coord      = torch.cat([log_h, torch.sin(xfm), torch.cos(xfm)], dim=-1)
        t_h        = self.trunk(coord)
        correction = beta @ t_h.t() + self.correction_bias

        return theta_phys + correction, theta_raw, a1, b1, a2, b2, w, s, correction
