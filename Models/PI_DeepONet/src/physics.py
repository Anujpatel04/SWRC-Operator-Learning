import numpy as np
import torch

from .constants import H_CONST

def log10_h_fourier_features(log10_h, freqs):

    v = log10_h.reshape(-1, 1)
    if freqs is None or freqs.numel() == 0:
        return v
    xfm = v * freqs.view(1, -1) * (2.0 * np.pi)
    return torch.cat([v, torch.sin(xfm), torch.cos(xfm)], dim=-1)

def compute_swrc_physics(a1, b1, a2, b2, w, s, theta_s, D_batch, h_tensor,
                         F_tensor, sharpness_factor=None, kappa=H_CONST):

    a1 = torch.clamp(a1, min=1e-3, max=100.0)
    a2 = torch.clamp(a2, min=1e-3, max=100.0)
    b1 = torch.clamp(b1, min=1e-3, max=3.0)
    b2 = torch.clamp(b2, min=1e-3, max=3.0)
    w = torch.clamp(w, 0.05, 0.95)
    theta_s = torch.clamp(theta_s, 0.05, 1.0)

    R = torch.clamp(D_batch / 2.0, min=1e-6)
    log_R = torch.log(R)
    F_up = F_tensor.unsqueeze(0).expand(R.shape[0], -1)

    log_r1 = torch.log(a1) + b1 * log_R
    log_r2 = torch.log(a2) + b2 * log_R
    r1 = torch.exp(torch.clamp(log_r1, -13.8, 9.21))
    r2 = torch.exp(torch.clamp(log_r2, -13.8, 9.21))
    r = torch.clamp(w * r1 + (1.0 - w) * r2, min=1e-6, max=1e4)

    delta_F_up = F_up[:, 1:] - F_up[:, :-1]
    delta_R_up = torch.clamp(R[:, 1:] - R[:, :-1], min=1e-10)
    f_R_mid = delta_F_up / delta_R_up
    f_R = torch.cat([
        f_R_mid[:, :1],
        (f_R_mid[:, :-1] + f_R_mid[:, 1:]) / 2.0,
        f_R_mid[:, -1:],
    ], dim=1)
    f_R = torch.clamp(f_R, 0, 1e6)

    dR_norm = torch.clamp(R[:, 1:] - R[:, :-1], min=0)
    area_fR = (0.5 * (f_R[:, :-1] + f_R[:, 1:]) * dR_norm).sum(dim=1, keepdim=True) + 1e-12
    f_R = f_R / area_fR

    R_safe = R.clamp(min=1e-8)
    dr1_dR = a1 * b1 * torch.pow(R_safe, b1 - 1.0)
    dr2_dR = a2 * b2 * torch.pow(R_safe, b2 - 1.0)
    dr_dR = torch.clamp(torch.abs(w * dr1_dR + (1.0 - w) * dr2_dR), min=1e-10)
    f_r = torch.clamp(f_R / dr_dR, 0, 1e6)

    integrand = torch.clamp(r ** 3 * f_r, 0, 1e10)
    r_sorted, sort_idx = torch.sort(r, dim=1)
    intg_sorted = integrand.gather(1, sort_idx)

    r_crit = kappa / h_tensor

    r_s_exp = r_sorted.unsqueeze(2)
    intg_exp = intg_sorted.unsqueeze(2)
    log_r_s_exp = torch.log(r_sorted.clamp(min=1e-6)).unsqueeze(2)
    log_r_crit_exp = torch.log(r_crit.clamp(min=1e-6)).unsqueeze(0).unsqueeze(0)

    r_mean = r_sorted.mean(dim=1, keepdim=True).unsqueeze(2).clamp(min=1e-6)

    sharpness = 0.1 * r_mean + 1e-8
    if sharpness_factor is not None:
        sharpness = sharpness * sharpness_factor.unsqueeze(2)

    soft_mask = torch.sigmoid((log_r_crit_exp - log_r_s_exp) / sharpness)
    intg_soft = intg_exp * soft_mask

    dr = torch.clamp(r_s_exp[:, 1:, :] - r_s_exp[:, :-1, :], min=0)
    trapz = 0.5 * (intg_soft[:, :-1, :] + intg_soft[:, 1:, :]) * dr
    theta_integral = trapz.sum(dim=1)

    scale = theta_integral.mean(dim=1, keepdim=True) + 1e-6
    theta_integral = theta_integral / scale

    theta_raw = s * theta_integral
    ts = theta_s.expand_as(theta_raw)
    theta = torch.clamp(theta_raw, min=torch.zeros_like(theta_raw), max=ts)
    return theta, theta_raw
