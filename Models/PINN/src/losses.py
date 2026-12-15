import torch
import torch.nn as nn

def pinn_loss_swrc(theta_pred_clamped, theta_true, theta_s,
                   lambda2, theta_pred_raw, correction,
                   lambda_res=0.5, src_w=None):

    tp = theta_pred_clamped
    ts = theta_s if theta_s.shape == tp.shape else theta_s.expand_as(tp)
    theta_phys = torch.clamp(theta_pred_raw, min=torch.zeros_like(theta_pred_raw), max=ts)

    sw = None
    if src_w is not None:
        sw = src_w.view(-1, 1)
        sw = sw / (sw.mean() + 1e-12)

    def _huber(a, b):
        h = nn.functional.huber_loss(a, b, delta=0.05, reduction="none")
        return (h * sw).mean() if sw is not None else h.mean()

    L_physics = _huber(theta_phys, theta_true)
    L_res     = _huber(correction, (theta_true - theta_phys).detach()) if lambda_res > 0 else tp.new_tensor(0.0)
    return lambda2 * L_physics + lambda_res * L_res
