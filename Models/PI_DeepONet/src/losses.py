import torch
import torch.nn as nn

HUBER_DELTA = 0.05

def pinn_loss_swrc(theta_phys, theta_true, src_w=None, use_focal=True, mask=None):

    huber = nn.functional.huber_loss(
        theta_phys, theta_true, delta=HUBER_DELTA, reduction="none"
    )
    if mask is None:
        mask = torch.ones_like(huber)

    if use_focal and huber.shape[0] > 1:
        with torch.no_grad():
            per_sample_err = (huber * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            err_max = per_sample_err.max().clamp(min=1e-6)
            focal_w = 1.0 + 2.0 * (per_sample_err / err_max)
        huber = huber * focal_w.unsqueeze(1)

    if src_w is not None:
        sw = src_w.view(-1, 1)
        sw = sw / (sw.mean() + 1e-12)
        huber = huber * sw

    return (huber * mask).sum() / mask.sum().clamp(min=1.0)

def residual_loss(nn_correction, theta_true, theta_phys, mask=None):

    target = (theta_true - theta_phys).detach()
    el = nn.functional.huber_loss(
        nn_correction, target, delta=HUBER_DELTA, reduction="none"
    )
    if mask is None:
        return el.mean()
    return (el * mask).sum() / mask.sum().clamp(min=1.0)

def masked_huber(pred, target, mask=None):

    el = nn.functional.huber_loss(pred, target, delta=HUBER_DELTA, reduction="none")
    if mask is None:
        return el.mean()
    return (el * mask).sum() / mask.sum().clamp(min=1.0)
