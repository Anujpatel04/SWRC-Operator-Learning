import numpy as np
import torch
import torch.nn as nn

from .constants import SEED
from .metrics import r2_np
from .train import train_pinn_swrc

N_ENSEMBLE = 5

class EnsembleSWRC(nn.Module):

    def __init__(self, members, weights=None):
        super().__init__()
        self.members = nn.ModuleList(members)
        w = torch.tensor(weights if weights is not None else [1.0] * len(members),
                         dtype=torch.float32)
        self.register_buffer("weights", w / w.sum())

    def forward(self, X, D, h_tensor, F_tensor, theta_s):
        outs = [m(X, D, h_tensor, F_tensor, theta_s) for m in self.members]
        weighted = []
        for i in range(len(outs[0])):
            stacked = torch.stack([o[i] for o in outs], dim=0)
            w = self.weights.view(-1, *([1] * (stacked.dim() - 1)))
            weighted.append((stacked * w).sum(dim=0))
        return tuple(weighted)

def _val_r2(model, bundle, theta_s):
    model.eval()
    with torch.no_grad():
        ts_val = theta_s.compute_batch(bundle.Xr_val)
        vp, *_ = model(bundle.X_vl_t, bundle.D_vl_t, bundle.h_t, bundle.F_t, ts_val)
    return r2_np(vp.cpu().numpy().flatten(), bundle.y_val.flatten())

def train_ensemble(cfg, bundle, theta_s, base_model, n_members=N_ENSEMBLE):

    device = cfg["device"]
    members = [base_model]
    member_val_r2 = [_val_r2(base_model, bundle, theta_s)]
    print(f"Member 1/{n_members} — Val R²: {member_val_r2[0]:.4f}")

    for k in range(1, n_members):
        seed_k = SEED + k
        torch.manual_seed(seed_k)
        np.random.seed(seed_k)
        print(f"\n--- Member {k+1}/{n_members} (seed={seed_k}) ---")
        member_k, _ = train_pinn_swrc(cfg, bundle, theta_s, verbose=False)
        members.append(member_k)
        r2_k = _val_r2(member_k, bundle, theta_s)
        member_val_r2.append(r2_k)
        print(f"    Val R²: {r2_k:.4f}")

    ensemble = EnsembleSWRC(members).to(device)
    ensemble.eval()
    print(f"\nEnsemble weights: {ensemble.weights.cpu().numpy().round(3)}")

    return ensemble, members, member_val_r2
