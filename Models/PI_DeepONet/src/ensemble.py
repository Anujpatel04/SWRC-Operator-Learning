import numpy as np
import torch

from .metrics import r2_np
from .train import set_all_seeds, train_pinn_swrc

class EnsembleSWRC:

    def __init__(self, models):
        if not models:
            raise ValueError("EnsembleSWRC requires at least one model")
        self.models = list(models)
        self.use_physics_embedded = self.models[0].use_physics_embedded

    def __len__(self):
        return len(self.models)

    @property
    def encoder(self):
        return self.models[0].encoder

    @property
    def physics_param_head(self):
        return self.models[0].physics_param_head

    @property
    def training(self):
        return any(m.training for m in self.models)

    def eval(self):
        for m in self.models:
            m.eval()
        return self

    def train(self, mode=True):
        for m in self.models:
            m.train(mode)
        return self

    def to(self, device):
        for m in self.models:
            m.to(device)
        return self

    def parameters(self):
        for m in self.models:
            yield from m.parameters()

    def state_dicts(self):
        return [m.state_dict() for m in self.models]

    def __call__(self, x, D, h_tensor, F_tensor, theta_s):
        outs = [m(x, D, h_tensor, F_tensor, theta_s) for m in self.models]
        stacked = tuple(
            torch.stack([o[k] for o in outs], dim=0).mean(dim=0)
            for k in range(len(outs[0]))
        )
        return type(outs[0])(*stacked)

    def member_predictions(self, x, D, h_tensor, F_tensor, theta_s):

        with torch.no_grad():
            return np.stack(
                [m(x, D, h_tensor, F_tensor, theta_s).theta.cpu().numpy()
                 for m in self.models],
                axis=0,
            )

def train_ensemble(cfg, bundle, theta_s, seeds, *, verbose=True, save_dir=None):

    models = []
    per_member_r2 = []
    device = cfg["device"]

    for i, seed in enumerate(seeds):
        if verbose:
            print(f"\n  {'=' * 60}")
            print(f"  Ensemble member {i + 1}/{len(seeds)}  (seed={seed})")
            print(f"  {'=' * 60}")
        set_all_seeds(seed)
        model, _ = train_pinn_swrc(cfg, bundle, theta_s, verbose=False)
        model.eval()

        with torch.no_grad():
            ts_te = theta_s.compute(bundle.test.X_raw, bundle.raw_cols, device)
            pred = model(bundle.test.X_t, bundle.test.D_t,
                         bundle.h_t, bundle.F_t, ts_te).theta
        r2 = r2_np(pred.cpu().numpy().ravel(), bundle.test.y.ravel())
        per_member_r2.append(r2)
        if verbose:
            print(f"  Test R2 (member {i + 1}): {r2:.4f}")

        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            path = save_dir / f"pinn_swrc_seed{seed}.pt"
            torch.save({"model_state_dict": model.state_dict(), "seed": int(seed)}, path)
            if verbose:
                print(f"  Saved: {path}")

        models.append(model)

    if verbose and per_member_r2:
        print(f"\n  Per-member test R2: {[f'{r:.4f}' for r in per_member_r2]}  "
              f"mean={np.mean(per_member_r2):.4f} std={np.std(per_member_r2):.4f}")
    return EnsembleSWRC(models), per_member_r2
