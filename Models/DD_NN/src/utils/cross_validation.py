import time
from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.model_selection import KFold, train_test_split

from ..config import (
    MODEL_CONFIG,
    N_CV_FOLDS,
    RANDOM_SEED,
    STANDARD_SUCTIONS,
    TRAINING_CONFIG,
)

N_OUT = len(STANDARD_SUCTIONS)
from ..data.preprocessing import create_data_loaders, scale_features
from ..evaluation.metrics import evaluate_model
from ..models.network import SoilHydraulicNN
from ..training.trainer import Trainer
from ..training.utils import set_seed

def cross_validate(
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = N_CV_FOLDS,
    device: torch.device = torch.device("cpu"),
    verbose: bool = True,
) -> List[Dict]:
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)
    fold_results: List[Dict] = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
        if verbose:
            print(f"\n{'=' * 50}\nFold {fold + 1}/{n_folds}\n{'=' * 50}")

        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        X_train, X_val, _, _ = scale_features(X_train, X_val)

        set_seed(RANDOM_SEED + fold)
        model = SoilHydraulicNN(
            input_dim=X.shape[1], output_dim=N_OUT, **MODEL_CONFIG,
        )
        train_loader, val_loader = create_data_loaders(X_train, y_train, X_val, y_val)
        trainer = Trainer(model, device=device)
        trainer.fit(
            train_loader, val_loader,
            num_epochs=200, patience=30,
            verbose=verbose, print_every=25,
        )
        _, metrics = evaluate_model(model, X_val, y_val[:, :N_OUT], device)

        fold_results.append({
            "fold": fold + 1,
            "val_rmse": metrics["rmse"],
            "val_r2": metrics["r2"],
            "model": trainer.get_model(),
        })
        if verbose:
            print(f"Fold {fold+1} Results: RMSE={metrics['rmse']:.4f}, R²={metrics['r2']:.4f}")

    return fold_results

def _resolve_subset_sizes(n_total: int, subset_sizes: Optional[List[int]]) -> np.ndarray:
    default_sizes = np.array([200, 400, 600, 800, 1000, 1200], dtype=int)
    if subset_sizes is None:
        if n_total < default_sizes.max():
            start = min(200, n_total)
            sizes = np.linspace(start, n_total, 6, dtype=int)
        else:
            sizes = default_sizes
    else:
        sizes = np.asarray(subset_sizes, dtype=int)

    sizes = np.unique(sizes)
    sizes = sizes[(sizes >= 20) & (sizes <= n_total)]
    if sizes.size == 0:
        raise ValueError("No valid subset sizes. Use values between 20 and dataset size.")
    return sizes

def run_learning_curve(
    X: np.ndarray,
    y: np.ndarray,
    device: torch.device = torch.device("cpu"),
    verbose: bool = True,
    num_runs: int = 50,
    subset_sizes: Optional[List[int]] = None,
) -> Dict[str, List]:

    if int(num_runs) < 1:
        raise ValueError("num_runs must be at least 1.")
    num_runs = int(num_runs)

    n_total = len(X)
    subset_sizes_arr = _resolve_subset_sizes(n_total, subset_sizes)

    rng = np.random.default_rng(RANDOM_SEED)
    train_rmse_mean: List[float] = []
    train_rmse_std: List[float] = []
    test_rmse_mean: List[float] = []
    test_rmse_std: List[float] = []

    for subset_size in subset_sizes_arr:
        run_train_rmse: List[float] = []
        run_test_rmse: List[float] = []
        subset_start = time.time()

        if verbose:
            print(f"\n[learning-curve] subset={subset_size} | runs={num_runs}")

        for run in range(num_runs):
            run_start = time.time()
            subset_idx = rng.choice(n_total, size=int(subset_size), replace=False)
            X_sub, y_sub = X[subset_idx], y[subset_idx]

            X_train, X_test, y_train, y_test = train_test_split(X_sub, y_sub, test_size=0.2)
            X_train_scaled, X_test_scaled, _, _ = scale_features(X_train, X_test)

            set_seed(RANDOM_SEED + run)
            model = SoilHydraulicNN(
                input_dim=X.shape[1], output_dim=N_OUT, **MODEL_CONFIG,
            )
            train_loader, test_loader = create_data_loaders(
                X_train_scaled, y_train, X_test_scaled, y_test,
            )
            trainer = Trainer(model, device=device)
            trainer.fit(
                train_loader, test_loader,
                num_epochs=TRAINING_CONFIG["num_epochs"],
                patience=TRAINING_CONFIG["patience"],
                verbose=False,
            )

            y_train, y_test = y_train[:, :N_OUT], y_test[:, :N_OUT]
            train_pred, _ = evaluate_model(model, X_train_scaled, y_train, device)
            test_pred, _ = evaluate_model(model, X_test_scaled, y_test, device)
            train_rmse = float(np.sqrt(np.mean((train_pred.flatten() - y_train.flatten()) ** 2)))
            test_rmse = float(np.sqrt(np.mean((test_pred.flatten() - y_test.flatten()) ** 2)))
            run_train_rmse.append(train_rmse)
            run_test_rmse.append(test_rmse)

            if verbose and (run == 0 or (run + 1) % 5 == 0 or run == num_runs - 1):
                elapsed = time.time() - run_start
                print(
                    f"    run {run + 1:02d}/{num_runs} | "
                    f"train_rmse={train_rmse:.4f} test_rmse={test_rmse:.4f} | "
                    f"{elapsed:.1f}s"
                )

        train_rmse_mean.append(float(np.mean(run_train_rmse)))
        train_rmse_std.append(float(np.std(run_train_rmse)))
        test_rmse_mean.append(float(np.mean(run_test_rmse)))
        test_rmse_std.append(float(np.std(run_test_rmse)))

        if verbose:
            elapsed = time.time() - subset_start
            print(
                f"  summary subset={subset_size} | "
                f"train={train_rmse_mean[-1]:.4f}+-{train_rmse_std[-1]:.4f} | "
                f"test={test_rmse_mean[-1]:.4f}+-{test_rmse_std[-1]:.4f} | "
                f"elapsed={elapsed/60:.1f} min"
            )

    return {
        "subset_sizes": subset_sizes_arr.astype(int).tolist(),
        "train_rmse_mean": train_rmse_mean,
        "train_rmse_std": train_rmse_std,
        "test_rmse_mean": test_rmse_mean,
        "test_rmse_std": test_rmse_std,
    }
