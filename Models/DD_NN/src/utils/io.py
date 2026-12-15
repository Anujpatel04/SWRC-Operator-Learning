import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from ..config import FEATURE_TRANSFORM_CONFIG, OUTPUT_DIR, SAVED_MODEL_DIR

def save_results(
    results: Dict[str, Any],
    filename: str = "results.json",
    output_dir: Path = OUTPUT_DIR,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    def convert(obj):
        if hasattr(obj, "item"):
            return obj.item()
        if hasattr(obj, "tolist"):
            return obj.tolist()
        return obj

    with (output_dir / filename).open("w") as f:
        json.dump({k: convert(v) for k, v in results.items()}, f, indent=2)

def generate_report(
    metrics: Dict[str, Any],
    config: Dict[str, Any],
    output_dir: Path = OUTPUT_DIR,
) -> str:

    from ..config import STANDARD_SUCTIONS, TRAINING_CONFIG, N_ENSEMBLE_MODELS

    pca_state = "enabled" if FEATURE_TRANSFORM_CONFIG.get("use_pca") else "disabled"
    h_points = STANDARD_SUCTIONS
    source_order = ["GRIZZLY", "UNSODA", "HANDFORD"]

    lines = [
        "",
        "DD-NN SWRC - RESULTS REPORT",
        "",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M:%S}",
        "",
        "Architecture:",
        "  Type:            Residual MLP ensemble (data-driven)",
        f"  Hidden dim:      {config.get('hidden_dim', 'N/A')}",
        f"  Residual blocks: {config.get('num_blocks', 'N/A')}",
        f"  Activation:      {config.get('activation', 'N/A')}",
        f"  Dropout:         {config.get('dropout', 'N/A')}",
        f"  Learning rate:   {TRAINING_CONFIG.get('learning_rate', 'N/A')}",
        f"  h grid:          {len(h_points)} points, "
        f"{h_points[0]:.0f}-{h_points[-1]:.0f} cm",
        f"  Ensemble:        {N_ENSEMBLE_MODELS} members",
        f"  PCA:             {pca_state}",
        "",
        "Overall metrics:",
        f"  {'split':<8} {'n':>5}  {'RMSE':>8}  {'RMSLE':>8}  {'MAE':>8}  {'R2':>8}",
    ]
    for name in ("train", "val", "test"):
        if f"{name}_rmse" not in metrics:
            continue
        n = metrics.get(f"{name}_n", 0)
        lines.append(
            f"  {name:<8} {n:>5d}  {metrics[f'{name}_rmse']:>8.4f}  "
            f"{metrics[f'{name}_rmsle']:>8.4f}  {metrics[f'{name}_mae']:>8.4f}  "
            f"{metrics[f'{name}_r2']:>8.4f}"
        )

    for title, key in (("Train", "train_by_dataset"), ("Test", "test_by_dataset")):
        by_ds = metrics.get(key, {})
        if not by_ds:
            continue
        lines += ["", f"{title} metrics per source dataset:",
                  f"  {'dataset':<10} {'n':>5}  {'RMSE':>8}  {'RMSLE':>8}  {'R2':>8}"]
        for label in source_order:
            m = by_ds.get(label)
            if m is None:
                continue
            lines.append(f"  {label:<10} {m['n_samples']:>5d}  {m['rmse']:>8.4f}  "
                         f"{m['rmsle']:>8.4f}  {m['r2']:>8.4f}")

    per_h = metrics.get("test_per_h_point", [])
    if per_h:
        lines += ["", "Test metrics per suction point:",
                  f"  {'pF':>6} {'h (cm)':>8} {'RMSE':>8} {'MAE':>8} {'R2':>8} {'RMSLE':>8}"]
        for row in per_h:
            lines.append(f"  {row['pF']:>6.3f} {row['h_cm']:>8d} {row['rmse']:>8.4f} "
                         f"{row['mae']:>8.4f} {row['r2']:>8.4f} {row['rmsle']:>8.4f}")

    if "cv_rmse_mean" in metrics:
        lines += ["", "5-fold cross-validation (full dataset):",
                  f"  RMSE = {metrics['cv_rmse_mean']:.4f}   R2 = {metrics['cv_r2_mean']:.4f}"]
    lines.append("")

    report = "\n".join(lines)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.txt").write_text(report)
    return report

def save_ensemble(
    ensemble,
    scaler,
    pca,
    model_config: Dict[str, Any],
    output_dir: Path = SAVED_MODEL_DIR,
    filename: str = "ensemble_checkpoint.pt",
) -> Path:

    import torch

    first = ensemble.models[0]
    checkpoint = {
        "n_models": ensemble.n_models,
        "model_states": [m.state_dict() for m in ensemble.models],
        "model_config": {
            "input_dim": first.input_dim,
            "output_dim": first.output_dim,
            "hidden_dim": model_config["hidden_dim"],
            "num_blocks": model_config["num_blocks"],
            "dropout": model_config["dropout"],
            "activation": model_config["activation"],
            "theta_s_ceiling": bool(getattr(first, "theta_s_ceiling", False)),
        },
        "scaler": scaler,
        "pca": pca,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / filename
    torch.save(checkpoint, save_path)
    print(f"    Ensemble saved → {save_path}")
    return save_path

def load_ensemble(
    checkpoint_path: Path,
    device=None,
) -> Tuple[Any, Any, Optional[Any]]:

    import torch

    from ..models import EnsembleModel, SoilHydraulicNN

    if device is None:
        device = torch.device("cpu")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = checkpoint["model_config"]
    models = []
    for state in checkpoint["model_states"]:
        model = SoilHydraulicNN(
            input_dim=cfg["input_dim"],
            output_dim=cfg["output_dim"],
            hidden_dim=cfg["hidden_dim"],
            num_blocks=cfg["num_blocks"],
            dropout=cfg["dropout"],
            activation=cfg["activation"],
            theta_s_ceiling=cfg.get("theta_s_ceiling", False),
        )
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        models.append(model)

    return EnsembleModel(models), checkpoint["scaler"], checkpoint["pca"]
