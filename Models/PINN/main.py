#!/usr/bin/env python3

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from PINN.src import config as cfg_mod
from PINN.src import constants, ensemble
from PINN.src.checkpoint import load_ensemble_model, save_checkpoints
from PINN.src.data import load_and_prepare
from PINN.src.ensemble import train_ensemble
from PINN.src.evaluate import (evaluate_model, generate_report,
                               print_per_dataset, save_metrics)
from PINN.src.plots import save_all_plots
from PINN.src.preprocessing import build_data_bundle
from PINN.src.theta_s import ThetaSModel
from PINN.src.train import train_pinn_swrc

def guard_saved_model(saved_dir, names, overwrite):

    saved_dir = Path(saved_dir)
    existing = [n for n in names if (saved_dir / n).is_file()]
    if existing and not overwrite:
        raise SystemExit(
            f"\nRefusing to overwrite the published models in {saved_dir}:\n"
            + "".join(f"    {n}\n" for n in existing)
            + "\nScore them with '--mode evaluate' instead of retraining.\n"
            "To retrain anyway, re-run with --overwrite, or send the new model\n"
            "elsewhere with --saved-model-dir <path>.\n"
        )

def resolve_hyperparams(args, saved_dir, cfg, bundle, theta_s):

    best_params = None
    if args.mode in ("tune", "all") and not args.smoke:

        try:
            from PINN.src.tuning import OPTUNA_AVAILABLE, tune_and_get_params
        except ImportError:
            OPTUNA_AVAILABLE = False
        if OPTUNA_AVAILABLE:
            best_params = tune_and_get_params(cfg, bundle, theta_s, saved_dir,
                                              n_trials=args.trials)
        else:
            print("  Tuning unavailable; falling back to the saved hyperparameters.")
    if best_params is None and not args.smoke and not args.no_tuned_params:
        bp = Path(saved_dir) / "best_hyperparams.json"
        if bp.is_file():
            best_params = json.loads(bp.read_text())
            print(f"  Loaded tuned hyperparameters from {bp}")

    final = dict(cfg_mod.DEFAULT_HYPERPARAMS)
    if best_params is not None:
        final.update(best_params)
        print("\nUsing TUNED hyperparameters")
    else:
        print("\nUsing DEFAULT hyperparameters")

    final["epochs"], final["patience"] = (3, 3) if args.smoke else (800, 100)
    return final

def main(args):
    torch.manual_seed(constants.SEED)
    np.random.seed(constants.SEED)

    output_dir = args.output_dir or str(cfg_mod.OUTPUT_DIR)
    saved_dir = args.saved_model_dir or str(cfg_mod.SAVED_MODEL_DIR)
    if args.smoke:
        output_dir = args.output_dir or str(cfg_mod.PROJECT_ROOT / "outputs" / "smoke")
        saved_dir = args.saved_model_dir or str(cfg_mod.PROJECT_ROOT / "saved_model_smoke")
        print("SMOKE MODE: few epochs / one member; artifacts go to "
              f"{output_dir} and {saved_dir}")

    cfg = cfg_mod.default_config()
    print(f"Device        : {cfg['device']}")
    print(f"NN inputs     : {len(cfg['psd_cols']) + len(cfg['soil_cols'])}")

    n_members = 1 if args.smoke else ensemble.N_ENSEMBLE

    print("\n[1/4] Loading data and the frozen theta_s model (PINN_theta_s)...")
    df, theta_cols, df_swrc_long = load_and_prepare(cfg)
    theta_s = ThetaSModel.load(cfg)
    bundle = build_data_bundle(cfg, df, theta_cols, df_swrc_long)

    print("\n[2/4] Resolving hyperparameters...")
    cfg.update(resolve_hyperparams(args, saved_dir, cfg, bundle, theta_s))
    print(f"  hidden_layers: {cfg['hidden_layers']}  activation: {cfg['activation']}  "
          f"dropout: {cfg['dropout']:.4f}  lr: {cfg['lr']:.2e}  batch_size: {cfg['batch_size']}")
    bundle.train_loader, bundle.val_loader = bundle.make_loaders(cfg["batch_size"])

    if args.mode == "tune":
        print("\nTuning finished; no model trained (use --mode all to continue).")
        return

    single_model = None
    if args.mode == "evaluate":
        ckpt_path = Path(saved_dir) / "pinn_swrc_ensemble.pt"
        if not ckpt_path.is_file():
            raise SystemExit(
                f"No trained ensemble found at {ckpt_path}.\n"
                f"Run '--mode train' (or '--mode all') first."
            )
        print(f"\n[3/4] Loading saved ensemble <- {ckpt_path}")
        ensemble_model, ck = load_ensemble_model(ckpt_path, device=cfg["device"])
        print(f"  {ck.get('n_members', len(ensemble_model.members))} members")
    else:
        guard_saved_model(saved_dir,
                          ["pinn_swrc_ensemble.pt", "pinn_swrc.pt", "scaler_X_swrc.pkl"],
                          args.overwrite)
        print("\n[3/4] Training PINN (SWRC)...\n")
        single_model, _ = train_pinn_swrc(cfg, bundle, theta_s, verbose=True)
        ensemble_model, _, _ = train_ensemble(cfg, bundle, theta_s, single_model,
                                              n_members=n_members)

    print("\n[4/4] Evaluating...")
    results, _ = evaluate_model(ensemble_model, bundle, theta_s, verbose=True)
    print_per_dataset(results)
    print(f"    Wrote {save_metrics(results, output_dir)}")
    print(f"    Wrote {generate_report(results, cfg, len(ensemble_model.members), output_dir)}")

    if not args.no_plots:
        save_all_plots(ensemble_model, bundle, theta_s, output_dir)
    if single_model is not None:
        save_checkpoints(cfg, single_model, ensemble_model, bundle, saved_dir)

    print(f"\nDone. Results: {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PINN SWRC pipeline")
    parser.add_argument("--mode", choices=["evaluate", "train", "tune", "all"],
                        default="evaluate", help="Execution mode")
    parser.add_argument("--smoke", action="store_true",
                        help="Fast wiring check: tiny model, few epochs")
    parser.add_argument("--trials", type=int, default=60,
                        help="Optuna trial budget (tune/all)")
    parser.add_argument("--no-plots", action="store_true", help="Skip figure generation")
    parser.add_argument("--no-tuned-params", action="store_true",
                        help="Ignore the saved hyperparameter JSON; use defaults")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow retraining to replace the published checkpoints")
    parser.add_argument("--output-dir", default=None, help="Override the output folder")
    parser.add_argument("--saved-model-dir", default=None,
                        help="Override the checkpoint folder")
    main(parser.parse_args())
