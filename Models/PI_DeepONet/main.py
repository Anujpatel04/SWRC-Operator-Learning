#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PI_DeepONet.src import config as cfg_mod
from PI_DeepONet.src.checkpoint import (checkpoint_scaler, load_ensemble_model,
                                        save_checkpoints)
from PI_DeepONet.src.data import load_and_prepare
from PI_DeepONet.src.ensemble import train_ensemble
from PI_DeepONet.src.evaluate import (evaluate_model, generate_report,
                                      print_per_dataset, save_metrics)
from PI_DeepONet.src.plots import save_all_plots
from PI_DeepONet.src.preprocessing import build_data_bundle
from PI_DeepONet.src.theta_s import ThetaSModel
from PI_DeepONet.src.train import set_all_seeds

SCALER_TOL = 1e-4

def build_stage(cfg, verbose=True):

    print("\n[1/4] Loading frozen theta_s model (DeepONet_theta_s)...")
    theta_s = ThetaSModel.load(cfg, verbose=verbose)

    print("\n[2/4] Loading and interpolating SWRC data...")
    df, theta_cols, swrc_long = load_and_prepare(cfg, verbose=verbose)
    print(f"    Modelling table: {len(df)} soils x {len(theta_cols)} h-points")

    bundle = build_data_bundle(cfg, df, theta_cols, swrc_long, verbose=verbose)
    return theta_s, bundle

def check_scaler(bundle, ckpt, cfg):

    ck_mean, ck_std = checkpoint_scaler(ckpt)
    d_mean = float(np.max(np.abs(bundle.scaler.mean_ - ck_mean)))
    d_std = float(np.max(np.abs(bundle.scaler.scale_ - ck_std)))
    print(f"    Split fingerprint vs checkpoint scaler: "
          f"max|dmean|={d_mean:.3e}  max|dstd|={d_std:.3e}")
    if max(d_mean, d_std) <= SCALER_TOL:
        print("    Training split reproduced exactly.")
        return bundle

    print("    WARNING: rebuilt split does not match the checkpoint's scaler.")
    print("             Falling back to the checkpoint's scaler for scoring.")

    class _FixedScaler:
        mean_, scale_ = ck_mean, ck_std

        def transform(self, X):
            return (np.asarray(X, dtype=np.float64) - ck_mean) / ck_std

    return build_data_bundle(cfg, bundle.df, bundle.theta_cols, bundle.df_swrc_long,
                             scaler=_FixedScaler(), verbose=False)

def do_evaluate(cfg, theta_s, bundle, model, ckpt, out_dir, make_plots=True):
    print("\n[4/4] Evaluating...")
    results, preds = evaluate_model(model, bundle, theta_s, verbose=True)
    print_per_dataset(results)

    metrics_path = save_metrics(results, out_dir)
    report_path = generate_report(results, cfg, ckpt or {}, out_dir)
    print(f"    Wrote {metrics_path}")
    print(f"    Wrote {report_path}")

    if make_plots:
        print("\n    Generating figures...")
        for path in save_all_plots(model, bundle, theta_s, out_dir, preds=preds):
            print(f"      {path.name}")
    return results

def guard_saved_model(saved_dir, names, overwrite):

    saved_dir = Path(saved_dir)
    existing = [n for n in names if (saved_dir / n).is_file()]
    if existing and not overwrite:
        raise SystemExit(
            f"\nRefusing to overwrite the published models in {saved_dir}:\n"
            + "".join(f"    {n}\n" for n in existing)
            + "\nScore them with '--mode evaluate' instead of retraining.\n"
            "To retrain anyway, re-run with --overwrite.\n"
        )

def main(args):
    cfg = cfg_mod.default_config()
    out_dir = Path(args.output_dir) if args.output_dir else cfg_mod.OUTPUT_DIR
    saved_dir = cfg_mod.SAVED_MODEL_DIR

    params = cfg_mod.load_best_params(verbose=True) if not args.no_tuned_params else None
    cfg_mod.apply_hyperparams(cfg, params, final=True)

    if args.smoke:
        cfg = cfg_mod.smoke_config(cfg)
        out_dir = Path(args.output_dir) if args.output_dir else \
            cfg_mod.PROJECT_ROOT / "outputs" / "smoke"
        saved_dir = cfg_mod.PROJECT_ROOT / "saved_model_smoke"
        print("SMOKE MODE: reduced soils / epochs / model size; artifacts go to "
              f"{out_dir} and {saved_dir}")

    print(f"Device: {cfg['device']}")
    print(f"Data:   {Path(cfg['master_grizzly_unsoda_csv']).parent}")
    print(f"theta_s:{Path(cfg['theta_s_checkpoint']).parent}")
    set_all_seeds(cfg["seed"])

    theta_s, bundle = build_stage(cfg)

    ckpt = None
    model = None

    if args.mode in ("tune", "all"):

        try:
            from PI_DeepONet.src.tuning import run_hyperparameter_tuning, save_study
        except ImportError:
            raise SystemExit("Tuning module not available; use --mode train or --mode evaluate.")
        print("\n[3/4] Hyperparameter tuning (Optuna)...")
        study = run_hyperparameter_tuning(
            cfg, bundle, theta_s,
            n_trials=args.trials if args.trials else (2 if args.smoke else cfg_mod.N_OPTUNA_TRIALS),
            timeout=args.timeout,
            epochs=cfg["epochs"] if args.smoke else cfg_mod.TUNING_EPOCHS,
            seed=cfg["seed"],
        )
        if study is not None:
            params_path = (saved_dir / cfg_mod.BEST_HYPERPARAMS_JSON.name)
            save_study(study, params_path)
            cfg_mod.apply_hyperparams(cfg, study.best_params, final=not args.smoke)
            if args.smoke:
                cfg = cfg_mod.smoke_config(cfg)
            bundle.rebuild_loaders(cfg["batch_size"])

    if args.mode in ("train", "all"):
        guard_saved_model(saved_dir,
                          ["pinn_swrc_ensemble.pt", "scaler_X_swrc.pkl"],
                          args.overwrite)
        seeds = cfg_mod.ENSEMBLE_SEEDS[:2] if args.smoke else cfg_mod.ENSEMBLE_SEEDS
        print(f"\n[3/4] Training {len(seeds)}-member ensemble "
              f"(epochs={cfg['epochs']}, batch={cfg['batch_size']})...")
        model, _ = train_ensemble(cfg, bundle, theta_s, seeds,
                                  save_dir=saved_dir / "ensemble")
        ckpt_path, _ = save_checkpoints(cfg, bundle, model, seeds,
                                        saved_model_dir=saved_dir)

        _, ckpt = load_ensemble_model(ckpt_path, device=cfg["device"], verbose=False)

    if args.mode == "evaluate":
        ckpt_path = saved_dir / cfg_mod.ENSEMBLE_CKPT.name
        if not ckpt_path.is_file():
            raise SystemExit(
                f"No trained ensemble at {ckpt_path}.\n"
                f"Run '--mode train' (or '--mode all') first."
            )
        print(f"\n[3/4] Loading saved ensemble <- {ckpt_path}")
        model, ckpt = load_ensemble_model(ckpt_path, device=cfg["device"])
        bundle = check_scaler(bundle, ckpt, cfg)

    if args.mode == "tune" and model is None:
        print("\nTuning finished; no model trained (use --mode all to continue).")
        return

    do_evaluate(cfg, theta_s, bundle, model, ckpt, out_dir,
                make_plots=not args.no_plots)
    print(f"\nDone. Results: {out_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PI-DeepONet SWRC pipeline")
    parser.add_argument("--mode", choices=["evaluate", "train", "tune", "all"],
                        default="evaluate", help="Execution mode")
    parser.add_argument("--smoke", action="store_true",
                        help="Fast wiring check: few soils, tiny model, few epochs")
    parser.add_argument("--trials", type=int, default=None,
                        help="Optuna trial budget (tune/all)")
    parser.add_argument("--timeout", type=int, default=None,
                        help="Optuna timeout in seconds")
    parser.add_argument("--no-plots", action="store_true", help="Skip figure generation")
    parser.add_argument("--no-tuned-params", action="store_true",
                        help="Ignore the saved hyperparameter JSON; use defaults")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow retraining to replace the published checkpoints")
    parser.add_argument("--output-dir", default=None, help="Override the output folder")
    main(parser.parse_args())
