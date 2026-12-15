#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from DD_NN.src.config import (
    OUTPUT_DIR, MODEL_CONFIG, TRAINING_CONFIG,
    N_ENSEMBLE_MODELS, RANDOM_SEED, STANDARD_SUCTIONS, SAVED_MODEL_DIR,
)
from DD_NN.src.data import load_all_data, preprocess_all_data, create_data_loaders
from DD_NN.src.data.features import theta_at_wettest
from DD_NN.src.data.preprocessing import prepare_data_splits
from DD_NN.src.models import SoilHydraulicNN, EnsembleModel
from DD_NN.src.training import Trainer, set_seed
from DD_NN.src.training.utils import get_device
from DD_NN.src.evaluation import (
    compute_metrics, compute_metrics_by_group, per_h_point_metrics,
    classify_dataset, DATASET_ORDER,
    plot_train_test_1to1,
)
from DD_NN.src.utils import save_results, save_ensemble, cross_validate
from DD_NN.src.utils.io import generate_report, load_ensemble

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

def train_single_model(X_train, y_train, X_val, y_val, device, verbose=True,
                       model_config=MODEL_CONFIG):
    model = SoilHydraulicNN(
        input_dim=X_train.shape[1],
        output_dim=len(STANDARD_SUCTIONS),
        **model_config,
    )

    train_loader, val_loader = create_data_loaders(X_train, y_train, X_val, y_val)

    trainer = Trainer(model, device=device)
    history = trainer.fit(
        train_loader, val_loader,
        num_epochs=TRAINING_CONFIG['num_epochs'],
        patience=TRAINING_CONFIG['patience'],
        verbose=verbose,
        print_every=50,
    )
    return trainer.get_model(), history

def train_ensemble(X_train, y_train, X_val, y_val, device, n_models=N_ENSEMBLE_MODELS, verbose=True,
                   model_config=MODEL_CONFIG):
    models = []
    for i in range(n_models):
        if verbose:
            print(f"  Model {i+1}/{n_models}...", end=" ", flush=True)
        set_seed(RANDOM_SEED + i * 100)
        model, _ = train_single_model(X_train, y_train, X_val, y_val, device, verbose=False,
                                      model_config=model_config)
        models.append(model)
        if verbose:
            print("done")
    return EnsembleModel(models)

def add_column(A, ids, value_by_id):

    return np.column_stack([A, [value_by_id[i] for i in ids]])

def main(args):
    device = get_device()
    print(f"Device: {device}")
    set_seed(RANDOM_SEED)
    model_config = MODEL_CONFIG
    output_dir, saved_dir = OUTPUT_DIR, SAVED_MODEL_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n[1/5] Loading data...")
    data_list = load_all_data()
    X, y, sample_ids, feature_names = preprocess_all_data(data_list)

    if args.split_by_dataset:
        splits = prepare_data_splits(
            X, y, sample_ids,
            train_datasets=["GRIZZLY", "UNSODA"],
            test_datasets=["HANDFORD"],
        )
        print("    Split mode: train on GRIZZLY+UNSODA, test on HANDFORD")
    else:
        splits = prepare_data_splits(X, y, sample_ids)
    X_train, X_val, X_test = splits['X_train'], splits['X_val'], splits['X_test']
    y_train, y_val, y_test = splits['y_train'], splits['y_val'], splits['y_test']
    ids_train, ids_val, ids_test = splits['ids_train'], splits['ids_val'], splits['ids_test']

    print(f"    Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    theta_wet = {d["sample_id"]: theta_at_wettest(d["wrc_suction"], d["wrc_water"]) for d in data_list}
    y_train_fit = add_column(y_train, ids_train, theta_wet)
    y_val_fit = add_column(y_val, ids_val, theta_wet)
    print(f"    θ_s label added for {len(sample_ids)} soils")
    cv_summary = None

    if args.mode in ('all', 'cv'):
        print("\n[2/5] Cross-validation...")
        cv_results = cross_validate(X, add_column(y, sample_ids, theta_wet), device=device, verbose=False)
        cv_rmse = float(np.mean([r['val_rmse'] for r in cv_results]))
        cv_r2 = float(np.mean([r['val_r2'] for r in cv_results]))
        cv_summary = {'cv_rmse_mean': cv_rmse, 'cv_r2_mean': cv_r2}
        print(f"    CV Mean: RMSE={cv_rmse:.4f}, R²={cv_r2:.4f}")

    if args.mode in ('all', 'train'):
        guard_saved_model(saved_dir, ['ensemble_checkpoint.pt'], args.overwrite)
        print("\n[3/5] Training ensemble...")
        ensemble = train_ensemble(X_train, y_train_fit, X_val, y_val_fit, device, model_config=model_config)
        save_ensemble(ensemble, splits['scaler'], splits['pca'], model_config, output_dir=saved_dir)

    if args.mode == 'evaluate':
        ckpt_path = saved_dir / 'ensemble_checkpoint.pt'
        if not ckpt_path.exists():
            raise SystemExit(
                f"No trained ensemble found at {ckpt_path}.\n"
                f"Run '--mode train' (or '--mode all') first."
            )
        print(f"\n[3/5] Loading saved ensemble ← {ckpt_path}")
        ensemble, _, _ = load_ensemble(ckpt_path, device)

    if args.mode in ('all', 'train', 'evaluate'):
        print("\n[4/5] Evaluating...")
        train_preds = ensemble.predict(X_train, device)
        val_preds = ensemble.predict(X_val, device)
        test_preds = ensemble.predict(X_test, device)

        train_metrics = compute_metrics(y_train, train_preds)
        val_metrics = compute_metrics(y_val, val_preds)
        test_metrics = compute_metrics(y_test, test_preds)
        print(f"    Train: RMSE={train_metrics['rmse']:.4f}, RMSLE={train_metrics['rmsle']:.4f}, "
              f"MAE={train_metrics['mae']:.4f}, R²={train_metrics['r2']:.4f}")
        print(f"    Val:   RMSE={val_metrics['rmse']:.4f}, RMSLE={val_metrics['rmsle']:.4f}, "
              f"MAE={val_metrics['mae']:.4f}, R²={val_metrics['r2']:.4f}")
        print(f"    Test:  RMSE={test_metrics['rmse']:.4f}, RMSLE={test_metrics['rmsle']:.4f}, "
              f"MAE={test_metrics['mae']:.4f}, R²={test_metrics['r2']:.4f}")

        train_groups = [classify_dataset(s) for s in ids_train]
        test_groups = [classify_dataset(s) for s in ids_test]
        train_by_ds = compute_metrics_by_group(y_train, train_preds, train_groups, DATASET_ORDER)
        test_by_ds = compute_metrics_by_group(y_test, test_preds, test_groups, DATASET_ORDER)

        def _print_per_dataset(title, by_ds):
            print(f"    {title} per dataset:")
            print(f"      {'dataset':<10} {'n':>5}  {'RMSE':>8}  {'RMSLE':>8}  {'R²':>8}")
            for label in DATASET_ORDER:
                m = by_ds.get(label)
                if m is None:
                    continue
                print(f"      {label:<10} {m['n_samples']:>5d}  "
                      f"{m['rmse']:>8.4f}  {m['rmsle']:>8.4f}  {m['r2']:>8.4f}")

        _print_per_dataset("Train", train_by_ds)
        _print_per_dataset("Test ", test_by_ds)

        print("\n[5/5] Generating plots...")
        plot_train_test_1to1(
            y_train, train_preds, ids_train,
            y_test, test_preds, ids_test,
            output_dir=output_dir,
        )

        all_metrics = {
            'train_rmse': train_metrics['rmse'],
            'train_rmsle': train_metrics['rmsle'],
            'train_mae': train_metrics['mae'],
            'train_r2': train_metrics['r2'],
            'val_rmse': val_metrics['rmse'],
            'val_rmsle': val_metrics['rmsle'],
            'val_mae': val_metrics['mae'],
            'val_r2': val_metrics['r2'],
            'test_rmse': test_metrics['rmse'],
            'test_rmsle': test_metrics['rmsle'],
            'test_mae': test_metrics['mae'],
            'test_r2': test_metrics['r2'],
            'train_n': int(len(y_train)),
            'val_n': int(len(y_val)),
            'test_n': int(len(y_test)),
            'train_by_dataset': train_by_ds,
            'test_by_dataset': test_by_ds,
            'test_per_h_point': per_h_point_metrics(y_test, test_preds, STANDARD_SUCTIONS),
        }
        if cv_summary is not None:
            all_metrics.update(cv_summary)
        ts_pred = ensemble.predict_theta_s(X_test, device)
        ts_true = np.array([theta_wet[i] for i in ids_test])
        all_metrics['test_theta_s_rmse'] = float(np.sqrt(np.mean((ts_pred - ts_true) ** 2)))
        all_metrics['test_theta_s_r2'] = float(1 - np.sum((ts_pred - ts_true) ** 2)
                                               / np.sum((ts_true - ts_true.mean()) ** 2))
        print(f"    θ_s (test): RMSE={all_metrics['test_theta_s_rmse']:.4f}, "
              f"R²={all_metrics['test_theta_s_r2']:.4f}")
        save_results(all_metrics, 'metrics.json', output_dir=output_dir)
        generate_report(all_metrics, model_config, output_dir=output_dir)

    print(f"\nDone. Results: {output_dir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Soil Hydraulic Neural Network')
    parser.add_argument(
        '--mode',
        choices=['all', 'train', 'evaluate', 'cv'],
        default='evaluate',
        help='Execution mode',
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Allow retraining to replace the published checkpoint.',
    )
    parser.add_argument(
        '--split-by-dataset',
        action='store_true',
        help='Train on GRIZZLY+UNSODA, test on HANDFORD (instead of random 80/20 split).',
    )
    main(parser.parse_args())
