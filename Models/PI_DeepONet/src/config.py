import json
from pathlib import Path

import torch

from .constants import H_CONST

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
BUNDLE_ROOT = PROJECT_ROOT.parent

_SHARED_DATA_DIR = BUNDLE_ROOT / "Traning_DATA"
_LOCAL_DATA_DIR = PROJECT_ROOT / "Traning_DATA"
TRAINING_DATA_ROOT = _SHARED_DATA_DIR if _SHARED_DATA_DIR.is_dir() else _LOCAL_DATA_DIR

DATA_DIR = TRAINING_DATA_ROOT / "model_inputs"

SPLIT_CSV = DATA_DIR / "split.csv"

SAVED_MODEL_DIR = PROJECT_ROOT / "saved_model"
ENSEMBLE_DIR = SAVED_MODEL_DIR / "ensemble"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "training"

ENSEMBLE_CKPT = SAVED_MODEL_DIR / "pinn_swrc_ensemble.pt"
SCALER_PKL = SAVED_MODEL_DIR / "scaler_X_swrc.pkl"
BEST_HYPERPARAMS_JSON = SAVED_MODEL_DIR / "physics_informed_best_hyperparams.json"

THETA_S_CKPT_NAME = "theta_s_deeponet_ensemble.pt"
_THETA_S_CANDIDATES = [
    BUNDLE_ROOT / "theta_s_deeponet" / "saved_model",
    PROJECT_ROOT / "theta_s_deeponet" / "saved_model",
]

def resolve_theta_s_dir():

    for cand in _THETA_S_CANDIDATES:
        if (cand / THETA_S_CKPT_NAME).is_file():
            return cand
    raise FileNotFoundError(
        "Frozen DeepONet_theta_s checkpoint not found. Looked in:\n  "
        + "\n  ".join(str(c) for c in _THETA_S_CANDIDATES)
    )

def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

DEFAULT_HYPERPARAMS = {

    "n_fourier_h": 4,
    "latent_p": 128,
    "branch_hidden": 256,
    "trunk_hidden": 128,
    "trunk_n_layers": 4,

    "dropout": 0.05,
    "lr": 5e-04,
    "weight_decay": 1e-05,
    "batch_size": 32,
    "activation": "SiLU",
    "epochs": 600,
    "patience": 50,

    "lambda2": 0.5,
    "lambda_res": 0.3,

    "mixup_alpha": 0.21,
    "input_noise_std": 0.01,
}

FINAL_EPOCHS = 800
FINAL_PATIENCE = 120

ENSEMBLE_SEEDS = [42, 43, 44, 45, 46]

TUNING_EPOCHS = 300
TUNING_PATIENCE = 40
N_OPTUNA_TRIALS = 100

MODEL_HYPERPARAM_KEYS = {"latent_p", "branch_hidden", "trunk_hidden", "trunk_n_layers"}

def default_config(device=None, data_dir=None):

    data = Path(data_dir) if data_dir is not None else DATA_DIR
    cfg = {

        "master_grizzly_unsoda_csv": str(data / "MASTER_GRIZZLY_UNSODA.csv"),
        "master_hanford_csv": str(data / "MASTER_HANFORD.csv"),
        "swrc_grizzly_unsoda_csv": str(data / "GRIZZLY_UNSODA_water_retention.csv"),
        "swrc_hanford_csv": str(data / "HANFORD_water_retention.csv"),

        "data_path": None,
        "swrc_path": None,
        "theta_s_pinn1_path": None,

        "theta_s_checkpoint": None,
        "theta_s_scaler_path": None,

        "test_size": 0.20,
        "val_size": 0.15,
        "seed": 42,

        "psd_cols": [f"D{p:02d}" for p in range(5, 100, 10)],
        "soil_cols": ["bd", "pd", "Clay", "Silt", "Sand", "OM"],
        "BD_col": "bd",
        "PD_col": "pd",
        "swrc_id_col": "Soil_ID",
        "swrc_h_col": "Suction_Pressure",
        "swrc_theta_col": "Water_Content",

        "use_physics_embedded": True,
        "physics_cutoff_sharpness": 40.0,
        "physics_capillary_kappa_cm": H_CONST,
        "physics_pore_weight_power": 3.0,
        "physics_normalize_pdfs": True,
        "physics_warmup_epochs": 0,
        "physics_debug_every": 0,

        "stratify_by_source": True,
        "use_source_loss_weights": True,
        "use_mixup": True,

        "max_soils": None,

        "device": device or default_device(),
    }
    cfg.update(DEFAULT_HYPERPARAMS)

    ts_dir = resolve_theta_s_dir()
    cfg["theta_s_checkpoint"] = str(ts_dir / THETA_S_CKPT_NAME)
    cfg["theta_s_scaler_path"] = str(ts_dir / "scaler_X.pkl")
    return cfg

def load_best_params(path=BEST_HYPERPARAMS_JSON, verbose=True):

    path = Path(path)
    if not path.is_file():
        if verbose:
            print(f"  No saved hyperparameters at {path}; using defaults.")
        return None

    params = json.loads(path.read_text())

    if not (set(params) & MODEL_HYPERPARAM_KEYS):
        if verbose:
            print(f"  WARNING: {path} does not match this hyperparameter set; ignoring.")
        return None

    if verbose:
        print(f"  Loaded tuned hyperparameters from {path}")
    return params

def apply_hyperparams(cfg, params, *, final=True):

    merged = dict(DEFAULT_HYPERPARAMS)
    if params:
        merged.update(params)
    if final:
        merged["epochs"] = FINAL_EPOCHS
        merged["patience"] = FINAL_PATIENCE
    cfg.update(merged)
    return cfg

def smoke_config(cfg):

    cfg.update({
        "max_soils": 220,
        "epochs": 4,
        "patience": 2,
        "batch_size": 16,
        "latent_p": 32,
        "branch_hidden": 32,
        "trunk_hidden": 32,
        "trunk_n_layers": 2,
        "n_fourier_h": 2,
    })
    return cfg
