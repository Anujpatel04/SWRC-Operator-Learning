from pathlib import Path

import torch

PKG_ROOT     = Path(__file__).resolve().parent
PROJECT_ROOT = PKG_ROOT.parent
REPO_ROOT    = PROJECT_ROOT.parent

TRAINING_DATA_ROOT = REPO_ROOT / "Traning_DATA"
if not TRAINING_DATA_ROOT.is_dir() and (PROJECT_ROOT / "Traning_DATA").is_dir():
    TRAINING_DATA_ROOT = PROJECT_ROOT / "Traning_DATA"

DATA_DIR = TRAINING_DATA_ROOT / "model_inputs"

SPLIT_CSV = DATA_DIR / "split.csv"

_THETA_S_CANDIDATES = [
    REPO_ROOT / "theta_s" / "saved_model",
    PROJECT_ROOT / "theta_s" / "saved_model",
]

def resolve_theta_s_dir():

    for cand in _THETA_S_CANDIDATES:
        if (cand / "pinn_theta_s_ensemble.pt").is_file():
            return cand
    raise FileNotFoundError(
        "Frozen θ_s (PINN_theta_s) checkpoint not found. Looked in:\n  "
        + "\n  ".join(str(c) for c in _THETA_S_CANDIDATES)
    )

THETA_S_DIR = next(
    (c for c in _THETA_S_CANDIDATES if (c / "pinn_theta_s_ensemble.pt").is_file()),
    _THETA_S_CANDIDATES[0],
)

OUTPUT_DIR      = PROJECT_ROOT / "outputs" / "training"
SAVED_MODEL_DIR = PROJECT_ROOT / "saved_model"

def default_config():

    return {

        "master_grizzly_unsoda_csv": str(DATA_DIR / "MASTER_GRIZZLY_UNSODA.csv"),
        "master_hanford_csv"      : str(DATA_DIR / "MASTER_HANFORD.csv"),
        "swrc_grizzly_unsoda_csv"        : str(DATA_DIR / "GRIZZLY_UNSODA_water_retention.csv"),
        "swrc_hanford_csv"        : str(DATA_DIR / "HANFORD_water_retention.csv"),

        "data_path"         : None,
        "swrc_path"         : None,
        "theta_s_pinn1_path": None,

        "theta_s_checkpoint" : str(THETA_S_DIR / "pinn_theta_s_ensemble.pt"),
        "theta_s_scaler_path": str(THETA_S_DIR / "scaler_X.pkl"),

        "test_size": 0.20,
        "val_size" : 0.15,

        "psd_cols"      : [f"D{p:02d}" for p in range(5, 100, 10)],

        "soil_cols"     : ["bd", "pd", "OM", "Clay", "Silt", "Sand"],
        "BD_col"        : "bd",
        "PD_col"        : "pd",
        "swrc_id_col"   : "Soil_ID",
        "swrc_h_col"    : "Suction_Pressure",
        "swrc_theta_col": "Water_Content",

        "hidden_layers": [256, 128, 64],
        "dropout"      : 0.1,
        "activation"   : "SiLU",

        "epochs"      : 600,
        "batch_size"  : 32,
        "lr"          : 5e-4,
        "weight_decay": 1e-4,
        "patience"    : 50,

        "lambda2"   : 0.5,
        "lambda_res": 0.5,

        "use_bimodal_physics": True,
        "use_contact_angle"  : True,
        "contact_angle_deg"  : 0.0,

        "stratify_by_source"     : True,
        "use_source_loss_weights": True,

        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }

DEFAULT_HYPERPARAMS = {
    "hidden_layers": [512, 256, 128],
    "dropout"      : 0.0586,
    "lr"           : 1.79e-3,
    "weight_decay" : 3.09e-6,
    "batch_size"   : 32,
    "activation"   : "SiLU",
    "epochs"       : 800,
    "patience"     : 100,
    "lambda2"      : 0.5,
    "lambda_res"   : 0.5,
}
