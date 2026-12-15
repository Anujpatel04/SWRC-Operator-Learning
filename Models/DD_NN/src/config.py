from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parent

MODEL_CONFIG = {
    "hidden_dim": 224,
    "num_blocks": 4,
    "dropout": 0.03431001399075088,
    "activation": "tanh",

    "theta_s_ceiling": True,
}
TRAINING_CONFIG = {
    "batch_size": 32,
    "learning_rate": 0.0020455765227031346,
    "weight_decay": 1.984205285481314e-06,
    "optimizer": "adamw",
    "num_epochs": 800,
    "patience": 120,
    "use_mixup": False,
    "mixup_alpha": 0.0,
    "gradient_clip": 1.0,
}

SHARED_DATA_DIR = PROJECT_ROOT.parent / "Traning_DATA"
LOCAL_DATA_DIR = PROJECT_ROOT / "data"
TRAINING_DATA_ROOT = SHARED_DATA_DIR if SHARED_DATA_DIR.exists() else LOCAL_DATA_DIR

DATA_DIR = TRAINING_DATA_ROOT / "model_inputs"

SPLIT_CSV = DATA_DIR / "split.csv"

MASTER_GRIZZLY_UNSODA_CSV = DATA_DIR / "MASTER_GRIZZLY_UNSODA.csv"
MASTER_HANFORD_CSV = DATA_DIR / "MASTER_HANFORD.csv"
GRIZZLY_UNSODA_WRC_CSV = DATA_DIR / "GRIZZLY_UNSODA_water_retention.csv"
HANFORD_WRC_CSV = DATA_DIR / "HANFORD_water_retention.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "training"
SAVED_MODEL_DIR = PROJECT_ROOT / "saved_model"

STANDARD_SUCTIONS = np.array([
    1, 3, 5, 10, 30, 50, 100,
    300, 500, 1000, 3000,
    5000, 10000, 15000,
], dtype=np.float64)

FEATURE_TRANSFORM_CONFIG = {
    "use_pca": False,
    "pca_target": "psd_only",
    "pca_n_components": 3,
}

LOSS_CONFIG = {
    "monotonicity_weight": 0.05,
    "smoothness_weight": 0.01,
    "theta_min_weight": 0.05,
}

N_ENSEMBLE_MODELS = 5
N_CV_FOLDS = 5
RANDOM_SEED = 42

TEST_SIZE = 0.2
VAL_SIZE = 0.15
STRATIFY_BY_SOURCE = True
