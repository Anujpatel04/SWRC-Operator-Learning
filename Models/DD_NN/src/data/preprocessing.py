from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler
from torch.utils.data import DataLoader, TensorDataset

from ..config import (
    FEATURE_TRANSFORM_CONFIG,
    RANDOM_SEED,
    SPLIT_CSV,
    STRATIFY_BY_SOURCE,
    TEST_SIZE,
    TRAINING_CONFIG,
    VAL_SIZE,
)
from ..evaluation.visualization import classify_dataset
from .features import interpolate_wrc

N_PSD = 10

def load_split() -> Dict[str, str]:

    sp = pd.read_csv(SPLIT_CSV)
    return dict(zip(sp["soil_id"].astype(str).str.strip().str.lower(), sp["split"]))

def _split_key(sample_id) -> str:
    return str(sample_id).strip().lower()

def preprocess_all_data(
    data_list: List[Dict],
) -> Tuple[np.ndarray, np.ndarray, List, List]:

    split = load_split()
    X_list, y_list, sample_ids = [], [], []

    for sample in data_list:
        if _split_key(sample["sample_id"]) not in split:
            continue
        try:
            wrc = interpolate_wrc(sample["wrc_suction"], sample["wrc_water"])
            if wrc is None:
                continue
            x = np.asarray(sample["feature_vector"], dtype=float)
            x = np.where(np.isfinite(x), x, np.nan)
            X_list.append(x)
            y_list.append(wrc)
            sample_ids.append(sample["sample_id"])
        except Exception as e:
            print(f"Error processing sample {sample.get('sample_id', '?')}: {e}")
            continue

    X = np.array(X_list)
    y = np.array(y_list)
    feature_names = list(data_list[0]["feature_names"]) if data_list else []

    if "OM" in feature_names:
        om = feature_names.index("OM")
        X[:, om] = np.nan_to_num(X[:, om], nan=0.0)
    return X, y, sample_ids, feature_names

def _count_psd_cols(feature_names: Optional[List[str]]) -> int:

    if not feature_names:
        return 0
    n = 0
    for name in feature_names:
        if name.startswith("D_"):
            n += 1
        else:
            break
    return n

def scale_features(
    X_train: np.ndarray,
    X_test: np.ndarray,
    *,
    feature_names: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, RobustScaler, Optional[PCA]]:

    cfg = FEATURE_TRANSFORM_CONFIG
    use_pca = bool(cfg.get("use_pca", False))
    pca_n_components = cfg.get("pca_n_components", 3)
    pca_target = cfg.get("pca_target", "all")

    train_median = np.nanmedian(X_train, axis=0)
    train_median = np.where(np.isfinite(train_median), train_median, 0.0)

    X_train_imputed = np.where(np.isnan(X_train), train_median, X_train)
    X_test_imputed = np.where(np.isnan(X_test), train_median, X_test)

    n_psd = _count_psd_cols(feature_names) or N_PSD
    scaler = Pipeline([
        ("log_psd", ColumnTransformer(
            [("psd", FunctionTransformer(np.log1p), list(range(n_psd)))],
            remainder="passthrough")),
        ("robust", RobustScaler()),
    ])
    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_test_scaled = scaler.transform(X_test_imputed)

    if not use_pca:
        return X_train_scaled, X_test_scaled, scaler, None

    n_psd = _count_psd_cols(feature_names)

    if pca_target == "psd_only" and n_psd > 0:
        psd_train, soil_train = X_train_scaled[:, :n_psd], X_train_scaled[:, n_psd:]
        psd_test, soil_test = X_test_scaled[:, :n_psd], X_test_scaled[:, n_psd:]

        max_comp = min(psd_train.shape[0], psd_train.shape[1])
        n_comp = pca_n_components
        if isinstance(n_comp, (int, np.integer)):
            n_comp = int(min(int(n_comp), max_comp))

        pca = PCA(n_components=n_comp, random_state=RANDOM_SEED)
        psd_train = pca.fit_transform(psd_train)
        psd_test = pca.transform(psd_test)
        X_train_scaled = np.hstack([psd_train, soil_train])
        X_test_scaled = np.hstack([psd_test, soil_test])
    else:
        max_comp = min(X_train_scaled.shape[0], X_train_scaled.shape[1])
        n_comp = pca_n_components
        if isinstance(n_comp, (int, np.integer)):
            n_comp = int(min(int(n_comp), max_comp))
        pca = PCA(n_components=n_comp, random_state=RANDOM_SEED)
        X_train_scaled = pca.fit_transform(X_train_scaled)
        X_test_scaled = pca.transform(X_test_scaled)

    return X_train_scaled, X_test_scaled, scaler, pca

def create_data_loaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int = TRAINING_CONFIG["batch_size"],
    shuffle_train: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    train_ds = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    val_ds = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val))
    g = torch.Generator()
    g.manual_seed(RANDOM_SEED)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=shuffle_train, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader

def _safe_stratify(labels: Optional[np.ndarray]) -> Optional[np.ndarray]:

    if labels is None or len(labels) == 0:
        return None
    _, counts = np.unique(labels, return_counts=True)
    return labels if counts.min() >= 2 else None

def prepare_data_splits(
    X: np.ndarray,
    y: np.ndarray,
    sample_ids: List,
    test_size: float = TEST_SIZE,
    val_size: float = VAL_SIZE,
    random_state: int = RANDOM_SEED,
    feature_names: Optional[List[str]] = None,
    train_datasets: Optional[Sequence[str]] = None,
    test_datasets: Optional[Sequence[str]] = None,
    stratify_by_source: bool = STRATIFY_BY_SOURCE,
) -> Dict:

    labels = np.array([classify_dataset(s) for s in sample_ids])
    ids_arr = np.array(sample_ids, dtype=object)

    if train_datasets is not None and test_datasets is not None:

        train_ds = {d.upper() for d in train_datasets}
        test_ds = {d.upper() for d in test_datasets}
        pool_mask = np.isin(labels, list(train_ds))
        test_mask = np.isin(labels, list(test_ds))

        X_pool, y_pool = X[pool_mask], y[pool_mask]
        ids_pool, lab_pool = list(ids_arr[pool_mask]), labels[pool_mask]
        X_test, y_test, ids_test = X[test_mask], y[test_mask], list(ids_arr[test_mask])

        X_train, X_val, y_train, y_val, ids_train, ids_val = train_test_split(
            X_pool, y_pool, ids_pool,
            test_size=val_size, random_state=random_state,
            stratify=_safe_stratify(lab_pool) if stratify_by_source else None,
        )
    else:

        split = load_split()
        part = np.array([split.get(_split_key(s), "") for s in sample_ids])
        if (part == "").any() or len(part) != len(split):
            raise ValueError(f"Samples do not match {SPLIT_CSV.name}: "
                             f"{int((part == '').sum())} unlisted, "
                             f"{len(split)} listed vs {len(part)} samples")
        tr, vl, te = (part == "train"), (part == "val"), (part == "test")
        X_train, y_train, ids_train = X[tr], y[tr], list(ids_arr[tr])
        X_val, y_val, ids_val = X[vl], y[vl], list(ids_arr[vl])
        X_test, y_test, ids_test = X[te], y[te], list(ids_arr[te])

    n_val = len(X_val)
    X_other = np.vstack([X_val, X_test]) if len(X_test) else X_val
    X_train_scaled, X_other_scaled, scaler, pca = scale_features(
        X_train, X_other, feature_names=feature_names,
    )
    X_val_scaled = X_other_scaled[:n_val]
    X_test_scaled = X_other_scaled[n_val:]

    return {
        "X_train": X_train_scaled,
        "X_val": X_val_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "ids_train": ids_train,
        "ids_val": ids_val,
        "ids_test": ids_test,
        "scaler": scaler,
        "pca": pca,
    }
