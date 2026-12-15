from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .constants import H_POINTS, PERCENTILES
from .data import all_input_cols, check_split, theta_s_raw_cols

def source_label(soil_id):

    s = str(soil_id).strip().upper()
    if s.startswith("UN"):
        return "UNSODA"
    if s.startswith("G") and len(s) > 1 and s[1].isdigit():
        return "GRIZZLY"
    return "HANDFORD"

@dataclass
class Split:

    name: str
    X: np.ndarray
    X_scaled: np.ndarray
    X_raw: np.ndarray
    y: np.ndarray
    D: np.ndarray
    mask: np.ndarray
    soil_ids: np.ndarray
    sources: np.ndarray
    theta_s_constraint: np.ndarray
    src_w: np.ndarray
    X_t: torch.Tensor = field(repr=False, default=None)
    y_t: torch.Tensor = field(repr=False, default=None)
    D_t: torch.Tensor = field(repr=False, default=None)
    mask_t: torch.Tensor = field(repr=False, default=None)
    src_w_t: torch.Tensor = field(repr=False, default=None)

    def __len__(self):
        return len(self.y)

@dataclass
class DataBundle:

    cfg: dict
    df: object
    df_swrc_long: object
    theta_cols: list
    input_cols: list
    raw_cols: list
    scaler: StandardScaler
    train: Split
    val: Split
    test: Split
    h_t: torch.Tensor = field(repr=False, default=None)
    F_t: torch.Tensor = field(repr=False, default=None)
    train_loader: Optional[DataLoader] = field(repr=False, default=None)
    val_loader: Optional[DataLoader] = field(repr=False, default=None)

    @property
    def n_inputs(self):
        return self.train.X_scaled.shape[1]

    @property
    def n_h(self):
        return int(self.h_t.shape[0])

    def splits(self):
        return {"train": self.train, "val": self.val, "test": self.test}

    def rebuild_loaders(self, batch_size):

        self.train_loader, self.val_loader = make_loaders(
            self.train, self.val, batch_size
        )
        return self

def _to_t(arr, device):
    return torch.tensor(np.asarray(arr), dtype=torch.float32, device=device)

def _attach_tensors(split, device):
    split.X_t = _to_t(split.X_scaled, device)
    split.y_t = _to_t(split.y, device)
    split.D_t = _to_t(split.D, device)
    split.mask_t = _to_t(split.mask, device)
    split.src_w_t = _to_t(split.src_w.reshape(-1, 1), device)
    return split

def make_loaders(train, val, batch_size):

    device = train.X_t.device
    train_ds = TensorDataset(
        train.X_t, train.y_t, train.D_t, _to_t(train.X_raw, device),
        train.src_w_t, train.mask_t,
    )
    val_ds = TensorDataset(
        val.X_t, val.y_t, val.D_t, _to_t(val.X_raw, device),
        val.src_w_t, val.mask_t,
    )

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False),
    )

def build_arrays(cfg, df, theta_cols):

    input_cols = all_input_cols(cfg)
    raw_cols = theta_s_raw_cols(cfg)

    missing = [c for c in input_cols + list(theta_cols) if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    X = df[input_cols].values.astype(np.float32)
    y = df[theta_cols].values.astype(np.float32)
    ts_constraint = df["theta_s_constraint"].values.astype(np.float32).reshape(-1, 1)
    D_vals = df[cfg["psd_cols"]].values.astype(np.float32)

    X_raw = df[raw_cols].values.astype(np.float32)

    n_psd = len(cfg["psd_cols"])
    X[:, :n_psd] = np.log10(X[:, :n_psd] + 1.0)

    soil_ids = df["soil_id"].astype(str).str.strip().values

    if "h_min_meas" in df.columns:
        h_min = df["h_min_meas"].values.astype(np.float32)
    else:
        h_min = np.zeros(len(df), dtype=np.float32)
    loss_mask = (H_POINTS[None, :] >= 0.999 * h_min[:, None]).astype(np.float32)
    loss_mask[loss_mask.sum(axis=1) == 0] = 1.0

    return {
        "X": X, "y": y, "theta_s_constraint": ts_constraint, "D": D_vals,
        "X_raw": X_raw, "mask": loss_mask, "soil_ids": soil_ids,
        "sources": np.array([source_label(s) for s in soil_ids]),
        "input_cols": input_cols, "raw_cols": raw_cols,
    }

def source_weights(sources, enabled=True):

    if not enabled:
        return np.ones(len(sources), dtype=np.float32), {}
    uniq, cnt = np.unique(sources, return_counts=True)
    inv = {lbl: float(len(sources)) / (len(uniq) * c) for lbl, c in zip(uniq, cnt)}
    return np.array([inv[l] for l in sources], dtype=np.float32), inv

def _assemble(cfg, df, theta_cols, df_swrc_long, arrays, index_map, scaler,
              verbose=True):

    device = cfg["device"]
    if scaler is None:
        scaler = StandardScaler().fit(arrays["X"][index_map["train"]])

    splits = {}
    for name, idx in index_map.items():
        idx = np.asarray(idx)
        srcs = arrays["sources"][idx]
        w, _ = source_weights(srcs, enabled=(name == "train"
                                             and cfg.get("use_source_loss_weights", True)))
        splits[name] = _attach_tensors(Split(
            name=name,
            X=arrays["X"][idx],
            X_scaled=scaler.transform(arrays["X"][idx]).astype(np.float32),
            X_raw=arrays["X_raw"][idx], y=arrays["y"][idx], D=arrays["D"][idx],
            mask=arrays["mask"][idx], soil_ids=arrays["soil_ids"][idx], sources=srcs,
            theta_s_constraint=arrays["theta_s_constraint"][idx], src_w=w,
        ), device)

    if verbose:
        for name, sp in splits.items():
            per_src = {lbl: int((sp.sources == lbl).sum()) for lbl in np.unique(sp.sources)}
            print(f"    {name:<5} n={len(sp):4d}  per-source: {per_src}")

    bundle = DataBundle(
        cfg=cfg, df=df, df_swrc_long=df_swrc_long, theta_cols=list(theta_cols),
        input_cols=arrays["input_cols"], raw_cols=arrays["raw_cols"], scaler=scaler,
        train=splits["train"], val=splits["val"], test=splits["test"],
        h_t=torch.tensor(H_POINTS, dtype=torch.float32, device=device),
        F_t=torch.tensor(PERCENTILES, dtype=torch.float32, device=device),
    )
    bundle.rebuild_loaders(cfg["batch_size"])
    return bundle

def build_bundle_from_indices(cfg, df, theta_cols, df_swrc_long, index_map,
                              arrays=None, scaler=None, verbose=False):

    arrays = build_arrays(cfg, df, theta_cols) if arrays is None else arrays
    return _assemble(cfg, df, theta_cols, df_swrc_long, arrays, index_map, scaler,
                     verbose=verbose)

def build_data_bundle(cfg, df, theta_cols, df_swrc_long, scaler=None, verbose=True):

    seed = int(cfg.get("seed", 42))
    arrays = build_arrays(cfg, df, theta_cols)
    loss_mask = arrays["mask"]
    soil_ids, src_all = arrays["soil_ids"], arrays["sources"]

    stratify_all = src_all if cfg.get("stratify_by_source", True) else None

    if verbose:
        counts = {lbl: int((src_all == lbl).sum()) for lbl in np.unique(src_all)}
        print(f"    Source distribution ({len(soil_ids)} soils): {counts}")
        print(f"    Loss mask: {loss_mask.mean() * 100:.1f}% of grid targets supervised")

    idx_all = np.arange(len(df))
    idx_trval, idx_test = train_test_split(
        idx_all, test_size=cfg["test_size"], random_state=seed, stratify=stratify_all)
    stratify_trval = src_all[idx_trval] if cfg.get("stratify_by_source", True) else None
    idx_train, idx_val = train_test_split(
        idx_trval, test_size=cfg["val_size"], random_state=seed,
        stratify=stratify_trval)
    if not cfg.get("max_soils"):
        check_split(soil_ids[idx_train], soil_ids[idx_val], soil_ids[idx_test])

    if verbose and cfg.get("use_source_loss_weights", True):
        _, inv = source_weights(src_all[idx_train])
        print(f"    Source loss weights: { {k: round(v, 3) for k, v in inv.items()} }")

    return _assemble(cfg, df, theta_cols, df_swrc_long, arrays,
                     {"train": idx_train, "val": idx_val, "test": idx_test},
                     scaler, verbose=verbose)
