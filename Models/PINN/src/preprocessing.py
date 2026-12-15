from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from .constants import H_POINTS, PERCENTILES, SEED
from .data import check_split

def _src_label(sid):
    s = str(sid).strip().upper()
    if s.startswith("UN"):
        return "UNSODA"
    if s.startswith("G") and len(s) > 1 and s[1].isdigit():
        return "GRIZZLY"
    return "HANDFORD"

@dataclass
class DataBundle:

    device: str
    n_inputs: int
    input_cols: list
    psd_cols: list
    theta_cols: list
    df_swrc_long: Any
    scaler_X: Any

    X_tr_full: np.ndarray; y_tr_full: np.ndarray; ts_tr_full: np.ndarray
    D_tr_full: np.ndarray; Xr_tr_full: np.ndarray; src_tr_full: np.ndarray

    X_train: np.ndarray; y_train: np.ndarray; ts_train: np.ndarray; D_train: np.ndarray
    Xr_train: np.ndarray; soil_train: np.ndarray; src_train: np.ndarray
    X_val: np.ndarray; y_val: np.ndarray; ts_val: np.ndarray; D_val: np.ndarray
    Xr_val: np.ndarray; soil_val: np.ndarray; src_val: np.ndarray
    X_test: np.ndarray; y_test: np.ndarray; ts_test: np.ndarray; D_test: np.ndarray
    Xr_test: np.ndarray; soil_test: np.ndarray; src_test: np.ndarray

    src_w_train: np.ndarray; src_w_val: np.ndarray
    X_train_s: np.ndarray; X_val_s: np.ndarray; X_test_s: np.ndarray

    X_tr_t: torch.Tensor; y_tr_t: torch.Tensor; ts_tr_t: torch.Tensor
    D_tr_t: torch.Tensor; Xr_tr_t: torch.Tensor; srcw_tr_t: torch.Tensor
    X_vl_t: torch.Tensor; y_vl_t: torch.Tensor; ts_vl_t: torch.Tensor
    D_vl_t: torch.Tensor; Xr_vl_t: torch.Tensor; srcw_vl_t: torch.Tensor
    X_ts_t: torch.Tensor; y_ts_t: torch.Tensor; ts_ts_t: torch.Tensor; D_ts_t: torch.Tensor
    h_t: torch.Tensor; F_t: torch.Tensor

    train_ds: Any; val_ds: Any
    train_loader: Any = None
    val_loader: Any = None

    def make_loaders(self, batch_size):

        train_loader = DataLoader(self.train_ds, batch_size=batch_size, shuffle=True,  drop_last=True)
        val_loader   = DataLoader(self.val_ds,   batch_size=batch_size, shuffle=False, drop_last=False)
        return train_loader, val_loader

def build_data_bundle(cfg, df, theta_cols, df_swrc_long, split_indices=None):

    device     = cfg["device"]
    input_cols = cfg["psd_cols"] + cfg["soil_cols"]

    missing = [c for c in input_cols + theta_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    X      = df[input_cols].values.astype(np.float32)
    y      = df[theta_cols].values.astype(np.float32)
    ts     = df["theta_s_constraint"].values.astype(np.float32).reshape(-1, 1)
    D_vals = df[cfg["psd_cols"]].values.astype(np.float32)

    raw_cols_with_om = cfg["psd_cols"] + ["bd", "pd", "OM", "Clay", "Silt", "Sand"]
    X_raw  = df[raw_cols_with_om].values.astype(np.float32)

    n_psd = len(cfg["psd_cols"])
    X[:, :n_psd] = np.log10(X[:, :n_psd] + 1.0)
    soil_ids = df["soil_id"].astype(str).str.strip().values

    src_all   = np.array([_src_label(s) for s in soil_ids])
    strat_all = src_all if cfg.get("stratify_by_source", True) else None
    print(f"\nSource distribution: { {lbl: int((src_all == lbl).sum()) for lbl in np.unique(src_all)} }")

    from sklearn.model_selection import train_test_split

    if split_indices is None:
        (X_tr_full, X_test, y_tr_full, y_test, ts_tr_full, ts_test,
         D_tr_full, D_test, Xr_tr_full, Xr_test, soil_tr_full, soil_test,
         src_tr_full, src_test) = train_test_split(
            X, y, ts, D_vals, X_raw, soil_ids, src_all,
            test_size=cfg["test_size"], random_state=SEED, stratify=strat_all,
        )

        strat_trval = src_tr_full if cfg.get("stratify_by_source", True) else None
        (X_train, X_val, y_train, y_val, ts_train, ts_val, D_train, D_val,
         Xr_train, Xr_val, soil_train, soil_val, src_train, src_val) = train_test_split(
            X_tr_full, y_tr_full, ts_tr_full, D_tr_full, Xr_tr_full, soil_tr_full, src_tr_full,
            test_size=cfg["val_size"], random_state=SEED, stratify=strat_trval,
        )
        check_split(soil_train, soil_val, soil_test)
    else:
        tr_i = np.asarray(split_indices["train"])
        vl_i = np.asarray(split_indices["val"])
        ts_i = np.asarray(split_indices["test"])
        trfull_i = np.concatenate([tr_i, vl_i])

        def _take(i):
            return (X[i], y[i], ts[i], D_vals[i], X_raw[i], soil_ids[i], src_all[i])

        (X_tr_full, y_tr_full, ts_tr_full, D_tr_full,
         Xr_tr_full, _, src_tr_full) = _take(trfull_i)
        (X_train, y_train, ts_train, D_train,
         Xr_train, soil_train, src_train) = _take(tr_i)
        (X_val, y_val, ts_val, D_val, Xr_val, soil_val, src_val) = _take(vl_i)
        (X_test, y_test, ts_test, D_test, Xr_test, soil_test, src_test) = _take(ts_i)
    print(f"Train : {len(X_train)}  |  Val : {len(X_val)}  |  Test : {len(X_test)}")

    if cfg.get("use_source_loss_weights", True):
        uniq, cnt = np.unique(src_train, return_counts=True)
        inv = {lbl: float(len(src_train)) / (len(uniq) * c) for lbl, c in zip(uniq, cnt)}
        src_w_train = np.array([inv[lbl] for lbl in src_train], dtype=np.float32)
        src_w_val   = np.ones(len(src_val), dtype=np.float32)
    else:
        src_w_train = np.ones(len(src_train), dtype=np.float32)
        src_w_val   = np.ones(len(src_val),   dtype=np.float32)

    scaler_X  = StandardScaler()
    X_train_s = scaler_X.fit_transform(X_train)
    X_val_s   = scaler_X.transform(X_val)
    X_test_s  = scaler_X.transform(X_test)

    def to_t(*arrs):
        return [torch.tensor(a, dtype=torch.float32).to(device) for a in arrs]

    X_tr_t, y_tr_t, ts_tr_t, D_tr_t = to_t(X_train_s, y_train, ts_train, D_train)
    X_vl_t, y_vl_t, ts_vl_t, D_vl_t = to_t(X_val_s,   y_val,   ts_val,   D_val)
    X_ts_t, y_ts_t, ts_ts_t, D_ts_t = to_t(X_test_s,  y_test,  ts_test,  D_test)
    (Xr_tr_t,)  = to_t(Xr_train)
    (Xr_vl_t,)  = to_t(Xr_val)
    (srcw_tr_t,) = to_t(src_w_train.reshape(-1, 1))
    (srcw_vl_t,) = to_t(src_w_val.reshape(-1, 1))

    h_t = torch.tensor(H_POINTS,    dtype=torch.float32).to(device)
    F_t = torch.tensor(PERCENTILES, dtype=torch.float32).to(device)

    train_ds = TensorDataset(X_tr_t, y_tr_t, ts_tr_t, D_tr_t, Xr_tr_t, srcw_tr_t)
    val_ds   = TensorDataset(X_vl_t, y_vl_t, ts_vl_t, D_vl_t, Xr_vl_t, srcw_vl_t)

    bundle = DataBundle(
        device=device, n_inputs=X_train_s.shape[1], input_cols=input_cols,
        psd_cols=cfg["psd_cols"], theta_cols=theta_cols, df_swrc_long=df_swrc_long,
        scaler_X=scaler_X,
        X_tr_full=X_tr_full, y_tr_full=y_tr_full, ts_tr_full=ts_tr_full,
        D_tr_full=D_tr_full, Xr_tr_full=Xr_tr_full, src_tr_full=src_tr_full,
        X_train=X_train, y_train=y_train, ts_train=ts_train, D_train=D_train,
        Xr_train=Xr_train, soil_train=soil_train, src_train=src_train,
        X_val=X_val, y_val=y_val, ts_val=ts_val, D_val=D_val,
        Xr_val=Xr_val, soil_val=soil_val, src_val=src_val,
        X_test=X_test, y_test=y_test, ts_test=ts_test, D_test=D_test,
        Xr_test=Xr_test, soil_test=soil_test, src_test=src_test,
        src_w_train=src_w_train, src_w_val=src_w_val,
        X_train_s=X_train_s, X_val_s=X_val_s, X_test_s=X_test_s,
        X_tr_t=X_tr_t, y_tr_t=y_tr_t, ts_tr_t=ts_tr_t, D_tr_t=D_tr_t,
        Xr_tr_t=Xr_tr_t, srcw_tr_t=srcw_tr_t,
        X_vl_t=X_vl_t, y_vl_t=y_vl_t, ts_vl_t=ts_vl_t, D_vl_t=D_vl_t,
        Xr_vl_t=Xr_vl_t, srcw_vl_t=srcw_vl_t,
        X_ts_t=X_ts_t, y_ts_t=y_ts_t, ts_ts_t=ts_ts_t, D_ts_t=D_ts_t,
        h_t=h_t, F_t=F_t, train_ds=train_ds, val_ds=val_ds,
    )
    bundle.train_loader, bundle.val_loader = bundle.make_loaders(cfg["batch_size"])
    return bundle
