from typing import Dict, List, Optional
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import (
    HANFORD_WRC_CSV,
    MASTER_GRIZZLY_UNSODA_CSV,
    MASTER_HANFORD_CSV,
    GRIZZLY_UNSODA_WRC_CSV,
)

def _clean_cols(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]
    return out

def _normalize_soil_id(values: pd.Series) -> pd.Series:
    return (
        values.astype(str)
        .str.strip()
        .str.replace("*", "", regex=False)
        .str.upper()
    )

def _load_master_tables() -> pd.DataFrame:
    masters = []
    for path in (MASTER_GRIZZLY_UNSODA_CSV, MASTER_HANFORD_CSV):
        if not path.exists():
            raise FileNotFoundError(f"Missing required master table: {path}")
        df = _clean_cols(pd.read_csv(path))
        if "soil_id" not in df.columns:
            raise ValueError(f"'soil_id' not found in {path}")
        df["soil_id"] = _normalize_soil_id(df["soil_id"])
        masters.append(df)

    master_df = pd.concat(masters, ignore_index=True, sort=False)
    master_df = master_df.drop_duplicates(subset=["soil_id"], keep="first").reset_index(drop=True)
    return master_df

def _load_water_retention_tables() -> pd.DataFrame:
    frames = []
    for path in (GRIZZLY_UNSODA_WRC_CSV, HANFORD_WRC_CSV):
        if not path.exists():
            raise FileNotFoundError(f"Missing required water-retention table: {path}")
        df = _clean_cols(pd.read_csv(path))

        rename_map = {}
        for col in df.columns:
            low = col.lower()
            if low in {"soil_id", "soil id"}:
                rename_map[col] = "Soil_ID"
            elif low in {"suction_pressure", "suction"}:
                rename_map[col] = "Suction_Pressure"
            elif low in {"water_content", "water content"}:
                rename_map[col] = "Water_Content"
        df = df.rename(columns=rename_map)

        required = {"Soil_ID", "Suction_Pressure", "Water_Content"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns {missing} in {path}")

        df["Soil_ID"] = _normalize_soil_id(df["Soil_ID"])
        df["Suction_Pressure"] = pd.to_numeric(df["Suction_Pressure"], errors="coerce")
        df["Water_Content"] = pd.to_numeric(df["Water_Content"], errors="coerce")
        df = df.dropna(subset=["Soil_ID", "Suction_Pressure", "Water_Content"])
        frames.append(df[["Soil_ID", "Suction_Pressure", "Water_Content"]])

    return pd.concat(frames, ignore_index=True)

def _build_feature_columns(master_df: pd.DataFrame) -> List[str]:

    d_cols = [f"D_.{p:02d}" for p in range(5, 100, 10) if f"D_.{p:02d}" in master_df.columns]
    soil_cols = [c for c in ("bd", "pd", "OM", "Clay", "Silt", "Sand") if c in master_df.columns]
    feature_cols = d_cols + soil_cols
    if not feature_cols:
        raise ValueError("No feature columns found in master tables.")
    return feature_cols

def load_all_data(data_dir: Optional[Path] = None) -> List[Dict]:

    master_df = _load_master_tables()
    wr_df = _load_water_retention_tables()

    feature_cols = _build_feature_columns(master_df)
    master_df[feature_cols] = master_df[feature_cols].apply(pd.to_numeric, errors="coerce")
    master_df = master_df.dropna(subset=feature_cols, how="all").copy()

    data_list: List[Dict] = []
    for _, row in master_df.iterrows():
        soil_id = row["soil_id"]
        g = wr_df[wr_df["Soil_ID"] == soil_id]
        if g.empty:
            continue

        feature_vector = row[feature_cols].to_numpy(dtype=float)
        if np.isnan(feature_vector).all():
            continue

        wrc_suction = g["Suction_Pressure"].to_numpy(dtype=float)
        wrc_water = g["Water_Content"].to_numpy(dtype=float)
        if len(wrc_suction) < 2:
            continue

        data_list.append({
            "sample_id": soil_id,
            "feature_vector": feature_vector,
            "feature_names": feature_cols,
            "wrc_suction": wrc_suction,
            "wrc_water": wrc_water,
        })

    if not data_list:
        raise RuntimeError(
            "No training samples were built from the provided CSV tables. "
            "Check soil_id overlap between master and water-retention tables."
        )

    return data_list
