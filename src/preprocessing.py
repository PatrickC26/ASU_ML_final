"""Preprocessing, domain feature engineering, and stratified splitting for UCI Covertype."""

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler

from src.config import (
    QUANTITATIVE_COLS,
    RANDOM_STATE,
    SOIL_COLS,
    SOIL_ELU_CODES,
    TARGET_COL,
    WILDERNESS_COLS,
)
from src.data_utils import decode_one_hot_index


SOIL_CLIMATIC_MAP = np.array([0] + [int(SOIL_ELU_CODES[i][0]) for i in range(1, 41)], dtype=np.int32)
SOIL_GEOLOGIC_MAP = np.array([0] + [int(SOIL_ELU_CODES[i][1]) for i in range(1, 41)], dtype=np.int32)

# Surface rockiness / stoniness ordinal level extracted from covtype.info ELU descriptions:
# 0: non-stony / unspecified, 1: stony, 2: very stony / rubbly, 3: extremely stony / bouldery
_EXTREMELY_STONY_OR_BOULDERY = {1, 22, 24, 25, 27, 28, 29, 30, 31, 32, 33, 34, 36, 37, 38, 39, 40}
_VERY_STONY_OR_RUBBLY = {2, 3, 4, 5, 9, 10, 11, 13, 18, 26}
_STONY = {6, 12}

SOIL_STONINESS_MAP = np.zeros(41, dtype=np.int32)
for _i in range(1, 41):
    if _i in _EXTREMELY_STONY_OR_BOULDERY:
        SOIL_STONINESS_MAP[_i] = 3
    elif _i in _VERY_STONY_OR_RUBBLY:
        SOIL_STONINESS_MAP[_i] = 2
    elif _i in _STONY:
        SOIL_STONINESS_MAP[_i] = 1

# Presence of Rock outcrop / Rock land in soil complex description
_ROCK_OUTCROP_SET = {1, 3, 4, 5, 6, 10, 11, 12, 13, 27, 28, 30, 32, 33, 34, 35, 36, 37, 40}
SOIL_ROCK_OUTCROP_MAP = np.array([1 if i in _ROCK_OUTCROP_SET else 0 for i in range(41)], dtype=np.int8)

ENGINEERED_CONTINUOUS_COLS = [
    "Hydro_Euclidean_Dist",
    "Elevation_Minus_Vert_Hydro",
    "Elevation_Plus_Vert_Hydro",
    "Hydro_Slope_Ratio",
    "Aspect_Sin",
    "Aspect_Cos",
    "Hillshade_Mean",
    "Hillshade_Range",
    "Hillshade_Noon_9am_Diff",
    "Hillshade_Noon_3pm_Diff",
    "Hillshade_3pm_9am_Diff",
    "Dist_Hydro_Road_Mean",
    "Dist_Hydro_Fire_Mean",
    "Dist_Road_Fire_Mean",
    "Dist_Road_Minus_Fire",
    "Dist_Hydro_Minus_Road",
]

ENGINEERED_ORDINAL_COLS = [
    "Soil_Climatic_Zone",
    "Soil_Geologic_Zone",
    "Soil_Stoniness_Level",
    "Soil_Has_Rock_Outcrop",
]


class CovertypeFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain-specific, leakage-free feature engineering for UCI Covertype.

    Transforms raw 54 cartographic columns by adding:
    - True 3D/Euclidean hydrology distance and estimated water-table elevation
    - Cyclical sin/cos encoding of Aspect (fixing 0/360 degree discontinuity)
    - Hillshade summary & diurnal contrast features
    - Pairwise distance aggregates & contrasts (hydrology, roadways, fire points)
    - USFS ELU Soil taxonomic codes (climatic zone, geologic zone, stoniness, rock outcrop)
    """

    def __init__(self, drop_zero_variance: bool = False):
        self.drop_zero_variance = drop_zero_variance
        self.kept_cols_: list[str] | None = None

    def fit(self, X: pd.DataFrame, y=None):
        X_feat = self._compute_features(X)
        if self.drop_zero_variance:
            variances = X_feat.var(axis=0)
            self.kept_cols_ = variances[variances > 0].index.tolist()
        else:
            self.kept_cols_ = X_feat.columns.tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_feat = self._compute_features(X)
        if self.kept_cols_ is not None:
            return X_feat[self.kept_cols_]
        return X_feat

    @staticmethod
    def _compute_features(X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()

        elev = out["Elevation"].to_numpy(dtype=np.float32)
        aspect_rad = np.deg2rad(out["Aspect"].to_numpy(dtype=np.float32))
        h_hydro = out["Horizontal_Distance_To_Hydrology"].to_numpy(dtype=np.float32)
        v_hydro = out["Vertical_Distance_To_Hydrology"].to_numpy(dtype=np.float32)
        h_road = out["Horizontal_Distance_To_Roadways"].to_numpy(dtype=np.float32)
        h_fire = out["Horizontal_Distance_To_Fire_Points"].to_numpy(dtype=np.float32)
        hs_9 = out["Hillshade_9am"].to_numpy(dtype=np.float32)
        hs_12 = out["Hillshade_Noon"].to_numpy(dtype=np.float32)
        hs_3 = out["Hillshade_3pm"].to_numpy(dtype=np.float32)

        out["Hydro_Euclidean_Dist"] = np.hypot(h_hydro, v_hydro).astype(np.float32)
        out["Elevation_Minus_Vert_Hydro"] = (elev - v_hydro).astype(np.float32)
        out["Elevation_Plus_Vert_Hydro"] = (elev + v_hydro).astype(np.float32)
        out["Hydro_Slope_Ratio"] = (v_hydro / (h_hydro + 1.0)).astype(np.float32)

        out["Aspect_Sin"] = np.sin(aspect_rad).astype(np.float32)
        out["Aspect_Cos"] = np.cos(aspect_rad).astype(np.float32)

        hs_stack = np.vstack([hs_9, hs_12, hs_3])
        out["Hillshade_Mean"] = ((hs_9 + hs_12 + hs_3) / 3.0).astype(np.float32)
        out["Hillshade_Range"] = (hs_stack.max(axis=0) - hs_stack.min(axis=0)).astype(np.float32)
        out["Hillshade_Noon_9am_Diff"] = (hs_12 - hs_9).astype(np.float32)
        out["Hillshade_Noon_3pm_Diff"] = (hs_12 - hs_3).astype(np.float32)
        out["Hillshade_3pm_9am_Diff"] = (hs_3 - hs_9).astype(np.float32)

        out["Dist_Hydro_Road_Mean"] = (0.5 * (h_hydro + h_road)).astype(np.float32)
        out["Dist_Hydro_Fire_Mean"] = (0.5 * (h_hydro + h_fire)).astype(np.float32)
        out["Dist_Road_Fire_Mean"] = (0.5 * (h_road + h_fire)).astype(np.float32)
        out["Dist_Road_Minus_Fire"] = (h_road - h_fire).astype(np.float32)
        out["Dist_Hydro_Minus_Road"] = (h_hydro - h_road).astype(np.float32)

        soil_idx = decode_one_hot_index(out, SOIL_COLS)
        out["Soil_Climatic_Zone"] = SOIL_CLIMATIC_MAP[soil_idx]
        out["Soil_Geologic_Zone"] = SOIL_GEOLOGIC_MAP[soil_idx]
        out["Soil_Stoniness_Level"] = SOIL_STONINESS_MAP[soil_idx]
        out["Soil_Has_Rock_Outcrop"] = SOIL_ROCK_OUTCROP_MAP[soil_idx]

        # Cast quantitative columns to float32 for uniform memory-efficient downstream usage
        for col in QUANTITATIVE_COLS:
            out[col] = out[col].astype(np.float32)

        return out


def make_stratified_splits(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Create 3-way stratified split (train / validation / test) with 0-indexed targets (0..6)."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].to_numpy(dtype=np.int64) - 1  # 0..6 for XGBoost/LightGBM/sklearn

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    relative_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=relative_val_size,
        stratify=y_train_val,
        random_state=random_state,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_linear_preprocessor(use_engineered: bool = True) -> Pipeline:
    """Build leakage-free preprocessing pipeline for scale/skew-sensitive models (e.g., Logistic Regression).

    Applies Yeo-Johnson power transform + standard scaling to continuous features,
    one-hot encoding to decoded soil taxonomic zones (if engineered),
    and passes binary indicators through unchanged.
    """
    if not use_engineered:
        ct = ColumnTransformer(
            transformers=[
                ("num", Pipeline([("pwr", PowerTransformer()), ("sc", StandardScaler())]), QUANTITATIVE_COLS),
                ("bin", "passthrough", WILDERNESS_COLS + SOIL_COLS),
            ],
            remainder="drop",
        )
        return ct

    num_cols = QUANTITATIVE_COLS + ENGINEERED_CONTINUOUS_COLS
    cat_cols = ["Soil_Climatic_Zone", "Soil_Geologic_Zone"]
    pass_cols = WILDERNESS_COLS + SOIL_COLS + ["Soil_Stoniness_Level", "Soil_Has_Rock_Outcrop"]

    ct = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("pwr", PowerTransformer()), ("sc", StandardScaler())]), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("bin", "passthrough", pass_cols),
        ],
        remainder="drop",
    )
    return Pipeline([("fe", CovertypeFeatureEngineer()), ("ct", ct)])
