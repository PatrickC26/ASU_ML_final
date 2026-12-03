"""Dataset loading and shared data utilities for UCI Covertype."""

from pathlib import Path
import numpy as np
import pandas as pd

from src.config import (
    ALL_COLS,
    QUANTITATIVE_COLS,
    RAW_DATA_PATH,
    SOIL_COLS,
    TARGET_COL,
    WILDERNESS_COLS,
)


def load_covertype(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw UCI Covertype dataset with explicit compact dtypes."""
    dtype_map = {col: "int32" for col in QUANTITATIVE_COLS}
    for col in WILDERNESS_COLS + SOIL_COLS:
        dtype_map[col] = "int8"
    dtype_map[TARGET_COL] = "int8"

    df = pd.read_csv(
        path,
        header=None,
        names=ALL_COLS,
        dtype=dtype_map,
        compression="gzip",
    )
    return df


def decode_one_hot_index(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Convert mutually exclusive binary columns into 1-based integer indices (0 if all zero)."""
    arr = df[cols].to_numpy(dtype=np.int8)
    row_sums = arr.sum(axis=1)
    idx = arr.argmax(axis=1) + 1
    idx = np.where(row_sums == 1, idx, 0)
    return idx
