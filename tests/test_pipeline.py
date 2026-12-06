"""Unit tests for preprocessing, feature engineering, and post-processing modules."""

import numpy as np
import pandas as pd

from src.config import FEATURE_COLS, SOIL_COLS, TARGET_COL, WILDERNESS_COLS
from src.analysis import bootstrap_intervals
from src.models import SEARCH_SPACE
from src.postprocessing import (
    ClassThresholdOptimizer,
    TemperatureScaler,
    compute_ece,
    evaluate_probs,
)
from src.preprocessing import CovertypeFeatureEngineer, build_linear_preprocessor


def _make_synthetic_df(n_rows: int = 70) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = {
        "Elevation": rng.integers(2000, 3500, size=n_rows),
        "Aspect": rng.integers(0, 361, size=n_rows),
        "Slope": rng.integers(0, 45, size=n_rows),
        "Horizontal_Distance_To_Hydrology": rng.integers(0, 800, size=n_rows),
        "Vertical_Distance_To_Hydrology": rng.integers(-50, 200, size=n_rows),
        "Horizontal_Distance_To_Roadways": rng.integers(0, 5000, size=n_rows),
        "Hillshade_9am": rng.integers(100, 255, size=n_rows),
        "Hillshade_Noon": rng.integers(150, 255, size=n_rows),
        "Hillshade_3pm": rng.integers(50, 240, size=n_rows),
        "Horizontal_Distance_To_Fire_Points": rng.integers(0, 4000, size=n_rows),
    }
    wild = np.zeros((n_rows, 4), dtype=np.int8)
    wild[np.arange(n_rows), rng.integers(0, 4, size=n_rows)] = 1
    for i, col in enumerate(WILDERNESS_COLS):
        data[col] = wild[:, i]

    soil = np.zeros((n_rows, 40), dtype=np.int8)
    soil[np.arange(n_rows), rng.integers(0, 40, size=n_rows)] = 1
    for i, col in enumerate(SOIL_COLS):
        data[col] = soil[:, i]

    data[TARGET_COL] = np.tile(np.arange(1, 8), n_rows // 7 + 1)[:n_rows].astype(np.int8)
    return pd.DataFrame(data)


def test_feature_engineer_output_shape_and_values():
    df = _make_synthetic_df(35)
    X = df[FEATURE_COLS].copy()
    # Force Aspect 0 and 360 to test circular consistency
    X.loc[0, "Aspect"] = 0
    X.loc[1, "Aspect"] = 360

    fe = CovertypeFeatureEngineer()
    X_out = fe.fit_transform(X)

    assert X_out.shape == (35, 74)
    assert np.isclose(X_out.loc[0, "Aspect_Sin"], X_out.loc[1, "Aspect_Sin"], atol=1e-5)
    assert np.isclose(X_out.loc[0, "Aspect_Cos"], X_out.loc[1, "Aspect_Cos"], atol=1e-5)
    assert np.all(X_out["Hydro_Euclidean_Dist"] >= X_out["Horizontal_Distance_To_Hydrology"])
    assert set(X_out["Soil_Climatic_Zone"].unique()).issubset({2, 3, 4, 5, 6, 7, 8})
    assert not X_out.isna().any().any()


def test_linear_preprocessor_no_nans():
    df = _make_synthetic_df(50)
    X = df[FEATURE_COLS]
    prep = build_linear_preprocessor(use_engineered=True)
    X_tr = prep.fit_transform(X.iloc[:35])
    X_te = prep.transform(X.iloc[35:])
    assert X_tr.shape[0] == 35
    assert X_te.shape[0] == 15
    assert X_tr.shape[1] == X_te.shape[1]
    assert np.isfinite(X_tr).all()
    assert np.isfinite(X_te).all()


def test_temperature_scaler_and_threshold_optimizer():
    rng = np.random.default_rng(7)
    n = 350
    y = np.repeat(np.arange(7), 50)
    logits = rng.normal(0.0, 1.0, size=(n, 7))
    logits[np.arange(n), y] += 2.0
    # Artificially over-confident temperature (logits * 3)
    probs_overconf = np.exp(logits * 3.0)
    probs_overconf /= probs_overconf.sum(axis=1, keepdims=True)

    scaler = TemperatureScaler().fit(probs_overconf, y)
    probs_cal = scaler.transform(probs_overconf)
    assert scaler.temperature_ > 1.2
    assert evaluate_probs(probs_cal, y)["log_loss"] <= evaluate_probs(probs_overconf, y)["log_loss"]
    assert compute_ece(probs_cal, y) <= compute_ece(probs_overconf, y) + 0.02

    opt = ClassThresholdOptimizer(n_classes=7, n_iters=2).fit(probs_cal, y)
    preds = opt.predict(probs_cal)
    assert preds.shape == (n,)
    assert evaluate_probs(probs_cal, y, preds=preds)["macro_f1"] >= evaluate_probs(probs_cal, y)["macro_f1"]


def test_bootstrap_intervals_bracket_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 7, size=2000)
    good = np.where(rng.random(2000) < 0.9, y, rng.integers(0, 7, size=2000))
    out = bootstrap_intervals(y, {"good": good, "same": good.copy()}, reference="good", n_boot=300)
    row = out.set_index("model").loc["same"]
    assert row["accuracy_lo"] <= row["accuracy"] <= row["accuracy_hi"]
    assert row["macro_f1_lo"] <= row["macro_f1"] <= row["macro_f1_hi"]
    assert row["macro_f1_diff_lo"] == row["macro_f1_diff_hi"] == 0.0


def test_bagging_uses_all_features_unlike_random_forest():
    bag = SEARCH_SPACE["Bagging"][0](min_samples_leaf=1)
    forest = SEARCH_SPACE["RandomForest"][0](max_features="sqrt", min_samples_leaf=1)
    assert bag.estimator.max_features is None and bag.max_features == 1.0
    assert forest.max_features == "sqrt"
