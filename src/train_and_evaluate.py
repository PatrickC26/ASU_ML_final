"""End-to-end training, ensembling, post-processing, and evaluation for UCI Covertype."""

import gc
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier, early_stopping as lgb_early_stopping, log_evaluation
from scipy.optimize import minimize
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    COVER_TYPE_NAMES,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    ensure_output_dirs,
)
from src.data_utils import load_covertype
from src.postprocessing import (
    ClassThresholdOptimizer,
    TemperatureScaler,
    evaluate_probs,
    per_class_report_df,
    reliability_curve_data,
    selective_prediction_curve,
    top_confusion_pairs,
)
from src.preprocessing import (
    CovertypeFeatureEngineer,
    build_linear_preprocessor,
    make_stratified_splits,
)


def fit_simplex_weights(val_prob_list: list[np.ndarray], y_val: np.ndarray) -> np.ndarray:
    """Find non-negative weights summing to 1 that minimize validation log-loss."""
    n_models = len(val_prob_list)
    n_classes = val_prob_list[0].shape[1]
    row_idx = np.arange(len(y_val))

    def loss_fn(w: np.ndarray) -> float:
        blend = np.zeros_like(val_prob_list[0], dtype=np.float64)
        for weight, p in zip(w, val_prob_list):
            blend += weight * p
        p_true = np.clip(blend[row_idx, y_val], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    init_w = np.full(n_models, 1.0 / n_models)
    bounds = [(0.0, 1.0)] * n_models
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(loss_fn, init_w, method="SLSQP", bounds=bounds, constraints=constraints)
    w = np.clip(res.x, 0.0, 1.0)
    w /= w.sum()
    return w


def build_meta_features(prob_list: list[np.ndarray]) -> np.ndarray:
    """Concatenate clipped log-probabilities and raw probabilities for meta-learning."""
    feats = []
    for p in prob_list:
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        feats.append(np.log(p_clip))
    return np.hstack(feats).astype(np.float32)


def plot_model_comparison(results_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Accuracy, Macro-F1, and Log-Loss across models and ensembles."""
    df_plot = results_df.sort_values("accuracy", ascending=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))

    axes[0].barh(df_plot["model"], df_plot["accuracy"] * 100.0, color="#2b6cb0")
    axes[0].set_title("Test Accuracy (%)", fontweight="bold")
    axes[0].set_xlim(max(50, df_plot["accuracy"].min() * 100 - 3), 100)
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(df_plot["model"], df_plot["macro_f1"] * 100.0, color="#2f855a")
    axes[1].set_title("Test Macro-F1 (%)", fontweight="bold")
    axes[1].set_xlim(max(30, df_plot["macro_f1"].min() * 100 - 5), 100)
    axes[1].grid(axis="x", alpha=0.3)

    axes[2].barh(df_plot["model"], df_plot["log_loss"], color="#c05621")
    axes[2].set_title("Test Log-Loss (Lower is Better)", fontweight="bold")
    axes[2].grid(axis="x", alpha=0.3)

    for ax in axes:
        ax.tick_params(axis="y", labelsize=9)
    axes[1].set_yticklabels([])
    axes[2].set_yticklabels([])

    fig.suptitle("Model & Ensemble Comparison on Held-Out Test Set (N = 87,152)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_comparison(
    y_true: np.ndarray,
    preds_raw: np.ndarray,
    preds_post: np.ndarray,
    out_path: Path,
) -> None:
    """Plot side-by-side normalized confusion matrices (raw ensemble vs threshold-tuned)."""
    labels = [COVER_TYPE_NAMES[i] for i in range(1, 8)]
    cm_raw = confusion_matrix(y_true, preds_raw, labels=list(range(7)), normalize="true") * 100.0
    cm_post = confusion_matrix(y_true, preds_post, labels=list(range(7)), normalize="true") * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.heatmap(cm_raw, annot=True, fmt=".1f", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=axes[0], cbar=False)
    axes[0].set_title("Raw Stacking Ensemble (Recall %)", fontweight="bold")
    axes[0].set_ylabel("True Cover Type")
    axes[0].set_xlabel("Predicted Cover Type")
    axes[0].tick_params(axis="x", rotation=30)

    sns.heatmap(cm_post, annot=True, fmt=".1f", cmap="Greens", xticklabels=labels, yticklabels=labels, ax=axes[1], cbar=True)
    axes[1].set_title("Post-Processed (Class-Tuned for Macro-F1, Recall %)", fontweight="bold")
    axes[1].set_xlabel("Predicted Cover Type")
    axes[1].set_yticklabels([])
    axes[1].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_reliability_diagram(
    probs_raw: np.ndarray,
    probs_cal: np.ndarray,
    y_true: np.ndarray,
    ece_raw: float,
    ece_cal: float,
    out_path: Path,
) -> None:
    """Plot confidence reliability diagram before and after Temperature Scaling."""
    rel_raw = reliability_curve_data(probs_raw, y_true)
    rel_cal = reliability_curve_data(probs_cal, y_true)

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    ax.plot(
        rel_raw["mean_confidence"],
        rel_raw["empirical_accuracy"],
        marker="o",
        linewidth=2,
        label=f"Before Calibration (ECE={ece_raw:.4f})",
    )
    ax.plot(
        rel_cal["mean_confidence"],
        rel_cal["empirical_accuracy"],
        marker="s",
        linewidth=2,
        label=f"After Temperature Scaling (ECE={ece_cal:.4f})",
    )
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Reliability Diagram on Held-Out Test Set", fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_selective_prediction(sel_df: pd.DataFrame, out_path: Path) -> None:
    """Plot accuracy & macro-F1 vs coverage trade-off across confidence thresholds."""
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(sel_df["coverage_pct"], sel_df["accuracy"] * 100.0, marker="o", linewidth=2, color="#2b6cb0", label="Accuracy (%)")
    ax1.plot(sel_df["coverage_pct"], sel_df["macro_f1"] * 100.0, marker="s", linewidth=2, color="#2f855a", label="Macro-F1 (%)")

    for _, row in sel_df.iterrows():
        ax1.annotate(
            f"τ={row['confidence_threshold']:.2f}",
            (row["coverage_pct"], row["accuracy"] * 100.0),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8,
        )

    ax1.set_xlabel("Coverage (% of Test Cells Accepted)")
    ax1.set_ylabel("Performance (%)")
    ax1.set_title("Post-Processing Selective Prediction: Accuracy & Macro-F1 vs Coverage", fontweight="bold")
    ax1.invert_xaxis()
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_feature_importances(fi_df: pd.DataFrame, out_path: Path) -> None:
    """Plot top 20 normalized feature importances from LightGBM & ExtraTrees."""
    top20 = fi_df.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 7))
    y_pos = np.arange(len(top20))
    colors = ["#d69e2e" if eng else "#3182ce" for eng in top20["is_engineered"]]
    ax.barh(y_pos, top20["mean_norm_importance"] * 100.0, color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top20["feature"], fontsize=9)
    ax.set_xlabel("Mean Normalized Importance (%)")
    ax.set_title("Top 20 Features (Blue = Original, Gold = Engineered Domain Feature)", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_pipeline() -> None:
    ensure_output_dirs()
    t0 = time.time()

    print("1) Loading dataset & creating stratified splits (70% train / 15% val / 15% test)...")
    df = load_covertype()
    X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test = make_stratified_splits(
        df, val_size=0.15, test_size=0.15, random_state=RANDOM_STATE
    )
    del df
    gc.collect()

    print(f"   Split sizes -> Train: {len(X_train_raw):,}, Val: {len(X_val_raw):,}, Test: {len(X_test_raw):,}")

    # Feature engineering (leakage-free: deterministic row transforms + zero-variance check on train)
    fe = CovertypeFeatureEngineer(drop_zero_variance=False)
    X_train_eng = fe.fit_transform(X_train_raw)
    X_val_eng = fe.transform(X_val_raw)
    X_test_eng = fe.transform(X_test_raw)
    eng_cols = X_train_eng.columns.tolist()
    orig_cols = set(X_train_raw.columns.tolist())

    # Internal 90/10 split of Train for GBDT early stopping so Val remains 100% untouched!
    X_tr_sub_eng, X_es_eng, y_tr_sub, y_es = train_test_split(
        X_train_eng, y_train, test_size=0.10, stratify=y_train, random_state=RANDOM_STATE
    )
    X_tr_sub_raw, X_es_raw, _, _ = train_test_split(
        X_train_raw, y_train, test_size=0.10, stratify=y_train, random_state=RANDOM_STATE
    )

    results = []
    val_probs_dict = {}
    test_probs_dict = {}
    fi_records = {}

    def record_model(name: str, val_p: np.ndarray, test_p: np.ndarray, elapsed: float) -> None:
        val_p = val_p.astype(np.float32)
        test_p = test_p.astype(np.float32)
        val_probs_dict[name] = val_p
        test_probs_dict[name] = test_p
        m_test = evaluate_probs(test_p, y_test)
        m_val = evaluate_probs(val_p, y_val)
        row = {
            "model": name,
            "val_accuracy": m_val["accuracy"],
            "val_macro_f1": m_val["macro_f1"],
            "val_log_loss": m_val["log_loss"],
            "accuracy": m_test["accuracy"],
            "balanced_accuracy": m_test["balanced_accuracy"],
            "macro_f1": m_test["macro_f1"],
            "weighted_f1": m_test["weighted_f1"],
            "log_loss": m_test["log_loss"],
            "ece": m_test["ece"],
            "train_seconds": round(elapsed, 2),
        }
        results.append(row)
        print(
            f"   [{name}] Test Acc={m_test['accuracy']*100:.2f}% | "
            f"Macro-F1={m_test['macro_f1']*100:.2f}% | LogLoss={m_test['log_loss']:.4f} | "
            f"ECE={m_test['ece']:.4f} ({elapsed:.1f}s)"
        )

    # --- Model 1: Logistic Regression Baseline (with Yeo-Johnson + StandardScaler) ---
    print("\n2) Training Baseline Models...")
    ts = time.time()
    lin_prep = build_linear_preprocessor(use_engineered=True)
    X_tr_lin = lin_prep.fit_transform(X_train_raw)
    X_val_lin = lin_prep.transform(X_val_raw)
    X_test_lin = lin_prep.transform(X_test_raw)
    logreg = LogisticRegression(max_iter=300, C=2.0, solver="lbfgs", random_state=RANDOM_STATE)
    logreg.fit(X_tr_lin, y_train)
    record_model("LogReg_Preprocessed", logreg.predict_proba(X_val_lin), logreg.predict_proba(X_test_lin), time.time() - ts)
    del lin_prep, X_tr_lin, X_val_lin, X_test_lin, logreg
    gc.collect()

    # --- Model 2: Single Decision Tree Baseline ---
    ts = time.time()
    dt = DecisionTreeClassifier(max_depth=24, min_samples_leaf=4, random_state=RANDOM_STATE)
    dt.fit(X_train_eng, y_train)
    record_model("DecisionTree_Eng", dt.predict_proba(X_val_eng), dt.predict_proba(X_test_eng), time.time() - ts)
    del dt
    gc.collect()

    # --- Model 3: LightGBM on Raw 54 Features (Preprocessing Ablation) ---
    print("\n3) Training Tree & Boosting Ensembles...")
    ts = time.time()
    lgb_raw = LGBMClassifier(
        objective="multiclass",
        num_class=7,
        n_estimators=700,
        learning_rate=0.08,
        num_leaves=127,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=20,
        random_state=RANDOM_STATE,
        n_jobs=4,
        verbose=-1,
    )
    lgb_raw.fit(
        X_tr_sub_raw,
        y_tr_sub,
        eval_set=[(X_es_raw, y_es)],
        callbacks=[lgb_early_stopping(30, verbose=False), log_evaluation(0)],
    )
    record_model("LightGBM_Raw54", lgb_raw.predict_proba(X_val_raw), lgb_raw.predict_proba(X_test_raw), time.time() - ts)
    del lgb_raw, X_tr_sub_raw, X_es_raw
    gc.collect()

    # --- Model 4: LightGBM on Engineered 74 Features ---
    ts = time.time()
    lgb_eng = LGBMClassifier(
        objective="multiclass",
        num_class=7,
        n_estimators=700,
        learning_rate=0.08,
        num_leaves=127,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=20,
        random_state=RANDOM_STATE,
        n_jobs=4,
        verbose=-1,
    )
    lgb_eng.fit(
        X_tr_sub_eng,
        y_tr_sub,
        eval_set=[(X_es_eng, y_es)],
        callbacks=[lgb_early_stopping(30, verbose=False), log_evaluation(0)],
    )
    fi_records["LightGBM"] = lgb_eng.booster_.feature_importance(importance_type="gain").astype(np.float64)
    record_model("LightGBM_Eng74", lgb_eng.predict_proba(X_val_eng), lgb_eng.predict_proba(X_test_eng), time.time() - ts)
    del lgb_eng
    gc.collect()

    # --- Model 5: XGBoost (Hist) on Engineered 74 Features ---
    ts = time.time()
    xgb_eng = XGBClassifier(
        objective="multi:softprob",
        num_class=7,
        eval_metric="mlogloss",
        tree_method="hist",
        n_estimators=700,
        learning_rate=0.08,
        max_depth=9,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        early_stopping_rounds=30,
        random_state=RANDOM_STATE,
        n_jobs=4,
    )
    xgb_eng.fit(X_tr_sub_eng, y_tr_sub, eval_set=[(X_es_eng, y_es)], verbose=False)
    fi_records["XGBoost"] = xgb_eng.feature_importances_.astype(np.float64)
    record_model("XGBoost_Eng74", xgb_eng.predict_proba(X_val_eng), xgb_eng.predict_proba(X_test_eng), time.time() - ts)
    del xgb_eng, X_tr_sub_eng, X_es_eng, y_tr_sub, y_es
    gc.collect()

    # --- Model 6: HistGradientBoostingClassifier (sklearn) ---
    ts = time.time()
    hgb = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.09,
        max_leaf_nodes=127,
        min_samples_leaf=20,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=RANDOM_STATE,
    )
    hgb.fit(X_train_eng, y_train)
    record_model("HistGB_Eng74", hgb.predict_proba(X_val_eng), hgb.predict_proba(X_test_eng), time.time() - ts)
    del hgb
    gc.collect()

    # --- Model 7: Random Forest (Bagging) ---
    ts = time.time()
    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=28,
        min_samples_leaf=2,
        max_features="sqrt",
        n_jobs=4,
        random_state=RANDOM_STATE,
    )
    rf.fit(X_train_eng, y_train)
    fi_records["RandomForest"] = rf.feature_importances_.astype(np.float64)
    record_model("RandomForest_Eng74", rf.predict_proba(X_val_eng), rf.predict_proba(X_test_eng), time.time() - ts)
    del rf
    gc.collect()

    # --- Model 8: Extra Trees (Randomized Bagging Ensemble) ---
    ts = time.time()
    et = ExtraTreesClassifier(
        n_estimators=150,
        max_depth=32,
        min_samples_leaf=2,
        max_features="sqrt",
        n_jobs=4,
        random_state=RANDOM_STATE,
    )
    et.fit(X_train_eng, y_train)
    fi_records["ExtraTrees"] = et.feature_importances_.astype(np.float64)
    record_model("ExtraTrees_Eng74", et.predict_proba(X_val_eng), et.predict_proba(X_test_eng), time.time() - ts)
    del et, X_train_eng, X_val_eng, X_test_eng, X_train_raw, X_val_raw, X_test_raw
    gc.collect()

    # --- Stage 4: Heterogeneous Ensemble Combination ---
    print("\n4) Building Heterogeneous Ensembles (Blending & Stacking on untouched Val)...")
    ensemble_members = [
        "LightGBM_Eng74",
        "XGBoost_Eng74",
        "HistGB_Eng74",
        "RandomForest_Eng74",
        "ExtraTrees_Eng74",
    ]
    val_list = [val_probs_dict[m] for m in ensemble_members]
    test_list = [test_probs_dict[m] for m in ensemble_members]

    # 4a. Equal-weight Soft Voting
    ts = time.time()
    eq_val = np.mean(val_list, axis=0)
    eq_test = np.mean(test_list, axis=0)
    record_model("Ensemble_EqualSoftVote", eq_val, eq_test, time.time() - ts)

    # 4b. Optimal Weighted Soft Voting (SLSQP on Validation Log-Loss)
    ts = time.time()
    opt_weights = fit_simplex_weights(val_list, y_val)
    w_val = sum(w * p for w, p in zip(opt_weights, val_list))
    w_test = sum(w * p for w, p in zip(opt_weights, test_list))
    record_model("Ensemble_WeightedSoftVote", w_val, w_test, time.time() - ts)
    print("   Optimized Soft-Vote Weights:")
    for m, w in zip(ensemble_members, opt_weights):
        print(f"     {m}: {w:.4f}")

    # 4c. Stacking Meta-Learner (5-fold OOF on Val for leakage-free post-processing fit, final meta fit on all Val)
    ts = time.time()
    X_meta_val = build_meta_features(val_list)
    X_meta_test = build_meta_features(test_list)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    stack_val_oof = np.zeros_like(val_list[0], dtype=np.float64)
    for tr_idx, va_idx in skf.split(X_meta_val, y_val):
        meta_cv = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs", random_state=RANDOM_STATE)
        meta_cv.fit(X_meta_val[tr_idx], y_val[tr_idx])
        stack_val_oof[va_idx] = meta_cv.predict_proba(X_meta_val[va_idx])

    meta_final = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs", random_state=RANDOM_STATE)
    meta_final.fit(X_meta_val, y_val)
    stack_test_probs = meta_final.predict_proba(X_meta_test)
    record_model("Ensemble_Stacking_LogReg", stack_val_oof, stack_test_probs, time.time() - ts)

    # Choose best ensemble on Val Log-Loss for Post-Processing
    cand_names = ["Ensemble_EqualSoftVote", "Ensemble_WeightedSoftVote", "Ensemble_Stacking_LogReg"]
    best_ens_name = min(cand_names, key=lambda n: evaluate_probs(val_probs_dict[n], y_val)["log_loss"])
    print(f"\n   Best Ensemble selected on Val Log-Loss: {best_ens_name}")
    best_val_probs = val_probs_dict[best_ens_name]
    best_test_probs = test_probs_dict[best_ens_name]

    # --- Stage 5: Post-Processing ---
    print("\n5) Running Post-Processing (Calibration, Class-Multiplier Tuning, Abstention, Error Analysis)...")
    # 5a. Temperature Scaling
    temp_scaler = TemperatureScaler().fit(best_val_probs, y_val)
    cal_val_probs = temp_scaler.transform(best_val_probs)
    cal_test_probs = temp_scaler.transform(best_test_probs)
    m_cal = evaluate_probs(cal_test_probs, y_test)
    m_raw_best = evaluate_probs(best_test_probs, y_test)
    print(
        f"   [Post-Process: Temperature Scaling] T={temp_scaler.temperature_:.4f} | "
        f"LogLoss: {m_raw_best['log_loss']:.4f} -> {m_cal['log_loss']:.4f} | "
        f"ECE: {m_raw_best['ece']:.4f} -> {m_cal['ece']:.4f}"
    )

    # 5b. Per-Class Multiplier Optimization for Macro-F1
    thr_opt = ClassThresholdOptimizer(n_classes=7, n_iters=4).fit(cal_val_probs, y_val)
    preds_raw_best = best_test_probs.argmax(axis=1)
    preds_post_macro = thr_opt.predict(cal_test_probs)
    m_post_macro = evaluate_probs(cal_test_probs, y_test, preds=preds_post_macro)
    print(
        f"   [Post-Process: Class Threshold Tuning] "
        f"Acc: {m_raw_best['accuracy']*100:.2f}% -> {m_post_macro['accuracy']*100:.2f}% | "
        f"Macro-F1: {m_raw_best['macro_f1']*100:.2f}% -> {m_post_macro['macro_f1']*100:.2f}% | "
        f"Balanced Acc: {m_raw_best['balanced_accuracy']*100:.2f}% -> {m_post_macro['balanced_accuracy']*100:.2f}%"
    )
    print("   Learned Class Multipliers:")
    for idx, w in enumerate(thr_opt.weights_):
        print(f"     {COVER_TYPE_NAMES[idx + 1]}: {w:.4f}")

    # Per-class report before vs after threshold tuning
    rep_before = per_class_report_df(y_test, preds_raw_best).add_suffix("_raw")
    rep_after = per_class_report_df(y_test, preds_post_macro).add_suffix("_post")
    per_class_comp = pd.concat(
        [
            rep_before[["cover_type_raw", "support_raw", "precision_raw", "recall_raw", "f1_raw"]],
            rep_after[["precision_post", "recall_post", "f1_post"]],
        ],
        axis=1,
    ).rename(columns={"cover_type_raw": "cover_type", "support_raw": "support"})
    per_class_comp["f1_delta"] = per_class_comp["f1_post"] - per_class_comp["f1_raw"]

    # 5c. Selective prediction curve on calibrated probabilities
    sel_df = selective_prediction_curve(cal_test_probs, y_test)

    # 5d. Top confusion pairs (raw best ensemble)
    conf_pairs_raw = top_confusion_pairs(y_test, preds_raw_best, top_k=10)
    conf_pairs_post = top_confusion_pairs(y_test, preds_post_macro, top_k=10)

    # 5e. Feature importances aggregation
    fi_df = pd.DataFrame({"feature": eng_cols})
    for m_name, imp in fi_records.items():
        fi_df[f"{m_name}_norm"] = imp / (imp.sum() + 1e-12)
    norm_cols = [c for c in fi_df.columns if c.endswith("_norm")]
    fi_df["mean_norm_importance"] = fi_df[norm_cols].mean(axis=1)
    fi_df["is_engineered"] = ~fi_df["feature"].isin(orig_cols)
    fi_df = fi_df.sort_values("mean_norm_importance", ascending=False).reset_index(drop=True)

    # Save tables & plots
    results_df = pd.DataFrame(results)
    results_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    per_class_comp.to_csv(REPORTS_DIR / "per_class_postprocessing.csv", index=False)
    sel_df.to_csv(REPORTS_DIR / "selective_prediction.csv", index=False)
    conf_pairs_raw.to_csv(REPORTS_DIR / "top_confusions_raw.csv", index=False)
    conf_pairs_post.to_csv(REPORTS_DIR / "top_confusions_post.csv", index=False)
    fi_df.to_csv(REPORTS_DIR / "feature_importances.csv", index=False)

    plot_model_comparison(results_df, FIGURES_DIR / "model_comparison.png")
    plot_confusion_comparison(y_test, preds_raw_best, preds_post_macro, FIGURES_DIR / "confusion_matrix_comparison.png")
    plot_reliability_diagram(
        best_test_probs,
        cal_test_probs,
        y_test,
        m_raw_best["ece"],
        m_cal["ece"],
        FIGURES_DIR / "postprocess_reliability_diagram.png",
    )
    plot_selective_prediction(sel_df, FIGURES_DIR / "postprocess_selective_prediction.png")
    plot_feature_importances(fi_df, FIGURES_DIR / "feature_importances_top20.png")

    summary_payload = {
        "best_ensemble": best_ens_name,
        "soft_vote_weights": {m: round(float(w), 4) for m, w in zip(ensemble_members, opt_weights)},
        "postprocessing": {
            "temperature": round(float(temp_scaler.temperature_), 4),
            "raw_ensemble_test": m_raw_best,
            "temp_scaled_test": m_cal,
            "threshold_tuned_test": m_post_macro,
            "class_multipliers": {COVER_TYPE_NAMES[i + 1]: round(float(w), 4) for i, w in enumerate(thr_opt.weights_)},
        },
        "total_runtime_seconds": round(time.time() - t0, 2),
    }
    with open(REPORTS_DIR / "pipeline_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("\nPipeline complete! Total runtime:", f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_pipeline()
