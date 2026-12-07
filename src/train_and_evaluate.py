"""End-to-end training, ensembling, post-processing, and evaluation for UCI Covertype."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import joblib
import matplotlib
from joblib import parallel_config
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split

from src import N_JOBS
from src.analysis import (
    bootstrap_intervals,
    native_importance,
    permutation_scores,
    plot_cost,
    plot_importance_by_method,
    plot_size_curves,
    size_curve,
)
from src.config import (
    COVER_TYPE_NAMES,
    MODELS_DIR,
    RANDOM_STATE,
    TARGET_COL,
    run_output_dirs,
)
from src.data_utils import load_covertype
from src.models import SEARCH_SPACE, _lightgbm, fit_model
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

    fig.suptitle("Model & Ensemble Comparison on Held-Out Test Set", fontsize=13, fontweight="bold")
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


def timed_proba(model, X) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    probs = model.predict_proba(X)
    return probs.astype(np.float32), time.perf_counter() - start


_CACHE_SOURCES = ("models.py", "preprocessing.py", "data_utils.py", "analysis.py")


def cache_fingerprint(name: str, columns: list[str]) -> str:
    """Hash of everything a cached model depends on, so --resume never reuses stale fits."""
    h = hashlib.sha256()
    h.update(json.dumps({"name": name, "candidates": SEARCH_SPACE[name][1], "columns": columns,
                         "n_jobs": N_JOBS}, sort_keys=True, default=str).encode())
    src_dir = Path(__file__).resolve().parent
    for fname in _CACHE_SOURCES:
        h.update((src_dir / fname).read_bytes())
    return h.hexdigest()


def run_family(name: str, data: dict) -> dict:
    """Tune one method on validation macro-F1, then evaluate and explain the winner."""
    builder, candidates = SEARCH_SPACE[name]
    best, search = None, []
    for params in candidates:
        model, fit_s, rounds = fit_model(name, builder(**params), data["X_train"], data["y_train"])
        val_p, _ = timed_proba(model, data["X_val"])
        m = evaluate_probs(val_p, data["y_val"])
        search.append({"model": name, "params": json.dumps(params), "val_macro_f1": m["macro_f1"],
                       "val_accuracy": m["accuracy"], "val_log_loss": m["log_loss"],
                       "fit_seconds": round(fit_s, 2), "rounds_used": rounds})
        print(f"   [{name}] {params} -> val macro-F1 {m['macro_f1']:.4f} ({fit_s:.1f}s, rounds={rounds})", flush=True)
        if best is None or m["macro_f1"] > best["score"]:
            best = {"score": m["macro_f1"], "model": model, "params": params, "val_p": val_p,
                    "fit_seconds": fit_s, "rounds": rounds}
        del model
        gc.collect()

    model = best.pop("model")
    best["test_p"], best["predict_seconds"] = timed_proba(model, data["X_test"])
    best["search"] = search
    best["native"] = native_importance(name, model)
    best["curve"] = size_curve(name, model, data["X_val"], data["y_val"])
    best["permutation"] = permutation_scores(model, data["X_val"], data["y_val"])
    return best


def run_pipeline(sample: int | None = None, resume: bool = False) -> None:
    figures_dir, reports_dir = run_output_dirs(sample)
    t0 = time.time()

    print("1) Loading dataset & creating stratified splits (70% train / 15% val / 15% test)...")
    df = load_covertype()
    if sample:
        df, _ = train_test_split(df, train_size=sample, stratify=df[TARGET_COL], random_state=RANDOM_STATE)
    X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test = make_stratified_splits(
        df, val_size=0.15, test_size=0.15, random_state=RANDOM_STATE
    )
    del df
    gc.collect()
    print(f"   Split sizes -> Train: {len(X_train_raw):,}, Val: {len(X_val_raw):,}, Test: {len(X_test_raw):,}")

    fe = CovertypeFeatureEngineer()
    data = {
        "X_train": fe.fit_transform(X_train_raw), "y_train": y_train,
        "X_val": fe.transform(X_val_raw), "y_val": y_val,
        "X_test": fe.transform(X_test_raw),
    }
    eng_cols = data["X_train"].columns.tolist()
    orig_cols = set(X_train_raw.columns)

    results, search_rows, curves = [], [], []
    val_probs_dict, test_probs_dict, best_params = {}, {}, {}
    native_imp, perm_imp = {}, {}

    def record_model(name, val_p, test_p, fit_s, predict_s, rounds=None) -> None:
        val_p, test_p = val_p.astype(np.float32), test_p.astype(np.float32)
        val_probs_dict[name], test_probs_dict[name] = val_p, test_p
        m_test, m_val = evaluate_probs(test_p, y_test), evaluate_probs(val_p, y_val)
        results.append({
            "model": name,
            "val_accuracy": m_val["accuracy"],
            "val_macro_f1": m_val["macro_f1"],
            "val_log_loss": m_val["log_loss"],
            **m_test,
            "fit_seconds": round(fit_s, 2),
            "predict_seconds": round(predict_s, 3),
            "rounds_used": rounds,
        })
        print(
            f"   [{name}] Test Acc={m_test['accuracy']*100:.2f}% | Macro-F1={m_test['macro_f1']*100:.2f}% | "
            f"LogLoss={m_test['log_loss']:.4f} (fit {fit_s:.1f}s, predict {predict_s:.2f}s)", flush=True
        )

    print("\n2) Logistic regression baseline...")
    start = time.perf_counter()
    lin_prep = build_linear_preprocessor(use_engineered=True)
    X_tr_lin = lin_prep.fit_transform(X_train_raw)
    logreg = LogisticRegression(max_iter=1000, C=2.0, solver="lbfgs", random_state=RANDOM_STATE)
    logreg.fit(X_tr_lin, y_train)
    fit_s = time.perf_counter() - start
    print(f"   lbfgs iterations: {int(logreg.n_iter_.max())} / {logreg.max_iter}")
    val_p, _ = timed_proba(logreg, lin_prep.transform(X_val_raw))
    start = time.perf_counter()
    test_p = logreg.predict_proba(lin_prep.transform(X_test_raw))
    record_model("LogReg", val_p, test_p, fit_s, time.perf_counter() - start)
    del lin_prep, X_tr_lin, logreg
    gc.collect()

    print("\n3) Tuning each tree method on the validation set...")
    for name in SEARCH_SPACE:
        cache = MODELS_DIR / f"{name}{'_' + str(sample) if sample else ''}.joblib"
        fingerprint = cache_fingerprint(name, eng_cols)
        out = joblib.load(cache) if resume and cache.exists() else None
        if out is not None and out.get("fingerprint") == fingerprint:
            print(f"   [{name}] resumed from {cache.name}")
        else:
            if out is not None:
                print(f"   [{name}] {cache.name} is out of date (code or settings changed); refitting")
            out = run_family(name, data)
            out["fingerprint"] = fingerprint
            joblib.dump(out, cache)
        record_model(name, out["val_p"], out["test_p"], out["fit_seconds"], out["predict_seconds"], out["rounds"])
        search_rows += out["search"]
        best_params[name] = out["params"]
        perm_imp[name] = out["permutation"]
        if out["native"] is not None:
            native_imp[name] = out["native"]
        if out["curve"] is not None:
            curves.append(out["curve"])

    print("\n   Ablation: LightGBM on the 54 raw features with the same settings...")
    model, fit_s, rounds = fit_model("LightGBM", _lightgbm(**best_params["LightGBM"]), X_train_raw, y_train)
    val_p, _ = timed_proba(model, X_val_raw)
    test_p, predict_s = timed_proba(model, X_test_raw)
    record_model("LightGBM_Raw54", val_p, test_p, fit_s, predict_s, rounds)
    del model, data, X_train_raw, X_val_raw, X_test_raw
    gc.collect()

    # --- Stage 4: Heterogeneous Ensemble Combination ---
    print("\n4) Building Heterogeneous Ensembles (Blending & Stacking on untouched Val)...")
    ensemble_members = [
        "LightGBM",
        "XGBoost",
        "HistGB",
        "RandomForest",
        "ExtraTrees",
    ]
    base = {r["model"]: r for r in results}
    member_fit = sum(base[m]["fit_seconds"] for m in ensemble_members)
    member_pred = sum(base[m]["predict_seconds"] for m in ensemble_members)
    val_list = [val_probs_dict[m] for m in ensemble_members]
    test_list = [test_probs_dict[m] for m in ensemble_members]

    # 4a. Equal-weight Soft Voting
    ts = time.time()
    eq_val = np.mean(val_list, axis=0)
    eq_test = np.mean(test_list, axis=0)
    record_model("Ensemble_EqualSoftVote", eq_val, eq_test, member_fit + time.time() - ts, member_pred)

    # Both learned combiners are scored on validation out-of-fold, so that choosing between
    # them (and the bootstrap reference) never uses rows a combiner was fitted on.
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    val_folds = list(skf.split(np.zeros(len(y_val)), y_val))

    # 4b. Optimal Weighted Soft Voting (SLSQP on Validation Log-Loss)
    ts = time.time()
    w_val = np.zeros_like(val_list[0], dtype=np.float64)
    for tr_idx, va_idx in val_folds:
        fold_w = fit_simplex_weights([p[tr_idx] for p in val_list], y_val[tr_idx])
        w_val[va_idx] = sum(w * p[va_idx] for w, p in zip(fold_w, val_list))
    opt_weights = fit_simplex_weights(val_list, y_val)
    w_test = sum(w * p for w, p in zip(opt_weights, test_list))
    record_model("Ensemble_WeightedSoftVote", w_val, w_test, member_fit + time.time() - ts, member_pred)
    print("   Optimized Soft-Vote Weights:")
    for m, w in zip(ensemble_members, opt_weights):
        print(f"     {m}: {w:.4f}")

    # 4c. Stacking Meta-Learner (5-fold OOF on Val for leakage-free post-processing fit, final meta fit on all Val)
    ts = time.time()
    X_meta_val = build_meta_features(val_list)
    X_meta_test = build_meta_features(test_list)

    stack_val_oof = np.zeros_like(val_list[0], dtype=np.float64)
    for tr_idx, va_idx in val_folds:
        meta_cv = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs", random_state=RANDOM_STATE)
        meta_cv.fit(X_meta_val[tr_idx], y_val[tr_idx])
        stack_val_oof[va_idx] = meta_cv.predict_proba(X_meta_val[va_idx])

    meta_final = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs", random_state=RANDOM_STATE)
    meta_final.fit(X_meta_val, y_val)
    stack_test_probs = meta_final.predict_proba(X_meta_test)
    record_model("Ensemble_Stacking_LogReg", stack_val_oof, stack_test_probs, member_fit + time.time() - ts, member_pred)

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

    # 5e. Feature importances, kept separate per method
    fi_df = pd.DataFrame({"feature": eng_cols})
    for m_name, imp in native_imp.items():
        fi_df[f"{m_name}_native"] = imp
    for m_name, imp in perm_imp.items():
        fi_df[f"{m_name}_permutation"] = imp
    fi_df["is_engineered"] = ~fi_df["feature"].isin(orig_cols)

    # 5f. Bootstrap intervals; reference = model with best validation macro-F1
    reference = max(results, key=lambda r: r["val_macro_f1"])["model"]
    test_preds = {n: p.argmax(axis=1) for n, p in test_probs_dict.items()}
    bootstrap_intervals(y_test, test_preds, reference).to_csv(reports_dir / "bootstrap_intervals.csv", index=False)

    # Save tables & plots
    results_df = pd.DataFrame(results)
    results_df.to_csv(reports_dir / "model_comparison.csv", index=False)
    per_class_comp.to_csv(reports_dir / "per_class_postprocessing.csv", index=False)
    sel_df.to_csv(reports_dir / "selective_prediction.csv", index=False)
    conf_pairs_raw.to_csv(reports_dir / "top_confusions_raw.csv", index=False)
    conf_pairs_post.to_csv(reports_dir / "top_confusions_post.csv", index=False)
    fi_df.to_csv(reports_dir / "feature_importances.csv", index=False)
    pd.DataFrame(search_rows).to_csv(reports_dir / "tuning_results.csv", index=False)
    curve_df = pd.concat(curves, ignore_index=True)
    curve_df.to_csv(reports_dir / "ensemble_size_curves.csv", index=False)
    (reports_dir / "best_params.json").write_text(json.dumps(best_params, indent=2))

    plot_model_comparison(results_df, figures_dir / "model_comparison.png")
    plot_confusion_comparison(y_test, preds_raw_best, preds_post_macro, figures_dir / "confusion_matrix_comparison.png")
    plot_reliability_diagram(
        best_test_probs,
        cal_test_probs,
        y_test,
        m_raw_best["ece"],
        m_cal["ece"],
        figures_dir / "postprocess_reliability_diagram.png",
    )
    plot_selective_prediction(sel_df, figures_dir / "postprocess_selective_prediction.png")
    plot_importance_by_method(fi_df, "_native", "Native importance by method",
                              figures_dir / "feature_importance_native.png")
    plot_importance_by_method(fi_df, "_permutation", "Permutation importance (drop in validation macro-F1)",
                              figures_dir / "feature_importance_permutation.png")
    plot_size_curves(curve_df, figures_dir / "ensemble_size_curves.png")
    plot_cost(results_df, N_JOBS, figures_dir / "performance_vs_cost.png")

    summary_payload = {
        "best_ensemble": best_ens_name,
        "n_jobs": N_JOBS,
        "sample": sample,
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
    with open(reports_dir / "pipeline_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("\nPipeline complete! Total runtime:", f"{time.time() - t0:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, help="quick run on a stratified subsample")
    parser.add_argument("--resume", action="store_true", help="reuse per-model checkpoints in outputs/models")
    args = parser.parse_args()
    # Threads instead of processes: full-size bagging models overflow shared memory.
    with parallel_config(backend="threading"):
        run_pipeline(args.sample, args.resume)
