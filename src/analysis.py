"""Feature importance, performance-vs-ensemble-size curves, and bootstrap intervals."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import parallel_config
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score

from src import N_JOBS
from src.config import RANDOM_STATE

ASSIGNED = ["Bagging", "RandomForest", "AdaBoost", "LightGBM", "XGBoost"]


def native_importance(name: str, model) -> np.ndarray | None:
    """Each library's own importance, normalised to sum to 1.

    These are different quantities (impurity decrease vs. total split gain), so they are
    reported per method and never averaged. HistGB exposes none.
    """
    if name == "Bagging":
        imp = np.mean([t.feature_importances_ for t in model.estimators_], axis=0)
    elif name == "LightGBM":
        imp = model.booster_.feature_importance(importance_type="gain")
    elif name == "XGBoost":
        gain = model.get_booster().get_score(importance_type="total_gain")
        imp = np.array([gain.get(f, 0.0) for f in model.get_booster().feature_names])
    elif hasattr(model, "feature_importances_") and name != "HistGB":
        imp = model.feature_importances_
    else:
        return None
    imp = np.asarray(imp, dtype=np.float64)
    return imp / imp.sum()


def permutation_scores(model, X: pd.DataFrame, y: np.ndarray, n_rows: int = 10_000, n_repeats: int = 3):
    """Drop in validation macro-F1 when one feature is shuffled (same measure for all models)."""
    idx = np.random.default_rng(RANDOM_STATE).choice(len(y), size=min(n_rows, len(y)), replace=False)
    # Single-threaded predictors are parallelised across features; the others already
    # use their own threads. Threads (not processes) so large forests are never copied.
    single = type(model).__name__ in ("AdaBoostClassifier", "DecisionTreeClassifier")
    with parallel_config(backend="threading"):
        res = permutation_importance(
            model, X.iloc[idx], y[idx], scoring="f1_macro", n_repeats=n_repeats,
            random_state=RANDOM_STATE, n_jobs=N_JOBS if single else 1,
        )
    return res.importances_mean


def _checkpoints(n: int) -> list[int]:
    return sorted({int(round(v)) for v in np.geomspace(1, n, 20)})


def size_curve(name: str, model, X: pd.DataFrame, y: np.ndarray, n_rows: int = 20_000) -> pd.DataFrame | None:
    """Validation accuracy / macro-F1 using only the first k trees or boosting rounds."""
    idx = np.random.default_rng(RANDOM_STATE).choice(len(y), size=min(n_rows, len(y)), replace=False)
    X_s, y_s = X.iloc[idx], y[idx]
    preds_at: dict[int, np.ndarray] = {}

    if name in ("Bagging", "RandomForest", "ExtraTrees"):
        arr = X_s.to_numpy(dtype=np.float32)
        total = np.zeros((len(y_s), 7))
        wanted = set(_checkpoints(len(model.estimators_)))
        for k, tree in enumerate(model.estimators_, start=1):
            cols = tree.classes_.astype(int)
            total[:, cols] += tree.predict_proba(arr)
            if k in wanted:
                preds_at[k] = total.argmax(axis=1)
    elif name in ("AdaBoost", "HistGB"):
        n = len(model.estimators_) if name == "AdaBoost" else model.n_iter_
        wanted = set(_checkpoints(n))
        for k, pred in enumerate(model.staged_predict(X_s), start=1):
            if k in wanted:
                preds_at[k] = pred
    elif name == "LightGBM":
        for k in _checkpoints(model.best_iteration_ or model.n_estimators):
            preds_at[k] = model.predict_proba(X_s, num_iteration=k).argmax(axis=1)
    elif name == "XGBoost":
        for k in _checkpoints(model.best_iteration + 1):
            preds_at[k] = model.predict_proba(X_s, iteration_range=(0, k)).argmax(axis=1)
    else:
        return None

    return pd.DataFrame(
        [
            {"model": name, "n_estimators": k, "accuracy": accuracy_score(y_s, p),
             "macro_f1": f1_score(y_s, p, average="macro")}
            for k, p in sorted(preds_at.items())
        ]
    )


def _metrics_from_counts(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Accuracy and macro-F1 for a stack of confusion matrices (B, C, C)."""
    tp = np.diagonal(cm, axis1=1, axis2=2)
    denom = cm.sum(axis=1) + cm.sum(axis=2)
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)
    return tp.sum(axis=1) / cm.sum(axis=(1, 2)), f1.mean(axis=1)


def bootstrap_intervals(y: np.ndarray, preds: dict[str, np.ndarray], reference: str,
                        n_boot: int = 2000, n_classes: int = 7) -> pd.DataFrame:
    """95% percentile bootstrap intervals, plus paired macro-F1 differences vs. `reference`.

    Resampling test rows is equivalent to multinomial resampling of the cells of the joint
    (truth, reference prediction, model prediction) table, which is much faster.
    """
    rows = []
    shape = (n_classes,) * 3
    for name, pred in preds.items():
        rng = np.random.default_rng(RANDOM_STATE)  # same stream for every model
        codes = np.ravel_multi_index((y, preds[reference], pred), shape)
        counts = np.bincount(codes, minlength=n_classes**3)
        boot = rng.multinomial(len(y), counts / len(y), size=n_boot).reshape(n_boot, *shape)
        acc, f1 = _metrics_from_counts(boot.sum(axis=2))
        _, ref_f1 = _metrics_from_counts(boot.sum(axis=3))
        diff = f1 - ref_f1
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y, pred),
                "accuracy_lo": np.percentile(acc, 2.5),
                "accuracy_hi": np.percentile(acc, 97.5),
                "macro_f1": f1_score(y, pred, average="macro"),
                "macro_f1_lo": np.percentile(f1, 2.5),
                "macro_f1_hi": np.percentile(f1, 97.5),
                "reference": reference,
                "macro_f1_diff_lo": np.percentile(diff, 2.5),
                "macro_f1_diff_hi": np.percentile(diff, 97.5),
            }
        )
    return pd.DataFrame(rows)


def plot_importance_by_method(df: pd.DataFrame, suffix: str, title: str, out_path, top: int = 12) -> None:
    """One panel per method, so differently defined importances are never mixed."""
    names = [c.removesuffix(suffix) for c in df.columns if c.endswith(suffix)]
    names = [n for n in ASSIGNED if n in names]
    fig, axes = plt.subplots(1, len(names), figsize=(4.4 * len(names), 6), squeeze=False)
    for ax, name in zip(axes[0], names):
        s = df.set_index("feature")[name + suffix].nlargest(top).iloc[::-1]
        colors = ["#d69e2e" if df.set_index("feature").loc[f, "is_engineered"] else "#3182ce" for f in s.index]
        ax.barh(s.index, s.values, color=colors)
        ax.set_title(name, fontweight="bold")
        ax.tick_params(axis="y", labelsize=7.5)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle(f"{title} (blue = original, gold = engineered)", fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_size_curves(df: pd.DataFrame, out_path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, label in zip(axes, ("accuracy", "macro_f1"), ("Accuracy", "Macro-F1")):
        for name, g in df.groupby("model", sort=False):
            ax.plot(g["n_estimators"], g[metric] * 100, marker=".", label=name)
        ax.set_xscale("log")
        ax.set_xlabel("Trees / boosting rounds (log scale)")
        ax.set_ylabel(f"Validation {label} (%)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=9)
    fig.suptitle("Performance vs. ensemble size", fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_cost(results: pd.DataFrame, n_jobs: int, out_path) -> None:
    """Test macro-F1 against training time and test-set prediction time."""
    df = results[~results["model"].str.startswith("Ensemble_")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, col, label in zip(axes, ("fit_seconds", "predict_seconds"), ("Fit time", "Test prediction time")):
        ax.scatter(df[col], df["macro_f1"] * 100, color="#2b6cb0")
        for _, r in df.iterrows():
            ax.annotate(r["model"], (r[col], r["macro_f1"] * 100), fontsize=7.5,
                        textcoords="offset points", xytext=(4, 3))
        ax.set_xscale("log")
        ax.set_xlabel(f"{label} (s, log scale)")
        ax.set_ylabel("Test macro-F1 (%)")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Predictive performance vs. computation ({n_jobs}-thread budget)", fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
