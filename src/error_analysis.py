"""Per-class error analysis for every model, on the same test set as the main experiment.

Reads the saved test probabilities from outputs/models/*.joblib (written by
src.train_and_evaluate), refits only logistic regression (it is not cached), and writes:

  outputs/reports/per_class_all_models.csv      precision, recall, F1, support, F1 95% interval
  outputs/reports/top_confusions_all_models.csv top off-diagonal confusions per model
  outputs/reports/confusion_matrix_all_models.csv full 7x7 counts per model (long format)
The figures built from these files come from src.report_figures.

Before writing anything it checks that each model's macro-F1 matches model_comparison.csv,
so a changed split or stale checkpoint stops the run instead of producing wrong tables.

Run after src.train_and_evaluate:  uv run python -m src.error_analysis
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from src import N_JOBS  # noqa: F401  (sets thread limits before numpy work starts)
from src.config import (
    COVER_TYPE_NAMES, MODELS_DIR, RANDOM_STATE, REPORTS_DIR, ensure_output_dirs,
)
from src.data_utils import load_covertype
from src.models import SEARCH_SPACE
from src.postprocessing import top_confusion_pairs
from src.preprocessing import build_linear_preprocessor, make_stratified_splits

N_CLASSES = 7
N_BOOT = 1000
CLASS_NAMES = [COVER_TYPE_NAMES[i] for i in range(1, N_CLASSES + 1)]


def logreg_test_preds(X_train, y_train, X_test) -> np.ndarray:
    """Refit the logistic-regression baseline exactly as the main experiment does."""
    prep = build_linear_preprocessor(use_engineered=True)
    model = LogisticRegression(max_iter=1000, C=2.0, solver="lbfgs", random_state=RANDOM_STATE)
    model.fit(prep.fit_transform(X_train), y_train)
    return model.predict_proba(prep.transform(X_test)).argmax(axis=1)


def per_class_f1_from_counts(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    return np.divide(2 * tp, denom, out=np.zeros(N_CLASSES), where=denom > 0)


def bootstrap_class_f1(y_true: np.ndarray, preds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """95% intervals for per-class F1. The same resamples are used for every model."""
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y_true)
    draws = {m: np.empty((N_BOOT, N_CLASSES)) for m in preds}
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        for m, p in preds.items():
            cm = np.bincount(y_true[idx] * N_CLASSES + p[idx], minlength=N_CLASSES**2).reshape(N_CLASSES, N_CLASSES)
            draws[m][b] = per_class_f1_from_counts(cm)
    return {m: np.percentile(d, [2.5, 97.5], axis=0) for m, d in draws.items()}


def main() -> None:
    ensure_output_dirs()
    df = load_covertype()
    X_train, _, X_test, y_train, _, y_test = make_stratified_splits(df, val_size=0.15, test_size=0.15)
    del df

    preds = {}
    for name in SEARCH_SPACE:
        path = MODELS_DIR / f"{name}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; run src.train_and_evaluate first")
        preds[name] = joblib.load(path)["test_p"].argmax(axis=1)
    print("Refitting logistic regression (about 2 minutes)...", flush=True)
    preds["LogReg"] = logreg_test_preds(X_train, y_train, X_test)

    # Guard: the reproduced split must give the same macro-F1 as the main experiment.
    ref = pd.read_csv(REPORTS_DIR / "model_comparison.csv").set_index("model")["macro_f1"]
    for name, p in preds.items():
        got = f1_score(y_test, p, average="macro")
        if abs(got - ref[name]) > 1e-4:
            raise RuntimeError(f"{name}: macro-F1 {got:.5f} differs from model_comparison.csv {ref[name]:.5f}")
    print("Check passed: macro-F1 matches model_comparison.csv for all models.", flush=True)

    cm_rows = []
    for name, p in preds.items():
        cm = confusion_matrix(y_test, p, labels=list(range(N_CLASSES)))
        for i in range(N_CLASSES):
            for j in range(N_CLASSES):
                cm_rows.append({
                    "model": name, "true_class": CLASS_NAMES[i], "pred_class": CLASS_NAMES[j],
                    "count": int(cm[i, j]), "pct_of_true_class": cm[i, j] / cm[i].sum() * 100.0,
                })
    pd.DataFrame(cm_rows).to_csv(REPORTS_DIR / "confusion_matrix_all_models.csv", index=False)

    intervals = bootstrap_class_f1(y_test, preds)
    rows, conf_rows = [], []
    for name, p in preds.items():
        prec, rec, f1, sup = precision_recall_fscore_support(
            y_test, p, labels=list(range(N_CLASSES)), zero_division=0
        )
        for c in range(N_CLASSES):
            rows.append({
                "model": name, "cover_type": CLASS_NAMES[c], "precision": prec[c], "recall": rec[c],
                "f1": f1[c], "f1_lo": intervals[name][0, c], "f1_hi": intervals[name][1, c],
                "support": int(sup[c]),
            })
        errors = int((p != y_test).sum())
        conf = top_confusion_pairs(y_test, p, top_k=5)
        conf.insert(0, "model", name)
        conf["pct_of_all_errors"] = conf["count"] / errors * 100.0
        conf_rows.append(conf)
    long = pd.DataFrame(rows)
    long.to_csv(REPORTS_DIR / "per_class_all_models.csv", index=False)
    pd.concat(conf_rows).to_csv(REPORTS_DIR / "top_confusions_all_models.csv", index=False)

    print("Wrote per_class_all_models.csv, top_confusions_all_models.csv, confusion_matrix_all_models.csv ")


if __name__ == "__main__":
    main()
