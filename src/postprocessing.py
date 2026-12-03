"""Post-processing, calibration, threshold tuning, selective prediction, and error analysis."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)

from src.config import COVER_TYPE_NAMES


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) on top-1 predicted probabilities."""
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accuracies = (preds == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if mask.any():
            bin_acc = accuracies[mask].mean()
            bin_conf = confidences[mask].mean()
            ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def reliability_curve_data(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> pd.DataFrame:
    """Compute bin-wise confidence vs accuracy for reliability diagrams."""
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accuracies = (preds == y_true).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)

    rows = []
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        mask = (confidences >= lo) & (confidences <= hi) if b == 0 else (confidences > lo) & (confidences <= hi)
        if mask.any():
            rows.append(
                {
                    "bin_center": 0.5 * (lo + hi),
                    "mean_confidence": float(confidences[mask].mean()),
                    "empirical_accuracy": float(accuracies[mask].mean()),
                    "count": int(mask.sum()),
                }
            )
    return pd.DataFrame(rows)


def evaluate_probs(probs: np.ndarray, y_true: np.ndarray, preds: np.ndarray | None = None) -> dict:
    """Compute comprehensive multi-class evaluation metrics from predicted probabilities."""
    probs_clipped = np.clip(probs, 1e-12, 1.0)
    probs_clipped = probs_clipped / probs_clipped.sum(axis=1, keepdims=True)
    if preds is None:
        preds = probs_clipped.argmax(axis=1)

    metrics = {
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro")),
        "weighted_f1": float(f1_score(y_true, preds, average="weighted")),
        "log_loss": float(log_loss(y_true, probs_clipped, labels=list(range(probs.shape[1])))),
        "ece": compute_ece(probs_clipped, y_true, n_bins=15),
    }
    return metrics


def per_class_report_df(y_true: np.ndarray, preds: np.ndarray) -> pd.DataFrame:
    """Return per-class precision, recall, F1, and support as a clean DataFrame."""
    labels = list(range(7))
    target_names = [COVER_TYPE_NAMES[i + 1] for i in labels]
    rep = classification_report(
        y_true, preds, labels=labels, target_names=target_names, output_dict=True, zero_division=0
    )
    rows = []
    for name in target_names:
        d = rep[name]
        rows.append(
            {
                "cover_type": name,
                "precision": float(d["precision"]),
                "recall": float(d["recall"]),
                "f1": float(d["f1-score"]),
                "support": int(d["support"]),
            }
        )
    return pd.DataFrame(rows)


class TemperatureScaler:
    """Post-hoc temperature scaling on log-probabilities to minimize validation NLL."""

    def __init__(self):
        self.temperature_: float = 1.0

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "TemperatureScaler":
        logits = np.log(np.clip(probs, 1e-12, 1.0))

        def nll_loss(log_t: np.ndarray) -> float:
            t = float(np.exp(log_t[0]))
            scaled_probs = softmax(logits / t, axis=1)
            return float(log_loss(y_true, scaled_probs, labels=list(range(probs.shape[1]))))

        res = minimize(nll_loss, x0=np.array([0.0]), method="Nelder-Mead")
        self.temperature_ = float(np.exp(res.x[0]))
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        logits = np.log(np.clip(probs, 1e-12, 1.0))
        return softmax(logits / self.temperature_, axis=1)


class ClassThresholdOptimizer:
    """Post-hoc class-multiplier optimizer for Macro-F1 / Balanced Accuracy under class imbalance.

    Finds positive per-class multipliers w_c such that argmax_c (w_c * p_c) maximizes
    the chosen objective (Macro-F1 by default) via coordinate grid search on validation data.
    """

    def __init__(self, n_classes: int = 7, n_iters: int = 3):
        self.n_classes = n_classes
        self.n_iters = n_iters
        self.weights_: np.ndarray = np.ones(n_classes, dtype=np.float64)

    def fit(self, probs: np.ndarray, y_true: np.ndarray) -> "ClassThresholdOptimizer":
        weights = np.ones(self.n_classes, dtype=np.float64)
        grid = np.geomspace(0.35, 3.0, 29)
        best_score = f1_score(y_true, probs.argmax(axis=1), average="macro")

        for _ in range(self.n_iters):
            improved = False
            for c in range(self.n_classes):
                best_w_c = weights[c]
                scaled = probs * weights[None, :]
                # Base scores without class c changing repeatedly
                for g in grid:
                    trial = weights.copy()
                    trial[c] = g
                    preds = (probs * trial[None, :]).argmax(axis=1)
                    score = f1_score(y_true, preds, average="macro")
                    if score > best_score + 1e-6:
                        best_score = score
                        best_w_c = g
                        improved = True
                weights[c] = best_w_c
            if not improved:
                break

        # Normalize so geometric mean = 1.0
        weights /= np.exp(np.mean(np.log(weights)))
        self.weights_ = weights
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        return (probs * self.weights_[None, :]).argmax(axis=1)


def selective_prediction_curve(probs: np.ndarray, y_true: np.ndarray, thresholds=None) -> pd.DataFrame:
    """Evaluate accuracy, macro-F1, and coverage as a function of confidence abstention threshold."""
    if thresholds is None:
        thresholds = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]

    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    rows = []
    for thr in thresholds:
        mask = conf >= thr
        cov = float(mask.mean())
        if mask.sum() == 0:
            continue
        rows.append(
            {
                "confidence_threshold": float(thr),
                "coverage_pct": cov * 100.0,
                "rejected_pct": (1.0 - cov) * 100.0,
                "n_accepted": int(mask.sum()),
                "accuracy": float(accuracy_score(y_true[mask], preds[mask])),
                "macro_f1": float(f1_score(y_true[mask], preds[mask], average="macro", zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def top_confusion_pairs(y_true: np.ndarray, preds: np.ndarray, top_k: int = 10) -> pd.DataFrame:
    """Extract the most frequent off-diagonal misclassification pairs."""
    cm = confusion_matrix(y_true, preds, labels=list(range(7)))
    rows = []
    for i in range(7):
        row_total = cm[i].sum()
        for j in range(7):
            if i == j or cm[i, j] == 0:
                continue
            rows.append(
                {
                    "true_class": COVER_TYPE_NAMES[i + 1],
                    "pred_class": COVER_TYPE_NAMES[j + 1],
                    "count": int(cm[i, j]),
                    "pct_of_true_class": float(cm[i, j] / row_total * 100.0),
                }
            )
    df_pairs = pd.DataFrame(rows).sort_values("count", ascending=False).head(top_k).reset_index(drop=True)
    return df_pairs
