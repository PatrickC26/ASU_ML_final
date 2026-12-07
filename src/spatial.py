"""Leave-one-wilderness-area-out evaluation (train on 3 areas, test on the 4th).

Uses the settings selected by `src.train_and_evaluate`; nothing is re-tuned here.
"""

import argparse
import gc
import json

import matplotlib
from joblib import parallel_config
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from src.config import (
    RANDOM_STATE, REPORTS_DIR, TARGET_COL, WILDERNESS_COLS, WILDERNESS_NAMES, run_output_dirs,
)
from src.data_utils import decode_one_hot_index, load_covertype
from src.models import SEARCH_SPACE, fit_model
from src.preprocessing import CovertypeFeatureEngineer, build_linear_preprocessor

MODELS = ["LogReg", "Bagging", "RandomForest", "AdaBoost", "LightGBM", "XGBoost"]


def run_spatial(sample: int | None = None) -> pd.DataFrame:
    figures_dir, reports_dir = run_output_dirs(sample)
    # Settings come from the matching training run: its own folder for a subsample run
    # when it exists, otherwise the full-data run.
    source_dir = reports_dir if (reports_dir / "best_params.json").exists() else REPORTS_DIR
    best_params = json.loads((source_dir / "best_params.json").read_text())
    df = load_covertype()
    if sample:
        df, _ = train_test_split(df, train_size=sample, stratify=df[TARGET_COL], random_state=RANDOM_STATE)
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].to_numpy(dtype=np.int64) - 1
    area = decode_one_hot_index(X, WILDERNESS_COLS)
    X_eng = CovertypeFeatureEngineer().fit_transform(X)

    rows = []
    for held_out, area_name in WILDERNESS_NAMES.items():
        train, test = area != held_out, area == held_out
        # A class absent from the training areas cannot be learned; encode labels densely.
        classes, y_train = np.unique(y[train], return_inverse=True)
        majority = np.bincount(y[train]).argmax()
        for name in MODELS:
            if name == "LogReg":
                prep = build_linear_preprocessor()
                model = LogisticRegression(max_iter=1000, C=2.0)
                model.fit(prep.fit_transform(X[train]), y_train)
                pred = classes[model.predict(prep.transform(X[test]))]
            else:
                model = SEARCH_SPACE[name][0](**best_params[name])
                model, _, _ = fit_model(name, model, X_eng[train], y_train)
                pred = classes[np.asarray(model.predict(X_eng[test])).astype(int).ravel()]
            present = np.unique(y[test])
            rows.append(
                {
                    "held_out_area": area_name,
                    "model": name,
                    "n_train": int(train.sum()),
                    "n_test": int(test.sum()),
                    "n_classes_in_test": len(present),
                    "accuracy": accuracy_score(y[test], pred),
                    "macro_f1_present_classes": f1_score(
                        y[test], pred, labels=present, average="macro", zero_division=0
                    ),
                    "majority_class_accuracy": float(np.mean(y[test] == majority)),
                }
            )
            print(f"   hold out {area_name:<16} {name:<13} acc={rows[-1]['accuracy']:.4f}", flush=True)
            del model
            gc.collect()

    out = pd.DataFrame(rows)
    out.to_csv(reports_dir / "spatial_holdout.csv", index=False)

    random_split = pd.read_csv(source_dir / "model_comparison.csv").set_index("model")["accuracy"]
    pivot = out.pivot(index="model", columns="held_out_area", values="accuracy").loc[MODELS]
    pivot.insert(0, "Random split", [random_split[m] for m in MODELS])
    ax = (pivot * 100).plot.bar(figsize=(12, 5), width=0.82, rot=0)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("")
    ax.set_title("Random split vs. leave-one-wilderness-area-out", fontweight="bold")
    ax.legend(title="Test set", fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    ax.figure.savefig(figures_dir / "spatial_holdout.png", dpi=150)
    plt.close(ax.figure)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, help="quick run on a stratified subsample")
    sample = parser.parse_args().sample
    with parallel_config(backend="threading"):
        run_spatial(sample)
