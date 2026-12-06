"""Model definitions and the validation-set hyperparameter grids for every method."""

import time

from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import N_JOBS
from src.config import RANDOM_STATE

N_TREES = 150       # bagging, random forest, extra trees
ADA_ROUNDS = 100
EARLY_STOP_ROUNDS = 50


def _tree(**kw):
    return DecisionTreeClassifier(random_state=RANDOM_STATE, **kw)


def _bagging(**tree_kw):
    # Bagging = bootstrap rows, but every split may use every feature.
    return BaggingClassifier(_tree(**tree_kw), n_estimators=N_TREES, n_jobs=N_JOBS, random_state=RANDOM_STATE)


def _forest(cls, **kw):
    return cls(n_estimators=N_TREES, n_jobs=N_JOBS, random_state=RANDOM_STATE, **kw)


def _adaboost(max_depth, learning_rate):
    return AdaBoostClassifier(
        _tree(max_depth=max_depth), n_estimators=ADA_ROUNDS,
        learning_rate=learning_rate, random_state=RANDOM_STATE,
    )


def _lightgbm(learning_rate, num_leaves, n_estimators=3000):
    # min_child_weight and reg_lambda keep leaf values bounded; without them the
    # multiclass loss diverged on the rare classes and early stopping fired too soon.
    return LGBMClassifier(
        objective="multiclass", n_estimators=n_estimators, learning_rate=learning_rate,
        num_leaves=num_leaves, min_child_weight=1.0, reg_lambda=1.0, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8, random_state=RANDOM_STATE, n_jobs=N_JOBS, verbose=-1,
    )


def _xgboost(learning_rate, max_depth, n_estimators=2000):
    return XGBClassifier(
        objective="multi:softprob", eval_metric="mlogloss", tree_method="hist",
        n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
        early_stopping_rounds=EARLY_STOP_ROUNDS, random_state=RANDOM_STATE, n_jobs=N_JOBS,
    )


def _histgb(learning_rate, l2_regularization, max_iter=2000):
    return HistGradientBoostingClassifier(
        max_iter=max_iter, learning_rate=learning_rate, l2_regularization=l2_regularization,
        max_leaf_nodes=127, min_samples_leaf=50, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=EARLY_STOP_ROUNDS, random_state=RANDOM_STATE,
    )


# name -> (builder, candidate settings). Candidates are compared on validation macro-F1.
SEARCH_SPACE = {
    "DecisionTree": (_tree, [
        {"max_depth": 24, "min_samples_leaf": 4},
        {"max_depth": None, "min_samples_leaf": 1},
        {"max_depth": None, "min_samples_leaf": 4},
    ]),
    "Bagging": (_bagging, [{"min_samples_leaf": 1}, {"min_samples_leaf": 4}]),
    "RandomForest": (lambda **kw: _forest(RandomForestClassifier, **kw), [
        {"max_features": "sqrt", "min_samples_leaf": 1},
        {"max_features": "sqrt", "min_samples_leaf": 2},
        {"max_features": 0.3, "min_samples_leaf": 1},
    ]),
    "ExtraTrees": (lambda **kw: _forest(ExtraTreesClassifier, **kw), [
        {"max_features": "sqrt", "min_samples_leaf": 1},
        {"max_features": 0.3, "min_samples_leaf": 1},
    ]),
    "AdaBoost": (_adaboost, [
        {"max_depth": 3, "learning_rate": 0.5},
        {"max_depth": 10, "learning_rate": 0.5},
        {"max_depth": 20, "learning_rate": 0.5},
        {"max_depth": 25, "learning_rate": 0.5},
    ]),
    "LightGBM": (_lightgbm, [
        {"learning_rate": 0.05, "num_leaves": 127},
        {"learning_rate": 0.05, "num_leaves": 255},
    ]),
    "XGBoost": (_xgboost, [
        {"learning_rate": 0.08, "max_depth": 9},
        {"learning_rate": 0.1, "max_depth": 12},
    ]),
    "HistGB": (_histgb, [
        {"learning_rate": 0.05, "l2_regularization": 1.0},
        {"learning_rate": 0.02, "l2_regularization": 1.0},
    ]),
}


def fit_model(name: str, model, X, y):
    """Fit one model and return (model, fit_seconds, boosting_rounds_used or None).

    LightGBM and XGBoost early-stop on an internal 10% slice of the training data
    (HistGB does the same internally), so the validation set stays free for selection.
    """
    start = time.perf_counter()
    rounds = None
    if name.startswith(("LightGBM", "XGBoost")):
        X_fit, X_stop, y_fit, y_stop = train_test_split(
            X, y, test_size=0.10, stratify=y, random_state=RANDOM_STATE
        )
        if name.startswith("LightGBM"):
            model.fit(
                X_fit, y_fit, eval_set=[(X_stop, y_stop)],
                callbacks=[early_stopping(EARLY_STOP_ROUNDS, verbose=False), log_evaluation(0)],
            )
            rounds = model.best_iteration_ or model.n_estimators
        else:
            model.fit(X_fit, y_fit, eval_set=[(X_stop, y_stop)], verbose=False)
            rounds = model.best_iteration + 1
    else:
        model.fit(X, y)
        if name == "HistGB":
            rounds = model.n_iter_
        elif name == "AdaBoost":
            rounds = len(model.estimators_)
    return model, time.perf_counter() - start, rounds
