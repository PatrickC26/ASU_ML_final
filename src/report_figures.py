"""Report and slide figures, drawn from the saved CSVs in outputs/reports (nothing is retrained).

Run after src.train_and_evaluate, src.spatial and src.error_analysis:
    uv run python -m src.report_figures

Writes to outputs/figures:
  ranked_macro_f1.png          test macro-F1 per model with 95% bootstrap intervals
  cost_vs_f1.png               macro-F1 against fit time (single-thread models outlined)
  ensemble_size_macro_f1.png   validation macro-F1 against trees / rounds
  permutation_heatmap.png      permutation importance, top features x methods
  per_class_f1_heatmap.png     test F1, model x class
  per_class_f1_adaboost.png    AdaBoost test F1 per class, with class sizes
  confusion_matrices_selected.png   recall matrices for four models
  spatial_holdout_summary.png  held-out-area accuracy: ensembles vs logistic regression vs guessing

All text is sized to stay readable when the figure is scaled to a 6.5 inch page width.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import COVER_TYPE_NAMES, FIGURES_DIR, REPORTS_DIR, ensure_output_dirs

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 12.5,
    "xtick.labelsize": 11.5, "ytick.labelsize": 11.5, "legend.fontsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
})

MAROON, GOLD, ORANGE, BLUE, PINK, GRAY = "#8C1D40", "#FFC627", "#F2792E", "#1B9AD6", "#C97B96", "#8A8F94"
DISPLAY = {
    "DecisionTree": "Single tree", "Bagging": "Bagging", "RandomForest": "Random forest",
    "ExtraTrees": "Extra Trees", "AdaBoost": "AdaBoost", "LightGBM": "LightGBM",
    "XGBoost": "XGBoost", "HistGB": "HistGB", "LogReg": "Logistic regression",
}
COLOR = {
    "DecisionTree": GRAY, "Bagging": MAROON, "RandomForest": MAROON, "ExtraTrees": PINK,
    "AdaBoost": ORANGE, "LightGBM": BLUE, "XGBoost": BLUE, "HistGB": BLUE, "LogReg": GRAY,
}
CLASS_NAMES = [COVER_TYPE_NAMES[i] for i in range(1, 8)]
ENSEMBLES = ["Bagging", "RandomForest", "ExtraTrees", "AdaBoost", "LightGBM", "XGBoost", "HistGB"]
SINGLE_THREAD = {"DecisionTree", "AdaBoost"}


def _save(fig, name: str) -> None:
    fig.savefig(FIGURES_DIR / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"   wrote {name}")


def ranked_macro_f1() -> None:
    df = pd.read_csv(REPORTS_DIR / "bootstrap_intervals.csv").set_index("model")
    models = [m for m in ENSEMBLES + ["DecisionTree"]]
    d = df.loc[models].sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(d))
    ax.barh(y, d["macro_f1"] * 100, color=[COLOR[m] for m in d.index], height=0.65)
    ax.errorbar(d["macro_f1"] * 100, y, xerr=[(d["macro_f1"] - d["macro_f1_lo"]) * 100,
                (d["macro_f1_hi"] - d["macro_f1"]) * 100], fmt="none", ecolor="black", capsize=4, lw=1.4)
    for yi, (m, r) in zip(y, d.iterrows()):
        ax.text(r["macro_f1_hi"] * 100 + 0.12, yi, f"{r['macro_f1'] * 100:.1f}", va="center", fontweight="bold")
    ax.set_yticks(y, [DISPLAY[m] for m in d.index])
    ax.set_xlim(88, 97.2)
    ax.set_xlabel("Test macro-F1 (%), with 95% bootstrap interval")
    ax.grid(axis="x", alpha=0.3)
    _save(fig, "ranked_macro_f1.png")


def cost_vs_f1() -> None:
    res = pd.read_csv(REPORTS_DIR / "model_comparison.csv").set_index("model")
    models = ENSEMBLES + ["DecisionTree"]
    # Label offsets in points (dx, dy), chosen so the crowded cluster stays readable.
    offset = {
        "ExtraTrees": (-40, 38), "RandomForest": (-15, -48), "Bagging": (30, -52),
        "LightGBM": (-55, 42), "XGBoost": (55, 40), "HistGB": (-5, 42),
        "AdaBoost": (-5, -45), "DecisionTree": (15, 22),
    }
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    for m in models:
        x, yv = res.loc[m, "fit_seconds"], res.loc[m, "macro_f1"] * 100
        ax.scatter(x, yv, s=190, color=COLOR[m], edgecolor="black" if m in SINGLE_THREAD else "white",
                   linewidth=2.2 if m in SINGLE_THREAD else 1.2, zorder=3)
        ax.annotate(DISPLAY[m], (x, yv), xytext=offset[m], textcoords="offset points", fontsize=12,
                    fontweight="bold", ha="center",
                    arrowprops={"arrowstyle": "-", "color": "0.45", "lw": 1})
    ax.set_xscale("log")
    ax.set_xlim(9, 4000)
    ax.set_ylim(89.5, 97)
    ax.set_xlabel("Fit time (seconds, log scale)")
    ax.set_ylabel("Test macro-F1 (%)")
    ax.grid(alpha=0.3)
    ax.text(0.015, 0.03, "Black outline: single-threaded.  Logistic regression (57.9%) is off the axis.",
            transform=ax.transAxes, fontsize=10.5, color="0.3")
    _save(fig, "cost_vs_f1.png")


def ensemble_size() -> None:
    c = pd.read_csv(REPORTS_DIR / "ensemble_size_curves.csv")
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    style = {  # (colour, linestyle, marker): the three boosting libraries need to stay distinguishable
        "Bagging": (MAROON, "-", "o"), "RandomForest": (MAROON, "--", "s"), "ExtraTrees": (PINK, "-", "o"),
        "AdaBoost": (ORANGE, "-", "o"), "LightGBM": ("#1B9AD6", "-", "o"),
        "XGBoost": ("#0B4F7A", "--", "s"), "HistGB": ("#5AB9E8", "-.", "^"),
    }
    for m in ENSEMBLES:
        s = c[c.model == m].sort_values("n_estimators")
        color, ls, marker = style[m]
        ax.plot(s["n_estimators"], s["macro_f1"] * 100, marker=marker, ms=4.5, lw=2, color=color,
                ls=ls, label=DISPLAY[m])
    ax.set_xscale("log")
    ax.set_ylim(80, 97)
    ax.set_xlabel("Trees or boosting rounds (log scale)")
    ax.set_ylabel("Validation macro-F1 (%)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", ncol=2, frameon=True)
    _save(fig, "ensemble_size_macro_f1.png")


def permutation_heatmap(top: int = 8) -> None:
    f = pd.read_csv(REPORTS_DIR / "feature_importances.csv").set_index("feature")
    models = ["Bagging", "RandomForest", "ExtraTrees", "AdaBoost", "LightGBM", "XGBoost", "HistGB", "DecisionTree"]
    p = f[[f"{m}_permutation" for m in models]] * 100
    p.columns = [DISPLAY[m] for m in models]
    p = p.loc[p.mean(axis=1).sort_values(ascending=False).index[:top]]
    p.index = [i.replace("_", " ") for i in p.index]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    sns.heatmap(p, annot=True, fmt=".0f", cmap="YlOrBr", ax=ax, cbar_kws={"label": "Drop in validation macro-F1 (points)"},
                annot_kws={"fontsize": 12})
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    _save(fig, "permutation_heatmap.png")


def per_class_heatmap() -> None:
    d = pd.read_csv(REPORTS_DIR / "per_class_all_models.csv")
    order = ["DecisionTree", "Bagging", "RandomForest", "ExtraTrees", "AdaBoost", "LightGBM", "XGBoost", "HistGB", "LogReg"]
    wide = d.pivot(index="model", columns="cover_type", values="f1").loc[order, CLASS_NAMES] * 100
    wide.index = [DISPLAY[m] for m in wide.index]
    fig, ax = plt.subplots(figsize=(10.5, 6))
    sns.heatmap(wide, annot=True, fmt=".1f", cmap="YlGnBu", vmin=0, vmax=100, ax=ax,
                cbar_kws={"label": "Test F1 (%)"}, annot_kws={"fontsize": 12})
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    _save(fig, "per_class_f1_heatmap.png")


def per_class_adaboost(model: str = "AdaBoost") -> None:
    d = pd.read_csv(REPORTS_DIR / "per_class_all_models.csv")
    d = d[d.model == model].set_index("cover_type").loc[CLASS_NAMES]
    big = d["support"] >= 5000
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(d))[::-1]
    ax.barh(y, d["f1"] * 100, color=[MAROON if b else GOLD for b in big], height=0.65)
    for yi, (n, r) in zip(y, d.iterrows()):
        ax.text(r["f1"] * 100 + 0.15, yi, f"{r['f1'] * 100:.1f}", va="center", fontweight="bold")
    ax.set_yticks(y, [f"{n}  (n={int(r['support']):,})" for n, r in d.iterrows()])
    ax.set_xlim(85, 100)
    ax.set_xlabel(f"Test F1 (%), {DISPLAY[model]}")
    ax.grid(axis="x", alpha=0.3)
    _save(fig, "per_class_f1_adaboost.png")


def confusion_matrices(models=("AdaBoost", "LightGBM", "RandomForest", "DecisionTree")) -> None:
    c = pd.read_csv(REPORTS_DIR / "confusion_matrix_all_models.csv")
    short = ["Spruce/Fir", "Lodgepole", "Ponderosa", "Cottonwood", "Aspen", "Douglas-fir", "Krummholz"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    for ax, m in zip(axes.ravel(), models):
        q = c[c.model == m].pivot(index="true_class", columns="pred_class", values="pct_of_true_class")
        q = q.loc[CLASS_NAMES, CLASS_NAMES]
        annot = q.map(lambda v: f"{v:.1f}" if v >= 0.5 else "")
        sns.heatmap(q, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=100, cbar=False, ax=ax,
                    xticklabels=short, yticklabels=short, annot_kws={"fontsize": 12}, linewidths=0.4, linecolor="white")
        ax.set_title(f"{DISPLAY[m]} (recall, %)", fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.tick_params(axis="x", rotation=40)
    plt.tight_layout()
    _save(fig, "confusion_matrices_selected.png")


def spatial_summary() -> None:
    s = pd.read_csv(REPORTS_DIR / "spatial_holdout.csv")
    mc = pd.read_csv(REPORTS_DIR / "model_comparison.csv").set_index("model")
    areas = ["Rawah", "Neota", "Comanche Peak", "Cache la Poudre"]
    ens = s[s.model != "LogReg"].groupby("held_out_area").accuracy.mean().loc[areas] * 100
    lr = s[s.model == "LogReg"].set_index("held_out_area").loc[areas, "accuracy"] * 100
    maj = s.groupby("held_out_area").majority_class_accuracy.first().loc[areas] * 100
    random_split = mc.loc[["Bagging", "RandomForest", "AdaBoost", "LightGBM", "XGBoost"], "accuracy"].mean() * 100
    x = np.arange(len(areas))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for off, vals, color, lab in [(-w, ens, MAROON, "Ensembles (mean of 5)"),
                                   (0, lr, GRAY, "Logistic regression"),
                                   (w, maj, GOLD, "Always guess most common training class")]:
        bars = ax.bar(x + off, vals, w, color=color, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}%", ha="center", fontweight="bold", fontsize=11)
    ax.axhline(random_split, color="black", ls="--", lw=1.4)
    ax.text(3.45, random_split + 1.2, f"Random split: {random_split:.0f}%", ha="right", fontweight="bold")
    ax.set_xticks(x, areas)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Accuracy on held-out area (%)")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.72), frameon=True)
    ax.grid(axis="y", alpha=0.3)
    _save(fig, "spatial_holdout_summary.png")


def main() -> None:
    ensure_output_dirs()
    for fn in (ranked_macro_f1, cost_vs_f1, ensemble_size, permutation_heatmap, per_class_heatmap,
               per_class_adaboost, confusion_matrices, spatial_summary):
        fn()


if __name__ == "__main__":
    main()
