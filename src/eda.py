"""Exploratory Data Analysis (EDA) for UCI Forest Covertype."""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    CLIMATIC_ZONE_NAMES,
    COVER_TYPE_NAMES,
    FIGURES_DIR,
    GEOLOGIC_ZONE_NAMES,
    QUANTITATIVE_COLS,
    REPORTS_DIR,
    SOIL_COLS,
    SOIL_ELU_CODES,
    TARGET_COL,
    WILDERNESS_COLS,
    WILDERNESS_NAMES,
    ensure_output_dirs,
)
from src.data_utils import decode_one_hot_index, load_covertype


def compute_integrity_checks(df: pd.DataFrame) -> dict:
    """Run data quality, integrity, range, and ordering checks."""
    wilderness_sums = df[WILDERNESS_COLS].sum(axis=1)
    soil_sums = df[SOIL_COLS].sum(axis=1)

    first_15120_counts = (
        df.iloc[:15120][TARGET_COL].value_counts().sort_index().to_dict()
    )
    rest_counts = (
        df.iloc[15120:][TARGET_COL].value_counts().sort_index().to_dict()
    )

    checks = {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "missing_values_total": int(df.isna().sum().sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "wilderness_onehot_all_valid": bool((wilderness_sums == 1).all()),
        "soil_onehot_all_valid": bool((soil_sums == 1).all()),
        "aspect_out_of_0_360": int(((df["Aspect"] < 0) | (df["Aspect"] > 360)).sum()),
        "aspect_eq_360_count": int((df["Aspect"] == 360).sum()),
        "aspect_eq_0_count": int((df["Aspect"] == 0).sum()),
        "slope_out_of_0_90": int(((df["Slope"] < 0) | (df["Slope"] > 90)).sum()),
        "neg_horiz_hydrology": int((df["Horizontal_Distance_To_Hydrology"] < 0).sum()),
        "neg_vert_hydrology": int((df["Vertical_Distance_To_Hydrology"] < 0).sum()),
        "hillshade_3pm_zero_count": int((df["Hillshade_3pm"] == 0).sum()),
        "soil_type_min_count": int(df[SOIL_COLS].sum().min()),
        "soil_type_min_col": str(df[SOIL_COLS].sum().idxmin()),
        "first_15120_class_counts": {int(k): int(v) for k, v in first_15120_counts.items()},
        "remaining_class_counts": {int(k): int(v) for k, v in rest_counts.items()},
    }
    return checks


def compute_quantitative_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute distribution, skewness, zero-rate, and IQR outlier statistics."""
    rows = []
    for col in QUANTITATIVE_COLS:
        s = df[col].astype(np.float64)
        q1, med, q3 = np.percentile(s, [25, 50, 75])
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_pct = float(((s < lower) | (s > upper)).mean() * 100.0)
        rows.append(
            {
                "feature": col,
                "mean": float(s.mean()),
                "std": float(s.std()),
                "min": float(s.min()),
                "q25": float(q1),
                "median": float(med),
                "q75": float(q3),
                "max": float(s.max()),
                "skew": float(s.skew()),
                "zero_pct": float((s == 0).mean() * 100.0),
                "iqr_outlier_pct": outlier_pct,
            }
        )
    return pd.DataFrame(rows)


def plot_class_distribution(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    """Plot class counts and percentages."""
    counts = df[TARGET_COL].value_counts().sort_index()
    total = len(df)
    summary = pd.DataFrame(
        {
            "cover_type": counts.index,
            "name": [COVER_TYPE_NAMES[c] for c in counts.index],
            "count": counts.values,
            "pct": counts.values / total * 100.0,
        }
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    palette = sns.color_palette("viridis", len(summary))
    bars = ax.bar(summary["name"], summary["count"], color=palette)
    ax.set_title("UCI Covertype Class Distribution (N = 581,012)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of 30m x 30m Cells")
    ax.set_xlabel("Forest Cover Type")
    plt.xticks(rotation=25, ha="right")
    for bar, (_, row) in zip(bars, summary.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 3500,
            f"{row['count']:,}\n({row['pct']:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_ylim(0, summary["count"].max() * 1.15)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return summary


def plot_quantitative_by_class(df: pd.DataFrame, out_path: Path) -> None:
    """Plot distributions of key quantitative features across forest cover types."""
    selected = [
        "Elevation",
        "Slope",
        "Horizontal_Distance_To_Hydrology",
        "Vertical_Distance_To_Hydrology",
        "Horizontal_Distance_To_Roadways",
        "Horizontal_Distance_To_Fire_Points",
    ]
    sample_df = df.sample(n=min(60000, len(df)), random_state=42).copy()
    sample_df["Cover_Name"] = sample_df[TARGET_COL].map(COVER_TYPE_NAMES)
    order = [COVER_TYPE_NAMES[i] for i in range(1, 8)]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, col in zip(axes.flat, selected):
        sns.boxplot(
            data=sample_df,
            x="Cover_Name",
            y=col,
            order=order,
            ax=ax,
            showfliers=False,
            palette="Set2",
            hue="Cover_Name",
            legend=False,
        )
        ax.set_title(col.replace("_", " "), fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30, labelsize=8.5)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Key Quantitative Features by Cover Type (60k Stratified/Random Sample, No Fliers)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    """Plot Pearson correlation heatmap for quantitative features."""
    corr = df[QUANTITATIVE_COLS].corr()
    short_labels = [c.replace("Horizontal_Distance_To_", "Horiz_Dist_").replace("Vertical_Distance_To_", "Vert_Dist_") for c in QUANTITATIVE_COLS]

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        xticklabels=short_labels,
        yticklabels=short_labels,
        ax=ax,
        annot_kws={"size": 8},
    )
    ax.set_title("Pearson Correlation Matrix of Quantitative Features", fontsize=13, fontweight="bold")
    plt.xticks(rotation=35, ha="right", fontsize=8.5)
    plt.yticks(fontsize=8.5)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return corr


def plot_categorical_associations(df: pd.DataFrame, out_wilderness: Path, out_climatic: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Analyze Wilderness Area and Soil Climatic Zone relationships with Cover Type."""
    wild_idx = decode_one_hot_index(df, WILDERNESS_COLS)
    soil_idx = decode_one_hot_index(df, SOIL_COLS)
    climatic_zone = np.array([int(SOIL_ELU_CODES[s][0]) for s in soil_idx])
    geologic_zone = np.array([int(SOIL_ELU_CODES[s][1]) for s in soil_idx])

    temp = pd.DataFrame(
        {
            "Wilderness": pd.Series(wild_idx).map(WILDERNESS_NAMES),
            "Climatic_Zone": pd.Series(climatic_zone).map(CLIMATIC_ZONE_NAMES),
            "Geologic_Zone": pd.Series(geologic_zone).map(GEOLOGIC_ZONE_NAMES),
            "Cover_Name": df[TARGET_COL].map(COVER_TYPE_NAMES),
        }
    )

    ct_wild = pd.crosstab(temp["Wilderness"], temp["Cover_Name"], normalize="index") * 100.0
    col_order = [COVER_TYPE_NAMES[i] for i in range(1, 8)]
    ct_wild = ct_wild.reindex(columns=col_order, fill_value=0.0)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.heatmap(ct_wild, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax)
    ax.set_title("Cover Type Composition (%) Within Each Wilderness Area", fontsize=12, fontweight="bold")
    ax.set_xlabel("Cover Type")
    ax.set_ylabel("Wilderness Area")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    fig.savefig(out_wilderness, dpi=150)
    plt.close(fig)

    ct_clim = pd.crosstab(temp["Climatic_Zone"], temp["Cover_Name"], normalize="index") * 100.0
    ct_clim = ct_clim.reindex(columns=col_order, fill_value=0.0)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.heatmap(ct_clim, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax)
    ax.set_title("Cover Type Composition (%) by Soil ELU Climatic Zone", fontsize=12, fontweight="bold")
    ax.set_xlabel("Cover Type")
    ax.set_ylabel("Climatic Zone")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    fig.savefig(out_climatic, dpi=150)
    plt.close(fig)

    return ct_wild, ct_clim


def run_eda() -> dict:
    """Execute full EDA pipeline and persist figures + summary reports."""
    ensure_output_dirs()
    df = load_covertype()

    checks = compute_integrity_checks(df)
    quant_stats = compute_quantitative_stats(df)
    class_summary = plot_class_distribution(df, FIGURES_DIR / "eda_class_distribution.png")
    plot_quantitative_by_class(df, FIGURES_DIR / "eda_quantitative_by_class.png")
    corr = plot_correlation_heatmap(df, FIGURES_DIR / "eda_correlation_heatmap.png")
    ct_wild, ct_clim = plot_categorical_associations(
        df,
        FIGURES_DIR / "eda_wilderness_cover_heatmap.png",
        FIGURES_DIR / "eda_soil_climatic_cover.png",
    )

    # Strongest correlations (off-diagonal)
    corr_pairs = []
    cols = corr.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr.iloc[i, j])
            if abs(val) >= 0.30:
                corr_pairs.append({"f1": cols[i], "f2": cols[j], "r": round(val, 4)})
    corr_pairs.sort(key=lambda x: abs(x["r"]), reverse=True)

    summary = {
        "integrity": checks,
        "class_distribution": class_summary.to_dict(orient="records"),
        "quantitative_stats": quant_stats.to_dict(orient="records"),
        "strong_correlations_abs_ge_0_30": corr_pairs,
        "wilderness_cover_pct": ct_wild.round(2).to_dict(orient="index"),
        "climatic_cover_pct": ct_clim.round(2).to_dict(orient="index"),
    }

    with open(REPORTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    quant_stats.to_csv(REPORTS_DIR / "eda_quantitative_stats.csv", index=False)
    class_summary.to_csv(REPORTS_DIR / "eda_class_distribution.csv", index=False)
    print(json.dumps(checks, indent=2))
    print("\nClass distribution:")
    print(class_summary.to_string(index=False))
    print("\nQuantitative stats:")
    print(quant_stats.round(2).to_string(index=False))
    print("\nStrong correlations (|r| >= 0.30):")
    for pair in corr_pairs:
        print(f"  {pair['f1']} <-> {pair['f2']}: r = {pair['r']}")
    return summary


if __name__ == "__main__":
    run_eda()
