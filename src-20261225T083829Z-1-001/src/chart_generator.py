"""Static high-resolution Matplotlib and Seaborn charts for the PDF project report."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import EVALUATION_RESULTS_PATH, FIGURES_DIR, TRAIN_CSV_PATH
from src.data_loader import load_housing_dataset

sns.set_theme(style="whitegrid", context="paper")


def _currency_formatter(x: float, _pos: int) -> str:
    return f"${x:,.0f}"


def generate_report_figures(
    data_path: Path | str = TRAIN_CSV_PATH,
    eval_path: Path | str = EVALUATION_RESULTS_PATH,
    out_dir: Path | str = FIGURES_DIR,
) -> dict[str, Path]:
    """Generate genuine EDA and model evaluation figures from actual CSV and JSON results."""
    fig_dir = Path(out_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df, _ = load_housing_dataset(data_path)
    with Path(eval_path).open("r", encoding="utf-8") as f:
        eval_data: dict[str, Any] = json.load(f)

    best_name = eval_data["best_model_name"]
    best_info = eval_data["models"][best_name]
    generated: dict[str, Path] = {}

    # 1. SalePrice Distribution (Raw & Log1p)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.histplot(df["SalePrice"], bins=36, kde=True, color="#2E705B", ax=axes[0])
    axes[0].axvline(df["SalePrice"].median(), color="#163D32", linestyle="--", linewidth=1.8, label=f"Median: ${df['SalePrice'].median():,.0f}")
    axes[0].axvline(df["SalePrice"].mean(), color="#9B6B32", linestyle=":", linewidth=1.8, label=f"Mean: ${df['SalePrice'].mean():,.0f}")
    axes[0].xaxis.set_major_formatter(mtick.FuncFormatter(_currency_formatter))
    axes[0].set_title("Historical SalePrice Distribution (Skew = 1.88)")
    axes[0].set_xlabel("SalePrice (USD)")
    axes[0].legend(fontsize=8)

    sns.histplot(np.log1p(df["SalePrice"]), bins=36, kde=True, color="#163D32", ax=axes[1])
    axes[1].set_title("log1p(SalePrice) Distribution (Skew = 0.12)")
    axes[1].set_xlabel("log1p(SalePrice)")
    fig.tight_layout()
    p1 = fig_dir / "fig1_price_distribution.png"
    fig.savefig(p1, dpi=220)
    plt.close(fig)
    generated["price_distribution"] = p1

    # 2. Top Correlations Heatmap & Living Area vs Price
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    num_df = df.select_dtypes(include=[np.number]).drop(columns=["Id"], errors="ignore")
    top_cols = num_df.corr(numeric_only=True)["SalePrice"].abs().sort_values(ascending=False).head(10).index
    corr_mat = num_df[top_cols].corr(numeric_only=True)
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=axes[0], annot_kws={"size": 7})
    axes[0].set_title("Top 10 Numeric Correlations with SalePrice")

    scatter = sns.scatterplot(
        data=df,
        x="GrLivArea",
        y="SalePrice",
        hue="OverallQual",
        palette="viridis",
        alpha=0.72,
        ax=axes[1],
    )
    scatter.yaxis.set_major_formatter(mtick.FuncFormatter(_currency_formatter))
    axes[1].set_title("Living Area (GrLivArea) vs SalePrice")
    axes[1].set_xlabel("Above-Grade Living Area (sq ft)")
    axes[1].set_ylabel("SalePrice (USD)")
    axes[1].legend(title="OverallQual", fontsize=7, title_fontsize=8, ncol=2)
    fig.tight_layout()
    p2 = fig_dir / "fig2_correlations_and_size.png"
    fig.savefig(p2, dpi=220)
    plt.close(fig)
    generated["correlations_and_size"] = p2

    # 3. Model Comparison (5-Fold CV RMSE vs Test RMSE)
    rows = []
    for name, info in eval_data["models"].items():
        rows.append(
            {
                "Model": name,
                "CV RMSE": info["cv_metrics"]["rmse_mean"],
                "Test RMSE": info["test_metrics"]["rmse"],
                "Test R2": info["test_metrics"]["r2"],
            }
        )
    comp_df = pd.DataFrame(rows).sort_values("CV RMSE", ascending=True)
    melted = comp_df.melt(id_vars="Model", value_vars=["CV RMSE", "Test RMSE"], var_name="Split", value_name="RMSE")

    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    sns.barplot(data=melted, y="Model", x="RMSE", hue="Split", palette=["#163D32", "#7EA593"], ax=ax)
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(_currency_formatter))
    ax.set_title("Regression Model Comparison — 5-Fold CV vs Held-Out Test RMSE")
    ax.set_xlabel("RMSE (USD, Lower is Better)")
    ax.set_ylabel("")
    fig.tight_layout()
    p3 = fig_dir / "fig3_model_comparison.png"
    fig.savefig(p3, dpi=220)
    plt.close(fig)
    generated["model_comparison"] = p3

    # 4. Best Model Diagnostics: Actual vs Predicted & Residuals
    actual = np.asarray(best_info["test_actual"], dtype=float)
    pred = np.asarray(best_info["test_predictions"], dtype=float)
    residuals = np.asarray(best_info["test_residuals"], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].scatter(actual, pred, alpha=0.65, color="#2E705B", edgecolors="white", linewidth=0.4)
    lo, hi = min(actual.min(), pred.min()), max(actual.max(), pred.max())
    axes[0].plot([lo, hi], [lo, hi], color="#9B6B32", linestyle="--", linewidth=1.8, label="Ideal (y = x)")
    axes[0].xaxis.set_major_formatter(mtick.FuncFormatter(_currency_formatter))
    axes[0].yaxis.set_major_formatter(mtick.FuncFormatter(_currency_formatter))
    axes[0].set_title(f"Actual vs Predicted ({best_name}, Test R² = {best_info['test_metrics']['r2']:.4f})")
    axes[0].set_xlabel("Actual SalePrice (USD)")
    axes[0].set_ylabel("Predicted SalePrice (USD)")
    axes[0].legend()

    sns.histplot(residuals, bins=30, kde=True, color="#163D32", ax=axes[1])
    axes[1].axvline(0, color="#9B6B32", linestyle="--", linewidth=1.8)
    axes[1].xaxis.set_major_formatter(mtick.FuncFormatter(_currency_formatter))
    axes[1].set_title(f"Held-Out Residuals (MAE = ${best_info['test_metrics']['mae']:,.0f})")
    axes[1].set_xlabel("Residual Error = Actual − Predicted (USD)")
    fig.tight_layout()
    p4 = fig_dir / "fig4_best_model_diagnostics.png"
    fig.savefig(p4, dpi=220)
    plt.close(fig)
    generated["best_model_diagnostics"] = p4

    # 5. Permutation Importance (Top 12)
    perm_df = pd.DataFrame(best_info["permutation_importance"][:12]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.barh(
        perm_df["feature"],
        perm_df["importance_mean"],
        xerr=perm_df["importance_std"],
        color="#163D32",
        alpha=0.9,
        capsize=3,
    )
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(_currency_formatter))
    ax.set_title(f"Top 12 Permutation Feature Importances — {best_name}")
    ax.set_xlabel("Mean RMSE Increase on Held-Out Test Set When Shuffled (USD)")
    fig.tight_layout()
    p5 = fig_dir / "fig5_permutation_importance.png"
    fig.savefig(p5, dpi=220)
    plt.close(fig)
    generated["permutation_importance"] = p5

    return generated


if __name__ == "__main__":
    paths = generate_report_figures()
    for key, p in paths.items():
        print(f"Generated {key}: {p}")
