"""Exploratory data analysis: correlation, encoding, importance, plots."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

# Non-interactive backend for headless / scheduled runs (DataOps)
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import FIGURES_DIR, REPORTS_DIR
from src.data.preprocessing import TARGET_COLUMN, _numeric_columns

logger = logging.getLogger(__name__)
sns.set_theme(style="whitegrid", font_scale=1.05)
PLOT_DPI = 160
TEAL = "#0f766e"
CORAL = "#e11d48"


def _bin_numeric(series: pd.Series, q: int = 5) -> pd.Series:
    return pd.qcut(series, q=q, duplicates="drop")


def run_eda(df: pd.DataFrame) -> dict:
    """Run EDA pipeline and persist artifacts."""
    report: dict = {}
    numeric_cols = _numeric_columns(df)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found")

    y = df[TARGET_COLUMN].astype(int)
    X_num = df[numeric_cols]

    # Correlation matrix (Pearson)
    corr = X_num.corr(method="pearson")
    report["correlation_matrix"] = corr.round(4).to_dict()

    # Top correlations with target
    if numeric_cols:
        target_corr = (
            df[numeric_cols + [TARGET_COLUMN]]
            .corr()[TARGET_COLUMN]
            .drop(TARGET_COLUMN)
            .sort_values(key=abs, ascending=False)
        )
        report["feature_target_correlation"] = {
            k: float(v) for k, v in target_corr.head(15).items()
        }

    # Binning example on PAY_AMT1 (or first numeric)
    bin_col = "PAY_AMT1" if "PAY_AMT1" in df.columns else numeric_cols[0]
    if bin_col in df.columns:
        binned = _bin_numeric(df[bin_col])
        report["binning"] = {
            "column": bin_col,
            "bins": int(binned.nunique()),
            "default_rate_by_bin": (
                df.assign(_bin=binned).groupby("_bin", observed=True)[TARGET_COLUMN].mean().round(4).to_dict()
            ),
        }

    # Encoding: one-hot for low-cardinality PAY_0..PAY_6 if present
    pay_cols = [c for c in df.columns if c.startswith("PAY_") and c != "PAY_AMT1"]
    encode_cols = pay_cols[:3] if pay_cols else []
    report["encoding"] = {"one_hot_columns": encode_cols, "method": "OneHotEncoder"}

    # Feature importance via Random Forest on numeric + encoded pays
    feature_df = X_num.copy()
    if encode_cols:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        encoded = ohe.fit_transform(df[encode_cols].astype(str))
        enc_names = ohe.get_feature_names_out(encode_cols)
        feature_df = pd.concat(
            [feature_df, pd.DataFrame(encoded, columns=enc_names, index=df.index)],
            axis=1,
        )

    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(feature_df, y)
    importances = pd.Series(clf.feature_importances_, index=feature_df.columns)
    report["feature_importance_top15"] = (
        importances.sort_values(ascending=False).head(15).round(4).to_dict()
    )

    report["figures"] = {}

    # Univariate — separate full-width figures (readable in Streamlit)
    counts = y.value_counts().sort_index()
    fig_t, ax_t = plt.subplots(figsize=(8, 4.5))
    counts.plot(
        kind="bar",
        ax=ax_t,
        color=[TEAL, CORAL],
        edgecolor="white",
        width=0.55,
    )
    ax_t.set_title("Target: default vs non-default", fontsize=13, fontweight="600")
    ax_t.set_xlabel("default (0 = no, 1 = yes)")
    ax_t.set_ylabel("Count")
    ax_t.set_xticklabels(["No default", "Default"], rotation=0)
    fig_t.tight_layout()
    target_path = FIGURES_DIR / "target_distribution.png"
    fig_t.savefig(target_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig_t)
    report["figures"]["target"] = str(target_path)

    if numeric_cols:
        sample_col = numeric_cols[0]
        fig_u, ax_u = plt.subplots(figsize=(9, 4.5))
        sns.histplot(df[sample_col], kde=True, ax=ax_u, color=TEAL, bins=40)
        ax_u.set_title(f"Univariate: {sample_col} (normalized)", fontsize=13, fontweight="600")
        ax_u.set_xlabel(sample_col)
        fig_u.tight_layout()
        uni_path = FIGURES_DIR / "univariate_feature.png"
        fig_u.savefig(uni_path, dpi=PLOT_DPI, bbox_inches="tight")
        plt.close(fig_u)
        report["figures"]["univariate"] = str(uni_path)

    # Horizontal bar — correlation & importance (dashboard-friendly)
    if report.get("feature_target_correlation"):
        top_corr = pd.Series(report["feature_target_correlation"]).sort_values(key=abs, ascending=True)
        fig_c, ax_c = plt.subplots(figsize=(9, 5.5))
        colors = [CORAL if v < 0 else TEAL for v in top_corr.values]
        top_corr.plot(kind="barh", ax=ax_c, color=colors)
        ax_c.set_title("Top correlations with default", fontsize=13, fontweight="600")
        ax_c.set_xlabel("Pearson r")
        ax_c.axvline(0, color="#a1a1aa", linewidth=0.8)
        fig_c.tight_layout()
        corr_path = FIGURES_DIR / "correlation_with_target.png"
        fig_c.savefig(corr_path, dpi=PLOT_DPI, bbox_inches="tight")
        plt.close(fig_c)
        report["figures"]["correlation_bars"] = str(corr_path)

    top_imp = importances.sort_values(ascending=True).tail(12)
    fig_i, ax_i = plt.subplots(figsize=(9, 5.5))
    top_imp.plot(kind="barh", ax=ax_i, color=TEAL)
    ax_i.set_title("Feature importance (Random Forest)", fontsize=13, fontweight="600")
    ax_i.set_xlabel("Importance")
    fig_i.tight_layout()
    imp_path = FIGURES_DIR / "feature_importance.png"
    fig_i.savefig(imp_path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig_i)
    report["figures"]["importance_bars"] = str(imp_path)

    # Combined legacy asset for backward compatibility
    if numeric_cols:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        counts.plot(kind="bar", ax=axes[0], color=[TEAL, CORAL])
        axes[0].set_title("Target distribution")
        sns.histplot(df[numeric_cols[0]], kde=True, ax=axes[1], color=TEAL)
        axes[1].set_title(numeric_cols[0])
        fig.tight_layout()
        legacy = FIGURES_DIR / "univariate_eda.png"
        fig.savefig(legacy, dpi=PLOT_DPI, bbox_inches="tight")
        plt.close(fig)

    # Bivariate heatmap — tall figure, rotated labels
    if len(numeric_cols) >= 2:
        subset = numeric_cols[:10]
        fig2, ax2 = plt.subplots(figsize=(11, 9))
        sns.heatmap(
            df[subset].corr(),
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            center=0,
            vmin=-1,
            vmax=1,
            square=True,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8},
            ax=ax2,
        )
        ax2.set_title("Feature correlation matrix", fontsize=13, fontweight="600", pad=12)
        plt.setp(ax2.get_xticklabels(), rotation=45, ha="right", fontsize=9)
        plt.setp(ax2.get_yticklabels(), rotation=0, fontsize=9)
        fig2.tight_layout()
        bi_path = FIGURES_DIR / "bivariate_correlation.png"
        fig2.savefig(bi_path, dpi=PLOT_DPI, bbox_inches="tight")
        plt.close(fig2)
        report["figures"]["bivariate"] = str(bi_path)

    # Categorical vs target: SEX, EDUCATION if present
    for cat in ("SEX", "EDUCATION", "MARRIAGE"):
        if cat in df.columns:
            rate = df.groupby(cat)[TARGET_COLUMN].mean().round(4)
            report[f"default_rate_by_{cat.lower()}"] = {str(k): float(v) for k, v in rate.items()}

    report_path = REPORTS_DIR / "eda_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(report), f, indent=2)
    report["report_path"] = str(report_path)
    logger.info("EDA complete; reports at %s", report_path)
    return report


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj) if not np.isnan(obj) else None
    return obj