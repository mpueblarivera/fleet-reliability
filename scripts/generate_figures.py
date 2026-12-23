#!/usr/bin/env python3
"""Reproducible figure generator for FleetReliability-AI.

Generates all 5 publication figures in ``reports/figures/`` directly from
repository data, ``src/`` modules, and the serialized model artifact
(``models/best_model.bin``), without depending on ``notebooks/notebook.ipynb``.

Visual standard: Ingeniería Editorial (professional-brand skill).
- Exact HEX palette: Navy Ink (#1E293B), Chalk White (#F1F5F9),
  Denim Blue (#64748B), Neon Orange (#F97316 / #C45600 AA).
- Typography: Fira Sans (titles), Inter (axes/ticks/legends),
  Fira Code (technical tags, feature names, direct numeric labels).
- Hygiene: no top/right spines, horizontal dashed #E2E8F0 grid, 300 DPI.

Usage:
    uv run python scripts/generate_figures.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.constants import RANDOM_STATE, configure_logging  # noqa: E402
from src.data_loader import load_raw_data  # noqa: E402
from src.features import (  # noqa: E402
    FAILURE_MODES,
    PHYSICAL_FEATURE_COLUMNS,
    RAW_FEATURE_COLUMNS,
    TARGET_COLUMN,
    PhysicalFeatureTransformer,
    normalize_raw_dataframe,
)
from src.montecarlo import (  # noqa: E402
    RISK_AVERSION_LAMBDA,
    compute_bayes_threshold,
    evaluate_policy_cost,
    optimize_dual_thresholds_mc,
)

logger: logging.Logger = configure_logging()

FIGURES_DIR: Path = PROJECT_ROOT / "reports" / "figures"
RAW_DATA_FILE: Path = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
TRAIN_DEV_FILE: Path = PROJECT_ROOT / "data" / "processed" / "train_dev.csv"
MODEL_ARTIFACT_FILE: Path = PROJECT_ROOT / "models" / "best_model.bin"

# ---------------------------------------------------------------------------
# Ingeniería Editorial Design Tokens (professional-brand)
# ---------------------------------------------------------------------------
IE_COLORS: dict[str, str] = {
    "navy": "#1E293B",
    "navy_deep": "#0F172A",
    "slate_dark": "#3B4D6B",
    "denim": "#64748B",
    "slate_light": "#94A3B8",
    "outline": "#CBD5E1",
    "grid": "#E2E8F0",
    "chalk": "#F1F5F9",
    "surface": "#F8FAFC",
    "white": "#FFFFFF",
    "muted_text": "#475569",
    "orange": "#F97316",
    "orange_aa": "#C45600",
    "orange_tint": "#FFEDE6",
    "error": "#BA1A1A",
}

IE_CATEGORICAL: list[str] = ["#1E293B", "#3B4D6B", "#64748B", "#94A3B8"]
IE_CATEGORICAL_EXT: list[str] = [
    "#0F172A",
    "#1E293B",
    "#3B4D6B",
    "#64748B",
    "#94A3B8",
    "#CBD5E1",
]

IE_SEQUENTIAL_CMAP: LinearSegmentedColormap = LinearSegmentedColormap.from_list(
    "ie_sequential",
    ["#F1F5F9", "#CBD5E1", "#94A3B8", "#64748B", "#3B4D6B", "#1E293B"],
)

IE_DIVERGING_CMAP: LinearSegmentedColormap = LinearSegmentedColormap.from_list(
    "ie_diverging",
    ["#1E293B", "#3B4D6B", "#64748B", "#F1F5F9", "#FDBA74", "#F97316", "#C45600"],
)


def apply_ingenieria_editorial_style(surface: str = "#FFFFFF") -> None:
    """Applies Ingeniería Editorial rcParams to Matplotlib / Seaborn."""
    mpl.rcParams.update(
        {
            "figure.facecolor": surface,
            "axes.facecolor": surface,
            "savefig.facecolor": surface,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Fira Sans", "DejaVu Sans"],
            "font.monospace": ["Fira Code", "DejaVu Sans Mono", "monospace"],
            "axes.titlesize": 14,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 16,
            "axes.titlecolor": IE_COLORS["navy"],
            "axes.labelsize": 10,
            "axes.labelcolor": IE_COLORS["muted_text"],
            "axes.labelpad": 8,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.color": IE_COLORS["muted_text"],
            "ytick.color": IE_COLORS["muted_text"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": True,
            "axes.spines.bottom": True,
            "axes.edgecolor": IE_COLORS["outline"],
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "grid.color": IE_COLORS["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "grid.alpha": 1.0,
            "axes.prop_cycle": mpl.cycler(color=IE_CATEGORICAL),
            "lines.linewidth": 1.8,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "legend.labelcolor": IE_COLORS["muted_text"],
        }
    )


def _save_figure(fig: plt.Figure, filename: str) -> Path:
    """Exports a Matplotlib figure at 300 DPI and closes it."""
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor=IE_COLORS["white"])
    plt.close(fig)
    logger.info("Exported %s (%s bytes)", out_path.relative_to(PROJECT_ROOT), f"{out_path.stat().st_size:,}")
    return out_path


def generate_01_target_imbalance(df_eda: pd.DataFrame) -> Path:
    """Figure 01: Target class imbalance and conditional failure rate by variant."""
    target_counts = df_eda[TARGET_COLUMN].value_counts().sort_index()
    n_neg = int(target_counts[0])
    n_pos = int(target_counts[1])
    imbalance_ratio = n_neg / n_pos

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor=IE_COLORS["white"])

    # Panel A: Target class distribution (Semantic Spotlight on Failure class)
    labels = ["Normal Operation (0)", "Machine Failure (1)"]
    counts = [n_neg, n_pos]
    colors = [IE_COLORS["navy"], IE_COLORS["orange"]]
    bars = axes[0].bar(labels, counts, color=colors, width=0.52, edgecolor="none")
    axes[0].set_title(
        "Target Class Distribution (Machine Failure)",
        fontfamily="Fira Sans",
        fontsize=14,
        fontweight="semibold",
        loc="left",
        color=IE_COLORS["navy"],
        pad=16,
    )
    axes[0].set_ylabel("Observation Count", fontfamily="Inter", color=IE_COLORS["muted_text"])
    axes[0].set_ylim(0, n_neg * 1.18)
    for bar, count in zip(bars, counts):
        pct = count / len(df_eda) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 180,
            f"{count:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontfamily="Fira Code",
            fontsize=9.5,
            fontweight="medium",
            color=IE_COLORS["navy"],
        )
    axes[0].text(
        0.97,
        0.92,
        f"Imbalance Ratio: {imbalance_ratio:.1f} : 1",
        transform=axes[0].transAxes,
        ha="right",
        va="top",
        fontfamily="Fira Code",
        fontsize=9,
        color=IE_COLORS["navy"],
        bbox=dict(
            boxstyle="square,pad=0.4",
            facecolor=IE_COLORS["chalk"],
            edgecolor=IE_COLORS["outline"],
            linewidth=0.8,
        ),
    )

    # Panel B: Conditional failure rate by machine_type (Neutral categorical ramp)
    type_order = ["L", "M", "H"]
    type_stats = (
        df_eda.groupby("machine_type")[TARGET_COLUMN]
        .agg(["count", "sum", "mean"])
        .reindex(type_order)
    )
    rates_pct = type_stats["mean"] * 100
    bars_t = axes[1].bar(
        [f"Type {t}" for t in type_order],
        rates_pct,
        color=IE_CATEGORICAL[:3],
        width=0.52,
        edgecolor="none",
    )
    fleet_avg = float(df_eda[TARGET_COLUMN].mean() * 100)
    axes[1].axhline(
        fleet_avg,
        color=IE_COLORS["denim"],
        linestyle="--",
        linewidth=1.1,
        label=f"Fleet Average ({fleet_avg:.2f}%)",
    )
    axes[1].set_title(
        "Conditional Failure Rate by Asset Variant",
        fontfamily="Fira Sans",
        fontsize=14,
        fontweight="semibold",
        loc="left",
        color=IE_COLORS["navy"],
        pad=16,
    )
    axes[1].set_ylabel("Failure Rate (%)", fontfamily="Inter", color=IE_COLORS["muted_text"])
    axes[1].set_ylim(0, rates_pct.max() * 1.32)
    axes[1].legend(loc="upper right", frameon=False)
    for bar, (_, row) in zip(bars_t, type_stats.iterrows()):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.12,
            f"{row['mean'] * 100:.2f}%\n({int(row['sum'])}/{int(row['count'])})",
            ha="center",
            va="bottom",
            fontfamily="Fira Code",
            fontsize=9,
            fontweight="medium",
            color=IE_COLORS["navy"],
        )

    plt.tight_layout(pad=1.8)
    return _save_figure(fig, "01_target_imbalance.png")


def generate_02_correlation_matrix(df_eda: pd.DataFrame) -> Path:
    """Figure 02: Side-by-side Pearson and Spearman correlation heatmaps."""
    numeric_raw = [c for c in RAW_FEATURE_COLUMNS if c != "machine_type"]
    corr_cols = numeric_raw + list(PHYSICAL_FEATURE_COLUMNS) + [TARGET_COLUMN]
    pearson_corr = df_eda[corr_cols].corr(method="pearson")
    spearman_corr = df_eda[corr_cols].corr(method="spearman")

    fig, axes = plt.subplots(1, 2, figsize=(19, 8.2), facecolor=IE_COLORS["white"])
    for ax, matrix, title in [
        (axes[0], pearson_corr, "Pearson Linear Correlation Matrix"),
        (axes[1], spearman_corr, "Spearman Monotonic Correlation Matrix"),
    ]:
        ax.grid(False)
        hm = sns.heatmap(
            matrix,
            annot=True,
            fmt=".2f",
            cmap=IE_DIVERGING_CMAP,
            center=0.0,
            vmin=-1.0,
            vmax=1.0,
            linewidths=1.0,
            linecolor=IE_COLORS["white"],
            square=True,
            cbar_kws={"shrink": 0.78},
            annot_kws={"fontfamily": "Fira Code", "fontsize": 8.5},
            ax=ax,
        )
        for text_obj in ax.texts:
            try:
                val = float(text_obj.get_text())
                text_obj.set_color(
                    IE_COLORS["white"] if (val <= -0.45 or val >= 0.65) else IE_COLORS["navy"]
                )
            except ValueError:
                pass
        ax.set_title(
            title,
            fontfamily="Fira Sans",
            fontsize=14,
            fontweight="semibold",
            loc="left",
            color=IE_COLORS["navy"],
            pad=16,
        )
        ax.tick_params(axis="x", rotation=40, labelsize=8.5, colors=IE_COLORS["muted_text"])
        ax.tick_params(axis="y", rotation=0, labelsize=8.5, colors=IE_COLORS["muted_text"])
        for spine in ["top", "right", "left", "bottom"]:
            ax.spines[spine].set_visible(False)
        cbar = hm.collections[0].colorbar
        cbar.outline.set_visible(False)
        cbar.ax.tick_params(labelsize=8.5, colors=IE_COLORS["muted_text"])

    plt.tight_layout(pad=2.0)
    return _save_figure(fig, "02_correlation_matrix.png")


def generate_03_failure_modes_distribution(df_eda: pd.DataFrame) -> Path:
    """Figure 03: Distribution of specific post-mortem failure modes."""
    mode_counts = df_eda[list(FAILURE_MODES)].sum().sort_values(ascending=False)
    mode_summary = pd.DataFrame(
        {
            "Failure Mode": mode_counts.index,
            "Count": mode_counts.values,
            "% of Dataset": (mode_counts.values / len(df_eda) * 100).round(2),
        }
    )

    fig, ax = plt.subplots(figsize=(10.2, 5.4), facecolor=IE_COLORS["white"])
    bars = ax.bar(
        mode_summary["Failure Mode"],
        mode_summary["Count"],
        color=IE_CATEGORICAL_EXT[: len(mode_summary)],
        width=0.56,
        edgecolor="none",
    )
    ax.set_title(
        f"Distribution of Specific Post-Mortem Failure Modes (N = {len(df_eda):,})",
        fontfamily="Fira Sans",
        fontsize=14,
        fontweight="semibold",
        loc="left",
        color=IE_COLORS["navy"],
        pad=16,
    )
    ax.set_xlabel(
        "Failure Mode Flag (Excluded from X to Prevent Target Leakage)",
        fontfamily="Inter",
        color=IE_COLORS["muted_text"],
    )
    ax.set_ylabel("Event Count", fontfamily="Inter", color=IE_COLORS["muted_text"])
    ax.set_ylim(0, mode_counts.max() * 1.24)

    mode_descriptions = {
        "HDF": "Heat Dissipation",
        "OSF": "Overstrain",
        "PWF": "Power Failure",
        "TWF": "Tool Wear",
        "RNF": "Random Failure",
    }
    ax.set_xticks(range(len(mode_summary)))
    ax.set_xticklabels(
        [f"{m}\n({mode_descriptions[m]})" for m in mode_summary["Failure Mode"]],
        fontfamily="Inter",
        fontsize=9,
    )

    for bar, (_, row) in zip(bars, mode_summary.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2.5,
            f"{int(row['Count'])} ({row['% of Dataset']:.2f}%)",
            ha="center",
            va="bottom",
            fontfamily="Fira Code",
            fontsize=9.5,
            fontweight="medium",
            color=IE_COLORS["navy"],
        )

    plt.tight_layout()
    return _save_figure(fig, "03_failure_modes_distribution.png")


def generate_04_physics_features_separation(df_eda: pd.DataFrame) -> Path:
    """Figure 04: 2x2 validation of derived physical features vs failure modes."""
    pwf_pos = df_eda.loc[df_eda["PWF"] == 1, "mechanical_power_kw"]
    hdf_0 = df_eda[df_eda["HDF"] == 0]
    hdf_1 = df_eda[df_eda["HDF"] == 1]
    osf_0 = df_eda[df_eda["OSF"] == 0]
    osf_1 = df_eda[df_eda["OSF"] == 1]

    fig, axes = plt.subplots(2, 2, figsize=(15, 11), facecolor=IE_COLORS["white"])

    # Panel 1: Mechanical Power (kW) vs PWF
    sns.kdeplot(
        data=df_eda[df_eda["PWF"] == 0],
        x="mechanical_power_kw",
        fill=True,
        alpha=0.25,
        color=IE_COLORS["navy"],
        linewidth=1.6,
        label="PWF = 0 (Normal Power)",
        ax=axes[0, 0],
    )
    sns.kdeplot(
        data=df_eda[df_eda["PWF"] == 1],
        x="mechanical_power_kw",
        fill=True,
        alpha=0.35,
        color=IE_COLORS["orange"],
        linewidth=1.8,
        label=f"PWF = 1 (n={len(pwf_pos)})",
        ax=axes[0, 0],
    )
    axes[0, 0].axvline(3.5, color=IE_COLORS["denim"], linestyle="--", linewidth=1.1, label="Safe Bounds [3.5, 9.0] kW")
    axes[0, 0].axvline(9.0, color=IE_COLORS["denim"], linestyle="--", linewidth=1.1)
    axes[0, 0].axvspan(3.5, 9.0, color=IE_COLORS["chalk"], alpha=0.55, zorder=0)
    axes[0, 0].set_title(
        "1. Mechanical Power (kW) vs. Power Failure (PWF)",
        fontfamily="Fira Sans",
        fontsize=13,
        fontweight="semibold",
        loc="left",
        color=IE_COLORS["navy"],
        pad=14,
    )
    axes[0, 0].set_xlabel("mechanical_power_kw [kW]", fontfamily="Fira Code", fontsize=9, color=IE_COLORS["muted_text"])
    axes[0, 0].legend(loc="upper right", fontsize=8.5, frameon=False)

    # Panel 2: Delta T vs Rotational Speed (HDF Quadrant)
    axes[0, 1].scatter(
        hdf_0["rotational_speed_rpm"],
        hdf_0["temperature_difference_k"],
        s=12,
        alpha=0.22,
        color=IE_COLORS["navy"],
        edgecolor="none",
        label="HDF = 0",
    )
    axes[0, 1].scatter(
        hdf_1["rotational_speed_rpm"],
        hdf_1["temperature_difference_k"],
        s=42,
        alpha=0.95,
        color=IE_COLORS["orange"],
        edgecolor=IE_COLORS["white"],
        linewidth=0.5,
        zorder=5,
        label=f"HDF = 1 (n={len(hdf_1)})",
    )
    axes[0, 1].axvline(1380, color=IE_COLORS["denim"], linestyle="--", linewidth=1.1)
    axes[0, 1].axhline(8.6, color=IE_COLORS["denim"], linestyle="--", linewidth=1.1)
    axes[0, 1].fill_between([1100, 1380], 7.4, 8.6, color=IE_COLORS["orange_tint"], alpha=0.6, zorder=0, label="HDF Failure Quadrant")
    axes[0, 1].set_title(
        "2. Thermal Gradient vs. Rotational Speed (HDF Quadrant)",
        fontfamily="Fira Sans",
        fontsize=13,
        fontweight="semibold",
        loc="left",
        color=IE_COLORS["navy"],
        pad=14,
    )
    axes[0, 1].set_xlabel("rotational_speed_rpm [rpm]", fontfamily="Fira Code", fontsize=9, color=IE_COLORS["muted_text"])
    axes[0, 1].set_ylabel("temperature_difference_k [K]", fontfamily="Fira Code", fontsize=9, color=IE_COLORS["muted_text"])
    axes[0, 1].legend(loc="upper right", fontsize=8.5, frameon=False)

    # Panel 3: Tool Wear vs Torque (OSF Hyperbolic Strain Boundaries)
    axes[1, 0].scatter(
        osf_0["tool_wear_min"],
        osf_0["torque_nm"],
        s=12,
        alpha=0.20,
        color=IE_COLORS["navy"],
        edgecolor="none",
        label="OSF = 0",
    )
    axes[1, 0].scatter(
        osf_1["tool_wear_min"],
        osf_1["torque_nm"],
        s=42,
        alpha=0.95,
        color=IE_COLORS["orange"],
        edgecolor=IE_COLORS["white"],
        linewidth=0.5,
        zorder=5,
        label=f"OSF = 1 (n={len(osf_1)})",
    )
    wear_grid = np.linspace(120, 260, 200)
    for limit, lstyle, lcolor, cname in [
        (11_000, "--", IE_COLORS["navy"], "L limit (11,000)"),
        (12_000, "-.", IE_COLORS["slate_dark"], "M limit (12,000)"),
        (13_000, ":", IE_COLORS["denim"], "H limit (13,000)"),
    ]:
        axes[1, 0].plot(wear_grid, limit / wear_grid, linestyle=lstyle, color=lcolor, linewidth=1.3, label=cname)
    axes[1, 0].set_ylim(0, 82)
    axes[1, 0].set_title(
        "3. Tool Wear vs. Torque & Strain Index Thresholds (OSF)",
        fontfamily="Fira Sans",
        fontsize=13,
        fontweight="semibold",
        loc="left",
        color=IE_COLORS["navy"],
        pad=14,
    )
    axes[1, 0].set_xlabel("tool_wear_min [min]", fontfamily="Fira Code", fontsize=9, color=IE_COLORS["muted_text"])
    axes[1, 0].set_ylabel("torque_nm [Nm]", fontfamily="Fira Code", fontsize=9, color=IE_COLORS["muted_text"])
    axes[1, 0].legend(loc="lower left", fontsize=8, ncol=2, frameon=False)

    # Panel 4: Heat Stress Ratio Separation (Boxplots — Spotlight on Failure=1)
    bp = axes[1, 1].boxplot(
        [
            df_eda.loc[df_eda[TARGET_COLUMN] == 0, "heat_stress_ratio"].to_numpy(),
            df_eda.loc[df_eda[TARGET_COLUMN] == 1, "heat_stress_ratio"].to_numpy(),
        ],
        widths=0.5,
        patch_artist=True,
        flierprops=dict(marker="o", markersize=3.5, markerfacecolor=IE_COLORS["denim"], markeredgecolor="none", alpha=0.55),
        capprops=dict(linewidth=1.0),
    )
    bp["boxes"][0].set(facecolor=IE_COLORS["chalk"], edgecolor=IE_COLORS["navy"], linewidth=1.1)
    bp["medians"][0].set(color=IE_COLORS["navy"], linewidth=1.8)
    for w in bp["whiskers"][:2]:
        w.set(color=IE_COLORS["navy"], linewidth=1.0)
    for c in bp["caps"][:2]:
        c.set(color=IE_COLORS["navy"], linewidth=1.0)
    bp["boxes"][1].set(facecolor=IE_COLORS["orange_tint"], edgecolor=IE_COLORS["orange_aa"], linewidth=1.1)
    bp["medians"][1].set(color=IE_COLORS["orange_aa"], linewidth=1.8)
    for w in bp["whiskers"][2:]:
        w.set(color=IE_COLORS["orange_aa"], linewidth=1.0)
    for c in bp["caps"][2:]:
        c.set(color=IE_COLORS["orange_aa"], linewidth=1.0)

    axes[1, 1].set_xticks([1, 2])
    axes[1, 1].set_xticklabels(["Normal (0)", "Machine Failure (1)"], fontfamily="Inter")
    axes[1, 1].set_title(
        "4. Heat Stress Ratio Separation by Machine Failure",
        fontfamily="Fira Sans",
        fontsize=13,
        fontweight="semibold",
        loc="left",
        color=IE_COLORS["navy"],
        pad=14,
    )
    axes[1, 1].set_xlabel("")
    axes[1, 1].set_ylabel("heat_stress_ratio [(K/rpm)*1000]", fontfamily="Fira Code", fontsize=9, color=IE_COLORS["muted_text"])

    med_0 = float(df_eda.loc[df_eda[TARGET_COLUMN] == 0, "heat_stress_ratio"].median())
    med_1 = float(df_eda.loc[df_eda[TARGET_COLUMN] == 1, "heat_stress_ratio"].median())
    med_hdf = float(df_eda.loc[df_eda["HDF"] == 1, "heat_stress_ratio"].median())
    axes[1, 1].text(
        0.97,
        0.95,
        f"Median Normal : {med_0:.2f}\nMedian Failure: {med_1:.2f}\nMedian HDF=1  : {med_hdf:.2f}",
        transform=axes[1, 1].transAxes,
        ha="right",
        va="top",
        fontfamily="Fira Code",
        fontsize=8.5,
        color=IE_COLORS["navy"],
        bbox=dict(
            boxstyle="square,pad=0.4",
            facecolor=IE_COLORS["chalk"],
            edgecolor=IE_COLORS["outline"],
            linewidth=0.8,
        ),
    )

    fig.suptitle(
        "Experimental Validation of Derived Physical Features Against Root-Cause Failure Modes",
        fontfamily="Fira Sans",
        fontsize=15,
        fontweight="semibold",
        color=IE_COLORS["navy"],
        x=0.04,
        ha="left",
        y=1.01,
    )
    plt.tight_layout(pad=1.8)
    return _save_figure(fig, "04_physics_features_separation.png")


def generate_monte_carlo_cost_curve() -> Path:
    """Figure 05: 2D Monte Carlo objective surface and operational policy comparison."""
    df_dev = pd.read_csv(TRAIN_DEV_FILE)
    artifact: dict[str, Any] = joblib.load(MODEL_ARTIFACT_FILE)
    pipeline = artifact["pipeline"]
    metadata: dict[str, Any] = artifact.get("metadata", {})
    model_label: str = metadata.get("model_name", artifact.get("model_version", "Calibrated Model"))

    y_dev = df_dev[TARGET_COLUMN].to_numpy()
    eq_type = df_dev["machine_type"].to_numpy()
    df_dev_feat = PhysicalFeatureTransformer().fit_transform(df_dev[list(RAW_FEATURE_COLUMNS)])
    y_prob = pipeline.predict_proba(df_dev_feat)[:, 1]

    theta_bayes = compute_bayes_threshold()
    mc_2d_results = optimize_dual_thresholds_mc(
        y_true=y_dev,
        y_prob_calibrated=y_prob,
        equipment_type=eq_type,
        risk_lambda=RISK_AVERSION_LAMBDA,
        n_iterations=1000,
        random_seed=RANDOM_STATE,
    )
    theta_1_opt = float(mc_2d_results["theta_1_opt"])
    theta_2_opt = float(mc_2d_results["theta_2_opt"])

    policy_calibrated = evaluate_policy_cost(
        y_true=y_dev,
        y_prob_calibrated=y_prob,
        equipment_type=eq_type,
        theta_1=theta_1_opt,
        theta_2=theta_2_opt,
        risk_lambda=RISK_AVERSION_LAMBDA,
        n_iterations=1000,
        random_seed=RANDOM_STATE,
    )
    policy_static = evaluate_policy_cost(
        y_true=y_dev,
        y_prob_calibrated=y_prob,
        equipment_type=eq_type,
        theta_1=0.50,
        theta_2=0.50,
        risk_lambda=RISK_AVERSION_LAMBDA,
        n_iterations=1000,
        random_seed=RANDOM_STATE,
    )
    policy_reactive = evaluate_policy_cost(
        y_true=y_dev,
        y_prob_calibrated=y_prob,
        equipment_type=eq_type,
        theta_1=1.01,
        theta_2=1.02,
        risk_lambda=RISK_AVERSION_LAMBDA,
        n_iterations=1000,
        random_seed=RANDOM_STATE,
    )

    policy_table = pd.DataFrame(
        [
            {"Policy": "Calibrated 2-Threshold", **policy_calibrated},
            {"Policy": "Static Binary (0.50)", **policy_static},
            {"Policy": "Reactive (Run-to-Failure)", **policy_reactive},
        ]
    )
    policy_table["Savings vs Static (%)"] = (
        (policy_static["expected_cost"] - policy_table["expected_cost"])
        / policy_static["expected_cost"]
        * 100.0
    )

    t1_grid = mc_2d_results["theta_1_grid"]
    t2_grid = mc_2d_results["theta_2_grid"]
    obj_surface_m = mc_2d_results["objective_surface"].T / 1e6
    p90_surface_m = mc_2d_results["p90_surface"].T / 1e6

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15.0, 6.2),
        gridspec_kw={"width_ratios": [1.35, 1.0]},
        facecolor=IE_COLORS["white"],
    )

    # Panel A: 2D Contour / Heatmap
    ax_2d = axes[0]
    ax_2d.set_facecolor(IE_COLORS["chalk"])
    ax_2d.grid(False)
    cmap_obj = IE_SEQUENTIAL_CMAP.copy()
    cmap_obj.set_bad(color=IE_COLORS["chalk"])

    mesh_t1, mesh_t2 = np.meshgrid(t1_grid, t2_grid)
    cf = ax_2d.contourf(mesh_t1, mesh_t2, np.ma.masked_invalid(obj_surface_m), levels=28, cmap=cmap_obj)
    cbar = fig.colorbar(cf, ax=ax_2d, pad=0.02)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=8.5, colors=IE_COLORS["muted_text"])
    cbar.set_label(
        r"Combined Objective $J = \mathbb{E}[\mathrm{Cost}] + 0.15 \cdot P_{90}$ (USD Millions)",
        fontsize=9.5,
        color=IE_COLORS["muted_text"],
    )

    cs_p90 = ax_2d.contour(
        mesh_t1,
        mesh_t2,
        np.ma.masked_invalid(p90_surface_m),
        levels=8,
        colors=IE_COLORS["denim"],
        linewidths=0.85,
        linestyles="--",
        alpha=0.85,
    )
    ax_2d.clabel(cs_p90, inline=True, fontsize=7.5, fmt="P90=%.2fM")

    ax_2d.plot([0.01, 0.99], [0.01, 0.99], color=IE_COLORS["navy"], linestyle="-", linewidth=1.2, label=r"Boundary $\theta_2 = \theta_1$")
    ax_2d.axvline(theta_bayes, color=IE_COLORS["denim"], linestyle=":", linewidth=1.5, label=rf"$\theta_{{\mathrm{{Bayes}}}} = {theta_bayes:.4f}$")
    ax_2d.text(
        0.56,
        0.25,
        "Infeasible Region\n" + r"($\theta_1 \geq \theta_2$)",
        color=IE_COLORS["muted_text"],
        fontfamily="Inter",
        fontsize=10,
        ha="center",
        fontweight="medium",
    )

    ax_2d.axvline(theta_1_opt, color=IE_COLORS["orange_aa"], linestyle="--", linewidth=1.0, alpha=0.8)
    ax_2d.axhline(theta_2_opt, color=IE_COLORS["orange_aa"], linestyle="--", linewidth=1.0, alpha=0.8)
    ax_2d.scatter(
        [theta_1_opt],
        [theta_2_opt],
        s=230,
        marker="*",
        color=IE_COLORS["orange"],
        edgecolor=IE_COLORS["white"],
        linewidth=1.0,
        zorder=10,
        label=rf"Joint Optimum ($\theta_1^*={theta_1_opt:.2f}, \theta_2^*={theta_2_opt:.2f}$)",
    )
    ax_2d.annotate(
        (
            "Optimal Policy\n"
            + f"theta_1* = {theta_1_opt:.2f}, theta_2* = {theta_2_opt:.2f}\n"
            + f"E[Cost]  = ${mc_2d_results['expected_cost_opt']/1e6:.3f}M\n"
            + f"VaR P90  = ${mc_2d_results['p90_cost_opt']/1e6:.3f}M\n"
            + f"J_min    = ${mc_2d_results['objective_min']/1e6:.3f}M"
        ),
        xy=(theta_1_opt, theta_2_opt),
        xytext=(0.18, 0.74),
        ha="left",
        va="center",
        fontfamily="Fira Code",
        fontsize=8.2,
        color=IE_COLORS["navy"],
        bbox=dict(boxstyle="square,pad=0.45", facecolor=IE_COLORS["white"], edgecolor=IE_COLORS["orange_aa"], linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color=IE_COLORS["orange_aa"], lw=1.4),
    )
    ax_2d.set_title(
        r"2D Joint Objective Surface $J(\theta_1, \theta_2)$ (M = 1,000 MC Iterations)",
        fontfamily="Fira Sans",
        fontsize=13,
        fontweight="semibold",
        loc="left",
        color=IE_COLORS["navy"],
        pad=16,
    )
    ax_2d.set_xlabel(r"Warning Threshold $\theta_1$ (Normal $\rightarrow$ Inspection)", fontfamily="Inter", color=IE_COLORS["muted_text"])
    ax_2d.set_ylabel(r"Critical Threshold $\theta_2$ (Inspection $\rightarrow$ Critical)", fontfamily="Inter", color=IE_COLORS["muted_text"])
    ax_2d.set_xlim(0.0, 1.0)
    ax_2d.set_ylim(0.0, 1.0)
    ax_2d.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor=IE_COLORS["white"], edgecolor=IE_COLORS["outline"])

    # Panel B: Policy Expected Cost & P10-P90 Interval Comparison
    ax_bar = axes[1]
    policy_labels = [
        "Calibrated 2-Threshold\n" + rf"($\theta_1^*={theta_1_opt:.2f}, \theta_2^*={theta_2_opt:.2f}$)",
        "Static Binary\n" + r"($\theta=0.50$)",
        "Reactive\n(Run-to-Failure)",
    ]
    exp_costs_m = policy_table["expected_cost"].to_numpy() / 1e6
    p10_err_m = (policy_table["expected_cost"] - policy_table["p10_cost"]).to_numpy() / 1e6
    p90_err_m = (policy_table["p90_cost"] - policy_table["expected_cost"]).to_numpy() / 1e6

    x_pos = np.arange(len(policy_labels))
    bars = ax_bar.bar(
        x_pos,
        exp_costs_m,
        color=[IE_COLORS["orange"], IE_COLORS["denim"], IE_COLORS["navy"]],
        width=0.52,
        edgecolor="none",
    )
    ax_bar.errorbar(
        x_pos,
        exp_costs_m,
        yerr=[p10_err_m, p90_err_m],
        fmt="none",
        ecolor=IE_COLORS["navy"],
        elinewidth=1.3,
        capsize=5,
        label=r"$P_{10}$–$P_{90}$ Uncertainty Band",
    )
    for idx, (bar, (_, row_val)) in enumerate(zip(bars, policy_table.iterrows())):
        top_y = (row_val["p90_cost"] / 1e6) + 0.14
        extra = f"\n(-{row_val['Savings vs Static (%)']:.1f}% vs 0.50)" if idx == 0 else ""
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            top_y,
            f"${row_val['expected_cost']/1e6:.3f}M\n(P90: ${row_val['p90_cost']/1e6:.2f}M){extra}",
            ha="center",
            va="bottom",
            fontfamily="Fira Code",
            fontsize=8.2,
            fontweight="medium" if idx == 0 else "normal",
            color=IE_COLORS["navy"],
        )

    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(policy_labels, fontfamily="Inter", fontsize=9)
    ax_bar.set_ylabel("Total Fleet Cost on train_dev (USD Millions)", fontfamily="Inter", color=IE_COLORS["muted_text"])
    ax_bar.set_ylim(0, max(policy_table["p90_cost"]) / 1e6 * 1.26)
    ax_bar.set_title(
        "Operational Policy Cost & Tail Risk ($P_{10}$–$P_{90}$)",
        fontfamily="Fira Sans",
        fontsize=13,
        fontweight="semibold",
        loc="left",
        color=IE_COLORS["navy"],
        pad=16,
    )
    ax_bar.legend(loc="upper left", fontsize=8.5, frameon=False)

    fig.suptitle(
        f"FleetReliability-AI — 2D Monte Carlo Cost Optimization ({model_label})",
        fontfamily="Fira Sans",
        fontsize=15,
        fontweight="semibold",
        color=IE_COLORS["navy"],
        x=0.04,
        ha="left",
        y=1.01,
    )
    plt.tight_layout(pad=1.8)
    return _save_figure(fig, "monte_carlo_cost_curve.png")


def main() -> None:
    """Entrypoint: apply Ingeniería Editorial theme and export all 5 figures."""
    apply_ingenieria_editorial_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = load_raw_data(RAW_DATA_FILE)
    df_eda = PhysicalFeatureTransformer().fit_transform(normalize_raw_dataframe(df_raw))

    generate_01_target_imbalance(df_eda)
    generate_02_correlation_matrix(df_eda)
    generate_03_failure_modes_distribution(df_eda)
    generate_04_physics_features_separation(df_eda)
    generate_monte_carlo_cost_curve()


if __name__ == "__main__":
    main()
