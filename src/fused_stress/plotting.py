"""
plotting.py — Publication-grade figure generation for RQ0–RQ4 and per-run summaries.

Key aggregation guarantees:
  1. RQ3 heatmap filters strictly to the paired Suite 101/102 stress matrix
     (``Sparsity_Ratio == 0.1`` and ``Sequential_Length == 1``), preventing Suite
     103 capacity/sequential runs from being averaged into the ``alpha=1.0, P=1.0``
     cell, and orders rows monotonically from ideal to harshest stress.
  2. RQ4 capacity frontier filters consistently to ``Suite_ID == 103`` (all 5
     sparsity ratios 5%–20% trained from the identical base-model trajectory).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as ticker  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from .baseline_bridge import get_project_root  # noqa: E402

STRESS_ORDER_LINE = [
    "α=1.0\nP=1.0",
    "α=0.5\nP=1.0",
    "α=0.5\nP=0.5",
    "α=0.1\nP=1.0",
    "α=0.1\nP=0.5",
]

STRESS_ORDER_HEATMAP = [
    "α=1.0, P=1.0",
    "α=0.5, P=1.0",
    "α=0.5, P=0.5",
    "α=0.1, P=1.0",
    "α=0.1, P=0.5",
]


def _configure_academic_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.4)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "axes.titlesize": 15,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "figure.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, transparent: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    primary = out_dir / f"{stem}.png"
    fig.savefig(primary)
    if transparent:
        fig.savefig(out_dir / f"{stem}_transparent.png", transparent=True)
    plt.close(fig)
    return primary


def plot_baseline_anchor(df: pd.DataFrame, out_dir: Path, transparent: bool = False) -> Path:
    df_base = df[df["Suite_ID"] == 101].copy()
    df_base["Method"] = df_base["Is_Retrain"].map({True: "Retraining", False: "FUSED"})
    df_melt = df_base.melt(
        id_vars=["Forget_Mode", "Method"],
        value_vars=["Final_R_Acc", "Final_F_Acc"],
        var_name="Metric",
        value_name="Accuracy",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), sharey=True)
    fig.subplots_adjust(wspace=0.28)
    for i, metric in enumerate(["Final_R_Acc", "Final_F_Acc"]):
        sub = df_melt[df_melt["Metric"] == metric]
        sns.barplot(
            data=sub,
            x="Forget_Mode",
            y="Accuracy",
            hue="Method",
            hue_order=["FUSED", "Retraining"],
            order=["class", "client"],
            ax=axes[i],
            palette=["#1f77b4", "#ff7f0e"],
        )
        axes[i].set_title(
            "Retained Accuracy (R-Acc ↑)"
            if metric == "Final_R_Acc"
            else "Forgotten Accuracy (F-Acc ↓)"
        )
        axes[i].set_xlabel("Forget Mode")
        axes[i].set_ylabel("Accuracy" if i == 0 else "")
        axes[i].set_ylim(0.0, 0.72)
        for container in axes[i].containers:
            axes[i].bar_label(container, fmt="%.3f", padding=3, fontsize=9)
        if axes[i].get_legend() is not None:
            axes[i].get_legend().remove()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(1.11, 0.5), title="Method")
    fig.suptitle("Baseline Anchor (RQ0): FUSED vs. Exact Retraining (α=1.0, P=1.0)", y=1.03)
    return _save_fig(fig, out_dir, "baseline_anchor", transparent=transparent)


def plot_rq1_stress(df: pd.DataFrame, out_dir: Path, transparent: bool = False) -> Path:
    df_rq1 = df[df["Suite_ID"].isin([101, 102]) & (df["Forget_Mode"] == "class")].copy()
    df_rq1["Method"] = df_rq1["Is_Retrain"].map({True: "Retraining", False: "FUSED"})
    df_rq1["Stress_Condition"] = (
        "α=" + df_rq1["Alpha"].astype(str) + "\nP=" + df_rq1["Participation_Rate"].astype(str)
    )
    df_rq1["Stress_Condition"] = pd.Categorical(
        df_rq1["Stress_Condition"], categories=STRESS_ORDER_LINE, ordered=True
    )
    df_rq1 = df_rq1.sort_values("Stress_Condition")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=False)
    sns.lineplot(
        data=df_rq1,
        x="Stress_Condition",
        y="Final_R_Acc",
        hue="Method",
        hue_order=["FUSED", "Retraining"],
        marker="o",
        linewidth=2.2,
        ax=axes[0],
        palette=["#1f77b4", "#ff7f0e"],
    )
    axes[0].set_title("Retained Accuracy (R-Acc ↑) Under Stress")
    axes[0].set_ylabel("R-Acc")
    axes[0].set_xlabel("Heterogeneity (α) & Participation (P)")

    sns.lineplot(
        data=df_rq1,
        x="Stress_Condition",
        y="Final_F_Acc",
        hue="Method",
        hue_order=["FUSED", "Retraining"],
        marker="s",
        linewidth=2.2,
        ax=axes[1],
        palette=["#1f77b4", "#ff7f0e"],
    )
    axes[1].set_title("Forgotten Accuracy (F-Acc ↓) Under Stress")
    axes[1].set_ylabel("F-Acc")
    axes[1].set_xlabel("Heterogeneity (α) & Participation (P)")

    fig.suptitle("RQ1: Utility Survives Federated Stress Better Than Class Forgetting", y=1.03)
    return _save_fig(fig, out_dir, "rq1_stress", transparent=transparent)


def plot_rq2_sequential(df: pd.DataFrame, out_dir: Path, transparent: bool = False) -> Path:
    df_rq2 = df[
        (df["Suite_ID"] == 103)
        & (df["Is_Retrain"] == False)  # noqa: E712
        & (df["Forget_Mode"] == "class")
        & (df["Node_ID"] == 5)
    ].sort_values("Sequential_Length")

    fig, ax1 = plt.subplots(figsize=(8.2, 4.8))
    color_r = "#1f77b4"
    color_c = "#2ca02c"
    color_f = "#d62728"

    ax1.set_xlabel("Sequential Deletion Step (Class 0 → Class 1 → Class 2)")
    ax1.set_ylabel("Retained / Context Accuracy", color=color_r)
    ax1.set_ylim(0.45, 0.85)
    ax1.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    l1 = ax1.plot(
        df_rq2["Sequential_Length"],
        df_rq2["Final_R_Acc"],
        marker="o",
        color=color_r,
        linewidth=2.2,
        label="R-Acc (Retained ↑)",
    )
    l2 = ax1.plot(
        df_rq2["Sequential_Length"],
        df_rq2["Context_C_Acc"],
        marker="^",
        color=color_c,
        linestyle="-.",
        linewidth=2.0,
        label="C-Acc (Context ↑)",
    )
    ax1.tick_params(axis="y", labelcolor=color_r)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Forgotten Accuracy (F-Acc ↓)", color=color_f)
    ax2.set_ylim(0.00, 0.30)
    l3 = ax2.plot(
        df_rq2["Sequential_Length"],
        df_rq2["Final_F_Acc"],
        marker="s",
        color=color_f,
        linestyle="--",
        linewidth=2.2,
        label="F-Acc (Forgotten ↓)",
    )
    ax2.tick_params(axis="y", labelcolor=color_f)
    ax2.grid(False)

    lines = l1 + l2 + l3
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="upper left", frameon=True)
    ax1.set_title(
        "RQ2: Sequential Unlearning Stability (α=1.0, P=1.0, Sparsity=10%)",
        pad=14,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "rq2_sequential", transparent=transparent)


def plot_rq3_privacy(df: pd.DataFrame, out_dir: Path, transparent: bool = False) -> Path:
    df_stress = df[
        df["Suite_ID"].isin([101, 102])
        & (df["Sequential_Length"] == 1)
        & (df["Sparsity_Ratio"] == 0.1)
    ].copy()

    def _pivot(sub: pd.DataFrame) -> pd.DataFrame:
        sub = sub.copy()
        sub["Condition"] = (
            "α=" + sub["Alpha"].astype(str) + ", P=" + sub["Participation_Rate"].astype(str)
        )
        piv = sub.pivot_table(
            index="Condition", columns="Forget_Mode", values="True_MIA_Privacy_Score"
        )
        ordered = [c for c in STRESS_ORDER_HEATMAP if c in piv.index]
        cols = [c for c in ["class", "client"] if c in piv.columns]
        return piv.reindex(index=ordered, columns=cols)

    hm_fused = _pivot(df_stress[df_stress["Is_Retrain"] == False])  # noqa: E712
    hm_retrain = _pivot(df_stress[df_stress["Is_Retrain"] == True])  # noqa: E712

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), sharey=True)
    fig.subplots_adjust(wspace=0.28)
    sns.heatmap(
        hm_fused,
        annot=True,
        cmap="Reds",
        ax=axes[0],
        vmin=0.45,
        vmax=0.95,
        fmt=".3f",
        cbar_kws={"label": "True MIA Accuracy (0.50 = ideal)"},
    )
    axes[0].set_title("FUSED: True MIA Score")
    axes[0].set_ylabel("Stress Condition (Ideal → Harsh)")
    axes[0].set_xlabel("Forget Mode")

    sns.heatmap(
        hm_retrain,
        annot=True,
        cmap="Reds",
        ax=axes[1],
        vmin=0.45,
        vmax=0.95,
        fmt=".3f",
        cbar=False,
    )
    axes[1].set_title("Exact Retraining: True MIA Baseline")
    axes[1].set_ylabel("")
    axes[1].set_xlabel("Forget Mode")

    fig.suptitle("RQ3: Privacy Vulnerability Across the Stress Matrix (Class vs. Client)", y=1.03)
    return _save_fig(fig, out_dir, "rq3_privacy", transparent=transparent)


def plot_rq4_capacity(df: pd.DataFrame, out_dir: Path, transparent: bool = False) -> Path:
    df_rq4 = (
        df[
            (df["Suite_ID"] == 103)
            & (df["Is_Retrain"] == False)  # noqa: E712
            & (df["Forget_Mode"] == "class")
            & (df["Sequential_Length"] == 1)
        ]
        .drop_duplicates(subset=["Sparsity_Ratio"])
        .sort_values("Sparsity_Ratio")
    )

    fig, ax1 = plt.subplots(figsize=(8.8, 5.0))
    color_r = "#1f77b4"
    color_f = "#d62728"
    color_m = "#9467bd"

    ax1.set_xlabel("Adapter Sparsity Ratio (Active Parameter Fraction)")
    ax1.set_ylabel("Retained Acc / True MIA Score", color=color_r)
    ax1.set_ylim(0.45, 0.78)
    l1 = ax1.plot(
        df_rq4["Sparsity_Ratio"],
        df_rq4["Final_R_Acc"],
        marker="o",
        color=color_r,
        linewidth=2.2,
        label="R-Acc (Retained ↑)",
    )
    l3 = ax1.plot(
        df_rq4["Sparsity_Ratio"],
        df_rq4["True_MIA_Privacy_Score"],
        marker="D",
        color=color_m,
        linestyle=":",
        linewidth=2.0,
        label="True MIA (Privacy ↓)",
    )
    ax1.tick_params(axis="y", labelcolor=color_r)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Forgotten Accuracy (F-Acc ↓)", color=color_f)
    ax2.set_ylim(0.04, 0.25)
    l2 = ax2.plot(
        df_rq4["Sparsity_Ratio"],
        df_rq4["Final_F_Acc"],
        marker="s",
        color=color_f,
        linestyle="--",
        linewidth=2.2,
        label="F-Acc (Forgotten ↓)",
    )
    ax2.tick_params(axis="y", labelcolor=color_f)
    ax2.grid(False)
    ax1.grid(True, linestyle="--", alpha=0.5)

    lines = l1 + l2 + l3
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="upper right", frameon=True)
    ax1.set_title(
        "RQ4: Adapter Capacity Frontier (Same Base Model, α=1.0, P=1.0)",
        pad=14,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "rq4_capacity", transparent=transparent)


def generate_all_figures(
    matrix_csv: str | Path,
    out_dir: str | Path,
    transparent: bool = False,
) -> List[Path]:
    """Generate all five publication figures (RQ0–RQ4) from the research matrix."""
    _configure_academic_style()
    df = pd.read_csv(matrix_csv)
    target_dir = Path(out_dir)
    return [
        plot_baseline_anchor(df, target_dir, transparent=transparent),
        plot_rq1_stress(df, target_dir, transparent=transparent),
        plot_rq2_sequential(df, target_dir, transparent=transparent),
        plot_rq3_privacy(df, target_dir, transparent=transparent),
        plot_rq4_capacity(df, target_dir, transparent=transparent),
    ]


def generate_run_plots(run_dir: str | Path, args: Optional[Any] = None) -> List[Path]:
    """Generate per-run bar & MIA gauge plots from ``<run_dir>/metrics/utility_metrics.json``."""
    base = Path(run_dir)
    metrics_path = base / "metrics" / "utility_metrics.json"
    if not metrics_path.exists():
        return []

    plots_dir = base / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    summary = payload.get("summary_metrics", {})
    r_acc = float(summary.get("R-Acc_Retaining", 0.0))
    f_acc = float(summary.get("F-Acc_Forgetting", 0.0))
    c_acc = float(summary.get("C-Acc_Context", 0.0))
    mia = float(summary.get("MIA_Mean_Privacy", 0.5))
    label_prefix = "Retrain" if payload.get("if_retrain", False) else "FUSED"
    title_suffix = f"{label_prefix} | mode={payload.get('forget_mode', '?')} | α={payload.get('alpha', '?')}"

    saved: List[Path] = []

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        ["R-Acc", "F-Acc", "C-Acc"],
        [r_acc, f_acc, c_acc],
        color=["#2196F3", "#F44336", "#4CAF50"],
        width=0.5,
    )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Accuracy Summary\n{title_suffix}", fontsize=10)
    for bar, val in zip(bars, [r_acc, f_acc, c_acc]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    acc_path = plots_dir / "accuracy_bars.png"
    fig.savefig(acc_path, dpi=150)
    plt.close(fig)
    saved.append(acc_path)

    fig, ax = plt.subplots(figsize=(4.5, 3))
    color = "#E53935" if mia > 0.7 else "#FB8C00" if mia > 0.55 else "#43A047"
    ax.barh(["MIA Score"], [mia], color=color)
    ax.set_xlim(0, 1)
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1, label="Ideal (0.50)")
    ax.set_title(f"MIA Privacy Score\n{title_suffix}", fontsize=10)
    ax.text(min(mia + 0.02, 0.90), 0, f"{mia:.3f}", va="center", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    mia_path = plots_dir / "mia_score.png"
    fig.savefig(mia_path, dpi=150)
    plt.close(fig)
    saved.append(mia_path)

    return saved


def cli_main(argv: Optional[List[str]] = None) -> None:
    root = get_project_root()
    parser = argparse.ArgumentParser(
        description="Generate RQ0–RQ4 publication figures from the harvested research matrix."
    )
    parser.add_argument(
        "--matrix",
        type=Path,
        default=root / "results" / "research_matrix.csv",
        help="Path to the harvested research matrix CSV.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=root / "assets",
        help="Output directory for generated PNG figures.",
    )
    parser.add_argument(
        "--transparent",
        action="store_true",
        help="Also export transparent-background variants for slides.",
    )
    args = parser.parse_args(argv)
    paths = generate_all_figures(args.matrix, args.out_dir, transparent=args.transparent)
    for p in paths:
        print(f"Saved figure -> {p}")


if __name__ == "__main__":
    cli_main()
