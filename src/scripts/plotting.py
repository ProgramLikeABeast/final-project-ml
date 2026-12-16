"""Reusable validation and frozen-test plotting utilities.

Architecture:
- `_draw_metric_bars`: atomic helper drawing one horizontal bar panel (values, labels, baseline reference lines).
- `_plot_acc_brier_pair`: shared helper drawing an Accuracy + Brier Score paired row using `_draw_metric_bars`.
- `plot_model_validation`: single 1x2 figure per classifier (`validation_<model>.png`).
- `plot_test_results`: single-page 5x2 figure (`test.png`) stacked top-to-bottom across 5 random seeds,
  showing all 4 classifiers' best frozen setups vs. test baselines in every seed block.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "mlp": "PyTorch MLP (DNN)",
}

MODEL_COLORS: dict[str, str] = {
    "logistic_regression": "#1f77b4",
    "random_forest": "#2ca02c",
    "xgboost": "#ff7f0e",
    "mlp": "#d62728",
}

_LABEL_TOKEN_RE = re.compile(r"^(drop|leaf|lam|lr|cw|wd|C|n|d|h)(.+)$")


def format_setup_label(setup_name: str) -> str:
    """Convert directory-safe setup names (e.g. d2_lr0p01_lam10) into clean chart labels."""
    parts: list[str] = []
    for token in setup_name.split("_"):
        m = _LABEL_TOKEN_RE.match(token)
        if not m:
            parts.append(re.sub(r"(?<=\d)p(?=\d)", ".", token))
            continue
        key, raw_val = m.group(1), m.group(2)
        val = re.sub(r"(?<=\d)p(?=\d)", ".", raw_val)
        parts.append(f"{key}={val}")
    return ", ".join(parts)


def _draw_metric_bars(
    ax: plt.Axes,
    labels: Sequence[str],
    values: Sequence[float],
    colors: Sequence[str],
    xlim: tuple[float, float],
    title: str,
    xlabel: str,
    ref_lines: Sequence[tuple[float, str, str, str]] = (),
    show_yticks: bool = True,
    show_legend: bool = True,
    legend_loc: str = "lower right",
) -> None:
    """Draw one horizontal bar band with value labels and baseline vertical reference lines."""
    y = np.arange(len(labels))
    text_offset = 0.012 * (xlim[1] - xlim[0])
    ax.barh(y, values, color=colors, alpha=0.88, edgecolor="white", zorder=3)

    for ref_val, ref_label, ref_color, ref_style in ref_lines:
        ax.axvline(ref_val, color=ref_color, linestyle=ref_style, linewidth=1.25, label=ref_label, zorder=4)

    for idx, val in enumerate(values):
        ax.text(
            float(val) + text_offset,
            idx,
            f"{float(val):.4f}",
            va="center",
            fontsize=8,
            zorder=5,
            bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=0.6),
        )

    ax.set_yticks(y)
    if show_yticks:
        ax.set_yticklabels(labels, fontsize=8.5)
    if not ax.yaxis_inverted():
        ax.invert_yaxis()
    ax.set_xlim(*xlim)
    if title:
        ax.set_title(title, fontsize=10, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    if show_legend and ref_lines:
        ax.legend(fontsize=7.8, loc=legend_loc, frameon=True, framealpha=0.92).set_zorder(6)


def _build_baseline_refs(
    baselines: dict[str, Any] | None,
) -> tuple[list[tuple[float, str, str, str]], list[tuple[float, str, str, str]]]:
    acc_refs: list[tuple[float, str, str, str]] = []
    brier_refs: list[tuple[float, str, str, str]] = []
    if not baselines:
        return acc_refs, brier_refs

    if "always_up" in baselines:
        v = float(baselines["always_up"]["accuracy"])
        acc_refs.append((v, f"Always Up ({v:.4f})", "black", "--"))
    if "previous_direction" in baselines:
        v = float(baselines["previous_direction"]["accuracy"])
        acc_refs.append((v, f"Prev Dir ({v:.4f})", "#6c757d", ":"))
    if "train_base_rate" in baselines:
        v = float(baselines["train_base_rate"]["brier_score"])
        brier_refs.append((v, f"Base Rate ({v:.4f})", "black", "--"))
    if "random_guess" in baselines:
        v = float(baselines["random_guess"]["brier_score"])
        brier_refs.append((v, f"Random ({v:.4f})", "#6c757d", ":"))
    return acc_refs, brier_refs


def _plot_acc_brier_pair(
    ax_acc: plt.Axes,
    ax_brier: plt.Axes,
    labels: Sequence[str],
    acc_vals: Sequence[float],
    brier_vals: Sequence[float],
    colors: Sequence[str],
    baselines: dict[str, Any] | None,
    acc_xlim: tuple[float, float],
    brier_xlim: tuple[float, float],
    acc_title: str = "",
    brier_title: str = "",
    acc_xlabel: str = "",
    brier_xlabel: str = "",
    show_legend: bool = True,
) -> None:
    """Plot a paired Accuracy (left) and Brier Score (right) band using `_draw_metric_bars`."""
    acc_refs, brier_refs = _build_baseline_refs(baselines)
    _draw_metric_bars(
        ax=ax_acc,
        labels=labels,
        values=acc_vals,
        colors=colors,
        xlim=acc_xlim,
        title=acc_title,
        xlabel=acc_xlabel,
        ref_lines=acc_refs,
        show_yticks=True,
        show_legend=show_legend,
        legend_loc="lower right",
    )
    _draw_metric_bars(
        ax=ax_brier,
        labels=labels,
        values=brier_vals,
        colors=colors,
        xlim=brier_xlim,
        title=brier_title,
        xlabel=brier_xlabel,
        ref_lines=brier_refs,
        show_yticks=False,
        show_legend=show_legend,
        legend_loc="upper right",
    )


def plot_model_validation(
    model_name: str,
    model_df: pd.DataFrame,
    figures_dir: Path | str,
    val_baselines: dict[str, Any] | None = None,
) -> Path:
    """Create `validation_<model_name>.png` comparing all setups of one classifier against baselines."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"validation_{model_name}.png"

    ordered = model_df.sort_values("val_brier", ascending=True).reset_index(drop=True)
    labels = [format_setup_label(s) for s in ordered["setup_name"].tolist()]
    colors = [MODEL_COLORS.get(model_name, "#1f77b4")] * len(labels)
    display_name = MODEL_DISPLAY_NAMES.get(model_name, model_name)

    acc_xlim = (min(0.42, float(ordered["val_acc"].min()) - 0.03), max(0.62, float(ordered["val_acc"].max()) + 0.04))
    brier_xlim = (min(0.240, float(ordered["val_brier"].min()) - 0.004), max(0.266, float(ordered["val_brier"].max()) + 0.008))

    fig, (ax_acc, ax_brier) = plt.subplots(
        1, 2, figsize=(14, max(5.8, 0.42 * len(labels) + 1.5)), dpi=150, sharey=True
    )
    _plot_acc_brier_pair(
        ax_acc=ax_acc,
        ax_brier=ax_brier,
        labels=labels,
        acc_vals=ordered["val_acc"].tolist(),
        brier_vals=ordered["val_brier"].tolist(),
        colors=colors,
        baselines=val_baselines,
        acc_xlim=acc_xlim,
        brier_xlim=brier_xlim,
        acc_title=f"{display_name} — Validation Accuracy",
        brier_title=f"{display_name} — Validation Brier Score",
        acc_xlabel="Validation Accuracy (higher is better)",
        brier_xlabel="Validation Brier Score (lower is better)",
        show_legend=True,
    )

    fig.suptitle(
        f"CS 6140 — Validation Summary (2023–2024): {display_name} ({len(labels)} Hyperparameter Setups vs. Baselines)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_test_results(
    test_df: pd.DataFrame,
    figures_dir: Path | str,
    test_baselines: dict[str, Any] | None = None,
    model_order: Sequence[str] = ("logistic_regression", "random_forest", "xgboost", "mlp"),
) -> Path:
    """Create a single-page `test.png` with 5 stacked blocks (one per random seed),
    each showing all 4 classifiers' best frozen setups vs. test baselines."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "test.png"

    seeds = sorted(test_df["seed"].unique().tolist())
    n_seeds = len(seeds)

    acc_min = min(0.47, float(test_df["test_acc"].min()) - 0.025)
    acc_max = max(0.565, float(test_df["test_acc"].max()) + 0.032)
    brier_min = min(0.2475, float(test_df["test_brier"].min()) - 0.0015)
    brier_max = max(0.2542, float(test_df["test_brier"].max()) + 0.0030)

    fig, axes = plt.subplots(
        n_seeds,
        2,
        figsize=(14.5, max(11.5, 2.35 * n_seeds + 1.2)),
        dpi=150,
        sharex="col",
        sharey="row",
    )
    if n_seeds == 1:
        axes = np.asarray([axes])

    for row_idx, seed in enumerate(seeds):
        seed_df = test_df[test_df["seed"] == seed].set_index("model_name")
        ordered_models = [m for m in model_order if m in seed_df.index]
        labels = [
            f"{MODEL_DISPLAY_NAMES.get(m, m)}\n({format_setup_label(str(seed_df.loc[m, 'setup_name']))})"
            for m in ordered_models
        ]
        acc_vals = [float(seed_df.loc[m, "test_acc"]) for m in ordered_models]
        brier_vals = [float(seed_df.loc[m, "test_brier"]) for m in ordered_models]
        colors = [MODEL_COLORS.get(m, "#1f77b4") for m in ordered_models]

        is_first = row_idx == 0
        is_last = row_idx == n_seeds - 1
        _plot_acc_brier_pair(
            ax_acc=axes[row_idx, 0],
            ax_brier=axes[row_idx, 1],
            labels=labels,
            acc_vals=acc_vals,
            brier_vals=brier_vals,
            colors=colors,
            baselines=test_baselines,
            acc_xlim=(acc_min, acc_max),
            brier_xlim=(brier_min, brier_max),
            acc_title=f"Seed {seed} — Test Accuracy" if not is_first else f"Frozen Test Accuracy (higher is better)  |  Seed {seed}",
            brier_title=f"Seed {seed} — Test Brier Score" if not is_first else f"Frozen Test Brier Score (lower is better)  |  Seed {seed}",
            acc_xlabel="Test Accuracy (2025–2026)" if is_last else "",
            brier_xlabel="Test Brier Score (2025–2026)" if is_last else "",
            show_legend=is_first,
        )

    fig.suptitle(
        "CS 6140 — Frozen Test Evaluation (2025–2026): Best Validation Setup per Classifier Across 5 Random Seeds",
        fontsize=12.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.975])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path
