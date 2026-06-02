#!/usr/bin/env python3
"""Generate figure and table assets for EEG like-vs-dislike class imbalance."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_methods_table(output_csv: Path) -> None:
    table = pd.DataFrame(
        [
            {
                "Method": "Class-weighted loss",
                "How it helps": "Penalizes minority-class mistakes more",
                "Best use": "Baseline for deep models and SVM/logistic",
                "Risk": "May over-focus on noisy minority samples",
            },
            {
                "Method": "Random undersampling",
                "How it helps": "Reduces majority samples for balanced training",
                "Best use": "Quick baseline with large majority class",
                "Risk": "Loses potentially useful data",
            },
            {
                "Method": "Random oversampling",
                "How it helps": "Duplicates minority samples",
                "Best use": "Small datasets needing simple balancing",
                "Risk": "Overfitting duplicated patterns",
            },
            {
                "Method": "SMOTE / feature-space synthesis",
                "How it helps": "Generates synthetic minority points",
                "Best use": "Hand-crafted feature pipelines",
                "Risk": "Can create unrealistic EEG features if manifold is complex",
            },
            {
                "Method": "EEG augmentation",
                "How it helps": "Adds realistic variability to minority trials",
                "Best use": "Deep learning on raw/TF EEG",
                "Risk": "Bad augmentation can corrupt label semantics",
            },
            {
                "Method": "Threshold tuning + PR-AUC",
                "How it helps": "Optimizes operating point for minority detection",
                "Best use": "Deployment and model selection",
                "Risk": "Needs validation set representative of deployment",
            },
        ]
    )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False)


def save_imbalance_diagram(output_png: Path) -> None:
    counts_before = {"Like": 780, "Dislike": 220}
    counts_after = {"Like": 440, "Dislike": 440}

    fig = plt.figure(figsize=(14, 8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.35], height_ratios=[1, 1])

    ax1 = fig.add_subplot(gs[:, 0])
    labels = list(counts_before.keys())
    before_vals = [counts_before[k] for k in labels]
    after_vals = [counts_after[k] for k in labels]
    x = np.arange(len(labels))
    width = 0.34

    ax1.bar(x - width / 2, before_vals, width=width, color="#B91C1C", label="Before balancing")
    ax1.bar(x + width / 2, after_vals, width=width, color="#0F766E", label="After mitigation")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Number of epochs/trials")
    ax1.set_title("Example: Like vs Dislike Class Imbalance")
    ax1.legend(frameon=True)
    ax1.grid(axis="y", alpha=0.25)

    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 1])
    for ax in (ax2, ax3):
        ax.axis("off")

    ax2.set_title("How imbalance arises in EEG experiments", loc="left", fontsize=12, weight="bold")
    boxes_top = [
        (0.02, 0.65, "Participant preference bias\n(more Like responses than Dislike)"),
        (0.35, 0.65, "Artifact rejection\nremoves minority class more often"),
        (0.68, 0.65, "Trial dropouts /\nlabel uncertainty filtering"),
        (0.35, 0.25, "Final training set\nmajority >> minority"),
    ]
    for x0, y0, text in boxes_top:
        ax2.text(
            x0,
            y0,
            text,
            transform=ax2.transAxes,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#FEF3C7", edgecolor="#D97706"),
            fontsize=10,
            va="center",
            ha="left",
        )

    arrowprops = dict(arrowstyle="->", color="#374151", lw=1.5)
    ax2.annotate("", xy=(0.43, 0.57), xytext=(0.23, 0.57), xycoords="axes fraction", arrowprops=arrowprops)
    ax2.annotate("", xy=(0.76, 0.57), xytext=(0.56, 0.57), xycoords="axes fraction", arrowprops=arrowprops)
    ax2.annotate("", xy=(0.50, 0.36), xytext=(0.80, 0.57), xycoords="axes fraction", arrowprops=arrowprops)
    ax2.annotate("", xy=(0.50, 0.36), xytext=(0.50, 0.57), xycoords="axes fraction", arrowprops=arrowprops)

    ax3.set_title("Practical mitigation pipeline", loc="left", fontsize=12, weight="bold")
    boxes_bottom = [
        (0.02, 0.72, "Stratified split\n(subject-aware CV)"),
        (0.25, 0.72, "Weighted loss\n(or focal loss)"),
        (0.48, 0.72, "Minority augmentation\n(time-shift, jitter, mixup*)"),
        (0.74, 0.72, "Balanced mini-batches"),
        (0.25, 0.25, "Evaluate with\nF1, balanced accuracy, PR-AUC"),
        (0.60, 0.25, "Tune threshold\nfor target recall/precision"),
    ]
    for x0, y0, text in boxes_bottom:
        ax3.text(
            x0,
            y0,
            text,
            transform=ax3.transAxes,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#DCFCE7", edgecolor="#15803D"),
            fontsize=10,
            va="center",
            ha="left",
        )

    ax3.annotate("", xy=(0.30, 0.62), xytext=(0.18, 0.62), xycoords="axes fraction", arrowprops=arrowprops)
    ax3.annotate("", xy=(0.55, 0.62), xytext=(0.42, 0.62), xycoords="axes fraction", arrowprops=arrowprops)
    ax3.annotate("", xy=(0.80, 0.62), xytext=(0.68, 0.62), xycoords="axes fraction", arrowprops=arrowprops)
    ax3.annotate("", xy=(0.35, 0.34), xytext=(0.80, 0.62), xycoords="axes fraction", arrowprops=arrowprops)
    ax3.annotate("", xy=(0.70, 0.34), xytext=(0.80, 0.62), xycoords="axes fraction", arrowprops=arrowprops)

    fig.suptitle("EEG Like vs Dislike Imbalance: Cause and Mitigation Overview", fontsize=15, weight="bold")

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=220)
    plt.close(fig)


def main() -> None:
    figure_path = Path("src/app/results/figures/eeg_imbalance_like_dislike_diagram.png")
    table_path = Path("src/app/results/tables/eeg_imbalance_methods_table.csv")

    save_methods_table(table_path)
    save_imbalance_diagram(figure_path)

    print(f"Saved diagram to: {figure_path}")
    print(f"Saved table to: {table_path}")


if __name__ == "__main__":
    main()
