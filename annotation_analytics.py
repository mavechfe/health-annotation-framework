"""
Annotation Analytics & Visualization
======================================
Generates visualizations from the annotation pipeline output,
including category distributions, agreement heatmaps, annotator
performance comparisons, and confidence score analyses.

Author: Mariana Fernandes
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

REPORT_PATH = "sample_output/annotation_report.json"
OUTPUT_DIR = Path("sample_output")

PALETTE = {
    "diagnosis": "#2E86AB",
    "treatment": "#A23B72",
    "symptom": "#F18F01",
    "medication": "#C73E1D",
    "procedure": "#3B1F2B",
    "lab_result": "#44BBA4",
    "patient_history": "#8B5CF6",
}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
})


def load_report(path: str = REPORT_PATH) -> dict:
    """Load the annotation report JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# 1. Category Distribution Pie Chart
# ---------------------------------------------------------------------------

def plot_category_distribution(report: dict) -> None:
    """Create a pie chart showing the distribution of adjudicated categories."""
    dist = report["quality_metrics"]["category_distribution"]

    labels = list(dist.keys())
    sizes = list(dist.values())
    colors = [PALETTE.get(label, "#999999") for label in labels]

    fig, ax = plt.subplots(figsize=(9, 7))
    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=None,
        autopct="%1.1f%%",
        colors=colors,
        startangle=140,
        pctdistance=0.80,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )

    for autotext in autotexts:
        autotext.set_fontsize(10)
        autotext.set_fontweight("bold")

    ax.legend(
        wedges,
        [f"{label} ({count})" for label, count in zip(labels, sizes)],
        title="Categories",
        loc="center left",
        bbox_to_anchor=(1, 0, 0.5, 1),
        fontsize=10,
    )

    ax.set_title("Annotation Category Distribution", fontweight="bold", pad=20)

    plt.tight_layout()
    output_path = OUTPUT_DIR / "category_distribution.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


# ---------------------------------------------------------------------------
# 2. Inter-Annotator Agreement Heatmap
# ---------------------------------------------------------------------------

def plot_agreement_heatmap(report: dict) -> None:
    """Create a heatmap of pairwise Cohen's Kappa values."""
    kappa_data = report["quality_metrics"]["pairwise_cohens_kappa"]
    annotators = report["metadata"]["annotators"]

    n = len(annotators)
    matrix = np.ones((n, n))

    for key, value in kappa_data.items():
        parts = key.split("_vs_")
        i = annotators.index(parts[0])
        j = annotators.index(parts[1])
        matrix[i, j] = value
        matrix[j, i] = value

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        xticklabels=annotators,
        yticklabels=annotators,
        vmin=0,
        vmax=1,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Cohen's Kappa"},
        ax=ax,
    )

    ax.set_title("Inter-Annotator Agreement (Cohen's Kappa)", fontweight="bold", pad=15)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")

    # Add overall metrics as text
    fleiss = report["quality_metrics"]["fleiss_kappa"]
    fleiss_interp = report["quality_metrics"]["fleiss_kappa_interpretation"]
    avg_kappa = report["quality_metrics"]["average_pairwise_cohens_kappa"]
    ax.text(
        0.5, -0.15,
        f"Fleiss' Kappa (all annotators): {fleiss} ({fleiss_interp})  |  "
        f"Avg. Pairwise Kappa: {avg_kappa}",
        transform=ax.transAxes,
        ha="center",
        fontsize=10,
        style="italic",
    )

    plt.tight_layout()
    output_path = OUTPUT_DIR / "agreement_heatmap.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


# ---------------------------------------------------------------------------
# 3. Annotator Performance Comparison
# ---------------------------------------------------------------------------

def plot_annotator_performance(report: dict) -> None:
    """Create a grouped bar chart comparing annotator metrics."""
    perf = pd.DataFrame(report["quality_metrics"]["annotator_performance"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Annotations count
    colors = ["#2E86AB", "#A23B72", "#44BBA4"]
    axes[0].bar(perf["annotator"], perf["total_annotations"], color=colors, edgecolor="white")
    axes[0].set_title("Total Annotations per Annotator", fontweight="bold")
    axes[0].set_ylabel("Count")
    axes[0].set_ylim(0, perf["total_annotations"].max() * 1.2)
    for i, v in enumerate(perf["total_annotations"]):
        axes[0].text(i, v + 0.3, str(v), ha="center", fontweight="bold")

    # Agreement rate
    bars = axes[1].bar(
        perf["annotator"],
        perf["agreement_rate"],
        color=colors,
        edgecolor="white",
    )
    axes[1].set_title("Agreement with Majority Vote", fontweight="bold")
    axes[1].set_ylabel("Agreement Rate")
    axes[1].set_ylim(0, 1.15)
    axes[1].axhline(y=0.75, color="gray", linestyle="--", alpha=0.5, label="Target (0.75)")
    axes[1].legend(fontsize=9)
    for i, v in enumerate(perf["agreement_rate"]):
        axes[1].text(i, v + 0.02, f"{v:.1%}", ha="center", fontweight="bold")

    for ax in axes:
        ax.set_xticklabels(perf["annotator"], rotation=30, ha="right")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.suptitle("Annotator Performance Summary", fontweight="bold", fontsize=14, y=1.02)
    plt.tight_layout()
    output_path = OUTPUT_DIR / "annotator_performance.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


# ---------------------------------------------------------------------------
# 4. Confidence Score Distribution
# ---------------------------------------------------------------------------

def plot_confidence_distribution(report: dict) -> None:
    """Create a histogram of NLP pre-classification confidence scores."""
    tasks = report["annotation_tasks"]
    confidences = [t["confidence_score"] for t in tasks]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        confidences,
        bins=15,
        color="#2E86AB",
        edgecolor="white",
        alpha=0.85,
    )

    mean_conf = np.mean(confidences)
    median_conf = np.median(confidences)

    ax.axvline(mean_conf, color="#C73E1D", linestyle="--", linewidth=1.5, label=f"Mean: {mean_conf:.3f}")
    ax.axvline(median_conf, color="#F18F01", linestyle="-.", linewidth=1.5, label=f"Median: {median_conf:.3f}")

    ax.set_title("NLP Pre-Classification Confidence Distribution", fontweight="bold")
    ax.set_xlabel("Confidence Score")
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    output_path = OUTPUT_DIR / "confidence_distribution.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


# ---------------------------------------------------------------------------
# 5. Disagreement Analysis
# ---------------------------------------------------------------------------

def plot_disagreement_analysis(report: dict) -> None:
    """Create charts analyzing annotation disagreements."""
    tasks = report["annotation_tasks"]

    # Count disagreements by pre-classified category
    disagreement_by_cat: dict[str, int] = {}
    agreement_by_cat: dict[str, int] = {}

    for task in tasks:
        cat = task["pre_classification"]
        if task["is_disagreement"]:
            disagreement_by_cat[cat] = disagreement_by_cat.get(cat, 0) + 1
        else:
            agreement_by_cat[cat] = agreement_by_cat.get(cat, 0) + 1

    all_cats = sorted(set(list(disagreement_by_cat.keys()) + list(agreement_by_cat.keys())))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Stacked bar: agreement vs disagreement per category
    agree_vals = [agreement_by_cat.get(c, 0) for c in all_cats]
    disagree_vals = [disagreement_by_cat.get(c, 0) for c in all_cats]

    x = np.arange(len(all_cats))
    width = 0.6

    axes[0].bar(x, agree_vals, width, label="Agreement", color="#44BBA4", edgecolor="white")
    axes[0].bar(x, disagree_vals, width, bottom=agree_vals, label="Disagreement", color="#C73E1D", edgecolor="white")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(all_cats, rotation=45, ha="right")
    axes[0].set_title("Agreement vs. Disagreement by Category", fontweight="bold")
    axes[0].set_ylabel("Number of Tasks")
    axes[0].legend()
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Disagreement rate summary
    total_tasks = report["quality_metrics"]["total_tasks"]
    total_disagreements = report["quality_metrics"]["total_disagreements"]
    total_agreements = total_tasks - total_disagreements

    sizes = [total_agreements, total_disagreements]
    labels_pie = [
        f"Agreement\n({total_agreements})",
        f"Disagreement\n({total_disagreements})",
    ]
    colors_pie = ["#44BBA4", "#C73E1D"]

    axes[1].pie(
        sizes,
        labels=labels_pie,
        autopct="%1.1f%%",
        colors=colors_pie,
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        textprops={"fontsize": 11},
    )
    axes[1].set_title("Overall Disagreement Rate", fontweight="bold")

    plt.suptitle("Disagreement Analysis", fontweight="bold", fontsize=14, y=1.02)
    plt.tight_layout()
    output_path = OUTPUT_DIR / "disagreement_analysis.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Generate all visualizations from the annotation report."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading annotation report...")
    report = load_report(REPORT_PATH)

    print("Generating visualizations...\n")
    plot_category_distribution(report)
    plot_agreement_heatmap(report)
    plot_annotator_performance(report)
    plot_confidence_distribution(report)
    plot_disagreement_analysis(report)

    print("\nAll visualizations saved to sample_output/")


if __name__ == "__main__":
    main()
