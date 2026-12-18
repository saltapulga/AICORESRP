"""
Segmentation Quality Visualization Tool (Improved Version)
==========================================================

This script visualizes segmentation quality outputs from:

1) quality_scores_per_label.csv
   - per patient, per label metrics

2) quality_scores_summary.csv
   - per patient aggregated metrics

----------------------------------------------------------
MAIN PURPOSE
----------------------------------------------------------

This tool helps:

- Understanding the overall segmentation quality distribution
- Identifying best-performing patients (data filtering for training)
- Comparing organ-specific performance
- Inspecing relationship between label 9 and other structures
- Analyzing inter-label consistency

----------------------------------------------------------
OUTPUT PLOTS
----------------------------------------------------------

Patient-level:
- Distribution of mean patient quality
- TOP 15 best patients (by mean composite)

Label-level:
- Mean composite score per label
- Boxplot distribution per label

Relationships:
- Label 9 vs other labels
- Correlation matrix across labels

----------------------------------------------------------
USAGE
----------------------------------------------------------

CUDA_VISIBLE_DEVICES=0 python /home/fmul-prr-advaned012/AICORESRP/code/utils/plot_segmentation_quality.py --per_label_csv /home/fmul-prr-advaned012/AICORESRP/results_method_comparison/weak_supervision_all_labels/iteration_02/quality_scores_results/quality_scores_per_label.csv --summary_csv /home/fmul-prr-advaned012/AICORESRP/results_method_comparison/weak_supervision_all_labels/iteration_02/quality_scores_results/quality_scores_summary.csv --output_dir /home/fmul-prr-advaned012/AICORESRP/results_method_comparison/weak_supervision_all_labels/iteration_02/quality_scores_results/plots
"""

import argparse
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from adjustText import adjust_text


PRIMARY_COLOR = "#2F6F73"
SECONDARY_COLOR = "#D98C5F"
GRID_COLOR = "#D8DEE4"


# ----------------------------
# Global plotting style
# ----------------------------
def set_style():
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["figure.figsize"] = (10, 6)
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["axes.titlesize"] = 15
    plt.rcParams["axes.labelsize"] = 12
    plt.rcParams["xtick.labelsize"] = 10
    plt.rcParams["ytick.labelsize"] = 10
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.edgecolor"] = "#B8C0C8"
    plt.rcParams["grid.color"] = GRID_COLOR
    plt.rcParams["grid.linewidth"] = 0.8

def clean_axes(ax, xlim=None):
    if xlim is not None:
        ax.set_xlim(*xlim)

#def clean_axes(ax, xlim=(0, 1)):
#    ax.set_xlim(*xlim)
#    ax.grid(axis="y", visible=False)
#    ax.grid(axis="x", alpha=0.7)


# ----------------------------
# Load CSVs
# ----------------------------
def load_data(per_label_csv, summary_csv):
    df_label = pd.read_csv(per_label_csv)
    df_summary = pd.read_csv(summary_csv)
    return df_label, df_summary


# ----------------------------
# 1. Patient-level plots
# ----------------------------
def plot_patient_distribution(df_summary, outdir):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(
        df_summary["mean_composite"].dropna(),
        bins=30,
        color=PRIMARY_COLOR,
        edgecolor="white",
        linewidth=0.8,
    )
    ax.set_title("Distribution of Mean Composite Score (Patients)", pad=14)
    ax.set_xlabel("Mean Composite Score")
    ax.set_ylabel("Number of Patients")
    clean_axes(ax)
    plt.tight_layout()
    plt.savefig(outdir / "patient_score_distribution.png", bbox_inches="tight")
    plt.close()


def plot_top_patients(df_summary, outdir, top_k=15):
    top = df_summary.nlargest(top_k, "mean_composite").sort_values("mean_composite")
    print(f"\nTop {top_k} Best Patients (Mean Composite Score):")
    print(top[["patient", "mean_composite"]])

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(top["patient"].astype(str), top["mean_composite"], color=PRIMARY_COLOR)
    ax.set_title(f"Top {top_k} Best Patients (Mean Composite Score)", pad=14)
    ax.set_xlabel("Mean Composite Score")
    ax.set_ylabel("Patient")
    clean_axes(ax)
    ax.bar_label(ax.containers[0], fmt="%.3f", padding=4, fontsize=9)
    plt.tight_layout()
    plt.savefig(outdir / "top_best_patients.png", bbox_inches="tight")
    plt.close()


# ----------------------------
# 2. Label-level analysis
# ----------------------------
def plot_label_means(df_label, outdir):
    fig, ax = plt.subplots(figsize=(9, 6))
    means = df_label.groupby("label")["composite_score"].mean().sort_index()
    ax.bar(means.index.astype(str), means.values, color=SECONDARY_COLOR)
    ax.set_title("Mean Composite Score per Label", pad=14)
    ax.set_xlabel("Label")
    ax.set_ylabel("Mean Composite Score")
    clean_axes(ax)
    ax.bar_label(ax.containers[0], fmt="%.3f", padding=4, fontsize=9)
    plt.tight_layout()
    plt.savefig(outdir / "label_mean_scores.png", bbox_inches="tight")
    plt.close()

def plot_label9_relationship(df_label, outdir):
    label9 = df_label[df_label["label"] == 9][["patient", "composite_score"]]
    others = df_label[df_label["label"] != 9].groupby("patient")["composite_score"].mean()

    merged = label9.set_index("patient").join(others, rsuffix="_others")

    fig, ax = plt.subplots(figsize=(14, 9))  # wider for label breathing room
    
    ax.scatter(
        merged["composite_score_others"],
        merged["composite_score"],
        s=42,
        color=PRIMARY_COLOR,
        edgecolor="white",
        linewidth=0.6,
        alpha=0.6,
        zorder=2
    )

    texts = []
    for patient_id, row in merged.iterrows():
        texts.append(ax.text(row["composite_score_others"], row["composite_score"], str(patient_id), fontsize=7))

    adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="#7A8088", lw=0.5))

    ax.set_title("Label 9 vs Other Labels Quality", pad=14)
    ax.set_xlabel("Mean Composite Score (Other Labels)")
    ax.set_ylabel("Label 9 Composite Score")
    clean_axes(ax)
    plt.tight_layout()
    plt.savefig(outdir / "label9_vs_others.png", bbox_inches="tight")
    plt.close()


def plot_label_boxplots(df_label, outdir):
    fig, ax = plt.subplots(figsize=(9, 6))

    labels = sorted(set(df_label["label"].unique()))
    data = [
        df_label[df_label["label"] == l]["composite_score"].dropna()
        for l in labels
    ]

    box = ax.boxplot(
        [values if len(values) else [np.nan] for values in data],
        labels=labels,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "#222222", "linewidth": 1.5},
        boxprops={"color": "#6B7280"},
        whiskerprops={"color": "#6B7280"},
        capprops={"color": "#6B7280"},
    )
    for patch in box["boxes"]:
        patch.set_facecolor("#E7F0F0")

    ax.set_title("Composite Score Distribution per Label", pad=14)
    ax.set_xlabel("Label")
    ax.set_ylabel("Composite Score")
    clean_axes(ax, xlim=(0.5, len(labels) + 0.5))
    for xpos, values in enumerate(data, start=1):
        if len(values) == 0:
            ax.text(
                xpos,
                0.03,
                "no data",
                ha="center",
                va="bottom",
                fontsize=9,
                color="#6B7280",
                rotation=90,
            )
    plt.tight_layout()
    plt.savefig(outdir / "label_boxplots.png", bbox_inches="tight")
    plt.close()
# ----------------------------
# Main
# ----------------------------
def main(args):
    set_style()

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    df_label, df_summary = load_data(args.per_label_csv, args.summary_csv)

    if args.exclude_patients:
        exclude = set(args.exclude_patients)
        before_label, before_summary = len(df_label), len(df_summary)

        df_label = df_label[~df_label["patient"].astype(str).isin(exclude)]
        df_summary = df_summary[~df_summary["patient"].astype(str).isin(exclude)]

        print(
            f"Excluded {exclude}: "
            f"{before_label - len(df_label)} per-label rows, "
            f"{before_summary - len(df_summary)} summary rows removed."
        )

    plot_patient_distribution(df_summary, outdir)
    plot_top_patients(df_summary, outdir, top_k=15)

    plot_label_means(df_label, outdir)
    plot_label_boxplots(df_label, outdir)

    plot_label9_relationship(df_label, outdir)

    print(f"\n✅ Plots saved to: {outdir}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--per_label_csv", required=True)
    parser.add_argument("--summary_csv", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--exclude_patients", nargs="+", default=[], help="Patient IDs (stems, e.g. AICORESRP007) to exclude from plotting.")

    args = parser.parse_args()
    main(args)
