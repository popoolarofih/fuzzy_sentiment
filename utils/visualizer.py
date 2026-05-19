"""
utils/visualizer.py
Generates membership function charts and result plots as base64 PNG strings.
"""

import io, base64
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from utils.fuzzy_engine import (
    SS_UOD, ND_UOD, IR_UOD, OS_UOD,
    SS_MF, ND_MF, IR_MF, OS_MF,
)

# Colour palette
COLORS = {
    "very_negative": "#C0392B",
    "negative":      "#E67E22",
    "neutral":       "#95A5A6",
    "positive":      "#27AE60",
    "very_positive": "#2980B9",
    "low":           "#8E44AD",
    "medium":        "#F39C12",
    "high":          "#16A085",
}

LABEL_DISPLAY = {
    "very_negative": "Very Negative",
    "negative":      "Negative",
    "neutral":       "Neutral",
    "positive":      "Positive",
    "very_positive": "Very Positive",
    "low": "Low", "medium": "Medium", "high": "High",
}


def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def plot_membership_functions(crisp_val: float, uod: np.ndarray,
                               mfs: dict, title: str,
                               xlabel: str) -> str:
    """Plot membership functions for a single variable with crisp value marker."""
    fig, ax = plt.subplots(figsize=(6, 2.8))
    for lbl, mf in mfs.items():
        color = COLORS.get(lbl, "#555")
        ax.plot(uod, mf, color=color, linewidth=2,
                label=LABEL_DISPLAY.get(lbl, lbl))
        ax.fill_between(uod, mf, alpha=0.08, color=color)

    # Mark crisp input value
    ax.axvline(crisp_val, color="#1A1A1A", linewidth=1.5,
               linestyle="--", alpha=0.85, label=f"Input = {crisp_val:.3f}")

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1.15)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=6)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel("μ (Membership)", fontsize=8)
    ax.legend(loc="upper right", fontsize=7, ncol=2)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return _fig_to_b64(fig)


def plot_aggregated_output(os_uod: np.ndarray, aggregated: np.ndarray,
                            crisp_score: float, label: str) -> str:
    """Plot the aggregated fuzzy output with defuzzified centroid."""
    fig, ax = plt.subplots(figsize=(6, 2.8))

    # Overlay individual OS membership functions (light)
    for lbl, mf in OS_MF.items():
        color = COLORS.get(lbl, "#aaa")
        ax.plot(os_uod, mf, color=color, linewidth=1, alpha=0.3,
                linestyle="--", label=LABEL_DISPLAY.get(lbl, lbl))

    # Aggregated output
    ax.fill_between(os_uod, aggregated, alpha=0.4, color="#5DADE2", label="Aggregated")
    ax.plot(os_uod, aggregated, color="#1A6FA0", linewidth=2)

    # Centroid marker
    ax.axvline(crisp_score, color="#C0392B", linewidth=2, linestyle="-",
               label=f"Centroid = {crisp_score:.3f}\n({label})")

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.05, 1.15)
    ax.set_title("Aggregated Fuzzy Output (Defuzzification)", fontsize=10,
                 fontweight="bold", pad=6)
    ax.set_xlabel("Overall Sentiment", fontsize=8)
    ax.set_ylabel("μ (Membership)", fontsize=8)
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return _fig_to_b64(fig)


def plot_sentiment_gauge(score: float, label: str) -> str:
    """A simple horizontal gauge showing the sentiment score."""
    fig, ax = plt.subplots(figsize=(6, 1.3))

    # Background gradient bar
    gradient = np.linspace(0, 1, 300).reshape(1, -1)
    ax.imshow(gradient, aspect="auto", cmap="RdYlGn",
              extent=[0, 1, 0, 1], alpha=0.85)

    # Score needle
    ax.axvline(score, color="black", linewidth=3)
    ax.annotate(f"{score:.3f}\n{label}",
                xy=(score, 0.5), xytext=(score, 1.6),
                ha="center", fontsize=10, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="black", lw=1.5))

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
    ax.set_xticklabels(["0\nVery\nNeg", "0.2", "0.4", "0.5\nNeutral",
                         "0.6", "0.8", "1.0\nVery\nPos"], fontsize=7)
    ax.set_title("Sentiment Score Gauge", fontsize=9, fontweight="bold", pad=14)
    ax.spines[["top", "left", "right"]].set_visible(False)
    fig.subplots_adjust(top=0.72, bottom=0.28)
    return _fig_to_b64(fig)


def generate_all_charts(result, features: dict) -> dict:
    """
    Generate all charts for a single inference result.
    Returns a dict of b64 PNG strings.
    """
    charts = {}
    charts["ss_chart"] = plot_membership_functions(
        features["sentiment_score"], SS_UOD, SS_MF,
        "Sentiment Score (SS) – Membership Functions", "Sentiment Score"
    )
    charts["nd_chart"] = plot_membership_functions(
        features["negation_density"], ND_UOD, ND_MF,
        "Negation Density (ND) – Membership Functions", "Negation Density"
    )
    charts["ir_chart"] = plot_membership_functions(
        features["intensifier_ratio"], IR_UOD, IR_MF,
        "Intensifier Ratio (IR) – Membership Functions", "Intensifier Ratio"
    )
    charts["output_chart"] = plot_aggregated_output(
        OS_UOD, result.aggregated_output,
        result.crisp_score, result.label
    )
    charts["gauge"] = plot_sentiment_gauge(result.crisp_score, result.label)
    return charts


def plot_evaluation_results(report: dict, cm: np.ndarray,
                             labels: list) -> dict:
    """Generate evaluation charts: bar chart of metrics + confusion matrix."""
    charts = {}

    # ── Metrics bar chart ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 4))
    metrics = ["precision", "recall", "f1-score"]
    x = np.arange(len(labels))
    width = 0.25
    c = ["#2980B9", "#27AE60", "#E67E22"]
    for i, m in enumerate(metrics):
        vals = [report.get(lbl, {}).get(m, 0) for lbl in labels]
        ax.bar(x + i * width, vals, width, label=m.capitalize(), color=c[i])
    ax.set_xticks(x + width)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Classification Report – Per-Class Metrics", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    charts["metrics_chart"] = _fig_to_b64(fig)

    # ── Confusion matrix ─────────────────────────────────────────────────────
    fig2, ax2 = plt.subplots(figsize=(5, 4))
    im = ax2.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig2.colorbar(im, ax=ax2)
    tick_marks = np.arange(len(labels))
    ax2.set_xticks(tick_marks)
    ax2.set_yticks(tick_marks)
    ax2.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax2.set_yticklabels(labels, fontsize=8)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax2.text(j, i, str(cm[i, j]),
                     ha="center", va="center", fontsize=9,
                     color="white" if cm[i, j] > thresh else "black")
    ax2.set_ylabel("True Label")
    ax2.set_xlabel("Predicted Label")
    ax2.set_title("Confusion Matrix", fontweight="bold")
    fig2.tight_layout()
    charts["confusion_matrix"] = _fig_to_b64(fig2)

    return charts
