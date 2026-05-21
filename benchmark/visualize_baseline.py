"""
Visualize baseline metrics from baseline_results.json.

This script produces:
  1) Confusion matrix heatmaps for "use" and "condition"
  2) A side-by-side bar chart for selected aggregate metrics

Example:
  python visualize_baseline.py \
    --input baseline_results.json \
    --output-dir baseline_plots
"""

import argparse
import json
import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_INPUT = os.path.join(os.path.dirname(__file__), "baseline_results.json")
DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "baseline_plots")

KEY_METRICS = [
    "accuracy",
    "weighted_f1",
    "macro_precision",
    "balanced_accuracy",
    "cohen_kappa",
    "macro_recall",
    "macro_f1",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize baseline results JSON (confusion matrices and summary metrics)."
    )
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
        help=f"Path to baseline results JSON (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save plots (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display plots interactively in addition to saving.",
    )
    return parser.parse_args()


def load_results(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _annotate_heatmap(ax, matrix: np.ndarray) -> None:
    max_val = matrix.max() if matrix.size else 0
    threshold = max_val * 0.6
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = int(matrix[i, j])
            text_color = "white" if value > threshold else "black"
            ax.text(j, i, str(value), ha="center", va="center", color=text_color, fontsize=9)


def plot_confusion_matrix(
    cm: List[List[int]],
    labels: List[str],
    title: str,
    output_path: str,
) -> None:
    matrix = np.array(cm, dtype=int)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Ground-truth label")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)

    _annotate_heatmap(ax, matrix)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_metric_comparison(results: Dict, output_path: str) -> None:
    use_metrics = results["use_metrics"]
    cond_metrics = results["condition_metrics"]

    use_vals = [float(use_metrics.get(k, 0.0)) for k in KEY_METRICS]
    cond_vals = [float(cond_metrics.get(k, 0.0)) for k in KEY_METRICS]

    x = np.arange(len(KEY_METRICS))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8, 5))
    bars_use = ax.bar(x - width / 2, use_vals, width=width, label="Use")
    bars_cond = ax.bar(x + width / 2, cond_vals, width=width, label="Condition")

    ax.set_title("Baseline Metric Comparison")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", "\n") for m in KEY_METRICS], fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend()

    for bars in (bars_use, bars_cond):
        for b in bars:
            height = b.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(b.get_x() + b.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def maybe_show(saved_paths: List[str], show: bool) -> None:
    if not show:
        return

    for path in saved_paths:
        img = plt.imread(path)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.imshow(img)
        ax.set_title(os.path.basename(path))
        ax.axis("off")
        fig.tight_layout()
    plt.show()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    results = load_results(args.input)

    use_cm_path = os.path.join(args.output_dir, "confusion_matrix_use.png")
    cond_cm_path = os.path.join(args.output_dir, "confusion_matrix_condition.png")
    metrics_path = os.path.join(args.output_dir, "metrics_comparison.png")

    plot_confusion_matrix(
        cm=results["use_metrics"]["confusion_matrix"],
        labels=results["use_metrics"]["confusion_matrix_labels"],
        title="Use: Confusion Matrix (rows=GT, cols=pred)",
        output_path=use_cm_path,
    )
    plot_confusion_matrix(
        cm=results["condition_metrics"]["confusion_matrix"],
        labels=results["condition_metrics"]["confusion_matrix_labels"],
        title="Condition: Confusion Matrix (rows=GT, cols=pred)",
        output_path=cond_cm_path,
    )
    plot_metric_comparison(results, metrics_path)

    saved_paths = [use_cm_path, cond_cm_path, metrics_path]
    print("Saved plots:")
    for p in saved_paths:
        print(f"  - {p}")

    maybe_show(saved_paths, args.show)


if __name__ == "__main__":
    main()
