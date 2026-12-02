"""Plot each filter score for usable vs. unusable faces and suggest cutoffs.

Inputs
  --results : CSV from filter-faces.py (face_id, blur_score, ...)
  --labels  : CSV with face_id and a usable column (1 = usable, 0 = unusable)

Usage:
    python plot-scores.py --results filter_results_labeled_iter3.csv --labels labels.csv
    python plot-scores.py ... --label-col keep      # if your column is named keep

Outputs: scores_plot.png plus a printed table of suggested cutoffs.

Cutoff rule: if the groups separate, the cutoff is the midpoint of the gap.
If they overlap, the cutoff is placed so at most --max-wrong (default 5%) of
usable faces would be wrongly dropped, and it reports how many unusable faces
that catches. With very few unusable faces, treat every cutoff as a rough guide.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# (column, which side is bad, label)
SCORES = [
    ("blur_score", "low", "Blur score (low = blurry)"),
    ("brightness_mean", "low", "Mean brightness (low = dark)"),
    ("brightness_mean", "high", "Mean brightness (high = overexposed)"),
    ("pct_dark", "high", "% dark pixels (high = dark)"),
    ("pct_bright", "high", "% blown-out pixels (high = overexposed)"),
    ("contrast", "low", "Contrast (low = flat)"),
]


def suggest(usable, unusable, bad, max_wrong):
    """Return (cutoff, % usable wrongly dropped, unusable caught, separated)."""
    if bad == "low":
        sep = len(unusable) and unusable.max() < usable.min()
        cut = (unusable.max() + usable.min()) / 2 if sep else np.percentile(usable, max_wrong * 100)
        wrong = (usable < cut).mean()
        caught = int((unusable < cut).sum())
    else:
        sep = len(unusable) and unusable.min() > usable.max()
        cut = (unusable.min() + usable.max()) / 2 if sep else np.percentile(usable, 100 - max_wrong * 100)
        wrong = (usable > cut).mean()
        caught = int((unusable > cut).sum())
    return cut, wrong, caught, bool(sep)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--label-col", default="usable")
    p.add_argument("--out", default="scores_plot.png")
    p.add_argument("--max-wrong", type=float, default=0.05)
    args = p.parse_args()

    res = pd.read_csv(args.results)
    lab = pd.read_csv(args.labels)[["face_id", args.label_col]].dropna()
    lab[args.label_col] = lab[args.label_col].astype(int)
    df = res.merge(lab, on="face_id", how="inner")
    usable_df = df[df[args.label_col] == 1]
    unusable_df = df[df[args.label_col] == 0]
    print(f"Labeled faces matched: {len(df)} (usable {len(usable_df)}, unusable {len(unusable_df)})")
    if len(unusable_df) < 10:
        print("WARNING: fewer than 10 unusable faces, cutoffs will be rough.")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    rng = np.random.default_rng(0)
    print(f"\n{'score':<38}{'cutoff':>9}{'usable wrongly dropped':>25}{'unusable caught':>17}  separated")
    for ax, (col, bad, title) in zip(axes.ravel(), SCORES):
        u, n = usable_df[col].dropna(), unusable_df[col].dropna()
        for x, vals, color in ((0, u, "#2e9e4f"), (1, n, "#d33")):
            ax.scatter(x + rng.uniform(-0.15, 0.15, len(vals)), vals, s=22, alpha=0.7, color=color)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"usable ({len(u)})", f"unusable ({len(n)})"])
        ax.set_title(title)
        if len(u):
            cut, wrong, caught, sep = suggest(u, n, bad, args.max_wrong)
            ax.axhline(cut, color="k", ls="--", lw=1)
            print(f"{title:<38}{cut:>9.3f}{wrong:>24.1%}{caught:>12}/{len(n):<4}  {sep}")
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()