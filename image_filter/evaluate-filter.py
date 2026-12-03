"""Apply a set of cutoffs to scored faces and compare against your labels.

Reads the scores from the results CSV (no need to rerun the filter), applies
the same rules as filter-faces-iter3.py, and reports:
  - usable faces wrongly dropped (target: 5% or less)
  - unusable faces wrongly kept
  - drops by reason
  - the face ids of each mistake

Usage:
    python evaluate-filter.py --results filter_results_new_cubes.csv --labels labels_full.csv --label-col keep \
        --blur-min 200 --brightness-min 47 --pct-dark-max 0.55 --contrast-min 50
Labels: 1 = usable, 0 = unusable.
"""
import argparse

import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--results", required=True)
p.add_argument("--labels", required=True)
p.add_argument("--label-col", default="keep")
p.add_argument("--blur-min", type=float, default=100.0)
p.add_argument("--brightness-min", type=float, default=50.0)
p.add_argument("--brightness-max", type=float, default=220.0)
p.add_argument("--pct-dark-max", type=float, default=0.5)
p.add_argument("--pct-bright-max", type=float, default=0.3)
p.add_argument("--contrast-min", type=float, default=50.0)
p.add_argument("--over-and", action="store_true",
               help="overexposed only if brightness AND % blown both exceed their cutoffs (default: either)")
p.add_argument("--show", type=int, default=40, help="max face ids to list per group")
args = p.parse_args()

res = pd.read_csv(args.results)
lab = pd.read_csv(args.labels)[["face_id", args.label_col]].dropna()
lab[args.label_col] = lab[args.label_col].astype(int)
d = res.merge(lab, on="face_id")
d = d.dropna(subset=["blur_score", "brightness_mean", "pct_dark", "pct_bright", "contrast"])

blur = d.blur_score < args.blur_min
is_dark = (d.brightness_mean < args.brightness_min) | (d.pct_dark > args.pct_dark_max)
dark = is_dark & (d.contrast < args.contrast_min)
hi_b = d.brightness_mean > args.brightness_max
hi_p = d.pct_bright > args.pct_bright_max
over = (hi_b & hi_p) if args.over_and else (hi_b | hi_p)
d["dropped"] = blur | dark | over
d["reason"] = [";".join(n for n, f in (("blur", b), ("dark", k), ("overexposed", o)) if f)
               for b, k, o in zip(blur, dark, over)]

usable = d[d[args.label_col] == 1]
unusable = d[d[args.label_col] == 0]
wrong_drop = usable[usable.dropped]
wrong_keep = unusable[~unusable.dropped]

print(f"Labeled faces: {len(d)} (usable {len(usable)}, unusable {len(unusable)})")
print(f"Cutoffs: blur<{args.blur_min}, bright<{args.brightness_min} or >{args.brightness_max}, "
      f"dark>{args.pct_dark_max} and contrast<{args.contrast_min}, blown>{args.pct_bright_max}\n")
print(f"Usable wrongly dropped : {len(wrong_drop)} / {len(usable)} = {len(wrong_drop)/max(len(usable),1):.1%}  (target <= 5%)")
print(f"Unusable wrongly kept  : {len(wrong_keep)} / {len(unusable)} = {len(wrong_keep)/max(len(unusable),1):.1%}")
print(f"Drops by reason (all labeled faces): blur {int(blur.sum())}, dark {int(dark.sum())}, overexposed {int(over.sum())}, any {int(d.dropped.sum())}")
multi = (d.reason.str.contains(";")).sum()
print(f"Faces with more than one drop reason: {int(multi)}")

cols = ["face_id", "reason", "blur_score", "brightness_mean", "pct_dark", "pct_bright", "contrast"]
if len(wrong_drop):
    print(f"\nUsable faces wrongly dropped:\n{wrong_drop[cols].head(args.show).to_string(index=False)}")
if len(wrong_keep):
    print(f"\nUnusable faces wrongly kept:\n{wrong_keep[cols].head(args.show).to_string(index=False)}")