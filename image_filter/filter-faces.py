"""Stage 2B quality filter, iteration 3 (blur + brightness) for cube faces.

All four changes vs. the first-pass filter:
  1. Resize every face to a fixed size before scoring, so cutoffs still
     work if image resolution changes.
  2. Crop to the middle of the face before scoring blur (drop sky + road).
  3. Score blur by region: split the crop into a grid and use a high
     percentile of the tile scores instead of the whole-image variance.
  4. Darkness check looks at detail: a face is only dropped as "dark" if it
     is both dark AND low-contrast, so shaded faces with visible detail stay.

Brightness and contrast are computed on the full (resized) face.

Input : folder of <image_id>_<side>.jpg files
Output: CSV with one row per face: scores, kept, drop_reason

Usage:
    python filter-faces-iter3.py --images cubes --out filter_results_iter3.csv
    python filter-faces-iter3.py --images cubes --out filter_results_old.csv --old

All thresholds are PLACEHOLDERS. Tune them against your hand labels.
"""
import argparse
import csv
import os

import cv2
import numpy as np


def blur_score_old(gray):
    """Variance of the Laplacian on the whole face. Higher = sharper."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def crop_middle(gray, top_frac=0.10, bottom_frac=0.20):
    """Drop the top (sky) and bottom (road/motorbike) strips."""
    h = gray.shape[0]
    return gray[int(h * top_frac): int(h * (1 - bottom_frac)), :]


def blur_score_tiled(gray, grid=4, percentile=90):
    """Laplacian variance per tile of a grid x grid split, then a high
    percentile across tiles. A sharp building next to a plain wall still
    scores as sharp because only the sharpest tiles count."""
    h, w = gray.shape
    th, tw = h // grid, w // grid
    scores = []
    for r in range(grid):
        for c in range(grid):
            tile = gray[r * th:(r + 1) * th, c * tw:(c + 1) * tw]
            scores.append(cv2.Laplacian(tile, cv2.CV_64F).var())
    return float(np.percentile(scores, percentile))


def brightness_stats(gray, dark_cutoff=40, bright_cutoff=235):
    """Mean brightness plus fraction of very dark and blown-out pixels."""
    return (
        float(gray.mean()),
        float((gray < dark_cutoff).mean()),
        float((gray > bright_cutoff).mean()),
        
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", required=True)
    p.add_argument("--out", default="filter_results_iter3.csv")
    p.add_argument("--old", action="store_true",
                   help="use the original whole-image blur score, no resize (for comparison)")
    p.add_argument("--size", type=int, default=512,
                   help="faces are resized to size x size before scoring")
    p.add_argument("--top-crop", type=float, default=0.10)
    p.add_argument("--bottom-crop", type=float, default=0.20)
    p.add_argument("--grid", type=int, default=4)
    p.add_argument("--percentile", type=float, default=90)
    # Placeholder thresholds
    '''
    p.add_argument("--blur-min", type=float, default=100.0)
    p.add_argument("--brightness-min", type=float, default=50.0)
    p.add_argument("--brightness-max", type=float, default=220.0)
    p.add_argument("--pct-dark-max", type=float, default=0.5)
    p.add_argument("--pct-bright-max", type=float, default=0.3)
    p.add_argument("--contrast-min", type=float, default=50.0,
                   help="a dark face is only dropped if its grayscale std is below this")
    '''
    p.add_argument("--blur-min", type=float, default=200.0)
    p.add_argument("--brightness-min", type=float, default=47.0)
    p.add_argument("--brightness-max", type=float, default=165.0)
    p.add_argument("--pct-dark-max", type=float, default=0.55)
    p.add_argument("--pct-bright-max", type=float, default=0.25)
    p.add_argument("--contrast-min", type=float, default=50.0)
    args = p.parse_args()

    face_ids = sorted(
        os.path.splitext(fn)[0]
        for fn in os.listdir(args.images)
        if fn.lower().endswith(".jpg")
    )
    mode = "old" if args.old else "new"
    print(f"Found {len(face_ids)} faces in {args.images} (blur mode: {mode})")

    fields = ["face_id", "image_id", "side", "blur_score", "brightness_mean",
              "pct_dark", "pct_bright", "contrast", "kept", "drop_reason"]

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()

        for face_id in face_ids:
            # "12345_left" -> image_id "12345", side "left"
            image_id, _, side = face_id.rpartition("_")

            path = os.path.join(args.images, f"{face_id}.jpg")
            img = cv2.imread(path)
            if img is None:
                w.writerow({"face_id": face_id, "image_id": image_id, "side": side,
                            "kept": False, "drop_reason": "unreadable"})
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if not args.old:
                gray = cv2.resize(gray, (args.size, args.size),
                                  interpolation=cv2.INTER_AREA)

            # Blur: old = whole face; new = middle crop + tiles
            if args.old:
                blur = blur_score_old(gray)
            else:
                middle = crop_middle(gray, args.top_crop, args.bottom_crop)
                blur = blur_score_tiled(middle, args.grid, args.percentile)

            # Brightness and contrast stay on the full (resized) face
            mean_b, pct_dark, pct_bright = brightness_stats(gray)

            '''
            mean_b, pct_dark, _ = brightness_stats(gray)
            h = gray.shape[0]
            _, _, pct_bright = brightness_stats(gray[int(h * 0.4):, :])
            contrast = float(gray.std())
            '''
            contrast = float(gray.std())

            reasons = []
            if blur < args.blur_min:
                reasons.append("blur")
            # Dark only if dark AND low-contrast (shaded faces with detail are kept)
            is_dark = mean_b < args.brightness_min or pct_dark > args.pct_dark_max
            if is_dark and contrast < args.contrast_min:
                reasons.append("dark")
            if mean_b > args.brightness_max or pct_bright > args.pct_bright_max:
                reasons.append("overexposed")

            w.writerow({
                "face_id": face_id,
                "image_id": image_id,
                "side": side,
                "blur_score": round(blur, 2),
                "brightness_mean": round(mean_b, 2),
                "pct_dark": round(pct_dark, 4),
                "pct_bright": round(pct_bright, 4),
                "contrast": round(contrast, 1),
                "kept": not reasons,
                "drop_reason": ";".join(reasons),
            })

    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()


    