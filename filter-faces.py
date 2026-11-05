"""Stage 2B: first-pass quality filter (blur + brightness) for cube faces.

Input : folder of <image_id>_left.jpg / <image_id>_right.jpg files
Output: CSV with one row per face: scores, kept, drop_reason

Usage:
    python filter-faces.py --images cubes --out filter_results_cubes.csv

All thresholds below are PLACEHOLDERS. Tune them against your hand labels.
"""
import argparse
import csv
import os

import cv2


def blur_score(gray):
    """Variance of the Laplacian on the whole face. Higher = sharper."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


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
    p.add_argument("--out", default="filter_results_cubes.csv")
    # Placeholder thresholds
    p.add_argument("--blur-min", type=float, default=100.0)
    p.add_argument("--brightness-min", type=float, default=50.0)
    p.add_argument("--brightness-max", type=float, default=220.0)
    p.add_argument("--pct-dark-max", type=float, default=0.5)
    p.add_argument("--pct-bright-max", type=float, default=0.3)
    args = p.parse_args()

    face_ids = sorted(
        os.path.splitext(fn)[0]
        for fn in os.listdir(args.images)
        if fn.lower().endswith(".jpg")
    )
    
    print(f"Found {len(face_ids)} faces in {args.images}")

    fields = ["face_id", "image_id", "side", "blur_score", "brightness_mean",
              "pct_dark", "pct_bright", "kept", "drop_reason"]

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
            blur = blur_score(gray)
            mean_b, pct_dark, pct_bright = brightness_stats(gray)

            reasons = []
            if blur < args.blur_min:
                reasons.append("blur")
            if mean_b < args.brightness_min or pct_dark > args.pct_dark_max:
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
                "kept": not reasons,
                "drop_reason": ";".join(reasons),
            })

    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()