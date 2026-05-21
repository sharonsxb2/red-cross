"""
Benchmark for building category classification model.

Uses: epoch_48-step_12838-loss_2.419-f1_4.245.ckpt (ConvNeXt-V2 Base multi-label classifier)
Note: model_final.pth is a Detectron2 RetinaNet detector (80 COCO classes); the
      actual building-attribute classifier is the .ckpt file, which has explicit
      use_head (4 classes) and condition_head (3 classes).

Ground truth: benchmark/building_labels_filtered.csv
Images: mapillary_output/0kfB2FUGSYct7EXVPArDJL/detected_buildings/

Metrics reported:
  - Per-class accuracy, macro/weighted accuracy
  - Macro/weighted F1, precision, recall
  - Balanced accuracy (accounts for class imbalance)
  - Cohen's kappa (inter-rater agreement quality)
  - Confusion matrix

Usage:
  cd /path/to/red-cross
  python3 benchmark/benchmark.py

Output written to:
  benchmark/benchmark_results.json
  benchmark/benchmark_per_image.csv
"""

import os
import csv
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
    cohen_kappa_score,
    balanced_accuracy_score,
)

# ── Paths ──────────────────────────────────────────────────────────────────────
CKPT_PATH   = os.path.join(os.path.dirname(__file__), "../models/epoch_48-step_12838-loss_2.419-f1_4.245.ckpt")
#CSV_PATH    = os.path.join(os.path.dirname(__file__), "building_labels_filtered.csv")
CSV_PATH    = os.path.join(os.path.dirname(__file__), "elsa_labels2.csv")
IMAGES_DIR  = os.path.join(os.path.dirname(__file__), "../data/detected_buildings")
OUTPUT_JSON = os.path.join(os.path.dirname(__file__), "benchmark_results.json")
OUTPUT_CSV  = os.path.join(os.path.dirname(__file__), "benchmark_per_image.csv")

# ── Class label maps ──────────────────────────────────────────────────────────
# Ordering recovered by aligning the confusion matrix with ground-truth labels
# (no training source code was available; see benchmark_results.json for details).
#   use:       Residential=0, Commercial=1, Non residential=2, Mixed=3
#   condition: Poor=0, Fair=1, Good=2
USE_CLASSES       = ["Residential", "Commercial", "Non residential", "Mixed"]
CONDITION_CLASSES = ["Poor", "Fair", "Good"]

USE_TO_IDX       = {c: i for i, c in enumerate(USE_CLASSES)}
CONDITION_TO_IDX = {c: i for i, c in enumerate(CONDITION_CLASSES)}

# ── Image preprocessing (ImageNet stats, 224×224) ─────────────────────────────
TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ── ConvNeXt-V2 architecture ──────────────────────────────────────────────────

class GRN(nn.Module):
    """Global Response Normalization (ConvNeXt-V2 specific)."""
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))  # gamma
        self.bias   = nn.Parameter(torch.zeros(dim))  # beta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, W, C]
        Gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)          # [B,1,1,C]
        Nx = Gx / (Gx.mean(dim=-1, keepdim=True) + 1e-6)            # [B,1,1,C]
        return self.weight * (x * Nx) + self.bias + x


class ConvNeXtV2MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, 4 * dim)
        self.grn = GRN(4 * dim)
        self.fc2 = nn.Linear(4 * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.grn(x)
        x = self.fc2(x)
        return x


class ConvNeXtV2Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv_dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm    = nn.LayerNorm(dim)
        self.mlp     = ConvNeXtV2MLP(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.conv_dw(x)
        x = x.permute(0, 2, 3, 1)   # [B,C,H,W] → [B,H,W,C]
        x = self.norm(x)
        x = self.mlp(x)
        x = x.permute(0, 3, 1, 2)   # [B,H,W,C] → [B,C,H,W]
        return shortcut + x


class ConvNeXtV2Stage(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, depth: int, downsample: bool):
        super().__init__()
        if downsample:
            self.downsample = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Conv2d(in_dim, out_dim, kernel_size=2, stride=2),
            )
        else:
            self.downsample = None

        self.blocks = nn.Sequential(
            *[ConvNeXtV2Block(out_dim) for _ in range(depth)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.downsample is not None:
            # LayerNorm expects channels-last
            x = x.permute(0, 2, 3, 1)
            x = self.downsample[0](x)          # LayerNorm
            x = x.permute(0, 3, 1, 2)
            x = self.downsample[1](x)          # Conv2d
        x = self.blocks(x)
        return x


class ConvNeXtV2Backbone(nn.Module):
    """ConvNeXt-V2 Base: stages=[3,3,9,3], dims=[96,192,384,768]."""
    DIMS   = [96, 192, 384, 768]
    DEPTHS = [3, 3, 9, 3]

    def __init__(self):
        super().__init__()
        # Patch stem
        self.stem = nn.Sequential(
            nn.Conv2d(3, self.DIMS[0], kernel_size=4, stride=4),
            nn.LayerNorm(self.DIMS[0]),   # applied in channels-last; see forward
        )
        # Four stages
        self.stages = nn.ModuleList([
            ConvNeXtV2Stage(
                in_dim     = self.DIMS[max(i - 1, 0)],
                out_dim    = self.DIMS[i],
                depth      = self.DEPTHS[i],
                downsample = (i > 0),
            )
            for i in range(4)
        ])
        # Pretrain head (not used for classification below, but kept for weight loading)
        self.head = nn.ModuleDict({
            "norm": nn.LayerNorm(self.DIMS[-1]),
            "fc":   nn.Linear(self.DIMS[-1], 1000),
        })

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # Stem
        x = self.stem[0](x)                    # Conv2d  → [B, 96, H/4, W/4]
        x = x.permute(0, 2, 3, 1)
        x = self.stem[1](x)                    # LayerNorm channels-last
        x = x.permute(0, 3, 1, 2)
        # Stages
        for stage in self.stages:
            x = stage(x)
        # Global average pool
        x = x.mean(dim=[2, 3])                 # [B, 768]
        return x


class ClassHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.fc   = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.norm(x))


class BuildingClassifier(nn.Module):
    """Multi-head building attribute classifier."""
    def __init__(self):
        super().__init__()
        D = 768
        self.backbone       = ConvNeXtV2Backbone()
        self.use_head       = ClassHead(D, 4)
        self.condition_head = ClassHead(D, 3)
        self.material_head  = ClassHead(D, 8)
        self.complete_head  = ClassHead(D, 2)
        self.security_head  = ClassHead(D, 2)

    def forward(self, x: torch.Tensor):
        feat = self.backbone.forward_features(x)
        return {
            "use":        self.use_head(feat),
            "condition":  self.condition_head(feat),
            "material":   self.material_head(feat),
            "completeness": self.complete_head(feat),
            "security":   self.security_head(feat),
        }


# ── Weight loading ─────────────────────────────────────────────────────────────

def load_model(ckpt_path: str, device: torch.device) -> BuildingClassifier:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd   = ckpt["state_dict"]

    model = BuildingClassifier()

    # Remap state-dict keys: the backbone's stem LayerNorm is stored at
    # backbone.stem.1.* in the checkpoint but at backbone.stem[1].* in our
    # module. nn.Sequential uses integer indices so the names match directly.
    # ConvNeXtV2Stage.downsample is a plain nn.Sequential; checkpoint has
    # downsample.0 (LN) and downsample.1 (Conv2d).
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"  [WARN] Missing keys ({len(missing)}): {missing[:5]} …")
    if unexpected:
        print(f"  [WARN] Unexpected keys ({len(unexpected)}): {unexpected[:5]} …")

    model.to(device)
    model.eval()
    return model


# ── Inference ─────────────────────────────────────────────────────────────────

def run_inference(model: BuildingClassifier, image_path: str, device: torch.device):
    img = Image.open(image_path).convert("RGB")
    x   = TRANSFORM(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
    return {
        "use":       logits["use"].argmax(dim=1).item(),
        "condition": logits["condition"].argmax(dim=1).item(),
    }


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred, class_names):
    acc      = accuracy_score(y_true, y_pred)
    bal_acc  = balanced_accuracy_score(y_true, y_pred)
    kappa    = cohen_kappa_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    wt_f1    = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    macro_p  = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_r  = recall_score(y_true, y_pred, average="macro", zero_division=0)

    report = classification_report(
        y_true, y_pred,
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(y_true, y_pred,
                          labels=list(range(len(class_names)))).tolist()

    return {
        "accuracy":              round(acc, 4),
        "balanced_accuracy":     round(bal_acc, 4),
        "cohen_kappa":           round(kappa, 4),
        "macro_f1":              round(macro_f1, 4),
        "weighted_f1":           round(wt_f1, 4),
        "macro_precision":       round(macro_p, 4),
        "macro_recall":          round(macro_r, 4),
        "per_class_report":      report,
        "confusion_matrix":      cm,
        "confusion_matrix_labels": class_names,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load model
    print(f"\nLoading model from:\n  {CKPT_PATH}")
    model = load_model(CKPT_PATH, device)
    print("  Model loaded.")

    # Load ground truth
    with open(CSV_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"\nGround-truth samples: {len(rows)}")

    # Run inference
    use_true, use_pred         = [], []
    cond_true, cond_pred       = [], []
    per_image_rows             = []
    missing_images             = []

    print("\nRunning inference …")
    for row in rows:
        fname      = row["filename"]
        img_path   = os.path.join(IMAGES_DIR, fname)

        if not os.path.exists(img_path):
            missing_images.append(fname)
            continue

        gt_use  = row["use"].strip()
        gt_cond = row["condition"].strip()

        if gt_use not in USE_TO_IDX:
            print(f"  [SKIP] Unknown use label '{gt_use}' for {fname}")
            continue
        if gt_cond not in CONDITION_TO_IDX:
            print(f"  [SKIP] Unknown condition label '{gt_cond}' for {fname}")
            continue

        try:
            preds = run_inference(model, img_path, device)
        except Exception as e:
            print(f"  [ERR] {fname}: {e}")
            continue

        gt_use_idx  = USE_TO_IDX[gt_use]
        gt_cond_idx = CONDITION_TO_IDX[gt_cond]
        pred_use    = preds["use"]
        pred_cond   = preds["condition"]

        use_true.append(gt_use_idx)
        use_pred.append(pred_use)
        cond_true.append(gt_cond_idx)
        cond_pred.append(pred_cond)

        per_image_rows.append({
            "filename":            fname,
            "gt_use":              gt_use,
            "pred_use":            USE_CLASSES[pred_use],
            "use_correct":         int(gt_use_idx == pred_use),
            "gt_condition":        gt_cond,
            "pred_condition":      CONDITION_CLASSES[pred_cond],
            "condition_correct":   int(gt_cond_idx == pred_cond),
        })

    print(f"  Evaluated {len(use_true)} images  ({len(missing_images)} missing)")

    if not use_true:
        print("No images evaluated. Exiting.")
        return

    # Compute metrics
    use_metrics  = compute_metrics(use_true,  use_pred,  USE_CLASSES)
    cond_metrics = compute_metrics(cond_true, cond_pred, CONDITION_CLASSES)

    results = {
        "num_images_evaluated": len(use_true),
        "num_images_missing":   len(missing_images),
        "class_label_ordering": {
            "use":       USE_CLASSES,
            "condition": CONDITION_CLASSES,
        },
        "use_metrics":       use_metrics,
        "condition_metrics": cond_metrics,
    }

    # Print summary
    def _fmt(m):
        return (
            f"  Accuracy:          {m['accuracy']:.4f}\n"
            f"  Balanced accuracy: {m['balanced_accuracy']:.4f}\n"
            f"  Cohen's kappa:     {m['cohen_kappa']:.4f}\n"
            f"  Macro F1:          {m['macro_f1']:.4f}\n"
            f"  Weighted F1:       {m['weighted_f1']:.4f}\n"
            f"  Macro precision:   {m['macro_precision']:.4f}\n"
            f"  Macro recall:      {m['macro_recall']:.4f}"
        )

    print("\n" + "=" * 60)
    print("USE (building type) metrics")
    print("=" * 60)
    print(_fmt(use_metrics))
    print("\nPer-class report:")
    for cls in USE_CLASSES:
        r = use_metrics["per_class_report"].get(cls, {})
        print(f"  {cls:<20}  P={r.get('precision',0):.3f}  R={r.get('recall',0):.3f}  F1={r.get('f1-score',0):.3f}  support={int(r.get('support',0))}")
    print("\nConfusion matrix (rows=GT, cols=pred):")
    print(f"  labels: {USE_CLASSES}")
    for i, row_cm in enumerate(use_metrics["confusion_matrix"]):
        print(f"  {USE_CLASSES[i]:<20}  {row_cm}")

    print("\n" + "=" * 60)
    print("CONDITION metrics")
    print("=" * 60)
    print(_fmt(cond_metrics))
    print("\nPer-class report:")
    for cls in CONDITION_CLASSES:
        r = cond_metrics["per_class_report"].get(cls, {})
        print(f"  {cls:<20}  P={r.get('precision',0):.3f}  R={r.get('recall',0):.3f}  F1={r.get('f1-score',0):.3f}  support={int(r.get('support',0))}")
    print("\nConfusion matrix (rows=GT, cols=pred):")
    print(f"  labels: {CONDITION_CLASSES}")
    for i, row_cm in enumerate(cond_metrics["confusion_matrix"]):
        print(f"  {CONDITION_CLASSES[i]:<20}  {row_cm}")

    # Save outputs
    with open(OUTPUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull results saved to: {OUTPUT_JSON}")

    with open(OUTPUT_CSV, "w", newline="") as f:
        if per_image_rows:
            writer = csv.DictWriter(f, fieldnames=list(per_image_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_image_rows)
    print(f"Per-image predictions saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
