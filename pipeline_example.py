#!/usr/bin/env python
"""
Building Classification Pipeline
=================================
End-to-end pipeline for classifying street-level building images by use and
condition using a two-stage approach:

  Stage 1 — Building detection (Grounding DINO)
      A finetuned Grounding DINO model filters out non-building images.
      Only images where DINO detects a building above the confidence threshold
      are passed to Stage 2.

  Stage 2 — Attribute classification (ConvNeXt-V2)
      Two separately trained checkpoints run on each confirmed building image:
        - use_model      → building use  (Residential / Commercial / Non residential / Mixed)
        - cond_model     → condition     (Poor / Fair / Good)

Input directory layout expected:
    MAPILLARY_OUTPUT_DIR/
        {sequence_id}/
            detected_buildings/
                *.jpg

Output:
    OUTPUT_CSV — one row per classified image with columns:
        image_path, use, condition

Usage:
    python pipeline_example.py

Configuration:
    Edit the paths in the Configuration section below before running.
    MAPILLARY_OUTPUT_DIR        — root directory containing sequence subfolders
    FINETUNED_DINO_PATH         — HuggingFace-format directory of the finetuned DINO model
    FILTER_BALANCED_CKPT        — checkpoint for use classification
    WEIGHTED_LINEAR_REINIT_CKPT — checkpoint for condition classification
    USE_CLASSES / CONDITION_CLASSES / TRANSFORM — adjust to match your model's training setup
    BuildingClassifier          — import your model class in the imports section
"""
import os
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
from your_classifier_module import BuildingClassifier  # replace with your model class

# ── Configuration ──────────────────────────────────────────────────────────────

BUILDING_CONFIDENCE_THRESHOLD = 0.40 # Note: we found this threshold was most accurate at detecting building in our particular dataset (Medan)
DINO_TEXT_PROMPT = "building ."

MAPILLARY_OUTPUT_DIR       = "output_dir"
FINETUNED_DINO_PATH        = "example/finetuned/dino/path"

FILTER_BALANCED_CKPT        = "example/path/to/filter_balanced/uncert_guided_best.pt"
WEIGHTED_LINEAR_REINIT_CKPT = "example/path/to/weighted_linear_reinit/uncert_guided_best.pt"
OUTPUT_CSV                  = "example/path/to/pipeline_results.csv"

USE_CLASSES       = ["Residential", "Commercial", "Non residential", "Mixed"]
CONDITION_CLASSES = ["Poor", "Fair", "Good"]
TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ── 1. Gather images ──────────────────────────────────────────────────────────

sequences = sorted([
    d for d in Path(MAPILLARY_OUTPUT_DIR).iterdir()
    if d.is_dir() and (d / "detected_buildings").exists()
])
print(f"Sequences: {len(sequences)}")

image_paths = sorted([
    str(p)
    for seq in sequences
    for p in (seq / "detected_buildings").glob("*.jpg")
])
print(f"Found {len(image_paths)} images")

# ── 2. Load DINO building detector ────────────────────────────────────────────

print(f"Loading DINO from: {FINETUNED_DINO_PATH}")

dino_processor = AutoProcessor.from_pretrained(FINETUNED_DINO_PATH)
dino_model = (
    AutoModelForZeroShotObjectDetection.from_pretrained(FINETUNED_DINO_PATH)
    .to(DEVICE)
    .eval()
)
print("DINO loaded.")

# ── 3. Filter images — keep only confirmed buildings ──────────────────────────

def is_building(image_path: str, threshold: float = BUILDING_CONFIDENCE_THRESHOLD) -> bool:
    image = Image.open(image_path).convert("RGB")
    inputs = dino_processor(
        images=image,
        text=DINO_TEXT_PROMPT,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.no_grad():
        outputs = dino_model(**inputs)

    results = dino_processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=threshold,
        target_sizes=[image.size[::-1]],
    )
    return len(results[0]["scores"]) > 0


confirmed_buildings = []
skipped = 0

for path in tqdm(image_paths, desc="DINO building check"):
    try:
        if is_building(path):
            confirmed_buildings.append(path)
        else:
            skipped += 1
    except Exception as e:
        print(f"[WARN] {path}: {e}")
        skipped += 1

print(f"\nPassed: {len(confirmed_buildings)}  |  Filtered out: {skipped}")

# ── 4. Load building attribute models ─────────────────────────────────────────

print("Use classes:      ", USE_CLASSES)
print("Condition classes:", CONDITION_CLASSES)


def load_classifier(ckpt_path: str) -> BuildingClassifier:
    ckpt  = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt)
    model = BuildingClassifier()
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  [WARN] Missing keys ({len(missing)}): {missing[:3]} ...")
    if unexpected:
        print(f"  [WARN] Unexpected keys ({len(unexpected)}): {unexpected[:3]} ...")
    return model.to(DEVICE).eval()


print("Loading filter_balanced model (use classification) ...")
use_model = load_classifier(FILTER_BALANCED_CKPT)
print("Loading weighted_linear_reinit model (condition classification) ...")
cond_model = load_classifier(WEIGHTED_LINEAR_REINIT_CKPT)
print("Both models loaded.")

# ── 5. Run classification on confirmed buildings ───────────────────────────────

def classify_image(path: str):
    image = Image.open(path).convert("RGB")
    x = TRANSFORM(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        use_logits  = use_model(x)["use"]
        cond_logits = cond_model(x)["condition"]

    use_label  = USE_CLASSES[use_logits.argmax(dim=1).item()]
    cond_label = CONDITION_CLASSES[cond_logits.argmax(dim=1).item()]
    return use_label, cond_label


records = []
for path in tqdm(confirmed_buildings, desc="Classifying"):
    try:
        use_label, cond_label = classify_image(path)
        records.append({"image_path": path, "use": use_label, "condition": cond_label})
    except Exception as e:
        print(f"[WARN] {path}: {e}")

print(f"Classified {len(records)} images.")

# ── 6. Save results ───────────────────────────────────────────────────────────

df = pd.DataFrame(records, columns=["image_path", "use", "condition"])
df.to_csv(OUTPUT_CSV, index=False)
print(f"Saved {len(df)} rows to {OUTPUT_CSV}")

print("\nUse distribution:")
print(df["use"].value_counts().to_string())
print("\nCondition distribution:")
print(df["condition"].value_counts().to_string())
