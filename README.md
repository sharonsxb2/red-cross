# Red Cross — Building Detection & Attribute Classification

Street-view building detection (Grounding DINO / YOLO) and fine-tuning pipelines for building **use** and **condition** labels.

## Repository layout

```
red-cross/
├── building_detection/     # DINO zero-shot detector, YOLO notebooks
├── benchmark/              # Evaluation scripts and label CSVs
├── data/                   # Cropped building images (see data/README.md)
├── models/                 # Pretrained classifier checkpoint (see models/README.md)
├── finetune/               # Fine-tuning and experiment scripts
├── data_collection/        # Mapillary image download notebooks
├── test_images/            # Sample images for quick detection tests
└── requirements.txt
```

## Quick start — building detection

```bash
pip install -r requirements.txt
python test_images.py
```

Uses `building_detection/building_detector_dino.py` (Grounding DINO). Results are written to `detection_results/`.

## Quick start — benchmark & fine-tuning

1. Copy or symlink the pretrained checkpoint into `models/` (instructions in `models/README.md`).
2. Place detected building crops under `data/detected_buildings/` (instructions in `data/README.md`).
3. Run evaluation or training from the repo root:

```bash
python benchmark/benchmark.py
python finetune/self_supervised_distillation.py --repo-root . --image-dir data/detected_buildings
```

See `finetune/README.md` for all training scripts.

## Large files

| Path | In git? |
|------|---------|
| `models/*.ckpt` | No — gitignored (~323 MB); copy manually |
| `data/detected_buildings/` | No — gitignored; download or symlink |
| `finetune/outputs/` | No — training artifacts |

## Citation

- [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)
- [HuggingFace Transformers](https://huggingface.co/transformers)
