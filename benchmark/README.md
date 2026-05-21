# Benchmark

Evaluate the pretrained building-attribute classifier on labeled CSVs.

| File | Role |
|------|------|
| `benchmark.py` | Main evaluation (`load_model`, `run_inference`, `compute_metrics`) |
| `baseline.py` | Alias of `benchmark.py` for backward compatibility |
| `visualize_results.py` | Confusion matrices and metric plots from JSON results |
| `building_labels_filtered.csv` | Primary ground-truth labels |
| `elsa_labels2.csv` | Alternate labeled set |

```bash
python benchmark/benchmark.py
```

Outputs `benchmark_results.json` and `benchmark_per_image.csv` in this directory.
