# Gram-Stain-AI

Reusable tools for whole-slide image classification with dual-stream multiple instance learning (DSMIL). The repository is framed as a general WSI framework: a slide is tiled into patches, patch features are extracted with SimCLR, CLIP, or combined encoders, and DSMIL learns a slide-level classifier from weak labels while exporting tile-level attention scores.

This code accompanies our corneal Gram stain AI work, but it is intentionally dataset-agnostic. It does not include raw slides, patient-level labels, derived feature tensors, manuscript prediction tables, or private experiment logs.

## Installation

```bash
git clone https://github.com/Redd-Cornea-AI/Gram-Stain-AI.git
cd Gram-Stain-AI
python -m pip install -e ".[dev,wsi]"
```

For CLIP or BMCA-CLIP feature extraction:

```bash
python -m pip install -e ".[clip]"
```

BMCA-CLIP weights are not redistributed in this repository. The default config points users to the public Hugging Face model: <https://huggingface.co/BIOMEDICA/BMC_CLIP_CF>.

## Manifest Format

Input labels are supplied as a CSV with:

```text
slide_id,slide_path,label,split,patient_id
```

`patient_id` is optional. If patient-level aggregation is enabled, labels are aggregated by `patient_id` using positive-precedence max labeling. See [docs/DATA_SCHEMA.md](docs/DATA_SCHEMA.md).

## CLI Workflow

Tile slides:

```bash
gram-stain-ai tile --config configs/generic_wsi.yaml
```

Extract tile features:

```bash
gram-stain-ai extract-features --config configs/generic_wsi.yaml
```

Train DSMIL from a feature manifest:

```bash
gram-stain-ai train \
  --config configs/generic_wsi.yaml \
  --features outputs/features/feature_manifest.csv \
  --output-dir outputs/artifacts/primary
```

Predict with a trained model or fold ensemble:

```bash
gram-stain-ai predict \
  --config configs/generic_wsi.yaml \
  --features outputs/features/feature_manifest.csv \
  --weights outputs/artifacts/primary/model.pth \
  --thresholds outputs/artifacts/primary/thresholds.json \
  --output outputs/predictions.csv
```

Export DSMIL attention scores for one feature CSV:

```bash
gram-stain-ai heatmap \
  --config configs/generic_wsi.yaml \
  --features outputs/features/example_slide.csv \
  --weights outputs/artifacts/primary/model.pth \
  --output outputs/attention/example_slide_attention.csv
```

## Weights

The public weights are distributed as GitHub Release assets rather than committed to Git. See [docs/WEIGHTS.md](docs/WEIGHTS.md) for the expected archive layout and how to use it.

## Scope and Limitations

This repository is for research and development. It is not a medical device and is not intended for clinical use without independent validation, regulatory review, and local quality assurance. See [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Citation

If this code is useful in your work, cite the manuscript associated with this repository and the original DSMIL work by Li, Li, and Eliceiri. See [docs/CITATION.md](docs/CITATION.md).
