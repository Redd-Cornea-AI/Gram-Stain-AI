# Gram-Stain-AI

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Weights](https://img.shields.io/badge/weights-v1.0.0-purple.svg)](https://github.com/Redd-Cornea-AI/Gram-Stain-AI/releases/tag/v1.0.0)

Gram-Stain-AI is a public, reusable framework for building whole-slide image (WSI) classifiers with dual-stream multiple instance learning (DSMIL). It grew out of our work on Gram-stained corneal scrapings, where the practical question was simple but difficult: can an AI system scan an entire smear, flag slides likely to contain bacteria, and point reviewers toward the regions that mattered most?

This repository is meant to be both a clean code release and a readable project home. If you only want the short version of the study, the summary below is the place to start. If you want to adapt the method, the rest of the README walks through the workflow: tiling slides, extracting SimCLR or BMCA-CLIP features, training DSMIL, running inference, and exporting attention scores.

## Project Summary

Gram stain microscopy can provide early evidence of bacterial keratitis, but full-slide review is time-consuming and can be difficult when organism burden is low, staining is variable, or artifacts mimic bacteria. In our submitted manuscript, we trained DSMIL models on Gram-stained corneal scraping WSI using paired 10x and 40x tiles and compared three feature strategies:

- domain-specific self-supervised SimCLR features
- pretrained biomedical BMCA-CLIP features
- combined SimCLR plus BMCA-CLIP features

The final analysis cohort included 648 patients with definitive bacteria-positive or bacteria-negative labels, split into a development set of 554 patients and an independent test set of 94 patients. On the independent test set, the combined model achieved 90.4% accuracy, 93.1% specificity, 94.4% negative predictive value, 78.3% precision, 81.8% sensitivity, 80.0% bacteria-positive F1-score, and 91.5% AUROC.

One of the most useful findings was not just that DSMIL worked, but that pretrained biomedical CLIP-style features were competitive with the combined model. That matters for small clinical AI teams: it suggests a lower-burden path to developing WSI triage tools without always needing weeks of domain-specific contrastive pretraining.

## What This Repository Provides

- A general DSMIL workflow for weakly supervised WSI classification.
- CLI commands for tiling, feature extraction, model training, prediction, and attention export.
- Configurable label schemas with optional patient-level aggregation.
- Example configs for generic WSI projects and Gram stain WSI.
- A primary public weights bundle distributed through GitHub Releases.
- Synthetic-only examples and tests, with no private patient data or manuscript lab notebook artifacts.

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

If this code is useful in your work, cite the manuscript associated with this repository. This implementation is based on PyTorch and adapted from the DSMIL-WSI repository by Bin Li et al. For reference, see the original DSMIL-WSI [repository](https://github.com/binli123/dsmil-wsi) and paper. See [docs/CITATION.md](docs/CITATION.md).
