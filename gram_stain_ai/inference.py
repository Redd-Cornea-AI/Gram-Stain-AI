"""Inference helpers for trained DSMIL models."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch

from .datasets import FeatureBagDataset, infer_feature_size
from .models import build_mil_model


def load_thresholds(path: str | Path | None) -> list[float]:
    if path is None:
        return [0.5]
    values = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(values, dict):
        if "thresholds" in values:
            values = values["thresholds"]
        else:
            values = list(values.values())
    if not isinstance(values, list):
        values = [values]
    return [float(value) for value in values]


def discover_weight_files(path: str | Path) -> list[Path]:
    path = Path(path)
    if path.is_file():
        return [path]
    candidates = sorted(path.glob("fold_*.pth")) or sorted(path.glob("mil_weights_fold_*.pth")) or sorted(path.glob("*.pth"))
    if not candidates:
        raise FileNotFoundError(f"No .pth weights found in {path}")
    return candidates


def load_models(weights: str | Path, feature_size: int, num_classes: int, device: torch.device) -> list[torch.nn.Module]:
    models = []
    for weight_path in discover_weight_files(weights):
        model = build_mil_model(feature_size=feature_size, num_classes=num_classes)
        state = torch.load(weight_path, map_location=device)
        model.load_state_dict(state, strict=False)
        model.to(device).eval()
        models.append(model)
    return models


def predict(
    feature_manifest_csv: str | Path,
    weights: str | Path,
    output_csv: str | Path,
    thresholds: str | Path | None = None,
    num_classes: int = 1,
    feature_size: int | None = None,
) -> Path:
    dataset = FeatureBagDataset(feature_manifest_csv)
    feature_size = feature_size or infer_feature_size(feature_manifest_csv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_models(weights, feature_size, num_classes, device)
    threshold_values = load_thresholds(thresholds)
    threshold = threshold_values[0]

    rows = []
    with torch.no_grad():
        for item in dataset:
            features = item["features"].to(device)
            fold_scores = []
            for model in models:
                _, bag_logits, _, _ = model(features)
                fold_scores.append(float(torch.sigmoid(bag_logits).item()))
            score = sum(fold_scores) / len(fold_scores)
            rows.append(
                {
                    "slide_id": item["slide_id"],
                    "label": int(item["label"].item()),
                    "score": score,
                    "prediction": int(score >= threshold),
                    "threshold": threshold,
                }
            )

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)
    return output_csv
