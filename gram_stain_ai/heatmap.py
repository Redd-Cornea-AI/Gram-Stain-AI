"""Attention export for DSMIL predictions."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from .datasets import read_feature_csv
from .inference import load_models


def export_attention(
    feature_csv: str | Path,
    weights: str | Path,
    output_csv: str | Path,
    feature_size: int | None = None,
    num_classes: int = 1,
) -> Path:
    features, tile_paths = read_feature_csv(feature_csv)
    feature_size = feature_size or int(features.shape[1])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_models(weights, feature_size, num_classes, device)
    features = features.to(device)

    attentions = []
    scores = []
    with torch.no_grad():
        for model in models:
            _, bag_logits, attention, _ = model(features)
            attentions.append(attention[:, 0].detach().cpu())
            scores.append(float(torch.sigmoid(bag_logits).item()))
    attention_mean = torch.stack(attentions, dim=0).mean(dim=0).numpy()
    df = pd.DataFrame({"tile_path": tile_paths, "attention": attention_mean})
    df["bag_score"] = sum(scores) / len(scores)
    df = df.sort_values("attention", ascending=False)

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return output_csv
