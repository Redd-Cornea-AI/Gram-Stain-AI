"""Datasets for DSMIL training and inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def read_feature_csv(path: str | Path) -> tuple[torch.Tensor, list[str]]:
    df = pd.read_csv(path)
    tile_paths = df["tile_path"].astype(str).tolist() if "tile_path" in df.columns else [""] * len(df)
    numeric = df.drop(columns=[column for column in ["tile_path", "x", "y", "level"] if column in df.columns])
    numeric = numeric.apply(pd.to_numeric, errors="raise")
    return torch.tensor(numeric.to_numpy(dtype=np.float32)), tile_paths


class FeatureBagDataset(Dataset):
    """A bag dataset where each row points to one or more feature CSVs."""

    def __init__(self, manifest_csv: str | Path, split: str | None = None) -> None:
        df = pd.read_csv(manifest_csv)
        required = {"slide_id", "feature_path", "label", "split"}
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError(f"Feature manifest is missing columns: {missing}")
        if split is not None:
            df = df[df["split"].astype(str).str.lower() == split.lower()]
        self.df = df.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.df.iloc[index]
        paths = str(row["feature_path"]).split(";")
        feature_parts = []
        tile_paths: list[str] = []
        for path in paths:
            features, tiles = read_feature_csv(path)
            feature_parts.append(features)
            tile_paths.extend(tiles)
        features = torch.cat(feature_parts, dim=0)
        label = torch.tensor([float(row["label"])], dtype=torch.float32)
        return {
            "slide_id": str(row["slide_id"]),
            "features": features,
            "label": label,
            "tile_paths": tile_paths,
        }


def infer_feature_size(manifest_csv: str | Path) -> int:
    dataset = FeatureBagDataset(manifest_csv)
    if len(dataset) == 0:
        raise ValueError("Cannot infer feature size from an empty manifest.")
    return int(dataset[0]["features"].shape[1])
