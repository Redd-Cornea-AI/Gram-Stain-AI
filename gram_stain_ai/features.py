"""Feature extraction from tiled WSI patches."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

from .config import FeatureConfig
from .models.dsmil import IClassifier


class PatchDataset(Dataset):
    def __init__(self, image_paths: Iterable[str | Path], transform: transforms.Compose | None = None) -> None:
        self.image_paths = [str(path) for path in image_paths]
        self.transform = transform or transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        path = self.image_paths[index]
        image = Image.open(path).convert("RGB")
        return self.transform(image), path


def get_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _build_resnet(backbone: str, norm_layer: str) -> tuple[nn.Module, int]:
    norm = nn.InstanceNorm2d if norm_layer == "instance" else nn.BatchNorm2d
    if backbone == "resnet18":
        resnet = models.resnet18(weights=None, norm_layer=norm)
        feature_size = 512
    elif backbone == "resnet34":
        resnet = models.resnet34(weights=None, norm_layer=norm)
        feature_size = 512
    elif backbone == "resnet50":
        resnet = models.resnet50(weights=None, norm_layer=norm)
        feature_size = 2048
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    resnet.fc = nn.Identity()
    return resnet, feature_size


def load_state_dict_flexible(module: nn.Module, weights_path: str | Path) -> None:
    state = torch.load(weights_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = OrderedDict((key.replace("module.", ""), value) for key, value in state.items())
    module.load_state_dict(state, strict=False)


def build_simclr_encoder(config: FeatureConfig, weights_path: str | None = None) -> tuple[IClassifier, int]:
    resnet, feature_size = _build_resnet(config.backbone, config.norm_layer)
    encoder = IClassifier(resnet, feature_size=feature_size, output_class=1)
    if weights_path:
        load_state_dict_flexible(encoder, weights_path)
    return encoder, feature_size


def _download_hf_file(model_id: str) -> str:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("Install the 'clip' extra to download Hugging Face CLIP weights.") from exc
    return hf_hub_download(repo_id=model_id, filename="BMC_CLIP_CF.pt")


def load_clip_model(config: FeatureConfig, device: torch.device):
    try:
        import clip
    except ImportError as exc:
        raise RuntimeError("Install the 'clip' extra to use CLIP features.") from exc

    model, preprocess = clip.load(config.clip_arch, device=str(device))
    weights = config.clip_weights
    if weights and weights != config.clip_arch:
        weights_path = _download_hf_file(weights) if "/" in weights and not Path(weights).exists() else weights
        state = torch.load(weights_path, map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        state = {key.replace("module.", ""): value for key, value in state.items()}
        model.load_state_dict(state, strict=False)
    model.eval()
    return model, preprocess


def extract_patch_features(
    patch_paths: list[str | Path],
    config: FeatureConfig,
    output_csv: str | Path,
) -> int:
    """Extract features for one bag of patches and write a feature CSV.

    The output CSV includes ``tile_path`` followed by numeric feature columns.
    """

    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if not patch_paths:
        raise ValueError(f"No patch paths supplied for feature extraction: {output_csv}")

    device = get_device(config.device)
    mode = config.mode.lower()
    if mode not in {"simclr", "clip", "combined"}:
        raise ValueError("features.mode must be one of: simclr, clip, combined")

    simclr_model = None
    simclr_size = 0
    if mode in {"simclr", "combined"}:
        simclr_model, simclr_size = build_simclr_encoder(config, config.simclr_weights)
        simclr_model.to(device).eval()

    clip_model = None
    clip_preprocess = None
    if mode in {"clip", "combined"}:
        clip_model, clip_preprocess = load_clip_model(config, device)

    transform = clip_preprocess if mode == "clip" else transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    loader = DataLoader(
        PatchDataset(patch_paths, transform=transform),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )

    all_rows: list[dict[str, object]] = []
    feature_size = 0
    with torch.no_grad():
        for batch, paths in loader:
            batch = batch.to(device)
            arrays = []
            if simclr_model is not None:
                feats, _ = simclr_model(batch)
                arrays.append(feats.cpu().numpy())
            if clip_model is not None:
                clip_feats = clip_model.encode_image(batch)
                arrays.append(clip_feats.float().cpu().numpy())
            features = np.concatenate(arrays, axis=1) if len(arrays) > 1 else arrays[0]
            feature_size = int(features.shape[1])
            for path, row in zip(paths, features, strict=True):
                record = {"tile_path": path}
                record.update({f"f{i}": float(value) for i, value in enumerate(row)})
                all_rows.append(record)

    pd.DataFrame(all_rows).to_csv(output_csv, index=False)
    return feature_size or simclr_size


def extract_manifest_features(
    slide_manifest: pd.DataFrame,
    tile_root: str | Path,
    feature_root: str | Path,
    config: FeatureConfig,
) -> tuple[pd.DataFrame, int]:
    """Extract features for every slide in a standardized manifest."""

    tile_root = Path(tile_root)
    feature_root = Path(feature_root)
    rows: list[dict[str, object]] = []
    feature_size = 0
    for row in tqdm(slide_manifest.itertuples(index=False), total=len(slide_manifest), desc="features"):
        slide_tile_dir = tile_root / str(row.slide_id)
        patch_paths = sorted(slide_tile_dir.rglob("*.jpg")) + sorted(slide_tile_dir.rglob("*.jpeg")) + sorted(slide_tile_dir.rglob("*.png"))
        if not patch_paths:
            raise FileNotFoundError(f"No tiles found for slide_id={row.slide_id} under {slide_tile_dir}")
        output_csv = feature_root / f"{row.slide_id}.csv"
        feature_size = extract_patch_features(patch_paths, config, output_csv)
        rows.append(
            {
                "slide_id": row.slide_id,
                "feature_path": str(output_csv),
                "label": int(row.label),
                "split": row.split,
                "patient_id": row.patient_id,
            }
        )
    return pd.DataFrame(rows), feature_size
