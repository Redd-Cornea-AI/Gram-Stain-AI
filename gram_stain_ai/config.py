"""Configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    manifest_csv: str = "examples/synthetic_manifest.csv"
    output_dir: str = "outputs"
    tile_dir: str = "outputs/tiles"
    feature_dir: str = "outputs/features"
    artifact_dir: str = "outputs/artifacts"
    slide_id_col: str = "slide_id"
    slide_path_col: str = "slide_path"
    label_col: str = "label"
    split_col: str = "split"
    patient_id_col: str = "patient_id"


@dataclass
class AggregationConfig:
    enabled: bool = False
    group_col: str = "patient_id"
    label_strategy: str = "max"


@dataclass
class TilingConfig:
    levels: list[int] = field(default_factory=lambda: [0])
    tile_size: int = 224
    overlap: int = 0
    background_entropy_threshold: float = 7.0
    image_format: str = "jpeg"
    quality: int = 95
    max_tiles_per_slide: int | None = None


@dataclass
class FeatureConfig:
    mode: str = "simclr"
    batch_size: int = 32
    num_workers: int = 0
    backbone: str = "resnet18"
    norm_layer: str = "instance"
    device: str = "auto"
    simclr_weights: str | None = None
    simclr_weights_low: str | None = None
    simclr_weights_high: str | None = None
    clip_arch: str = "ViT-L/14"
    clip_weights: str | None = "BIOMEDICA/BMC_CLIP_CF"
    tree_fusion: str = "cat"


@dataclass
class ModelConfig:
    num_classes: int = 1
    feature_size: int = 512
    dropout_patch: float = 0.0
    dropout_node: float = 0.2
    nonlinear: bool = True


@dataclass
class TrainingConfig:
    lr: float = 1e-4
    weight_decay: float = 1e-3
    num_epochs: int = 50
    stop_epochs: int = 10
    validation_split: float = 0.2
    seed: int = 0
    average_instance_and_bag_loss: bool = True


@dataclass
class HeatmapConfig:
    attention_percentile: float = 50.0
    output_csv: str = "outputs/attention.csv"


@dataclass
class AppConfig:
    data: DataConfig = field(default_factory=DataConfig)
    aggregation: AggregationConfig = field(default_factory=AggregationConfig)
    tiling: TilingConfig = field(default_factory=TilingConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    heatmap: HeatmapConfig = field(default_factory=HeatmapConfig)


def _update_dataclass(instance: Any, values: dict[str, Any]) -> Any:
    for key, value in values.items():
        if not hasattr(instance, key):
            raise ValueError(f"Unknown config field: {key}")
        current = getattr(instance, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            _update_dataclass(current, value)
        else:
            setattr(instance, key, value)
    return instance


def load_config(path: str | Path | None) -> AppConfig:
    """Load a YAML config file into an :class:`AppConfig`."""

    config = AppConfig()
    if path is None:
        return config

    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        values = yaml.safe_load(handle) or {}
    if not isinstance(values, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return _update_dataclass(config, values)


def resolve_path(path: str | Path, base_dir: str | Path | None = None) -> Path:
    """Resolve a path relative to ``base_dir`` when it is not absolute."""

    path = Path(path)
    if path.is_absolute():
        return path
    if base_dir is None:
        return path.resolve()
    return (Path(base_dir) / path).resolve()
