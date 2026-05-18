"""DSMIL training utilities."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from torch import nn
from tqdm import tqdm

from .config import AppConfig
from .datasets import FeatureBagDataset, infer_feature_size
from .models import build_mil_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dropout_instances(features: torch.Tensor, dropout: float) -> torch.Tensor:
    if dropout <= 0 or features.shape[0] <= 1:
        return features
    keep = torch.rand(features.shape[0], device=features.device) > dropout
    if not bool(keep.any()):
        keep[torch.randint(0, features.shape[0], (1,), device=features.device)] = True
    return features[keep]


def binary_loss(
    instance_logits: torch.Tensor,
    bag_logits: torch.Tensor,
    label: torch.Tensor,
    criterion: nn.Module,
    average_instance_and_bag_loss: bool = True,
) -> torch.Tensor:
    label = label.view(1, -1)
    bag_loss = criterion(bag_logits, label)
    if not average_instance_and_bag_loss:
        return bag_loss
    max_logits = instance_logits.max(dim=0).values.view(1, -1)
    return 0.5 * bag_loss + 0.5 * criterion(max_logits, label)


def evaluate(model: nn.Module, dataset: FeatureBagDataset, device: torch.device) -> dict[str, object]:
    model.eval()
    labels: list[int] = []
    scores: list[float] = []
    losses: list[float] = []
    criterion = nn.BCEWithLogitsLoss()
    with torch.no_grad():
        for item in dataset:
            features = item["features"].to(device)
            label = item["label"].to(device)
            instance_logits, bag_logits, _, _ = model(features)
            loss = binary_loss(instance_logits, bag_logits, label, criterion)
            prob = torch.sigmoid(bag_logits).item()
            labels.append(int(label.item()))
            scores.append(float(prob))
            losses.append(float(loss.item()))
    auc = None
    threshold = 0.5
    if len(set(labels)) > 1:
        auc = float(roc_auc_score(labels, scores))
        fpr, tpr, thresholds = roc_curve(labels, scores)
        j = tpr - fpr
        threshold = float(thresholds[int(np.argmax(j))])
    return {"loss": float(np.mean(losses)) if losses else None, "auc": auc, "threshold": threshold, "labels": labels, "scores": scores}


def _split_feature_manifest(manifest_csv: str | Path, config: AppConfig) -> tuple[Path, Path]:
    import pandas as pd

    manifest_csv = Path(manifest_csv)
    df = pd.read_csv(manifest_csv)
    splits = set(df["split"].astype(str).str.lower())
    if {"train", "val"} <= splits:
        return manifest_csv, manifest_csv
    training_source = df[df["split"].astype(str).str.lower() == "train"].copy()
    if training_source.empty:
        training_source = df.copy()
    train_df, val_df = train_test_split(
        training_source,
        test_size=config.training.validation_split,
        random_state=config.training.seed,
        stratify=training_source["label"] if training_source["label"].nunique() > 1 else None,
    )
    split_dir = Path(config.data.artifact_dir)
    split_dir.mkdir(parents=True, exist_ok=True)
    train_path = split_dir / "train_manifest.csv"
    val_path = split_dir / "val_manifest.csv"
    train_df.assign(split="train").to_csv(train_path, index=False)
    val_df.assign(split="val").to_csv(val_path, index=False)
    return train_path, val_path


def train_model(feature_manifest_csv: str | Path, config: AppConfig, output_dir: str | Path | None = None) -> dict[str, object]:
    """Train a DSMIL model from a feature manifest."""

    set_seed(config.training.seed)
    output_dir = Path(output_dir or config.data.artifact_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_manifest, val_manifest = _split_feature_manifest(feature_manifest_csv, config)

    feature_size = config.model.feature_size or infer_feature_size(feature_manifest_csv)
    if config.model.feature_size != feature_size:
        config.model.feature_size = feature_size

    train_dataset = FeatureBagDataset(train_manifest, split="train")
    val_dataset = FeatureBagDataset(val_manifest, split="val")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_mil_model(
        feature_size=feature_size,
        num_classes=config.model.num_classes,
        dropout_node=config.model.dropout_node,
        nonlinear=config.model.nonlinear,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.lr, weight_decay=config.training.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    best_auc = -1.0
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in tqdm(range(config.training.num_epochs), desc="train"):
        model.train()
        losses = []
        indices = list(range(len(train_dataset)))
        random.shuffle(indices)
        for index in indices:
            item = train_dataset[index]
            features = dropout_instances(item["features"].to(device), config.model.dropout_patch)
            label = item["label"].to(device)
            optimizer.zero_grad()
            instance_logits, bag_logits, _, _ = model(features)
            loss = binary_loss(
                instance_logits,
                bag_logits,
                label,
                criterion,
                average_instance_and_bag_loss=config.training.average_instance_and_bag_loss,
            )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        metrics = evaluate(model, val_dataset, device) if len(val_dataset) else {"auc": None, "loss": None, "threshold": 0.5}
        score = metrics["auc"] if metrics["auc"] is not None else -metrics["loss"]
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_loss": metrics["loss"], "val_auc": metrics["auc"]})
        if score is not None and score > best_auc:
            best_auc = float(score)
            best_epoch = epoch + 1
            best_state = {key: value.cpu() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= config.training.stop_epochs:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    final_metrics = evaluate(model, val_dataset, device) if len(val_dataset) else {"threshold": 0.5, "auc": None, "loss": None}
    model_path = output_dir / "model.pth"
    thresholds_path = output_dir / "thresholds.json"
    summary_path = output_dir / "training_summary.json"
    torch.save(model.state_dict(), model_path)
    thresholds_path.write_text(json.dumps([final_metrics["threshold"]], indent=2), encoding="utf-8")
    summary = {
        "model_path": str(model_path),
        "thresholds_path": str(thresholds_path),
        "feature_size": feature_size,
        "best_epoch": best_epoch,
        "best_validation_auc": final_metrics["auc"],
        "history": history,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
