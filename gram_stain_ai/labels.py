"""Manifest parsing and label aggregation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import AggregationConfig, DataConfig


STANDARD_COLUMNS = ["slide_id", "slide_path", "label", "split", "patient_id"]


def load_slide_manifest(path: str | Path, data: DataConfig, aggregation: AggregationConfig | None = None) -> pd.DataFrame:
    """Load a slide-level manifest and return standardized columns.

    Required input columns are configurable but standardize to:
    ``slide_id``, ``slide_path``, ``label``, ``split``, and optional
    ``patient_id``.
    """

    df = pd.read_csv(path)
    required = {
        "slide_id": data.slide_id_col,
        "slide_path": data.slide_path_col,
        "label": data.label_col,
        "split": data.split_col,
    }
    missing = [source for source in required.values() if source not in df.columns]
    if missing:
        raise ValueError(f"Manifest is missing required columns: {missing}")

    out = pd.DataFrame({target: df[source] for target, source in required.items()})
    if data.patient_id_col in df.columns:
        out["patient_id"] = df[data.patient_id_col]
    else:
        out["patient_id"] = out["slide_id"]

    out["slide_id"] = out["slide_id"].astype(str)
    out["patient_id"] = out["patient_id"].astype(str)
    out["split"] = out["split"].astype(str).str.lower()
    out["label"] = pd.to_numeric(out["label"], errors="raise").astype(int)

    if out[["slide_id", "slide_path", "split"]].isna().any().any():
        raise ValueError("Manifest contains missing slide_id, slide_path, or split values.")

    if aggregation and aggregation.enabled:
        out = aggregate_manifest(out, aggregation)
    return out[STANDARD_COLUMNS]


def aggregate_manifest(df: pd.DataFrame, aggregation: AggregationConfig) -> pd.DataFrame:
    """Aggregate rows into patient-level bags when requested."""

    if aggregation.group_col not in df.columns:
        raise ValueError(f"Aggregation group column not found: {aggregation.group_col}")
    if aggregation.label_strategy != "max":
        raise ValueError("Only label_strategy='max' is currently supported.")

    rows = []
    for group_id, group in df.groupby(aggregation.group_col, sort=True):
        splits = sorted(set(group["split"].astype(str)))
        if len(splits) != 1:
            raise ValueError(f"Group {group_id} spans multiple splits: {splits}")
        rows.append(
            {
                "slide_id": str(group_id),
                "slide_path": ";".join(group["slide_path"].astype(str)),
                "label": int(group["label"].max()),
                "split": splits[0],
                "patient_id": str(group_id),
            }
        )
    return pd.DataFrame(rows)


def write_feature_manifest(rows: list[dict[str, object]], output_path: str | Path) -> Path:
    """Write a feature manifest with the columns expected by training."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    required = ["slide_id", "feature_path", "label", "split"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Feature manifest rows are missing columns: {missing}")
    df.to_csv(output_path, index=False)
    return output_path


def aggregate_feature_manifest(df: pd.DataFrame, aggregation: AggregationConfig) -> pd.DataFrame:
    """Aggregate per-slide feature rows into grouped bags."""

    if not aggregation.enabled:
        return df
    if aggregation.group_col not in df.columns:
        raise ValueError(f"Aggregation group column not found: {aggregation.group_col}")
    if aggregation.label_strategy != "max":
        raise ValueError("Only label_strategy='max' is currently supported.")

    rows = []
    for group_id, group in df.groupby(aggregation.group_col, sort=True):
        splits = sorted(set(group["split"].astype(str)))
        if len(splits) != 1:
            raise ValueError(f"Group {group_id} spans multiple splits: {splits}")
        rows.append(
            {
                "slide_id": str(group_id),
                "feature_path": ";".join(group["feature_path"].astype(str)),
                "label": int(group["label"].max()),
                "split": splits[0],
                "patient_id": str(group_id),
            }
        )
    return pd.DataFrame(rows)
