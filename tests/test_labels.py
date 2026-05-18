from pathlib import Path

import pandas as pd

from gram_stain_ai.config import AggregationConfig, DataConfig
from gram_stain_ai.labels import aggregate_feature_manifest, load_slide_manifest


def test_load_manifest_and_patient_aggregation(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(
        [
            {"slide_id": "s1", "slide_path": "a.png", "label": 0, "split": "train", "patient_id": "p1"},
            {"slide_id": "s2", "slide_path": "b.png", "label": 1, "split": "train", "patient_id": "p1"},
            {"slide_id": "s3", "slide_path": "c.png", "label": 0, "split": "val", "patient_id": "p2"},
        ]
    ).to_csv(manifest, index=False)
    df = load_slide_manifest(manifest, DataConfig(), AggregationConfig(enabled=True))
    assert list(df["slide_id"]) == ["p1", "p2"]
    assert list(df["label"]) == [1, 0]
    assert df.loc[df["slide_id"] == "p1", "slide_path"].item() == "a.png;b.png"


def test_aggregate_feature_manifest() -> None:
    df = pd.DataFrame(
        [
            {"slide_id": "s1", "feature_path": "a.csv", "label": 0, "split": "train", "patient_id": "p1"},
            {"slide_id": "s2", "feature_path": "b.csv", "label": 1, "split": "train", "patient_id": "p1"},
        ]
    )
    grouped = aggregate_feature_manifest(df, AggregationConfig(enabled=True))
    assert grouped.loc[0, "slide_id"] == "p1"
    assert grouped.loc[0, "feature_path"] == "a.csv;b.csv"
    assert grouped.loc[0, "label"] == 1
