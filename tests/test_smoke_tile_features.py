from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from gram_stain_ai.config import FeatureConfig, TilingConfig
from gram_stain_ai.features import extract_manifest_features
from gram_stain_ai.tiling import tile_slide


def test_synthetic_tile_and_feature_smoke(tmp_path: Path) -> None:
    slide = tmp_path / "slide.png"
    image = Image.new("RGB", (256, 256), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 20, 180, 180), fill=(100, 40, 160))
    draw.line((0, 200, 255, 230), fill=(50, 50, 50), width=8)
    image.save(slide)

    tile_root = tmp_path / "tiles"
    records = tile_slide(
        slide,
        "slide_a",
        tile_root,
        TilingConfig(levels=[0], tile_size=128, background_entropy_threshold=0.1),
    )
    assert records

    manifest = pd.DataFrame(
        [{"slide_id": "slide_a", "slide_path": str(slide), "label": 1, "split": "train", "patient_id": "subject_a"}]
    )
    feature_manifest, feature_size = extract_manifest_features(
        manifest,
        tile_root,
        tmp_path / "features",
        FeatureConfig(mode="simclr", batch_size=2, num_workers=0, device="cpu"),
    )
    assert feature_size == 512
    feature_path = Path(feature_manifest.loc[0, "feature_path"])
    assert feature_path.exists()
    features = pd.read_csv(feature_path)
    assert "tile_path" in features.columns
    assert features.shape[1] == 513
