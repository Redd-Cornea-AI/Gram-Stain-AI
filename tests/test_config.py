from pathlib import Path

from gram_stain_ai.config import load_config


def test_load_config_overrides(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
data:
  manifest_csv: labels.csv
model:
  feature_size: 128
features:
  mode: simclr
""",
        encoding="utf-8",
    )
    config = load_config(config_path)
    assert config.data.manifest_csv == "labels.csv"
    assert config.model.feature_size == 128
    assert config.features.mode == "simclr"
