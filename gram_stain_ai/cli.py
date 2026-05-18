"""Command line interface for the public WSI DSMIL framework."""

from __future__ import annotations

import argparse
from pathlib import Path

from tqdm import tqdm

from .config import load_config
from .features import extract_manifest_features
from .heatmap import export_attention
from .inference import predict
from .labels import aggregate_feature_manifest, load_slide_manifest, write_feature_manifest
from .tiling import TileRecord, tile_slide
from .training import train_model


def _add_config_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None, help="Path to a YAML configuration file.")


def command_tile(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    manifest_path = args.manifest or config.data.manifest_csv
    tile_dir = Path(args.output_dir or config.data.tile_dir)
    manifest = load_slide_manifest(manifest_path, config.data)
    records: list[TileRecord] = []
    for row in tqdm(manifest.itertuples(index=False), total=len(manifest), desc="tile"):
        records.extend(tile_slide(row.slide_path, row.slide_id, tile_dir, config.tiling))
    index_path = tile_dir / "tiles.csv"
    index_path.parent.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    pd.DataFrame([record.__dict__ for record in records]).to_csv(index_path, index=False)
    print(f"Wrote {len(records)} tiles and index: {index_path}")


def command_extract_features(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    manifest_path = args.manifest or config.data.manifest_csv
    tile_dir = args.tile_dir or config.data.tile_dir
    feature_dir = args.output_dir or config.data.feature_dir
    manifest = load_slide_manifest(manifest_path, config.data)
    feature_manifest, feature_size = extract_manifest_features(manifest, tile_dir, feature_dir, config.features)
    feature_manifest = aggregate_feature_manifest(feature_manifest, config.aggregation)
    manifest_output = Path(feature_dir) / "feature_manifest.csv"
    write_feature_manifest(feature_manifest.to_dict(orient="records"), manifest_output)
    print(f"Wrote feature manifest: {manifest_output}")
    print(f"Detected feature size: {feature_size}")


def command_train(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    summary = train_model(args.features, config, args.output_dir)
    print(f"Wrote model: {summary['model_path']}")
    print(f"Wrote thresholds: {summary['thresholds_path']}")


def command_predict(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    output = predict(
        feature_manifest_csv=args.features,
        weights=args.weights,
        output_csv=args.output,
        thresholds=args.thresholds,
        num_classes=config.model.num_classes,
        feature_size=args.feature_size or config.model.feature_size,
    )
    print(f"Wrote predictions: {output}")


def command_heatmap(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    output = export_attention(
        feature_csv=args.features,
        weights=args.weights,
        output_csv=args.output or config.heatmap.output_csv,
        feature_size=args.feature_size or config.model.feature_size,
        num_classes=config.model.num_classes,
    )
    print(f"Wrote attention CSV: {output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gram-stain-ai", description="Reusable WSI DSMIL workflow tools.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    tile = subparsers.add_parser("tile", help="Tile slides listed in a manifest.")
    _add_config_arg(tile)
    tile.add_argument("--manifest", default=None, help="Override manifest CSV path.")
    tile.add_argument("--output-dir", default=None, help="Override tile output directory.")
    tile.set_defaults(func=command_tile)

    extract = subparsers.add_parser("extract-features", help="Extract SimCLR, CLIP, or combined tile features.")
    _add_config_arg(extract)
    extract.add_argument("--manifest", default=None, help="Override manifest CSV path.")
    extract.add_argument("--tile-dir", default=None, help="Override tile directory.")
    extract.add_argument("--output-dir", default=None, help="Override feature output directory.")
    extract.set_defaults(func=command_extract_features)

    train = subparsers.add_parser("train", help="Train a DSMIL model from feature CSV bags.")
    _add_config_arg(train)
    train.add_argument("--features", required=True, help="Feature manifest CSV.")
    train.add_argument("--output-dir", default=None, help="Directory for trained model artifacts.")
    train.set_defaults(func=command_train)

    pred = subparsers.add_parser("predict", help="Run DSMIL inference from a feature manifest.")
    _add_config_arg(pred)
    pred.add_argument("--features", required=True, help="Feature manifest CSV.")
    pred.add_argument("--weights", required=True, help="Model weight file or directory of fold weights.")
    pred.add_argument("--thresholds", default=None, help="Threshold JSON file.")
    pred.add_argument("--output", required=True, help="Prediction CSV output path.")
    pred.add_argument("--feature-size", type=int, default=None, help="Override feature dimension.")
    pred.set_defaults(func=command_predict)

    heat = subparsers.add_parser("heatmap", help="Export tile-level DSMIL attention scores.")
    _add_config_arg(heat)
    heat.add_argument("--features", required=True, help="Single feature CSV for one bag.")
    heat.add_argument("--weights", required=True, help="Model weight file or directory of fold weights.")
    heat.add_argument("--output", default=None, help="Attention CSV output path.")
    heat.add_argument("--feature-size", type=int, default=None, help="Override feature dimension.")
    heat.set_defaults(func=command_heatmap)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
