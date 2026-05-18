"""Create the primary release weights archive.

The script copies only explicitly supplied model artifacts into a temporary
bundle directory, writes a manifest and checksums, and creates the release
tarball. It never discovers private data files automatically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_required(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def build_bundle(args: argparse.Namespace) -> Path:
    output = Path(args.output)
    bundle_dir = output.with_suffix("").with_suffix("")
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True)

    copied = []
    mil_dir = bundle_dir / "mil"
    for fold in range(5):
        src = Path(args.mil_dir) / f"fold_{fold}.pth"
        if not src.exists():
            src = Path(args.mil_dir) / f"mil_weights_fold_{fold}_v6.pth"
        dst = mil_dir / f"fold_{fold}.pth"
        copy_required(src, dst)
        copied.append(dst)

    thresholds_dst = bundle_dir / "thresholds.json"
    copy_required(Path(args.thresholds), thresholds_dst)
    copied.append(thresholds_dst)

    embedder_files = []
    if args.embedder_low:
        dst = bundle_dir / "embedders" / "embedder-low.pth"
        copy_required(Path(args.embedder_low), dst)
        copied.append(dst)
        embedder_files.append(str(dst.relative_to(bundle_dir)))
    if args.embedder_high:
        dst = bundle_dir / "embedders" / "embedder-high.pth"
        copy_required(Path(args.embedder_high), dst)
        copied.append(dst)
        embedder_files.append(str(dst.relative_to(bundle_dir)))

    manifest = {
        "name": "gram-stain-ai-primary",
        "version": args.version,
        "feature_mode": args.feature_mode,
        "feature_size": args.feature_size,
        "num_classes": 1,
        "mil_weights": [f"mil/fold_{fold}.pth" for fold in range(5)],
        "thresholds": "thresholds.json",
        "embedders": embedder_files,
        "external_models": {
            "bmca_clip": "https://huggingface.co/BIOMEDICA/BMC_CLIP_CF"
        },
    }
    manifest_path = bundle_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    copied.append(manifest_path)

    sums_path = bundle_dir / "SHA256SUMS"
    sums_path.write_text(
        "\n".join(f"{sha256(path)}  {path.relative_to(bundle_dir)}" for path in sorted(copied)) + "\n",
        encoding="utf-8",
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz") as tar:
        for path in sorted(item for item in bundle_dir.rglob("*") if item.is_file()):
            tar.add(path, arcname=path.relative_to(bundle_dir))
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a curated public weights bundle.")
    parser.add_argument("--mil-dir", required=True, help="Directory containing the five primary MIL fold checkpoints.")
    parser.add_argument("--thresholds", required=True, help="Threshold JSON file for the primary ensemble.")
    parser.add_argument("--embedder-low", default=None, help="Optional low-magnification SimCLR embedder.")
    parser.add_argument("--embedder-high", default=None, help="Optional high-magnification SimCLR embedder.")
    parser.add_argument("--output", default="release/gram-stain-ai-primary-v1.0.0-weights.tar.gz")
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--feature-mode", default="combined")
    parser.add_argument("--feature-size", type=int, default=2560)
    args = parser.parse_args()
    print(build_bundle(args))


if __name__ == "__main__":
    main()
