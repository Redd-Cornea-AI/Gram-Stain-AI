"""Patch extraction for whole-slide and ordinary image files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from .config import TilingConfig


@dataclass
class TileRecord:
    slide_id: str
    tile_path: str
    level: int
    x: int
    y: int


class SlideReader:
    """Small adapter around OpenSlide with a PIL fallback for toy images."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._openslide = None
        self._image = None
        try:
            import openslide

            self._openslide = openslide.OpenSlide(str(self.path))
        except Exception:
            self._image = Image.open(self.path).convert("RGB")

    @property
    def level_count(self) -> int:
        if self._openslide is not None:
            return self._openslide.level_count
        return 1

    def dimensions(self, level: int = 0) -> tuple[int, int]:
        if self._openslide is not None:
            return tuple(self._openslide.level_dimensions[level])
        return self._image.size

    def read_region(self, x: int, y: int, level: int, size: tuple[int, int]) -> Image.Image:
        if self._openslide is not None:
            downsample = float(self._openslide.level_downsamples[level])
            location = (int(x * downsample), int(y * downsample))
            return self._openslide.read_region(location, level, size).convert("RGB")
        return self._image.crop((x, y, x + size[0], y + size[1])).convert("RGB")

    def close(self) -> None:
        if self._openslide is not None:
            self._openslide.close()
        if self._image is not None:
            self._image.close()


def tile_entropy(tile: Image.Image) -> float:
    """Compute 8-bit grayscale Shannon entropy."""

    arr = np.asarray(tile.convert("L"))
    hist = np.bincount(arr.ravel(), minlength=256).astype(np.float64)
    prob = hist[hist > 0] / hist.sum()
    return float(-(prob * np.log2(prob)).sum())


def iter_grid(width: int, height: int, tile_size: int, overlap: int) -> Iterable[tuple[int, int]]:
    step = tile_size - overlap
    if step <= 0:
        raise ValueError("overlap must be smaller than tile_size.")
    for y in range(0, max(height - tile_size + 1, 1), step):
        for x in range(0, max(width - tile_size + 1, 1), step):
            yield x, y


def tile_slide(slide_path: str | Path, slide_id: str, output_dir: str | Path, config: TilingConfig) -> list[TileRecord]:
    """Extract non-overlapping or overlapping patches from one slide."""

    output_dir = Path(output_dir)
    records: list[TileRecord] = []
    reader = SlideReader(slide_path)
    try:
        for level in config.levels:
            if level >= reader.level_count:
                raise ValueError(f"Requested level {level}, but slide has {reader.level_count} levels: {slide_path}")
            width, height = reader.dimensions(level)
            level_dir = output_dir / slide_id / f"level_{level}"
            level_dir.mkdir(parents=True, exist_ok=True)
            kept = 0
            for x, y in iter_grid(width, height, config.tile_size, config.overlap):
                tile = reader.read_region(x, y, level, (config.tile_size, config.tile_size))
                if tile.size != (config.tile_size, config.tile_size):
                    continue
                if tile_entropy(tile) < config.background_entropy_threshold:
                    continue
                suffix = "jpg" if config.image_format.lower() in {"jpg", "jpeg"} else config.image_format.lower()
                tile_path = level_dir / f"x{x}_y{y}.{suffix}"
                tile.save(tile_path, quality=config.quality)
                records.append(TileRecord(slide_id=slide_id, tile_path=str(tile_path), level=level, x=x, y=y))
                kept += 1
                if config.max_tiles_per_slide and kept >= config.max_tiles_per_slide:
                    break
    finally:
        reader.close()
    return records
