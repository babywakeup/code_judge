"""Paired SD1 images with binary masks rasterized from LabelMe polygons."""

from collections.abc import Sequence
import json
from math import isfinite
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from torch import Generator
from torch.utils.data import Subset, random_split

from .mvtec import MVTecPair, _AnomalyPairs


class SD1Pair(MVTecPair):
    """SD1 reference and query, with the LabelMe JSON path in mask."""


class SD1(_AnomalyPairs):
    """Use good images as references and annotated bad images as queries."""

    dataset_name = "SD1"
    default_directory = "SD1"
    normal_directory = "good"
    pair_type = SD1Pair

    def __init__(self, root: str | Path | None = None, *,
                 categories: Sequence[str] | None = None, reference_seed: int = 0,
                 valid_height: int | None = 1891):
        if valid_height is not None and (type(valid_height) is not int or valid_height < 1):
            raise ValueError("valid_height must be a positive integer or None")
        self.valid_height = valid_height
        super().__init__(root, categories=categories, reference_seed=reference_seed)

    def spatial_size(self, index: int) -> tuple[int, int]:
        height, width = super().spatial_size(index)
        if self.valid_height is not None:
            height = min(height, self.valid_height)
        return height, width

    def get_raw_sample(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the top valid rows of both RGB images and the query mask."""
        reference, query, labels = super().get_raw_sample(index)
        return reference[:self.valid_height], query[:self.valid_height], labels[:self.valid_height]

    def train_val_split(self, val_fraction: float = 0.5, *, seed: int = 42) -> tuple[Subset, Subset]:
        """Split the existing pairs reproducibly and return (train, val)."""
        if not 0 < val_fraction < 1:
            raise ValueError("val_fraction must be in (0, 1)")
        if len(self) < 2:
            raise ValueError("Need at least two SD1 pairs for train/val")
        val_count = min(len(self) - 1, max(1, round(len(self) * val_fraction)))
        generator = Generator().manual_seed(seed)
        train, val = random_split(self, [len(self) - val_count, val_count], generator=generator)
        return train, val

    @staticmethod
    def _images(directory: Path) -> list[Path]:
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing SD1 directory: {directory}")
        return sorted(path for path in directory.iterdir()
                      if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})

    def _references(self, directory: Path) -> list[Path]:
        return self._images(directory / "good")

    def _query_masks(self, directory: Path) -> list[tuple[Path, Path]]:
        pairs = []
        for query in self._images(directory / "bad"):
            annotation = query.with_suffix(".json")
            if not annotation.is_file():
                raise FileNotFoundError(f"Missing LabelMe annotation for {query.name}: {annotation}")
            pairs.append((query, annotation))
        return pairs

    @staticmethod
    def _load_mask(path: Path, size: tuple[int, int]) -> np.ndarray:
        try:
            annotation = json.loads(path.read_text(encoding="utf-8-sig"))
            if (annotation["imageWidth"], annotation["imageHeight"]) != size:
                raise ValueError(f"Annotation dimensions must match query size {size}")
            shapes = annotation["shapes"]
            if not isinstance(shapes, list) or not shapes:
                raise ValueError("Expected at least one polygon for a bad image")

            mask = Image.new("L", size)
            draw = ImageDraw.Draw(mask)
            for shape in shapes:
                if shape.get("shape_type", "polygon") != "polygon":
                    raise ValueError(f"Unsupported LabelMe shape type: {shape['shape_type']!r}")
                points = [(float(x), float(y)) for x, y in shape["points"]]
                if len(points) < 3 or not all(isfinite(x) and isfinite(y) for x, y in points):
                    raise ValueError("Polygon needs at least three finite points")
                draw.polygon(points, fill=1)
            return np.array(mask)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid SD1 LabelMe annotation {path}: {exc}") from exc
