"""Paired SD1 images with binary masks rasterized from LabelMe polygons."""

import json
from math import isfinite
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .mvtec import MVTecPair, _AnomalyPairs


class SD1Pair(MVTecPair):
    """SD1 reference and query, with the LabelMe JSON path in mask."""


class SD1(_AnomalyPairs):
    """Use good images as references and annotated bad images as queries."""

    dataset_name = "SD1"
    default_directory = "SD1"
    normal_directory = "good"
    pair_type = SD1Pair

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
