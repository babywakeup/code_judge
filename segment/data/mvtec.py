"""Labeled anomaly pairs from the original MVTec AD dataset."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image
from torch.utils.data import Dataset



@dataclass(frozen=True)
class MVTecPair:
    category: str
    defect: str
    reference: Path
    query: Path
    mask: Path


class _AnomalyPairs(Dataset):
    """Pair labeled anomaly queries with normal references."""

    def __init__(self, root: str | Path | None = None, *,
                 categories: Sequence[str] | None = None, reference_seed: int = 0):
        if isinstance(reference_seed, bool) or not isinstance(reference_seed, int):
            raise ValueError("reference_seed must be an integer")
        if isinstance(categories, str):
            raise ValueError("categories must be a sequence of category names")
        if root is None:
            root = Path(__file__).resolve().parents[2] / "data_" / self.default_directory
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(self.root)
        single_category = (self.root / self.normal_directory).is_dir()
        category_roots = (self.root,) if single_category else sorted(self.root.iterdir())
        available = {path.name: path for path in category_roots
                     if (path / self.normal_directory).is_dir()}
        self.categories = tuple(available if categories is None else categories)
        if not self.categories or len(set(self.categories)) != len(self.categories):
            raise ValueError("categories must be nonempty and unique")
        self.reference_seed = reference_seed
        self.has_labels = True

        pairs = []
        for category in self.categories:
            if category not in available:
                raise ValueError(f"Unknown {self.dataset_name} category: {category!r}")
            directory = available[category]
            references = self._references(directory)
            if not references:
                raise ValueError(f"No reference images for {category}")
            query_masks = self._query_masks(directory)
            if not query_masks:
                raise ValueError(f"No anomalous test queries for {category}")
            Random(f"{reference_seed}/{category}/reference").shuffle(references)
            Random(f"{reference_seed}/{category}/query").shuffle(query_masks)
            for index in range(max(len(references), len(query_masks))):
                reference = references[index % len(references)]
                query, mask = query_masks[index % len(query_masks)]
                pairs.append(self.pair_type(category, query.parent.name, reference, query, mask))
        self.pairs = tuple(pairs)
        self.filenames = tuple(pair.query.relative_to(self.root).as_posix() for pair in pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def spatial_size(self, index: int) -> tuple[int, int]:
        with Image.open(self.pairs[index].query) as image:
            return image.height, image.width

    def get_raw_sample(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return RGB uint8 images and a 0/255 uint8 mask in query coordinates."""
        pair = self.pairs[index]
        with Image.open(pair.reference) as image:
            reference = np.array(image.convert("RGB"))
        with Image.open(pair.query) as image:
            query = np.array(image.convert("RGB"))
        mask = self._load_mask(pair.mask, (query.shape[1], query.shape[0]))
        if mask.shape != query.shape[:2]:
            raise ValueError(f"{self.dataset_name} mask dimensions differ from query: {pair.mask}")
        return reference, query, (mask > 0).astype(np.uint8) * 255

    @staticmethod
    def _load_mask(path: Path, size: tuple[int, int]) -> np.ndarray:
        with Image.open(path) as image:
            return np.array(image.convert("L"))

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        reference, query, labels = self.get_raw_sample(index)
        return {"reference": reference, "query": query, "labels": labels}


class MVTec(_AnomalyPairs):
    """Pair anomalous test queries with same-category train/good references."""

    dataset_name = "MVTec"
    default_directory = "mvtec"
    normal_directory = "train/good"
    pair_type = MVTecPair

    def _references(self, directory):
        return sorted((directory / self.normal_directory).glob("*.png"))

    def _query_masks(self, directory):
        pairs = []
        for query in sorted((directory / "test").glob("*/*.png")):
            if query.parent.name == "good":
                continue
            mask = directory / "ground_truth" / query.parent.name / f"{query.stem}_mask.png"
            if not mask.is_file():
                raise FileNotFoundError(f"Missing MVTec mask: {mask}")
            pairs.append((query, mask))
        return pairs
