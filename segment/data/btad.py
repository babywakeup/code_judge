"""Labeled anomaly pairs from the local BTAD dataset."""

from pathlib import Path

from .mvtec import MVTecPair, _AnomalyPairs


class BTADPair(MVTecPair):
    """BTAD reference, anomaly query and its mask."""


class BTAD(_AnomalyPairs):
    """Pair test/ko images with same-category train/ok references."""

    dataset_name = "BTAD"
    default_directory = "BTAD"
    normal_directory = "train/ok"
    pair_type = BTADPair

    def __init__(self, root=None, *, categories=None, reference_seed=0):
        if root is None:
            root = Path(__file__).resolve().parents[2] / "data_" / self.default_directory
        root = Path(root).expanduser()
        if (root / "BTech_Dataset_transformed").is_dir():
            root /= "BTech_Dataset_transformed"
        super().__init__(root, categories=categories, reference_seed=reference_seed)

    @staticmethod
    def _images(directory):
        return sorted(path for path in directory.glob("*")
                      if path.is_file() and path.suffix.lower() in {".bmp", ".png"})

    def _references(self, directory):
        return self._images(directory / self.normal_directory)

    def _query_masks(self, directory):
        mask_dir = directory / "ground_truth" / "ko"
        masks = {}
        for mask in self._images(mask_dir):
            if mask.stem in masks:
                raise ValueError(f"Multiple BTAD masks for {mask.stem!r} in {mask_dir}")
            masks[mask.stem] = mask

        pairs = []
        for query in self._images(directory / "test" / "ko"):
            if query.stem not in masks:
                raise FileNotFoundError(f"Missing BTAD mask for {query.name} in {mask_dir}")
            pairs.append((query, masks[query.stem]))
        return pairs
