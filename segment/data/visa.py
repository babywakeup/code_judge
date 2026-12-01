"""Paired normal and anomalous images from the local VisA release."""

from pathlib import Path

from .mvtec import MVTecPair, _AnomalyPairs


class VisAPair(MVTecPair):
    """VisA reference, anomaly query and its mask."""


class VisA(_AnomalyPairs):
    """Pair anomaly images with normal references from the same object category."""

    dataset_name = "VisA"
    default_directory = "VisA_20220922"
    normal_directory = "Data/Images/Normal"
    pair_type = VisAPair

    @staticmethod
    def _images(directory: Path) -> list[Path]:
        return sorted(path for path in directory.iterdir()
                      if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"})

    def _references(self, directory: Path) -> list[Path]:
        return self._images(directory / self.normal_directory)

    def _query_masks(self, directory: Path) -> list[tuple[Path, Path]]:
        mask_dir = directory / "Data" / "Masks" / "Anomaly"
        pairs = []
        for query in self._images(directory / "Data" / "Images" / "Anomaly"):
            mask = mask_dir / f"{query.stem}.png"
            if not mask.is_file():
                raise FileNotFoundError(f"Missing VisA mask for {query.name}: {mask}")
            pairs.append((query, mask))
        return pairs
