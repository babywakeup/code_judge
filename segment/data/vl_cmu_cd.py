"""VL-CMU-CD paired images and shifted-view samples.

Load all local pairs and optionally pair nearby sequences within a group and angle.
"""

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset



def _parse_name(name: str) -> tuple[str, str, str]:
    """Return group, sequence and angle from ``<group>_1_<seq>_<angle>.png``."""
    path = Path(name)
    parts = path.stem.split("_")
    if path.name != name or path.suffix.lower() != ".png" or len(parts) != 4:
        raise ValueError(f"Expected a VL-CMU-CD PNG basename, got {name!r}")
    if parts[1] != "1" or not all(part.isdigit() for part in (parts[0], parts[2], parts[3])):
        raise ValueError(f"Expected <group>_1_<seq>_<angle>.png, got {name!r}")
    return parts[0], parts[2], parts[3]


def _resolve_sources(root: str | Path | None) -> tuple[Path, tuple[Path, ...]]:
    if root is None:
        root = Path(__file__).resolve().parents[2] / "data_" / "VL-CMU-CD2"
    root = Path(root).expanduser().resolve()
    for candidate in (root, root / "VL-CMU-CD-binary255"):
        if (candidate / "t0").is_dir():
            return candidate, (candidate,)
        sources = tuple(candidate / name for name in ("train", "val", "test")
                        if (candidate / name / "t0").is_dir())
        if sources:
            return candidate, sources
    raise FileNotFoundError(f"No VL-CMU-CD t0 directories under {root}")


class VLCMUCD(Dataset):
    """VL-CMU-CD returning raw paired images and binary masks.

    ``root`` accepts either the extracted ``VL-CMU-CD-binary255`` directory or
    its parent (including the repository's ``data_/VL-CMU-CD2``). All source
    directories are combined. ``filenames`` optionally selects a local subset.
    Raw masks are binarized with ``mask > 0``; this matches the reference loader
    for the grayscale anti-aliased masks in the binary255 release.
    """

    def __init__(self, root: str | Path | None = None, *,
                 filenames: Sequence[str] | None = None):

        self.root, sources = _resolve_sources(root)
        self._source_by_name = {}
        for source in sources:
            for folder in ("t1", "mask"):
                if not (source / folder).is_dir():
                    raise FileNotFoundError(f"Missing VL-CMU-CD directory: {source / folder}")
            for path in (source / "t0").glob("*.png"):
                if not path.is_file():
                    continue
                if path.name in self._source_by_name:
                    raise ValueError(f"Duplicate VL-CMU-CD filename across source directories: {path.name}")
                self._source_by_name[path.name] = source

        self.original_filenames = tuple(sorted(self._source_by_name if filenames is None else filenames))
        if not self.original_filenames:
            raise ValueError("No VL-CMU-CD samples found")
        if len(set(self.original_filenames)) != len(self.original_filenames):
            raise ValueError("Duplicate filenames are not allowed")

        for name in self.original_filenames:
            _parse_name(name)
            source = self._source_by_name.get(name)
            if source is None:
                raise FileNotFoundError(f"Missing VL-CMU-CD t0 file: {name}")
            for folder in ("t1", "mask"):
                path = source / folder / name
                if not path.is_file():
                    raise FileNotFoundError(f"Missing VL-CMU-CD sample file: {path}")

        self._records = tuple((name, name, name) for name in self.original_filenames)
        self._sample_names = self.original_filenames

    @property
    def filenames(self) -> tuple[str, ...]:
        """Sample identifiers, including virtual paired-sequence names."""
        return self._sample_names

    @property
    def group_ids(self) -> tuple[str, ...]:
        return tuple(_parse_name(record[0])[0] for record in self._records)

    @property
    def angles(self) -> tuple[int, ...]:
        return tuple(int(_parse_name(record[0])[2]) for record in self._records)

    @property
    def seq_ids(self) -> tuple[str, ...]:
        return tuple(_parse_name(record[0])[1] for record in self._records)

    def __len__(self) -> int:
        return len(self._records)

    def _index(self, index: int) -> int:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return index

    def _load_image(self, folder: str, name: str) -> np.ndarray:
        with Image.open(self._source_by_name[name] / folder / name) as image:
            return np.array(image.convert("RGB"))

    def spatial_size(self, index: int) -> tuple[int, int]:
        query_name = self._records[self._index(index)][0]
        with Image.open(self._source_by_name[query_name] / "t0" / query_name) as image:
            return image.height, image.width

    def get_raw_sample(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return uint8 HWC before/after and uint8 HW labels (0/255)."""
        before_name, after_name, mask_name = self._records[self._index(index)]
        before = self._load_image("t0", before_name)
        after = self._load_image("t1", after_name)
        with Image.open(self._source_by_name[mask_name] / "mask" / mask_name) as image:
            mask = np.array(image)
        if mask.ndim != 2:
            raise ValueError(f"VL-CMU-CD mask must be single-channel: {mask_name}")
        if before.shape != after.shape or mask.shape != before.shape[:2]:
            raise ValueError(f"VL-CMU-CD image/mask dimensions differ: {before_name}")
        return before, after, (mask > 0).astype(np.uint8) * 255

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        query, reference, labels = self.get_raw_sample(index)
        return {"reference": reference, "query": query, "labels": labels}


class DiffViewVLCMUCD(VLCMUCD):
    """Pair shifted sequence indices while retaining group and angle matches.

    Distance counts sequence positions within a group and angle.
    Labels come from the t0 image.
    """

    def __init__(self, root: str | Path | None = None, *,
                 adjacent_distance: int = 1, **kwargs):
        if isinstance(adjacent_distance, bool) or not isinstance(adjacent_distance, int):
            raise ValueError("adjacent_distance must be a non-zero integer")
        if adjacent_distance == 0:
            raise ValueError("adjacent_distance must be non-zero")
        super().__init__(root, **kwargs)

        sequences = defaultdict(list)
        for name in self.original_filenames:
            group, sequence, angle = _parse_name(name)
            sequences[group, angle].append((int(sequence), name))

        records = []
        for entries in sequences.values():
            entries.sort()
            for index, (_, before_name) in enumerate(entries):
                after_index = index + adjacent_distance
                if 0 <= after_index < len(entries):
                    _, after_name = entries[after_index]
                    records.append((before_name, after_name, before_name))
        records.sort()
        if not records:
            raise ValueError(
                "No shifted VL-CMU-CD pairs match both group and angle; "
                "check filenames and adjacent_distance."
            )
        self.adjacent_distance = adjacent_distance
        self._records = tuple(records)
        self._sample_names = tuple(
            f"{group}_1_{before_seq}.{_parse_name(after)[1]}_{angle}.png"
            for before, after, _ in records
            for group, before_seq, angle in [_parse_name(before)]
        )

    @property
    def seq_ids(self) -> tuple[str, ...]:
        return tuple(
            f"{_parse_name(before)[1]}.{_parse_name(after)[1]}"
            for before, after, _ in self._records
        )
