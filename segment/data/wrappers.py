"""Compose raw pairs with a target size and model preprocessing."""

from copy import copy
from math import ceil, isfinite

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from ..models.scene_change import SceneChangeProcessor


class TargetSizeDataset(Dataset):
    """Randomly resize and crop a raw pair to one target (height, width)."""

    def __init__(self, dataset: Dataset, *, size: tuple[int, int],
                 scale_range: tuple[float, float] = (1.0, 1.25)):
        if (not isinstance(size, (tuple, list)) or len(size) != 2 or
                any(type(value) is not int or value < 1 for value in size)):
            raise ValueError("size must be a pair of positive integers (height, width)")
        if (not isinstance(scale_range, (tuple, list)) or len(scale_range) != 2 or
                any(not isinstance(value, (int, float)) or isinstance(value, bool)
                    or not isfinite(value) for value in scale_range) or
                not 1 <= scale_range[0] <= scale_range[1]):
            raise ValueError("scale_range must satisfy 1 <= minimum <= maximum with finite values")
        self.dataset = dataset
        self.target_size = tuple(size)
        self.scale_range = tuple(scale_range)

    def __len__(self) -> int:
        return len(self.dataset)

    def spatial_size(self, index: int) -> tuple[int, int]:
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        return self.target_size

    def __getitem__(self, index: int) -> dict:
        sample = self.dataset[index]
        query, labels = sample["query"], sample["labels"]
        height, width = query.shape[:2]
        if labels.shape != (height, width):
            raise ValueError("labels must match the query's height and width")

        target_h, target_w = self.target_size
        cover_scale = max(target_h / height, target_w / width)
        minimum, maximum = self.scale_range
        zoom = minimum + (maximum - minimum) * torch.rand(()).item()
        scale = cover_scale * zoom
        resized_h = max(target_h, ceil(height * scale))
        resized_w = max(target_w, ceil(width * scale))
        top = torch.randint(resized_h - target_h + 1, ()).item()
        left = torch.randint(resized_w - target_w + 1, ()).item()
        crop = (left, top, left + target_w, top + target_h)

        reference, query = (
            np.array(Image.fromarray(image).resize(
                (resized_w, resized_h), Image.Resampling.BILINEAR).crop(crop))
            for image in (sample["reference"], query)
        )
        # Sample the same crop from the nearest-neighbor resized mask, without
        # allocating the full resized mask.
        x0, y0, x1, y1 = crop
        rows = ((2 * np.arange(y0, y1) + 1) * height) // (2 * resized_h)
        columns = ((2 * np.arange(x0, x1) + 1) * width) // (2 * resized_w)
        return {**sample, "reference": reference, "query": query,
                "labels": labels[np.ix_(rows, columns)], "target_size": self.target_size}


class ProcessedDataset(Dataset):
    """Convert reference, query and labels into model-ready tensors."""

    def __init__(self, dataset: Dataset, *, processor: SceneChangeProcessor | None = None,
                 hflip_prob: float = 0.0):
        if not 0 <= hflip_prob <= 1:
            raise ValueError("hflip_prob must be in [0,1]")
        self.dataset = dataset
        self.hflip_prob = hflip_prob
        self.processor = copy(processor) if processor is not None else SceneChangeProcessor()
        # Raw masks use 0 for background and 255 for foreground.
        self.processor.mask_value_map = {0: 0, 255: 1}

    def __len__(self) -> int:
        return len(self.dataset)

    def _output_size(self, height: int, width: int) -> tuple[int, int]:
        if getattr(self.dataset, "target_size", None) is None and self.processor.size is not None:
            return self.processor._target_size(height, width)
        patch = self.processor.patch_size
        return (max(1, (height + patch // 2) // patch) * patch,
                max(1, (width + patch // 2) // patch) * patch)

    def output_size(self, index: int) -> tuple[int, int]:
        """Return the same (height, width) as __getitem__, for size bucketing."""
        spatial_size = getattr(self.dataset, "spatial_size", None)
        if spatial_size is not None:
            return self._output_size(*spatial_size(index))
        return self._output_size(*self.dataset[index]["query"].shape[:2])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.dataset[index]
        reference, query, labels = sample["reference"], sample["query"], sample["labels"]
        if reference.shape != query.shape:
            height, width = query.shape[:2]
            reference = np.array(Image.fromarray(reference).resize(
                (width, height), Image.Resampling.BILINEAR))
        if self.hflip_prob and torch.rand(()).item() < self.hflip_prob:
            reference, query, labels = (
                np.flip(array, axis=1).copy() for array in (reference, query, labels))
        batch = self.processor(reference, query, segmentation_maps=labels,
                               input_data_format="channels_last", return_tensors="pt",
                               output_size=self._output_size(*query.shape[:2]))
        return {key: value.squeeze(0) for key, value in batch.items()}
