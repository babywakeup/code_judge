"""Compose raw pairs with a target size and model preprocessing."""

from copy import copy

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode, RandomResizedCrop, v2
from torchvision.transforms import functional as F

from ..models.scene_change import SceneChangeProcessor


class TargetSizeDataset(Dataset):
    """Apply one random resized crop to all fields of a raw pair."""

    def __init__(self, dataset: Dataset, *, size: tuple[int, int],
                 scale: tuple[float, float] = (0.5, 1.0),
                 ratio: tuple[float, float] = (0.9, 1.25)):
        if (not isinstance(size, (tuple, list)) or len(size) != 2 or
                any(type(value) is not int or value < 1 for value in size)):
            raise ValueError("size must be a pair of positive integers (height, width)")
        if not 0 < scale[0] <= scale[1] <= 1:
            raise ValueError("scale must specify an increasing range of image area fractions in (0, 1]")
        if not 0 < ratio[0] <= ratio[1] < float("inf"):
            raise ValueError("ratio must specify an increasing range of positive, finite width/height ratios")
        self.dataset = dataset
        self.target_size = tuple(size)
        self.scale = tuple(scale)
        self.ratio = tuple(ratio)

    def __len__(self) -> int:
        return len(self.dataset)

    def spatial_size(self, index: int) -> tuple[int, int]:
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        return self.target_size

    def __getitem__(self, index: int) -> dict:
        sample = self.dataset[index]
        reference, query, labels = (Image.fromarray(sample[key]) for key in ("reference", "query", "labels"))
        if reference.size != query.size or labels.size != query.size:
            raise ValueError("reference, query and labels must have the same spatial size")

        crop = RandomResizedCrop.get_params(query, self.scale, self.ratio)
        reference, query = (
            np.array(F.resized_crop(image, *crop, self.target_size, InterpolationMode.BILINEAR, antialias=True))
            for image in (reference, query)
        )
        labels = np.array(F.resized_crop(labels, *crop, self.target_size, InterpolationMode.NEAREST))
        return {**sample, "reference": reference, "query": query,
                "labels": labels, "target_size": self.target_size}


class ProcessedDataset(Dataset):
    """Convert reference, query and labels into model-ready tensors."""

    def __init__(self, dataset: Dataset, *, processor: SceneChangeProcessor | None = None,
                 hflip_prob: float = 0.0, vflip_prob: float = 0.0, color_jitter_prob: float = 0.0,
                 color_jitter_brightness: float = 0.0, color_jitter_contrast: float = 0.0,
                 gaussian_blur_prob: float = 0.0):
        for name, value in (
            ("hflip_prob", hflip_prob), ("vflip_prob", vflip_prob), ("color_jitter_prob", color_jitter_prob),
            ("color_jitter_brightness", color_jitter_brightness),
            ("color_jitter_contrast", color_jitter_contrast),
            ("gaussian_blur_prob", gaussian_blur_prob),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0,1]")
        self.dataset = dataset
        self.hflip_prob = hflip_prob
        self.vflip_prob = vflip_prob
        self.color_jitter_prob = color_jitter_prob
        self._color_jitter = v2.ColorJitter(
            brightness=color_jitter_brightness, contrast=color_jitter_contrast,
        )
        self.gaussian_blur_prob = gaussian_blur_prob
        self._gaussian_blur = v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))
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

    @staticmethod
    def _as_pil(image: np.ndarray | Image.Image) -> Image.Image:
        return image if isinstance(image, Image.Image) else Image.fromarray(image)

    def _apply_hflip(self, reference, query, labels):
        """Flip both images and the query mask with a shared random decision."""
        if not self.hflip_prob or torch.rand(()).item() >= self.hflip_prob:
            return reference, query, labels
        return F.hflip(self._as_pil(reference)), F.hflip(self._as_pil(query)), F.hflip(self._as_pil(labels))

    def _apply_vflip(self, reference, query, labels):
        """Flip both images and the query mask vertically with one random decision."""
        if not self.vflip_prob or torch.rand(()).item() >= self.vflip_prob:
            return reference, query, labels
        return F.vflip(self._as_pil(reference)), F.vflip(self._as_pil(query)), F.vflip(self._as_pil(labels))

    def _apply_color_jitter(self, reference, query):
        """Sample one brightness and contrast transform for both RGB images."""
        if not self.color_jitter_prob or torch.rand(()).item() >= self.color_jitter_prob:
            return reference, query
        return self._color_jitter(self._as_pil(reference), self._as_pil(query))

    def _apply_gaussian_blur(self, reference, query):
        """Blur both RGB images with a shared sigma."""
        if not self.gaussian_blur_prob or torch.rand(()).item() >= self.gaussian_blur_prob:
            return reference, query
        query_image = self._as_pil(query)
        # Reflection padding for the 3x3 kernel needs at least two pixels per axis.
        if min(query_image.size) < 2:
            return reference, query
        return self._gaussian_blur(self._as_pil(reference), query_image)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.dataset[index]
        reference, query, labels = sample["reference"], sample["query"], sample["labels"]
        height, width = query.shape[:2]
        if reference.shape != query.shape:
            reference = F.resize(self._as_pil(reference), (height, width), InterpolationMode.BILINEAR)
        reference, query, labels = self._apply_hflip(reference, query, labels)
        reference, query, labels = self._apply_vflip(reference, query, labels)
        reference, query = self._apply_color_jitter(reference, query)
        reference, query = self._apply_gaussian_blur(reference, query)
        batch = self.processor(reference, query, segmentation_maps=labels,
                               input_data_format="channels_last", return_tensors="pt",
                               output_size=self._output_size(height, width))
        return {key: value.squeeze(0) for key, value in batch.items()}
