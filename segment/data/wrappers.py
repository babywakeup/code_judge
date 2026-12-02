"""Augment raw image pairs and prepare model inputs."""

from copy import copy
from math import ceil, hypot, isfinite

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Subset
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


class CopyPasteDataset(Dataset):
    """Paste defects from raw donor queries using AlbumentationsX."""

    def __init__(self, dataset: Dataset, *, donor_dataset: Dataset | None = None,
                 prob: float = 0.3, scale: tuple[float, float] = (0.3, 1.0),
                 num_donors: int = 1, rotation_prob: float = 0.0,
                 rotation_range: tuple[float, float] = (-180.0, 180.0)):
        if not 0 <= prob <= 1:
            raise ValueError("prob must be in [0,1]")
        if len(scale) != 2 or not 0 < scale[0] <= scale[1] < float("inf"):
            raise ValueError("scale must contain two ordered positive, finite factors")
        if type(num_donors) is not int or num_donors < 1:
            raise ValueError("num_donors must be a positive integer")
        if not 0 <= rotation_prob <= 1:
            raise ValueError("rotation_prob must be in [0,1]")
        if (len(rotation_range) != 2 or not all(map(isfinite, rotation_range))
                or rotation_range[0] > rotation_range[1]):
            raise ValueError("rotation_range must contain two ordered finite angles")
        self.dataset = dataset
        self.donor_dataset = dataset if donor_dataset is None else donor_dataset
        self.prob = prob
        self.scale = tuple(scale)
        self.num_donors = num_donors
        self.rotation_prob = rotation_prob
        self._donor_rotation = None
        if self.prob:
            try:
                from albumentations import Compose, CopyAndPaste, Rotate
            except ImportError as exc:
                raise ImportError("CopyPasteDataset requires AlbumentationsX >= 2.6.6 and OpenCV") from exc
            self._transform = Compose(
                [CopyAndPaste(scale_range=self.scale, p=1.0)], telemetry=False,
            )
            if self.rotation_prob:
                self._donor_rotation = Compose(
                    [Rotate(angle_range=rotation_range, p=1.0)], telemetry=False,
                )

    @property
    def target_size(self) -> tuple[int, int] | None:
        return getattr(self.dataset, "target_size", None)

    def __len__(self) -> int:
        return len(self.dataset)

    def spatial_size(self, index: int) -> tuple[int, int]:
        dataset = self.dataset
        while isinstance(dataset, Subset):
            index = dataset.indices[index]
            dataset = dataset.dataset
        spatial_size = getattr(dataset, "spatial_size", None)
        if spatial_size is not None:
            return spatial_size(index)
        return dataset[index]["query"].shape[:2]

    def __getitem__(self, index: int) -> dict:
        return self._apply_copy_paste(self.dataset[index], index)

    def _rotate_donor(self, image: np.ndarray, footprint: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._donor_rotation is None or torch.rand(()).item() >= self.rotation_prob:
            return image, footprint

        rows, cols = np.nonzero(footprint)
        crop = np.s_[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
        image, footprint = image[crop], footprint[crop]
        height, width = footprint.shape
        # A square wider than the crop's diagonal keeps the full defect at any angle.
        side = ceil(hypot(height, width)) + 2
        top, left = (side - height) // 2, (side - width) // 2
        padding = ((top, side - height - top), (left, side - width - left))
        rotated = self._donor_rotation(
            image=np.pad(image, (*padding, (0, 0)), mode="edge"),
            mask=np.pad(footprint, padding),
            invocation_seed=torch.randint(2**32, ()).item(),
        )
        if not rotated["mask"].any():
            return image, footprint
        return rotated["image"], rotated["mask"]

    def _defect_metadata(self, donor: dict) -> dict | None:
        from scipy.ndimage import label

        components, count = label(donor["labels"] == 255)
        if not count:
            return None
        component = torch.randint(1, count + 1, ()).item()
        footprint = (components == component).astype(np.uint8)
        image, footprint = self._rotate_donor(donor["query"], footprint)
        return {"image": image, "mask": footprint, "semantic_mask": footprint * 255}

    def _apply_copy_paste(self, sample: dict, index: int) -> dict:
        if not self.prob or torch.rand(()).item() >= self.prob:
            return sample

        donor_count = len(self.donor_dataset)
        if not donor_count:
            return sample
        metadata = []
        same_dataset = self.donor_dataset is self.dataset
        for _ in range(self.num_donors):
            if same_dataset and donor_count == 1:
                donor = sample
            else:
                donor_index = torch.randint(donor_count - int(same_dataset), ()).item()
                if same_dataset and donor_index >= index % donor_count:
                    donor_index += 1
                donor = self.donor_dataset[donor_index]
            defect = self._defect_metadata(donor)
            if defect is not None:
                metadata.append(defect)
        if not metadata:
            return sample
        result = self._transform(
            image=sample["query"], mask=sample["labels"], copy_paste_metadata=metadata,
            invocation_seed=torch.randint(2**32, ()).item(),
        )
        # #写一段保存result["image"]，result["mask"]的代码
        # import os
        # import imageio
        # os.makedirs("output", exist_ok=True)
        # imageio.imwrite(os.path.join("output", f"image_{index}.png"), result["image"])
        # imageio.imwrite(os.path.join("output", f"mask_{index}.png"), result["mask"])

        return {**sample, "query": result["image"], "labels": result["mask"]}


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
