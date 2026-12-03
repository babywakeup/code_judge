"""Augment raw image pairs and prepare model inputs."""

from copy import copy
from math import ceil, exp, hypot, isfinite, log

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
                 rotation_range: tuple[float, float] = (-180.0, 180.0),
                 color_jitter_prob: float = 0.0, color_jitter_brightness: float = 0.1,
                 color_jitter_contrast: float = 0.1, opacity_range: tuple[float, float] = (1.0, 1.0),
                 blend_mode: str = "hard", blend_sigma_range: tuple[float, float] = (0.3, 0.7),
                 ratio_prob: float = 0.0, ratio_range: tuple[float, float] = (0.8, 1.25)):
        if not 0 <= prob <= 1:
            raise ValueError("prob must be in [0,1]")
        if len(scale) != 2 or not 0 < scale[0] <= scale[1] < float("inf"):
            raise ValueError("scale must contain two ordered positive, finite factors")
        if not 0 <= ratio_prob <= 1:
            raise ValueError("ratio_prob must be in [0,1]")
        if len(ratio_range) != 2 or not 0 < ratio_range[0] <= ratio_range[1] < float("inf"):
            raise ValueError("ratio_range must contain two ordered positive, finite factors")
        if type(num_donors) is not int or num_donors < 1:
            raise ValueError("num_donors must be a positive integer")
        if not 0 <= rotation_prob <= 1:
            raise ValueError("rotation_prob must be in [0,1]")
        if (len(rotation_range) != 2 or not all(map(isfinite, rotation_range))
                or rotation_range[0] > rotation_range[1]):
            raise ValueError("rotation_range must contain two ordered finite angles")
        for name, value in (
            ("color_jitter_prob", color_jitter_prob), ("color_jitter_brightness", color_jitter_brightness),
            ("color_jitter_contrast", color_jitter_contrast),
        ):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0,1]")
        if len(opacity_range) != 2 or not 0 < opacity_range[0] <= opacity_range[1] <= 1:
            raise ValueError("opacity_range must contain two ordered values in (0,1]")
        if blend_mode not in ("hard", "gaussian"):
            raise ValueError("blend_mode must be hard or gaussian")
        if len(blend_sigma_range) != 2 or not 0 <= blend_sigma_range[0] <= blend_sigma_range[1] < float("inf"):
            raise ValueError("blend_sigma_range must contain two ordered nonnegative finite values")
        self.dataset = dataset
        self.donor_dataset = dataset if donor_dataset is None else donor_dataset
        self.prob = prob
        self.scale = tuple(scale)
        self.num_donors = num_donors
        self.ratio_prob = ratio_prob
        self._log_ratio_range = tuple(log(value) for value in ratio_range)
        self.rotation_prob = rotation_prob
        self.opacity_range = tuple(opacity_range)
        self.blend_mode = blend_mode
        self._donor_rotation = None
        self._donor_color = None
        if self.prob:
            try:
                from albumentations import ColorJitter, Compose, CopyAndPaste, Rotate
            except ImportError as exc:
                raise ImportError("CopyPasteDataset requires AlbumentationsX >= 2.6.6 and OpenCV") from exc
            self._transform = Compose(
                [CopyAndPaste(scale_range=self.scale, blend_mode=blend_mode,
                              blend_sigma_range=blend_sigma_range, p=1.0)],
                telemetry=False,
            )
            if self.rotation_prob:
                self._donor_rotation = Compose(
                    [Rotate(angle_range=rotation_range, p=1.0)], telemetry=False,
                )
            if color_jitter_prob:
                self._donor_color = Compose(
                    [ColorJitter(
                        brightness_range=(1 - color_jitter_brightness, 1 + color_jitter_brightness),
                        contrast_range=(1 - color_jitter_contrast, 1 + color_jitter_contrast),
                        saturation_range=(1, 1), hue_range=(0, 0), p=color_jitter_prob,
                    )],
                    telemetry=False,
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

    def _resize_donor_aspect_ratio(
        self, image: np.ndarray, footprint: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not self.ratio_prob or torch.rand(()).item() >= self.ratio_prob:
            return image, footprint

        import cv2

        points = cv2.findNonZero(footprint)
        if len(points) < 2:
            return image, footprint
        rectangle = cv2.minAreaRect(points)
        corners = cv2.boxPoints(rectangle)
        edges = np.roll(corners, -1, axis=0) - corners
        long_edge = max(edges, key=lambda edge: edge @ edge)
        length = np.linalg.norm(long_edge)
        if length == 0:
            return image, footprint
        long_axis = long_edge / length

        log_ratio = torch.empty((), dtype=torch.float64).uniform_(*self._log_ratio_range).item()
        long_scale = exp(log_ratio / 2)
        short_scale = 1 / long_scale
        linear = short_scale * np.eye(2) + (long_scale - short_scale) * np.outer(long_axis, long_axis)
        center = np.asarray(rectangle[0])
        offset = center - linear @ center

        # Bound the full transformed pixel cells to avoid clipping the donor.
        height, width = footprint.shape
        bounds = (np.array([[0, 0], [width, 0], [0, height], [width, height]]) - 0.5) @ linear.T + offset
        origin = np.floor(bounds.min(axis=0) + 0.5).astype(int)
        end = np.ceil(bounds.max(axis=0) + 0.5).astype(int)
        size = tuple(map(int, end - origin))
        matrix = np.column_stack((linear, offset - origin))
        resized_mask = cv2.warpAffine(footprint, matrix, size, flags=cv2.INTER_NEAREST)
        if not resized_mask.any():
            return image, footprint
        resized_image = cv2.warpAffine(
            image, matrix, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
        return resized_image, resized_mask

    def _rotate_donor(self, image: np.ndarray, footprint: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._donor_rotation is None or torch.rand(()).item() >= self.rotation_prob:
            return image, footprint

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
        image = donor["query"]
        if self.ratio_prob or self._donor_rotation is not None or self._donor_color is not None:
            rows, cols = np.nonzero(footprint)
            crop = np.s_[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
            image, footprint = self._resize_donor_aspect_ratio(image[crop], footprint[crop])
            image, footprint = self._rotate_donor(image, footprint)
        if self._donor_color is not None:
            image = self._donor_color(image=image, invocation_seed=torch.randint(2**32, ()).item())["image"]
        return {"image": image, "mask": footprint, "semantic_mask": footprint * 255}

    def _paste(self, image: np.ndarray, labels: np.ndarray, donors: list[dict]) -> dict:
        return self._transform(
            image=image, mask=labels, copy_paste_metadata=donors,
            invocation_seed=torch.randint(2**32, ()).item(),
        )

    def _paste_donors(self, image: np.ndarray, labels: np.ndarray, donors: list[dict]) -> dict:
        if self.blend_mode == "hard" and self.opacity_range == (1.0, 1.0):
            return self._paste(image, labels, donors)

        image, labels = image.copy(), labels.copy()
        empty_mask = np.zeros_like(labels)
        for donor in donors:
            # An empty target mask lets us recover the new footprint even over an existing defect.
            result = self._paste(image, empty_mask, [donor])
            pasted = result["mask"] == 255
            opacity = torch.empty(()).uniform_(*self.opacity_range).item()
            blended = (1 - opacity) * image[pasted] + opacity * result["image"][pasted]
            image[pasted] = np.rint(blended).astype(image.dtype)
            labels[pasted] = 255
        return {"image": image, "mask": labels}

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
        result = self._paste_donors(sample["query"], sample["labels"], metadata)
        # Copy-Paste 调试预览，正式训练时可注释此块。
        # from pathlib import Path
        # from uuid import uuid4

        # preview_dir = Path("output")
        # preview_dir.mkdir(exist_ok=True)
        # image = Image.fromarray(result["image"])
        # alpha = Image.fromarray(result["mask"]).point([0] * 255 + [112])
        # overlay = Image.composite(Image.new("RGB", image.size, (255, 0, 0)), image, alpha)
        # overlay.save(preview_dir / f"copy_paste_{uuid4().hex}.png")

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
