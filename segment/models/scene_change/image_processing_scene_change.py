"""Paired RGB image processing with synchronized label geometry."""

from collections.abc import Mapping

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from transformers import AutoConfig, AutoImageProcessor, BaseImageProcessor
from transformers.image_processing_utils import BatchFeature

_RGB_INTERPOLATION = {
    Image.Resampling.NEAREST: "nearest-exact",
    Image.Resampling.BILINEAR: "bilinear",
    Image.Resampling.BICUBIC: "bicubic",
}


class SceneChangeImageProcessor(BaseImageProcessor):
    """Single-modality processor for paired RGB images and segmentation labels."""

    model_input_names = ["pixel_values", "pixel_values_pair"]

    def __init__(self, size=None, input_size=None, patch_size=14, do_rescale=True, rescale_factor=1 / 255,
                 do_normalize=False, image_mean=None, image_std=None, input_data_format=None,
                 mask_value_map=None, ignore_index=255, resample=Image.Resampling.BILINEAR,
                 antialias=False, do_convert_rgb=True, **kwargs):
        super().__init__(**kwargs)
        if patch_size < 1:
            raise ValueError("patch_size must be positive")
        self.patch_size = patch_size
        self.set_input_size(input_size if input_size is not None else self._longest_edge(size))
        if resample not in _RGB_INTERPOLATION:
            raise ValueError("RGB resample must be nearest, bilinear or bicubic")
        self.resample = int(resample)
        self.antialias = antialias
        self.do_convert_rgb = do_convert_rgb
        self.do_rescale = do_rescale
        self.rescale_factor = rescale_factor
        self.do_normalize = do_normalize
        self.input_data_format = input_data_format
        self.image_mean = list(image_mean if image_mean is not None else [0.485, 0.456, 0.406])
        self.image_std = list(image_std if image_std is not None else [0.229, 0.224, 0.225])
        if len(self.image_mean) != 3 or len(self.image_std) != 3 or any(x <= 0 for x in self.image_std):
            raise ValueError("image_mean/std must contain three values; std must be positive")
        self.mask_value_map = ({int(k): int(v) for k, v in mask_value_map.items()}
                               if mask_value_map is not None else None)
        self.ignore_index = ignore_index

    @classmethod
    def from_backbone_pretrained(cls, backbone_name_or_path, input_size=None, local_files_only=True, **kwargs):
        backbone = AutoConfig.from_pretrained(backbone_name_or_path, local_files_only=local_files_only)
        patch_size = int(getattr(backbone, "patch_size", 14))
        pretrained = AutoImageProcessor.from_pretrained(backbone_name_or_path, local_files_only=local_files_only)
        options = {
            "patch_size": patch_size,
            "size": getattr(pretrained, "size", None) if getattr(pretrained, "do_resize", True) else None,
            "input_size": input_size,
            "antialias": getattr(pretrained, "antialias", True),
            "do_convert_rgb": getattr(pretrained, "do_convert_rgb", True),
        }
        for name in ("do_rescale", "rescale_factor", "do_normalize", "image_mean", "image_std",
                     "input_data_format", "resample"):
            value = getattr(pretrained, name, None)
            if value is not None:
                options[name] = value
        options.update(kwargs)
        return cls(**options)

    @staticmethod
    def _longest_edge(size):
        if size is None or isinstance(size, int):
            return size
        if not isinstance(size, Mapping):
            fields = ("longest_edge", "height", "width", "shortest_edge")
            size = {key: value for key in fields if (value := getattr(size, key, None)) is not None}
        if "longest_edge" in size:
            return int(size["longest_edge"])
        edges = [int(size[key]) for key in ("height", "width", "shortest_edge") if key in size]
        if not edges:
            raise ValueError("size must specify an image edge")
        return max(edges)

    def set_input_size(self, input_size):
        if input_size is None:
            self.size = None
            return
        longest_edge = int(input_size)
        if longest_edge < self.patch_size:
            raise ValueError("The longest edge must be at least one patch")
        self.size = {"longest_edge": longest_edge}

    @staticmethod
    def _validate_patch_dimensions(height, width, patch_size):
        if any(dimension < patch_size or dimension % patch_size for dimension in (height, width)):
            raise ValueError("size dimensions must be positive patch-size multiples")

    def _target_size(self, height, width):
        if self.size is None:
            target = (
                height // self.patch_size * self.patch_size,
                width // self.patch_size * self.patch_size,
            )
            if min(target) < self.patch_size:
                raise ValueError("Input image is smaller than one patch")
            return target
        patch = self.patch_size
        longest = self.size["longest_edge"] // patch * patch
        scale = longest / max(height, width)
        return tuple(min(longest, max(patch, int(dimension * scale / patch + 0.5) * patch))
                     for dimension in (height, width))

    @staticmethod
    def _resize(tensor, size, mode, antialias=False):
        if tensor.shape[-2:] == size:
            return tensor
        if tensor.ndim == 2:
            return F.interpolate(tensor[None, None], size=size, mode=mode)[0, 0]
        if mode in {"bilinear", "bicubic"}:
            return F.interpolate(tensor[None], size=size, mode=mode,
                                 align_corners=False, antialias=antialias)[0]
        return F.interpolate(tensor[None], size=size, mode=mode)[0]

    @staticmethod
    def _batch(images):
        if isinstance(images, (list, tuple)):
            return list(images)
        if isinstance(images, (np.ndarray, torch.Tensor)) and images.ndim == 4:
            return list(images)
        return [images]

    @staticmethod
    def _as_tensor(image):
        if isinstance(image, (Image.Image, np.ndarray)):
            return torch.from_numpy(np.array(image, copy=True))
        return image

    def _image_tensor(self, image, input_data_format):
        if isinstance(image, Image.Image):
            if self.do_convert_rgb:
                image = image.convert("RGB")
            input_data_format = "channels_last"
        image = self._as_tensor(image)
        if not isinstance(image, torch.Tensor) or image.ndim != 3:
            raise ValueError("Each RGB image must be PIL, numpy HWC/CHW or torch CHW/HWC")
        if input_data_format is None:
            first, last = image.shape[0] == 3, image.shape[-1] == 3
            if first == last:
                raise ValueError("Ambiguous channel layout; pass input_data_format explicitly")
            input_data_format = "channels_first" if first else "channels_last"
        if input_data_format == "channels_last":
            image = image.permute(2, 0, 1)
        elif input_data_format != "channels_first":
            raise ValueError("input_data_format must be channels_first or channels_last")
        if image.shape[0] != 3:
            raise ValueError("Images must have three RGB channels")
        return image

    @classmethod
    def _mask_tensor(cls, mask):
        mask = cls._as_tensor(mask)
        if not isinstance(mask, torch.Tensor):
            raise ValueError("Mask must be PIL, numpy or torch")
        if mask.ndim == 3 and mask.shape[0] == 1:
            mask = mask.squeeze(0)
        elif mask.ndim == 3 and mask.shape[-1] == 1:
            mask = mask.squeeze(-1)
        if mask.ndim != 2 or (mask.is_floating_point() and not torch.equal(mask, mask.round())):
            raise ValueError("Each mask must be an H,W array of integer class IDs")
        return mask.long()

    def preprocess(self, images, images_pair, segmentation_maps=None, return_tensors="pt",
                   input_data_format=None, do_rescale=None, do_normalize=None,
                   output_size=None, **kwargs):
        if kwargs:
            raise TypeError(f"Unexpected processor arguments: {sorted(kwargs)}")
        if output_size is not None:
            output_size = tuple(output_size)
            self._validate_patch_dimensions(*output_size, self.patch_size)
        images, pairs = self._batch(images), self._batch(images_pair)
        if not images or len(images) != len(pairs):
            raise ValueError("Provide equally sized, nonempty image-pair batches")
        if segmentation_maps is None:
            masks = [None] * len(images)
        elif isinstance(segmentation_maps, (np.ndarray, torch.Tensor)) and segmentation_maps.ndim == 3:
            if len(images) == 1 and (segmentation_maps.shape[0] == 1 or segmentation_maps.shape[-1] == 1):
                masks = [segmentation_maps]
            else:
                masks = list(segmentation_maps)
        else:
            masks = self._batch(segmentation_maps)
        if len(masks) != len(images):
            raise ValueError("One segmentation map is required per image pair")
        rescale = self.do_rescale if do_rescale is None else do_rescale
        normalize = self.do_normalize if do_normalize is None else do_normalize
        data_format = self.input_data_format if input_data_format is None else input_data_format
        rgb_mode = _RGB_INTERPOLATION[self.resample]
        data = {"pixel_values": [], "pixel_values_pair": []}
        if segmentation_maps is not None:
            data["labels"] = []
        for image, pair, mask in zip(images, pairs, masks):
            x = self._image_tensor(image, data_format)
            y = self._image_tensor(pair, data_format)
            if x.shape != y.shape:
                raise ValueError("Each image pair must have equal original dimensions")
            size = output_size if output_size is not None else self._target_size(*x.shape[-2:])
            for key, tensor in zip(self.model_input_names, (x, y)):
                is_integer = not tensor.is_floating_point()
                tensor = tensor.float()
                if rescale and (is_integer or tensor.max() > 1):
                    tensor = tensor * self.rescale_factor
                tensor = self._resize(tensor, size, mode=rgb_mode, antialias=self.antialias)
                if normalize:
                    mean = tensor.new_tensor(self.image_mean)[:, None, None]
                    std = tensor.new_tensor(self.image_std)[:, None, None]
                    tensor = (tensor - mean) / std
                data[key].append(tensor)
            if mask is not None:
                mask = self._mask_tensor(mask)
                if mask.shape != x.shape[-2:]:
                    raise ValueError("Mask dimensions must match the original images")
                if self.mask_value_map is not None:
                    mapped = torch.full_like(mask, self.ignore_index)
                    for source, target in self.mask_value_map.items():
                        mapped[mask == source] = target
                    mask = mapped
                data["labels"].append(self._resize(mask.float(), size, mode="nearest").long())
        if return_tensors is None:
            return BatchFeature(data=data)
        if str(return_tensors) not in {"pt", "np", "TensorType.PYTORCH", "TensorType.NUMPY"}:
            raise ValueError("Only pt, np or None return_tensors are supported")
        try:
            data = {key: torch.stack(values) for key, values in data.items()}
        except RuntimeError as exc:
            raise ValueError("Batch image sizes differ; configure a fixed size or process separately") from exc
        if str(return_tensors) in {"np", "TensorType.NUMPY"}:
            data = {key: value.cpu().numpy() for key, value in data.items()}
        return BatchFeature(data=data)

    def post_process_semantic_segmentation(self, outputs, target_sizes=None):
        logits = outputs.logits
        if target_sizes is not None and len(target_sizes) != logits.shape[0]:
            raise ValueError("One target size is required per batch item")
        results = []
        for index, item in enumerate(logits):
            if target_sizes is not None:
                item = F.interpolate(item[None], size=tuple(target_sizes[index]),
                                     mode="bilinear", align_corners=False)[0]
            results.append(item.argmax(dim=0))
        return results


SceneChangeProcessor = SceneChangeImageProcessor

__all__ = ["SceneChangeImageProcessor", "SceneChangeProcessor"]
