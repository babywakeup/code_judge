"""Inference for change segmentation against a fixed template image."""

from os import PathLike

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from .models import SceneChangeForSemanticSegmentation, SceneChangeImageProcessor


class Segmenter:
    """Compare aligned RGB images against the template supplied at initialization."""

    def __init__(
        self,
        checkpoint_dir: str | PathLike[str],
        template_image: str | PathLike[str] | Image.Image,
        *,
        device: str | torch.device | None = None,
    ):
        self._template = self._load_rgb(template_image)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self._processor = SceneChangeImageProcessor.from_pretrained(
            checkpoint_dir, local_files_only=True,
        )
        self._model = SceneChangeForSemanticSegmentation.from_pretrained(
            checkpoint_dir, local_files_only=True,
        ).to(self.device).eval()

    @staticmethod
    def _load_rgb(image: str | PathLike[str] | Image.Image) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        with Image.open(image) as source:
            return source.convert("RGB")

    def _infer(self, image):
        query = self._load_rgb(image)
        if query.size != self._template.size:
            raise ValueError(
                f"Query image size {query.size} must match template size {self._template.size}"
            )
        inputs = self._processor(
            images=self._template, images_pair=query, return_tensors="pt",
        ).to(self.device)
        return self._model(**inputs), (query.height, query.width)

    @torch.inference_mode()
    def predict(self, image: str | PathLike[str] | Image.Image) -> np.ndarray:
        """Return an H x W uint8 mask with 0 for unchanged and 1 for changed."""
        outputs, size = self._infer(image)
        mask, = self._processor.post_process_semantic_segmentation(
            outputs, target_sizes=[size],
        )
        return mask.to(device="cpu", dtype=torch.uint8).numpy()

    @torch.inference_mode()
    def predict_confidence(self, image: str | PathLike[str] | Image.Image) -> np.ndarray:
        """Return the per-pixel probability of change at the query image size."""
        outputs, size = self._infer(image)
        logits = outputs.logits.float()
        if logits.shape[-2:] != size:
            logits = F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
        foreground = logits.softmax(dim=1)[0, 1:]
        return foreground.sum(dim=0).clamp_max_(1).cpu().numpy()
