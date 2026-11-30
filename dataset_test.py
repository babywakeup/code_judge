"""Run a smoke test for each local paired-image dataset."""

from functools import cache
from pathlib import Path

import numpy as np
import torch

from segment.data import BTAD, MVTec, PSCD, SD1, VLCMUCD, ProcessedDataset, TargetSizeDataset
from segment.models.scene_change.image_processing_scene_change import SceneChangeProcessor


@cache
def _processor(longest_edge):
    backbone = Path(__file__).resolve().parents[2] / "hf_cache/facebook/dinov3-vitb16-pretrain-lvd1689m"
    return SceneChangeProcessor.from_backbone_pretrained(backbone, input_size=longest_edge, size=None)


def _check_dataset(raw):
    index = 0
    sample = raw[index]
    labels = sample["labels"]
    raw_values = np.unique(labels)
    assert labels.dtype == np.uint8 and set(raw_values) <= {0, 255}
    assert labels.shape == sample["query"].shape[:2]
    print(f"{type(raw).__name__}: {len(raw)} samples, raw {labels.shape}, labels {raw_values.tolist()}")

    # Use an unaligned crop to exercise patch alignment in ProcessedDataset.
    target = TargetSizeDataset(raw, size=(450, 680))
    for description, dataset, longest_edge in (
        ("source, longest=448", raw, 448),
        ("source, longest=672", raw, 672),
        ("target crop=450x680, patch alignment", target, None),
    ):
        processed = ProcessedDataset(dataset, processor=_processor(longest_edge))
        inputs = processed[index]
        height, width = processed.output_size(index)
        patch_size = processed.processor.patch_size
        assert height % patch_size == width % patch_size == 0
        if longest_edge is not None:
            assert max(height, width) == longest_edge // patch_size * patch_size
        else:
            assert (height, width) == (448, 688)
        assert inputs["pixel_values"].shape == inputs["pixel_values_pair"].shape == (3, height, width)
        assert inputs["labels"].shape == (height, width)
        classes = inputs["labels"].unique().tolist()
        assert inputs["labels"].dtype == torch.int64 and set(classes) <= {0, 1}
        print(f"  {description}: {height}x{width}, labels {classes}")


def dataset_test_btad():
    _check_dataset(BTAD())


def dataset_test_mvtec():
    _check_dataset(MVTec())


def dataset_test_pscd():
    _check_dataset(PSCD())


def dataset_test_vl_cmu_cd():
    _check_dataset(VLCMUCD())


def dataset_test_sd1():
    _check_dataset(SD1())


if __name__ == "__main__":
    dataset_test_btad()
    dataset_test_mvtec()
    dataset_test_pscd()
    dataset_test_vl_cmu_cd()
    dataset_test_sd1()
