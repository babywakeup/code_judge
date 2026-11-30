"""Random resize and crop preserve the paired image and label geometry."""

import numpy as np
import torch

from segment.data import ProcessedDataset, TargetSizeDataset
from segment.models.scene_change import SceneChangeProcessor


def test_random_resize_crop_keeps_pairs_and_labels_aligned():
    labels = np.zeros((16, 32), dtype=np.uint8)
    labels[:, 16:] = 255
    query = np.repeat(labels[..., None], 3, axis=2)
    raw = [{"reference": 255 - query, "query": query, "labels": labels}]
    dataset = TargetSizeDataset(raw, size=(28, 28), scale_range=(1.0, 1.0))

    processor = SceneChangeProcessor(mask_value_map={0: 0, 1: 1})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        first = dataset[0]
        second = dataset[0]
        torch.manual_seed(0)
        processed = ProcessedDataset(dataset, processor=processor)[0]

    assert processor.mask_value_map == {0: 0, 1: 1}
    assert first["labels"].dtype == np.uint8
    assert processed["labels"].dtype == torch.int64

    assert len(dataset) == 1
    assert first["target_size"] == (28, 28)
    assert first["query"].shape == first["reference"].shape == (28, 28, 3)
    assert first["labels"].shape == (28, 28)
    assert set(np.unique(first["labels"])) <= {0, 255}
    np.testing.assert_array_equal(first["query"][..., 0] > 127, first["labels"] == 255)
    np.testing.assert_allclose(first["reference"].astype(int) + first["query"], 255, atol=1)
    assert not np.array_equal(first["query"], second["query"])
    assert raw[0]["query"].shape == (16, 32, 3)
    assert set(processed) == {"pixel_values", "pixel_values_pair", "labels"}
    np.testing.assert_array_equal(processed["labels"], first["labels"] == 255)


def test_global_seed_controls_the_augmentation_sequence():
    query = np.arange(64 * 96 * 3, dtype=np.int32).astype(np.uint8).reshape(64, 96, 3)
    raw = [{"reference": query, "query": query, "labels": np.zeros((64, 96), dtype=np.uint8)}]
    dataset = TargetSizeDataset(raw, size=(28, 28))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        sequence = [dataset[0]["query"] for _ in range(3)]
        torch.manual_seed(42)
        for image in sequence:
            np.testing.assert_array_equal(image, dataset[0]["query"])
        torch.manual_seed(43)
        assert not np.array_equal(sequence[0], dataset[0]["query"])

    assert not np.array_equal(sequence[0], sequence[1])


def test_processed_output_size_matches_patch_aligned_tensors():
    labels = np.zeros((29, 40), dtype=np.uint8)
    labels[:, 20:] = 255
    query = np.repeat(labels[..., None], 3, axis=2)
    raw = [{"reference": query, "query": query, "labels": labels}]
    processor = SceneChangeProcessor(patch_size=14)
    targeted = TargetSizeDataset(raw, size=(31, 36), scale_range=(1, 1))
    for dataset in (raw, targeted):
        processed = ProcessedDataset(dataset, processor=processor)
        assert processed.output_size(0) == (28, 42)
        sample = processed[0]
        assert sample["pixel_values"].shape == sample["pixel_values_pair"].shape == (3, 28, 42)
        assert sample["labels"].shape == (28, 42)
        assert set(sample["labels"].unique().tolist()) == {0, 1}
    assert processor.size is None


def test_target_size_metadata_does_not_decode_images():
    class UnreadableDataset:
        def __len__(self):
            return 1

        def __getitem__(self, index):
            raise AssertionError("Size lookup should not decode a sample")

    dataset = ProcessedDataset(TargetSizeDataset(UnreadableDataset(), size=(450, 680)))
    assert dataset.output_size(0) == (448, 686)
