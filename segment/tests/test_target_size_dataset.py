"""Random resize and crop preserve the paired image and label geometry."""

from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest
import torch
from torchvision.transforms import RandomResizedCrop

from segment.data import CopyPasteDataset, ProcessedDataset, TargetSizeDataset
from segment.models.scene_change import SceneChangeProcessor


def test_random_resize_crop_keeps_pairs_and_labels_aligned():
    labels = np.zeros((16, 32), dtype=np.uint8)
    labels[:, 16:] = 255
    query = np.repeat(labels[..., None], 3, axis=2)
    raw = [{"reference": 255 - query, "query": query, "labels": labels}]
    dataset = TargetSizeDataset(raw, size=(28, 28), scale=(0.5, 0.5), ratio=(1, 1))

    processor = SceneChangeProcessor(mask_value_map={0: 0, 1: 1})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        first = dataset[0]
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
    assert raw[0]["query"].shape == (16, 32, 3)
    assert set(processed) == {"pixel_values", "pixel_values_pair", "labels"}
    np.testing.assert_array_equal(processed["labels"], first["labels"] == 255)


def test_copy_paste_rescales_one_defect_and_updates_query_mask():
    pytest.importorskip("albumentations", minversion="2.6.6")
    labels = np.zeros((28, 28), dtype=np.uint8)
    query = np.zeros((28, 28, 3), dtype=np.uint8)
    reference = query.copy()
    sample = {"reference": reference, "query": query, "labels": labels, "name": "example"}
    donor_labels = np.zeros((16, 20), dtype=np.uint8)
    donor_labels[2:6, 2:6] = 255
    donor_labels[8:12, 2:6] = 255
    donor_query = np.repeat(donor_labels[..., None], 3, axis=2)
    donors = [{"query": donor_query, "labels": donor_labels}]
    dataset = CopyPasteDataset([sample], donor_dataset=donors, prob=1.0, scale=(0.5, 0.5))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        augmented = dataset[0]
        torch.manual_seed(42)
        processed = ProcessedDataset(dataset)[0]

    assert augmented["reference"] is reference
    assert augmented["name"] == "example"
    assert dataset.spatial_size(0) == (28, 28)
    assert np.count_nonzero(labels) == 0
    assert np.count_nonzero(query[..., 0]) == 0
    assert np.count_nonzero(donor_labels) == 32
    assert np.count_nonzero(augmented["labels"]) == 4
    np.testing.assert_array_equal(augmented["query"][..., 0], augmented["labels"])
    np.testing.assert_array_equal(processed["labels"], augmented["labels"] == 255)


def test_copy_paste_changes_diagonal_defect_ratio_in_its_own_axes():
    pytest.importorskip("albumentations", minversion="2.6.6")
    cv2 = pytest.importorskip("cv2")
    rows, cols = np.indices((64, 64))
    footprint = (np.abs(rows - cols) <= 4) & (np.abs(rows + cols - 63) <= 24)
    donor = {"query": np.repeat(np.where(footprint, 200, 100).astype(np.uint8)[..., None], 3, axis=2),
             "labels": footprint.astype(np.uint8) * 255}
    target = {"query": np.zeros((96, 96, 3), dtype=np.uint8),
              "labels": np.zeros((96, 96), dtype=np.uint8)}
    dataset = CopyPasteDataset([target], donor_dataset=[donor], prob=1.0, scale=(1.0, 1.0),
                               ratio_prob=1.0, ratio_range=(1.25, 1.25))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        sample = dataset[0]
    _, original_sides, original_angle = cv2.minAreaRect(cv2.findNonZero(donor["labels"]))
    _, pasted_sides, pasted_angle = cv2.minAreaRect(cv2.findNonZero(sample["labels"]))
    assert max(pasted_sides) / min(pasted_sides) > 1.1 * max(original_sides) / min(original_sides)
    assert pasted_angle == pytest.approx(original_angle, abs=2)
    assert np.count_nonzero(sample["labels"]) == pytest.approx(footprint.sum(), rel=0.15)
    np.testing.assert_array_equal(sample["query"][..., 0] > 0, sample["labels"] == 255)


def test_copy_paste_rotates_edge_defect_and_its_mask():
    pytest.importorskip("albumentations", minversion="2.6.6")
    target_mask = np.zeros((28, 28), dtype=np.uint8)
    target = np.zeros((28, 28, 3), dtype=np.uint8)
    donor_mask = np.zeros((16, 20), dtype=np.uint8)
    donor_mask[:4, :12] = 255
    donor = np.repeat(donor_mask[..., None], 3, axis=2)
    wrapper = CopyPasteDataset(
        [{"query": target, "labels": target_mask}],
        donor_dataset=[{"query": donor, "labels": donor_mask}],
        prob=1.0, scale=(1.0, 1.0), rotation_prob=1.0, rotation_range=(90.0, 90.0),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        sample = wrapper[0]
    rows, cols = np.nonzero(sample["labels"])
    assert (np.ptp(rows) + 1, np.ptp(cols) + 1) == (12, 4)
    assert rows.size == 48
    np.testing.assert_array_equal(sample["query"][..., 0], sample["labels"])


@pytest.mark.parametrize("blend_mode", ["hard", "gaussian"])
def test_copy_paste_opacity_preserves_background_and_binary_mask(blend_mode):
    pytest.importorskip("albumentations", minversion="2.6.6")
    target = np.full((28, 28, 3), 50, dtype=np.uint8)
    labels = np.zeros((28, 28), dtype=np.uint8)
    donor = {"query": np.full((7, 7, 3), 200, dtype=np.uint8),
             "labels": np.full((7, 7), 255, dtype=np.uint8)}
    dataset = CopyPasteDataset(
        [{"query": target, "labels": labels}], donor_dataset=[donor],
        prob=1.0, scale=(1.0, 1.0), opacity_range=(0.5, 0.5),
        blend_mode=blend_mode, blend_sigma_range=(0.7, 0.7),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        result = dataset[0]
    footprint = result["labels"] == 255
    assert footprint.sum() == 49
    assert np.all(result["labels"][~footprint] == 0)
    assert np.all(result["query"][~footprint] == 50)
    pixels = result["query"][footprint]
    assert pixels.max() == 125
    if blend_mode == "hard":
        assert pixels.min() == 125
    else:
        assert 50 < pixels.min() < 125
    assert np.all(target == 50)


@pytest.mark.parametrize("brightness", [0.0, 0.2])
def test_copy_paste_donor_color_keeps_the_footprint(brightness):
    pytest.importorskip("albumentations", minversion="2.6.6")
    footprint = np.full((5, 5), 255, dtype=np.uint8)
    donor = {"query": np.broadcast_to(np.array([150, 100, 50], dtype=np.uint8), (5, 5, 3)).copy(),
             "labels": footprint}
    dataset = CopyPasteDataset([donor], color_jitter_prob=1.0, color_jitter_brightness=brightness,
                               color_jitter_contrast=0.0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        metadata = dataset._defect_metadata(donor)
    if brightness:
        assert np.any(metadata["image"] != donor["query"])
    else:
        np.testing.assert_array_equal(metadata["image"], donor["query"])
    np.testing.assert_array_equal(metadata["semantic_mask"], footprint)
    assert np.all(donor["query"] == [150, 100, 50])


def test_copy_paste_skips_empty_masks_and_disabled_augmentation():
    labels = np.zeros((16, 16), dtype=np.uint8)
    query = np.zeros((16, 16, 3), dtype=np.uint8)
    sample = {"reference": query, "query": query, "labels": labels}
    assert CopyPasteDataset([sample], prob=0.0)[0] is sample
    pytest.importorskip("albumentations", minversion="2.6.6")
    assert CopyPasteDataset([sample], prob=1.0)[0] is sample
    labels[0, 0] = 255
    assert CopyPasteDataset([sample], prob=0.0)[0] is sample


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


def test_color_jitter_shares_parameters_without_changing_labels():
    query = np.arange(28 * 28 * 3, dtype=np.int32).astype(np.uint8).reshape(28, 28, 3)
    labels = (query[..., 0] > 127).astype(np.uint8) * 255
    raw = [{"reference": query.copy(), "query": query, "labels": labels}]
    original = ProcessedDataset(raw)[0]
    dataset = ProcessedDataset(raw, color_jitter_prob=1.0, color_jitter_brightness=0.1, color_jitter_contrast=0.1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        augmented = dataset[0]
        torch.manual_seed(42)
        repeated = dataset[0]

    assert not torch.equal(augmented["pixel_values"], original["pixel_values"])
    assert torch.equal(augmented["pixel_values"], augmented["pixel_values_pair"])
    assert torch.equal(augmented["pixel_values"], repeated["pixel_values"])
    assert torch.equal(augmented["labels"], original["labels"])
    assert augmented["pixel_values"].shape == original["pixel_values"].shape


def test_gaussian_blur_shares_sigma_and_preserves_labels():
    labels = (np.indices((28, 28)).sum(axis=0) % 2).astype(np.uint8) * 255
    query = np.repeat(labels[..., None], 3, axis=2)
    raw = [{"reference": query.copy(), "query": query, "labels": labels}]
    original = ProcessedDataset(raw)[0]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        blurred = ProcessedDataset(raw, gaussian_blur_prob=1.0)[0]

    assert not torch.equal(blurred["pixel_values"], original["pixel_values"])
    torch.testing.assert_close(blurred["pixel_values"], blurred["pixel_values_pair"])
    torch.testing.assert_close(blurred["labels"], original["labels"])


def test_processed_output_size_matches_patch_aligned_tensors():
    labels = np.zeros((29, 40), dtype=np.uint8)
    labels[:, 20:] = 255
    query = np.repeat(labels[..., None], 3, axis=2)
    raw = [{"reference": query, "query": query, "labels": labels}]
    processor = SceneChangeProcessor(patch_size=14)
    targeted = TargetSizeDataset(raw, size=(31, 36), scale=(1, 1), ratio=(1, 2))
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


def test_shared_crop_is_sampled_once():
    query = np.random.default_rng(2).integers(0, 256, (38, 53, 3), dtype=np.uint8)
    labels = (query[..., 0] > 127).astype(np.uint8) * 255
    raw = [{"reference": 255 - query, "query": query, "labels": labels}]
    dataset = TargetSizeDataset(raw, size=(24, 40))

    with patch.object(RandomResizedCrop, "get_params", return_value=(7, 11, 20, 24)) as get_params:
        sample = dataset[0]
    get_params.assert_called_once()
    crop = (11, 7, 35, 27)
    for key in ("reference", "query", "labels"):
        interpolation = Image.Resampling.NEAREST if key == "labels" else Image.Resampling.BILINEAR
        expected = Image.fromarray(raw[0][key]).crop(crop).resize((40, 24), interpolation)
        np.testing.assert_array_equal(sample[key], np.array(expected))
