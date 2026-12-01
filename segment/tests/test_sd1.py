"""Check that SD1 splits existing pairs without changing their contents."""

import json

import numpy as np
from PIL import Image
import pytest
import torch

from segment.data import ProcessedDataset, SD1


@pytest.fixture
def dataset(tmp_path):
    for folder, count in (("good", 12), ("bad", 7)):
        directory = tmp_path / folder
        directory.mkdir()
        for index in range(count):
            (directory / f"{index}.jpg").touch()
            if folder == "bad":
                (directory / f"{index}.json").touch()
    return SD1(tmp_path)


def test_train_val_split_uses_existing_pair_indices(dataset):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        global_state = torch.random.get_rng_state()
        train, val = dataset.train_val_split(val_fraction=0.2)
        assert torch.equal(torch.random.get_rng_state(), global_state)
        torch.manual_seed(2)
        repeat_train, repeat_val = dataset.train_val_split(val_fraction=0.2)
        _, other_val = dataset.train_val_split(val_fraction=0.2, seed=43)
    assert (len(dataset), len(train), len(val)) == (12, 10, 2)
    assert train.dataset is val.dataset is dataset
    assert set(train.indices).isdisjoint(val.indices)
    assert sorted(train.indices + val.indices) == list(range(len(dataset)))
    assert (train.indices, val.indices) == (repeat_train.indices, repeat_val.indices)
    assert set(val.indices) != set(other_val.indices)


@pytest.mark.parametrize("fraction", [0, 1])
def test_invalid_val_fraction(dataset, fraction):
    with pytest.raises(ValueError, match="val_fraction"):
        dataset.train_val_split(fraction)


def test_valid_height_crops_images_and_mask_and_updates_bucket_size(tmp_path):
    for folder in ("good", "bad"):
        directory = tmp_path / folder
        directory.mkdir()
        image = np.zeros((42, 28, 3), dtype=np.uint8)
        image[20:] = 170
        Image.fromarray(image).save(directory / "sample.png")
    (tmp_path / "bad/sample.json").write_text(json.dumps({
        "imageWidth": 28, "imageHeight": 42,
        "shapes": [{"shape_type": "polygon", "points": [[2, 8], [20, 8], [20, 30], [2, 30]]}],
    }))

    source = SD1(tmp_path, valid_height=None)[0]
    dataset = SD1(tmp_path, valid_height=20)
    cropped = dataset[0]
    for key in ("reference", "query", "labels"):
        np.testing.assert_array_equal(cropped[key], source[key][:20])
    assert set(np.unique(cropped["labels"])) == {0, 255}
    assert dataset.spatial_size(0) == (20, 28)
    assert SD1(tmp_path).spatial_size(0) == (42, 28)

    processed = ProcessedDataset(dataset)
    assert processed[0]["labels"].shape == processed.output_size(0) == (14, 28)
