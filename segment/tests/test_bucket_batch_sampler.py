"""Check homogeneous batches across concatenated datasets."""

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

from segment.data import BucketBatchSampler, ProcessedDataset, TargetSizeDataset


def _dataset():
    image = np.zeros((28, 42, 3), dtype=np.uint8)
    raw = [{"reference": image, "query": image, "labels": image[..., 0]}] * 3
    source = ProcessedDataset(raw)
    target = ProcessedDataset(TargetSizeDataset(raw, size=(42, 28)))
    return ConcatDataset([source, target])


def test_batches_use_final_height_and_width():
    dataset = _dataset()
    sampler = BucketBatchSampler(dataset, batch_size=2, shuffle=False)
    loader = DataLoader(dataset, batch_sampler=sampler)
    assert list(sampler) == [[0, 1], [2], [3, 4], [5]]
    shapes = [tuple(batch["labels"].shape) for batch in loader]
    assert shapes == [(2, 28, 42), (1, 28, 42), (2, 42, 28), (1, 42, 28)]
    assert len(loader) == len(shapes)


def test_subset_drop_last_and_global_seed():
    dataset = Subset(_dataset(), [0, 3, 1, 4, 2, -1])
    sampler = BucketBatchSampler(dataset, batch_size=2, drop_last=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        batches = list(sampler)
        torch.manual_seed(42)
        assert batches == list(sampler)
    assert len(sampler) == len(batches) == 2
    assert all(len(batch) == 2 and len({i % 2 for i in batch}) == 1 for batch in batches)
    assert len({index for batch in batches for index in batch}) == 4
