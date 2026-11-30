"""Batch indices with matching model input geometry."""

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterator

import torch
from torch.utils.data import ConcatDataset, Dataset, Sampler, Subset


def _output_size(dataset: Dataset, index: int) -> tuple[int, int]:
    if isinstance(dataset, Subset):
        return _output_size(dataset.dataset, dataset.indices[index])
    if isinstance(dataset, ConcatDataset):
        if index < 0:
            index += len(dataset)
        if not 0 <= index < len(dataset):
            raise IndexError(index)
        child = bisect_right(dataset.cumulative_sizes, index)
        offset = dataset.cumulative_sizes[child - 1] if child else 0
        return _output_size(dataset.datasets[child], index - offset)
    output_size = getattr(dataset, "output_size", None)
    if not callable(output_size):
        raise TypeError(f"{type(dataset).__name__} must implement output_size(index)")
    height, width = output_size(index)
    return height, width


class BucketBatchSampler(Sampler[list[int]]):
    """Group indices by final (height, width) and batch each bucket separately."""

    def __init__(self, dataset: Dataset, batch_size: int, *, shuffle: bool = True,
                 drop_last: bool = False):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last

        buckets = defaultdict(list)
        for index in range(len(dataset)):
            buckets[_output_size(dataset, index)].append(index)
        self._buckets = tuple(buckets.values())

    def __len__(self) -> int:
        remainder = 0 if self.drop_last else self.batch_size - 1
        return sum((len(bucket) + remainder) // self.batch_size for bucket in self._buckets)

    def __iter__(self) -> Iterator[list[int]]:
        batches = []
        for bucket in self._buckets:
            indices = bucket
            if self.shuffle:
                indices = [bucket[i] for i in torch.randperm(len(bucket)).tolist()]
            stop = len(indices)
            if self.drop_last:
                stop -= stop % self.batch_size
            for start in range(0, stop, self.batch_size):
                batches.append(indices[start:start + self.batch_size])

        if self.shuffle:
            for index in torch.randperm(len(batches)).tolist():
                yield batches[index]
        else:
            yield from batches
