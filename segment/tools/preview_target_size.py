"""Show source-sized and explicitly sized SD1 batches."""

import argparse

from torch.utils.data import DataLoader

from segment.data import ProcessedDataset, SD1, TargetSizeDataset
from segment.models.scene_change import SceneChangeProcessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", help="SD1 root containing good and bad")
    parser.add_argument("--height", type=int, default=448)
    parser.add_argument("--width", type=int, default=448)
    args = parser.parse_args()

    raw = SD1(args.dataset)
    processor = SceneChangeProcessor()
    source = ProcessedDataset(raw, processor=processor)
    target = ProcessedDataset(
        TargetSizeDataset(raw, size=(args.height, args.width)),
        processor=processor,
    )
    for name, dataset in (("source", source), ("target", target)):
        batch = next(iter(DataLoader(dataset, batch_size=1)))
        shapes = {key: tuple(value.shape) for key, value in batch.items()}
        print(f"{name} ({len(dataset)} pairs): {shapes}")


if __name__ == "__main__":
    main()
