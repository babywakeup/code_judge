"""Offline VL-CMU-CD loader tests using generated paired images."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from segment.data import DiffViewVLCMUCD, ProcessedDataset, VLCMUCD


class VLCMUCDTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.parent = Path(self.temp.name)
        self.root = self.parent / "VL-CMU-CD-binary255"
        for split in ("train", "test"):
            for folder in ("t0", "t1", "mask"):
                (self.root / split / folder).mkdir(parents=True)

        # Five sequences with four views each exercise grouping by camera angle.
        for seq in range(5):
            for angle in (0, 90, 180, 270):
                self.write("train", f"001_1_{seq:02}_{angle}.png", seq)
        self.write("train", "013_1_00_0.png", 9)
        # This source has one view per sequence and a separate singleton group.
        self.write("test", "000_1_00_0.png", 1)
        self.write("test", "000_1_01_0.png", 2)
        self.write("test", "006_1_00_0.png", 3)

    def write(self, split, name, sequence):
        before = np.full((28, 28, 3), sequence * 10, dtype=np.uint8)
        after = np.full((28, 28, 3), sequence * 10 + 60, dtype=np.uint8)
        mask = np.zeros((28, 28), dtype=np.uint8)
        mask[:, :4] = 127
        for folder, array in (("t0", before), ("t1", after), ("mask", mask)):
            Image.fromarray(array).save(self.root / split / folder / name)

    def test_combined_sources_and_root_detection(self):
        dataset = VLCMUCD(self.parent)
        self.assertEqual(len(dataset), 24)
        self.assertEqual(set(dataset.group_ids), {"000", "001", "006", "013"})
        self.assertEqual(dataset.root, self.root.resolve())
        self.assertEqual(dataset.filenames, VLCMUCD(self.root).filenames)
        test_source = VLCMUCD(self.root / "test")
        self.assertEqual(len(test_source), 3)
        self.assertEqual(test_source.filenames[0], dataset.filenames[0])

    def test_raw_and_processed_sample(self):
        dataset = VLCMUCD(self.parent)
        self.assertEqual(dataset.spatial_size(0), (28, 28))
        before, after, labels = dataset.get_raw_sample(0)
        self.assertEqual(before.shape, (28, 28, 3))
        self.assertEqual(after.shape, (28, 28, 3))
        self.assertEqual(labels.dtype, np.uint8)
        self.assertEqual(set(np.unique(labels)), {0, 255})

        raw = dataset[0]
        self.assertEqual(set(raw), {"reference", "query", "labels"})
        np.testing.assert_array_equal(raw["reference"], after)
        np.testing.assert_array_equal(raw["query"], before)
        sample = ProcessedDataset(dataset)[0]
        self.assertEqual(set(sample), {"pixel_values", "pixel_values_pair", "labels"})
        for key, image in (("pixel_values", after), ("pixel_values_pair", before)):
            expected = torch.from_numpy(image).permute(2, 0, 1).float() / 255
            torch.testing.assert_close(sample[key], expected)
        self.assertEqual(sample["pixel_values"].shape, (3, 28, 28))
        self.assertEqual(sample["pixel_values_pair"].shape, (3, 28, 28))
        self.assertEqual(sample["labels"].shape, (28, 28))
        self.assertEqual(sample["labels"].dtype, torch.int64)
        self.assertEqual(set(sample["labels"].unique().tolist()), {0, 1})
        self.assertGreaterEqual(sample["pixel_values"].min().item(), 0)
        self.assertLessEqual(sample["pixel_values"].max().item(), 1)

        batch = next(iter(DataLoader(ProcessedDataset(dataset), batch_size=2)))
        self.assertEqual(batch["pixel_values"].shape, (2, 3, 28, 28))
        self.assertEqual(batch["labels"].shape, (2, 28, 28))

    def test_shifted_pairs_with_mixed_view_counts(self):
        shifted = DiffViewVLCMUCD(self.parent, adjacent_distance=1)
        self.assertEqual(len(shifted), 17)
        self.assertEqual(shifted.filenames[:2], ("000_1_00.01_0.png", "001_1_00.01_0.png"))
        before, after, labels = shifted.get_raw_sample(1)
        self.assertTrue(np.all(before == 0))
        self.assertTrue(np.all(after == 70))
        self.assertEqual(labels[:, :4].sum(), 28 * 4 * 255)

        reverse = DiffViewVLCMUCD(self.parent, adjacent_distance=-1)
        self.assertEqual(len(reverse), 17)
        before, after, _ = reverse.get_raw_sample(0)
        self.assertTrue(np.all(before == 20))
        self.assertTrue(np.all(after == 70))

    def test_errors_and_indexing(self):
        with self.assertRaises(ValueError):
            DiffViewVLCMUCD(self.parent, adjacent_distance=0)
        with self.assertRaises(ValueError):
            DiffViewVLCMUCD(self.parent, adjacent_distance=1.5)
        with self.assertRaises(IndexError):
            VLCMUCD(self.parent)[24]
        with self.assertRaises(FileNotFoundError):
            VLCMUCD(self.parent, filenames=["000_1_99_0.png"])
        with self.assertRaises(ValueError):
            VLCMUCD(self.parent, filenames=["../invalid.png"])
        np.testing.assert_array_equal(
            VLCMUCD(self.parent)[-1]["labels"],
            VLCMUCD(self.parent)[23]["labels"],
        )


if __name__ == "__main__":
    unittest.main()
