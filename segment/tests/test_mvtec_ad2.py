"""Offline reference/query protocol tests using generated MVTec AD 2 files."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from segment.data import MVTecAD2
from segment.training.config import DataArguments, get_dataset_type, make_datasets


class MVTecAD2Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.parent = Path(self.temp.name)
        self.root = self.parent / "mvtec_ad_2"
        for category in ("can", "rice"):
            for folder in ("train/good", "validation/good", "test_public/good",
                           "test_public/bad", "test_public/ground_truth/bad",
                           "test_private", "test_private_mixed"):
                (self.root / category / folder).mkdir(parents=True)
            for index in range(3):
                self.write(category, f"train/good/{index:03}_regular.png", 10 + index)
            self.write(category, "validation/good/000_regular.png", 50)
            self.write(category, "test_public/good/000_regular.png", 90)
            # Public bad has MORE IDs than public good: names are not clean counterparts.
            for name in ("000_regular", "000_shift_1", "001_regular"):
                self.write(category, f"test_public/bad/{name}.png", 150)
                mask = np.zeros((28, 28), dtype=np.uint8)
                mask[:, :4] = 127
                Image.fromarray(mask).save(
                    self.root / category / "test_public/ground_truth/bad" / f"{name}_mask.png")
            self.write(category, "test_private/000_regular.png", 200)
            self.write(category, "test_private_mixed/000_mixed.png", 210)

    def write(self, category, name, value):
        array = np.full((28, 28, 3), value, dtype=np.uint8)
        array[:, :4] += 5
        Image.fromarray(array).save(self.root / category / name)

    def test_official_splits_and_root_resolution(self):
        self.assertEqual(len(MVTecAD2(self.parent)), 6)
        self.assertEqual(len(MVTecAD2(self.root, mode="val")), 2)
        self.assertEqual(len(MVTecAD2(self.root, mode="test")), 8)
        self.assertEqual(len(MVTecAD2(self.root / "can", mode="test")), 4)
        self.assertEqual(MVTecAD2(self.parent).root, self.root)
        ds = MVTecAD2(self.root, categories=["rice"], mode="test")
        self.assertEqual(ds.categories, ("rice",))
        self.assertEqual(len(set(ds.filenames)), len(ds))
        for mode in ("train", "val"):
            ds = MVTecAD2(self.root, mode=mode)
            for i, pair in enumerate(ds.pairs):
                self.assertNotIn("test_public", pair.query.parts)
                self.assertEqual(ds.get_raw_sample(i)[2].sum(), 0)

    def test_references_are_train_normals_not_matching_public_good(self):
        ds = MVTecAD2(self.root, mode="test")
        for pair in ds.pairs:
            self.assertEqual(pair.reference.parent, self.root / pair.category / "train/good")
        train = MVTecAD2(self.root)
        self.assertTrue(all(pair.reference != pair.query for pair in train.pairs))
        # Mask and query exist even without public good/001_regular.png.
        i = ds.filenames.index("can/test_public/bad/001_regular.png")
        before, after, mask = ds.get_raw_sample(i)
        self.assertLess(before.max(), 30)
        self.assertGreaterEqual(after.min(), 150)
        self.assertEqual(mask.sum(), 28 * 4)

    def test_reference_determinism_and_variant_grouping(self):
        first = MVTecAD2(self.root, mode="test", reference_seed=123)
        second = MVTecAD2(self.root, mode="test", reference_seed=123)
        self.assertEqual(first.pairs, second.pairs)
        a = first.filenames.index("can/test_public/bad/000_regular.png")
        b = first.filenames.index("can/test_public/bad/000_shift_1.png")
        self.assertEqual(first.pairs[a].reference, first.pairs[b].reference)

    def test_processed_sample_batch_and_flip(self):
        ds = MVTecAD2(self.root, mode="test", categories=["can"])
        i = ds.filenames.index("can/test_public/bad/000_regular.png")
        sample = ds[i]
        self.assertEqual(set(sample), {"pixel_values", "pixel_values_pair", "labels"})
        self.assertEqual(sample["pixel_values"].shape, (3, 28, 28))
        self.assertEqual(sample["labels"].dtype, torch.int64)
        self.assertEqual(set(np.unique(ds.get_raw_sample(i)[2])), {0, 1})
        flipped = MVTecAD2(self.root, mode="test", categories=["can"], hflip_prob=1)[i]
        for key in sample:
            torch.testing.assert_close(flipped[key], sample[key].flip(-1))
        batch = next(iter(DataLoader(ds, batch_size=2)))
        self.assertEqual(batch["pixel_values_pair"].shape, (2, 3, 28, 28))
        torch.testing.assert_close(ds[-1]["labels"], ds[len(ds) - 1]["labels"])
        with self.assertRaises(IndexError):
            ds[len(ds)]

    def test_private_has_no_fake_zero_labels(self):
        for mode in ("private", "private-mixed"):
            ds = MVTecAD2(self.root, mode=mode)
            self.assertEqual(len(ds), 2)
            self.assertFalse(ds.has_labels)
            self.assertIsNone(ds.get_raw_sample(0)[2])
            self.assertEqual(set(ds[0]), {"pixel_values", "pixel_values_pair"})

    def test_training_factory_warns_and_does_not_leak_test(self):
        args = DataArguments(dataset="mvtec-ad2", data_root=str(self.root))
        self.assertIs(get_dataset_type(args), MVTecAD2)
        with self.assertWarnsRegex(UserWarning, "only normal"):
            train, val = make_datasets(args, None)
        self.assertEqual((len(train), len(val)), (6, 2))

    def test_invalid_arguments_and_missing_categories(self):
        for kwargs in ({"mode": "invalid"}, {"hflip_prob": 2},
                       {"reference_seed": 0.5}, {"categories": []},
                       {"categories": ["can", "can"]}, {"categories": ["../can"]},
                       {"categories": "can"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MVTecAD2(self.root, **kwargs)
        with self.assertRaises(FileNotFoundError):
            MVTecAD2(self.root, categories=["missing"])
        with self.assertRaises(ValueError):
            MVTecAD2(self.root / "can", categories=["rice"])

    def test_missing_mask_and_empty_reference_bank(self):
        path = self.root / "can/test_public/ground_truth/bad/000_regular_mask.png"
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            MVTecAD2(self.root, mode="test", categories=["can"])
        for path in (self.root / "rice/train/good").glob("*.png"):
            path.unlink()
        with self.assertRaises(ValueError):
            MVTecAD2(self.root, categories=["rice"])

    def test_single_train_image_cannot_make_distinct_reference(self):
        for path in (self.root / "can/train/good").glob("*.png"):
            if path.name != "000_regular.png":
                path.unlink()
        with self.assertRaisesRegex(ValueError, "another normal reference"):
            MVTecAD2(self.root, categories=["can"])
        self.assertEqual(len(MVTecAD2(self.root, mode="test", categories=["can"])), 4)

    def test_dimension_validation(self):
        ds = MVTecAD2(self.root, mode="test", categories=["can"])
        i = ds.filenames.index("can/test_public/bad/000_regular.png")
        Image.fromarray(np.zeros((14, 28), dtype=np.uint8)).save(ds.pairs[i].mask)
        with self.assertRaisesRegex(ValueError, "mask"):
            ds.get_raw_sample(i)
        Image.fromarray(np.zeros((14, 28, 3), dtype=np.uint8)).save(ds.pairs[i].query)
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            ds.get_raw_sample(i)


if __name__ == "__main__":
    unittest.main()
