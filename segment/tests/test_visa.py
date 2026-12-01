"""VisA pairs use same-category normals and same-stem anomaly masks."""

import numpy as np
from PIL import Image
import pytest

from segment.data import ProcessedDataset, VisA


def test_visa_pairs_uppercase_jpg_with_binary_labels(tmp_path):
    category = tmp_path / "pcb1"
    data = category / "Data"
    for folder in ("Images/Normal", "Images/Anomaly", "Masks/Anomaly"):
        (data / folder).mkdir(parents=True)
    for index in range(3):
        Image.new("RGB", (42, 28)).save(data / "Images/Normal" / f"{index:03}.JPG")
    Image.new("RGB", (42, 28)).save(data / "Images/Anomaly/000.JPG")
    mask = np.zeros((28, 42), dtype=np.uint8)
    mask[3:9] = 1
    mask[9:15] = 7
    mask_path = data / "Masks/Anomaly/000.png"
    Image.fromarray(mask).save(mask_path)

    dataset = VisA(tmp_path)
    assert len(dataset) == 3
    assert len({pair.reference for pair in dataset.pairs}) == 3
    assert {pair.mask for pair in dataset.pairs} == {mask_path}
    np.testing.assert_array_equal(dataset[0]["labels"], (mask > 0).astype(np.uint8) * 255)
    np.testing.assert_array_equal(ProcessedDataset(dataset)[0]["labels"], mask > 0)

    mask_path.unlink()
    with pytest.raises(FileNotFoundError, match="Missing VisA mask"):
        VisA(category)
