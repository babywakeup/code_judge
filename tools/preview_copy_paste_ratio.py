"""Save real donor comparisons using the training ratio implementation."""

from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label

from segment.data.mvtec import MVTec
from segment.data.wrappers import CopyPasteDataset


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "outputs" / "copy_paste_ratio_preview"
    output.mkdir(parents=True, exist_ok=True)
    dataset = MVTec(root / "data_" / "mvtec")
    ratios = (0.5, 0.8, 1.0, 1.25, 2.0)
    # No paste, rotation, color jitter or overall scale: isolate ratio only.
    transform = CopyPasteDataset(dataset, prob=0, ratio_prob=1)
    sheets, records = [], []
    for category in ("cable", "metal_nut", "wood", "hazelnut"):
        for index, pair in enumerate(dataset.pairs):
            if pair.category != category:
                continue
            sample = dataset[index]
            components, count = label(sample["labels"] == 255)
            if not count:
                continue
            sizes = np.bincount(components.ravel())
            sizes[0] = 0
            mask = (components == sizes.argmax()).astype(np.uint8)
            rows, cols = np.nonzero(mask)
            crop = np.s_[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
            image, mask = sample["query"][crop], mask[crop]
            if min(mask.shape) >= 12 and mask.sum() >= 150:
                break
        else:
            continue

        variants = []
        for ratio in ratios:
            transform._log_ratio_range = (float(np.log(ratio)),) * 2
            changed_image, changed_mask = transform._resize_donor_aspect_ratio(image, mask)
            variants.append((changed_image, changed_mask))

        cell_w, cell_h = 280, 300
        sheet = Image.new("RGB", (cell_w * 6, cell_h * 2 + 48), (35, 35, 35))
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 12), f"{category} | {pair.defect} | same display scale across columns", fill="white")
        all_variants = [(image, mask), *variants]
        zoom = min(250 / max(v[0].shape[1] for v in all_variants),
                   250 / max(v[0].shape[0] for v in all_variants))
        names = ["Before (original)", *[f"After ratio={r:g}" for r in ratios]]
        for column, ((rgb, footprint), name) in enumerate(zip(all_variants, names)):
            raw = Image.fromarray(rgb)
            alpha = Image.fromarray(footprint * 112)
            overlay = Image.composite(Image.new("RGB", raw.size, (255, 0, 0)), raw, alpha)
            for row, picture in enumerate((raw, overlay)):
                x, y = column * cell_w, 48 + row * cell_h
                draw.text((x + 10, y + 6), name, fill="white")
                draw.text((x + 10, y + 22), "RGB" if row == 0 else "Mask overlay", fill="white")
                size = (max(1, round(raw.width * zoom)), max(1, round(raw.height * zoom)))
                picture = picture.resize(size, Image.Resampling.BILINEAR)
                sheet.paste(picture, (x + (cell_w - size[0]) // 2, y + 45 + (250 - size[1]) // 2))
        path = output / f"{category}_ratio_comparison.png"
        sheet.save(path)
        Image.fromarray(image).save(output / f"{category}_before.png")
        Image.fromarray(mask * 255).save(output / f"{category}_before_mask.png")
        for ratio, (rgb, footprint) in zip(ratios, variants):
            Image.fromarray(rgb).save(output / f"{category}_ratio_{ratio:g}.png")
            Image.fromarray(footprint * 255).save(output / f"{category}_ratio_{ratio:g}_mask.png")
        sheets.append(sheet)
        records.append({"category": category, "query": str(pair.query.relative_to(root)),
                        "ratios": ratios, "before_shape": list(image.shape),
                        "after_shapes": [list(v[0].shape) for v in variants]})
        print(path)

    if not sheets:
        raise RuntimeError("No suitable donor defects found")
    overview = Image.new("RGB", (sheets[0].width, sum(s.height for s in sheets)), (35, 35, 35))
    y = 0
    for sheet in sheets:
        overview.paste(sheet, (0, y))
        y += sheet.height
    overview.save(output / "overview.png")
    (output / "metadata.json").write_text(json.dumps(records, indent=2) + "\n")
    print(output / "overview.png")


if __name__ == "__main__":
    main()
