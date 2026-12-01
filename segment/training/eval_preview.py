"""Export SD1 validation predictions after each Trainer evaluation."""

from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F
from transformers import TrainerCallback


def _overlay(query, mask, color):
    tint = Image.blend(query, Image.new("RGB", query.size, color), 0.55)
    return Image.composite(tint, query, mask)


def _comparison(reference, query, label, prediction):
    for image in (reference, query):
        image.thumbnail((512, 512), Image.Resampling.LANCZOS)
    label = label.resize(query.size, Image.Resampling.NEAREST)
    prediction = prediction.resize(query.size, Image.Resampling.NEAREST)
    truth, predicted = (np.asarray(mask) != 0 for mask in (label, prediction))
    errors = query
    for region, color in (
        (truth & predicted, "#27c77a"),
        (~truth & predicted, "#ff4e57"),
        (truth & ~predicted, "#449cff"),
    ):
        errors = _overlay(errors, Image.fromarray(region), color)

    panels = (
        ("Reference", reference),
        ("Query", query),
        ("Ground truth", _overlay(query, label, "#27c77a")),
        ("Prediction", _overlay(query, prediction, "#ffb347")),
        ("Match: green | FP: red | FN: blue", errors),
    )
    caption_height = 26
    canvas = Image.new("RGB", (sum(image.width for _, image in panels),
                               caption_height + max(image.height for _, image in panels)), "#151515")
    draw = ImageDraw.Draw(canvas)
    left = 0
    for title, image in panels:
        draw.text((left + 6, 8), title, fill="white")
        canvas.paste(image, (left, caption_height))
        left += image.width
    return canvas


class SD1PreviewCallback(TrainerCallback):
    """Run a separate inference pass to save masks in the query's valid coordinates."""

    def __init__(self, eval_dataset, autocast=nullcontext):
        self.eval_dataset = eval_dataset
        self.autocast = autocast
        self.final = False

    @torch.inference_mode()
    def on_evaluate(self, args, state, control, model=None, **kwargs):
        if not state.is_world_process_zero:
            return

        subset = self.eval_dataset.dataset
        prefix = "final-step" if self.final else "step"
        directory = Path(args.output_dir) / "eval_previews" / f"{prefix}-{state.global_step:06d}"
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
        try:
            for index, pair_index in enumerate(subset.indices):
                sample = subset[index]
                batch = self.eval_dataset[index]
                with self.autocast():
                    output = model(
                        pixel_values=batch["pixel_values"].unsqueeze(0).to(device),
                        pixel_values_pair=batch["pixel_values_pair"].unsqueeze(0).to(device),
                        return_dict=True,
                    )
                logits = F.interpolate(output.logits.float(), size=sample["labels"].shape,
                                       mode="bilinear", align_corners=False)
                foreground = logits.argmax(dim=1)[0].ne(0).cpu().numpy()
                prediction = Image.fromarray(foreground.astype(np.uint8) * 255)
                reference, query, label = (
                    Image.fromarray(sample[key]) for key in ("reference", "query", "labels")
                )
                destination = directory / f"sample-{pair_index:04d}"
                destination.mkdir(parents=True, exist_ok=True)
                for name, image in (("reference", reference), ("query", query),
                                    ("label", label), ("prediction", prediction)):
                    image.save(destination / f"{name}.png")
                _comparison(reference, query, label, prediction).save(destination / "comparison.png")
        finally:
            model.train(was_training)
