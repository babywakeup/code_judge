"""Synthetic forward/backward check, called by ``python -m segment.demo --smoke``."""

import torch
from transformers import DINOv3ViTConfig, Dinov2Config, set_seed

from ..models.scene_change import SceneChangeConfig, SceneChangeForSemanticSegmentation, SceneChangeProcessor
from ..training.config import DataArguments, ModelArguments, TrainingArguments, make_model_and_processor, parse_args


def run_smoke(model_args: ModelArguments, data_args: DataArguments, training_args: TrainingArguments):
    set_seed(training_args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = training_args.device
    if model_args.init_model or training_args.resume_from_checkpoint:
        model, processor = make_model_and_processor(model_args, data_args, training_args)
    else:
        decoder_type = model_args.decoder_type or "bilinear"
        if decoder_type == "pixelshuffle":
            backbone = (DINOv3ViTConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                                        intermediate_size=128, image_size=64)
                        if model_args.smoke_model_size == "tiny" else DINOv3ViTConfig())
        else:
            backbone = (Dinov2Config(hidden_size=64, num_hidden_layers=2,
                                     num_attention_heads=4, image_size=56)
                        if model_args.smoke_model_size == "tiny" else SceneChangeConfig().backbone_config)
        model = SceneChangeForSemanticSegmentation(SceneChangeConfig(
            backbone_config=backbone, classifier_relu=False, dropout=0, decoder_type=decoder_type,
            loss_type=model_args.loss_type or "cross_entropy",
            focal_gamma=2.0 if model_args.focal_gamma is None else model_args.focal_gamma,
            dice_weight=0.2 if model_args.dice_weight is None else model_args.dice_weight,
            class_weights=model_args.class_weights,
        ))
        processor = SceneChangeProcessor(patch_size=backbone.patch_size)

    patch = model.config.backbone_config.patch_size
    image_size = data_args.image_size if data_args.image_size is not None else 4 * patch
    if image_size < patch or image_size % patch:
        raise ValueError(f"image-size must be a positive multiple of patch size {patch}")
    model = model.to(device).train()
    before = torch.randint(0, 256, (3, image_size, image_size), dtype=torch.uint8)
    after = before.clone()
    labels = torch.zeros(image_size, image_size, dtype=torch.long)
    start, end = image_size // 4, image_size * 3 // 4
    after[:, start:end, start:end] = 255 - after[:, start:end, start:end]
    labels[start:end, start:end] = 1
    inputs = processor(before, after, segmentation_maps=labels).to(device)
    output = model(**inputs)
    if output.loss is None or not torch.isfinite(output.loss):
        raise RuntimeError("Smoke check returned an invalid training loss")
    output.loss.backward()
    if not any(p.grad is not None and torch.count_nonzero(p.grad) for p in model.parameters()):
        raise RuntimeError("Smoke check found no nonzero gradients")
    print(f"Smoke check passed; loss={output.loss.item():.6f}, logits={tuple(output.logits.shape)}")
    return output


if __name__ == "__main__":
    run_smoke(*parse_args())
