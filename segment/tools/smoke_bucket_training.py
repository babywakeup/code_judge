"""Run one CPU training epoch on mixed, directly processed source datasets."""

from math import isfinite
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import ConcatDataset, Subset
from transformers import DINOv3ViTConfig, set_seed

from ..data import BTAD, MVTec, PSCD, SD1, VLCMUCD, ProcessedDataset
from ..models.scene_change import SceneChangeConfig, SceneChangeForSemanticSegmentation, SceneChangeProcessor
from ..training import SceneChangeTrainer, TrainingArguments


def main():
    set_seed(42)
    torch.set_num_threads(2)
    backbone = DINOv3ViTConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, patch_size=16, image_size=112,
    )
    model = SceneChangeForSemanticSegmentation(SceneChangeConfig(
        backbone_config=backbone, freeze_backbone=True, classifier_relu=False, dropout=0,
    ))
    processor = SceneChangeProcessor(input_size=112, patch_size=backbone.patch_size)
    dataset = ConcatDataset([
        Subset(ProcessedDataset(dataset_type(), processor=processor), [0, 1])
        for dataset_type in (BTAD, MVTec, PSCD, VLCMUCD, SD1)
    ])

    before = model.classifier.weight.detach().clone()
    with TemporaryDirectory() as output_dir:
        args = TrainingArguments(
            output_dir=output_dir, use_cpu=True, per_device_train_batch_size=2,
            num_train_epochs=1, save_strategy="no", logging_steps=1,
            report_to=[], disable_tqdm=True,
        )
        trainer = SceneChangeTrainer(model=model, args=args, train_dataset=dataset, bucket_batches=True)
        result = trainer.train()

    if (result.global_step != 5 or not isfinite(result.training_loss)
            or torch.equal(before, model.classifier.weight)):
        raise RuntimeError("Bucket training did not complete with an updated classifier")
    print(f"Trained on {len(dataset)} samples in {result.global_step} steps, loss={result.training_loss:.6f}")


if __name__ == "__main__":
    main()
