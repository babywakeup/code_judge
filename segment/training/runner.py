"""Build the training components; let Transformers manage the training loop."""

import json
from dataclasses import asdict
from pathlib import Path

import torch
from transformers import set_seed

from .config import DataArguments, ModelArguments, TrainingArguments, make_datasets, make_model_and_processor
from .eval_preview import SD1PreviewCallback
from .trainer import SceneChangeTrainer


def train(model_args: ModelArguments, data_args: DataArguments, training_args: TrainingArguments):
    """Train/evaluate/save using SceneChangeTrainer, including resumable checkpoints."""
    set_seed(training_args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model, processor = make_model_and_processor(model_args, data_args, training_args)
    train_dataset, eval_dataset = make_datasets(data_args, processor, evaluate=training_args.do_eval)
    trainer = SceneChangeTrainer(
        model=model, args=training_args, train_dataset=train_dataset,
        eval_dataset=eval_dataset, processing_class=processor, bucket_batches=True,
    )
    if eval_dataset is not None:
        preview = SD1PreviewCallback(eval_dataset, autocast=trainer.accelerator.autocast)
        trainer.add_callback(preview)
    if trainer.is_world_process_zero():
        output = Path(training_args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        manifest = {
            "arguments": {"model": asdict(model_args), "data": asdict(data_args),
                          "training": training_args.to_dict()},
            "train_samples": len(train_dataset),
            "eval_samples": len(eval_dataset) if eval_dataset is not None else 0,
            "eval_source": "sd1_val" if eval_dataset is not None else None,
            "backbone_type": model.config.backbone_config.model_type,
            "metric_protocol": "reference image-macro precision/recall/accuracy/f1_score (epsilon=1e-8)",
            "extra_metrics": "pixel-micro foreground_miou/pixel_accuracy",
            "preprocessing": processor.to_dict(),
        }
        (output / "run_config.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
        print(f"Training {len(train_dataset)} pairs; "
              f"SD1 validation {manifest['eval_samples']} pairs; "
              f"backbone={model.config.backbone_config.model_type}; output={output}", flush=True)
    result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    trainer.save_model()
    trainer.save_state()
    trainer.log_metrics("train", result.metrics)
    trainer.save_metrics("train", result.metrics)
    summary = {"train": result.metrics}
    if eval_dataset is not None:
        preview.final = True
        metrics = trainer.evaluate()
        trainer.log_metrics("eval", metrics)
        trainer.save_metrics("eval", metrics)
        summary["eval"] = metrics
    return summary
