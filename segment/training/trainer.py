"""Transformers training with bounded-memory paired-image segmentation metrics."""

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import Trainer

from ..data import BucketBatchSampler


def prediction_masks(logits, labels):
    """Keep masks, not full logits, and align fixed-size outputs to the labels."""
    if isinstance(logits, tuple):
        logits = logits[0]
    if labels is not None and logits.shape[-2:] != labels.shape[-2:]:
        logits = F.interpolate(logits.float(), size=labels.shape[-2:],
                               mode="bilinear", align_corners=False)
    return logits.argmax(dim=1)


class SegmentationMetrics:
    """Accumulate only a confusion matrix across gathered evaluation batches."""

    def __init__(self, num_labels, ignore_index=255):
        self.num_labels = num_labels
        self.ignore_index = ignore_index
        self.confusion = np.zeros((num_labels, num_labels), dtype=np.int64)

    def __call__(self, prediction, compute_result=False):
        def as_numpy(value):
            return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)

        labels = as_numpy(prediction.label_ids).reshape(-1)
        masks = as_numpy(prediction.predictions).reshape(-1)
        valid = (labels != self.ignore_index) & (labels >= 0) & (labels < self.num_labels)
        valid &= (masks >= 0) & (masks < self.num_labels)
        encoded = labels[valid] * self.num_labels + masks[valid]
        self.confusion += np.bincount(encoded, minlength=self.num_labels ** 2).reshape(self.confusion.shape)
        if not compute_result:
            return {}
        diagonal = self.confusion.diagonal().astype(np.float64)
        union = self.confusion.sum(axis=0) + self.confusion.sum(axis=1) - diagonal
        iou = diagonal / np.maximum(union, 1)
        metrics = {
            "foreground_miou": float(iou[1:].mean() if self.num_labels > 1 else iou.mean()),
            "pixel_accuracy": float(diagonal.sum() / max(self.confusion.sum(), 1)),
        }
        self.confusion.fill(0)
        return metrics


class ReferenceChangeMetrics(SegmentationMetrics):
    """Reference image-macro P/R/accuracy/F1, plus the existing pixel-micro metrics.

    Matches Robust-Scene-Change-Detection evaluation.py (epsilon=1e-8).
    Ignore/padding pixels are excluded; all-ignored images are not averaged.
    """

    def __init__(self, ignore_index=255):
        super().__init__(2, ignore_index)
        self.metric_sum = np.zeros(4, dtype=np.float64)
        self.image_count = 0

    def __call__(self, prediction, compute_result=False):
        masks, labels = prediction.predictions, prediction.label_ids
        masks = masks.detach().cpu().numpy() if isinstance(masks, torch.Tensor) else np.asarray(masks)
        labels = labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
        if masks.shape != labels.shape or labels.ndim != 3:
            raise ValueError("Reference metrics require equal B,H,W prediction and label masks")
        for predicted, target in zip(masks, labels):
            valid = (target != self.ignore_index) & ((target == 0) | (target == 1))
            if not valid.any():
                continue
            predicted, target = predicted[valid].astype(bool), target[valid].astype(bool)
            tp = np.count_nonzero(predicted & target)
            fp = np.count_nonzero(predicted & ~target)
            fn = np.count_nonzero(~predicted & target)
            tn = np.count_nonzero(~predicted & ~target)
            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            accuracy = (tp + tn) / (tp + fp + fn + tn)
            f1 = 2 * recall * precision / (precision + recall + 1e-8)
            self.metric_sum += (precision, recall, accuracy, f1)
            self.image_count += 1
        metrics = super().__call__(prediction, compute_result=compute_result)
        if compute_result:
            values = self.metric_sum / max(self.image_count, 1)
            metrics.update(zip(("precision", "recall", "accuracy", "f1_score"), map(float, values)))
            self.metric_sum.fill(0)
            self.image_count = 0
        return metrics


class SceneChangeTrainer(Trainer):
    """Use HF optimization/checkpoints/AMP with the model's paired-image loss.

    The model owns weighted CE and ignored-label semantics. Evaluation gathers
    per-batch masks across processes and reduces them to a confusion matrix,
    rather than retaining dataset-sized full-resolution logits in memory.
    """

    def __init__(self, model, args, *, bucket_batches=False, **kwargs):
        args.label_names = ["labels"]
        args.remove_unused_columns = False  # Preserve both image inputs, also under PEFT.
        args.batch_eval_metrics = True
        metrics = (ReferenceChangeMetrics(model.config.loss_ignore_index) if model.config.num_labels == 2
                   else SegmentationMetrics(model.config.num_labels, model.config.loss_ignore_index))
        kwargs.setdefault("compute_metrics", metrics)
        kwargs.setdefault("preprocess_logits_for_metrics", prediction_masks)
        super().__init__(model=model, args=args, **kwargs)
        self.bucket_batches = bucket_batches
        if bucket_batches and self.accelerator.num_processes != 1:
            raise ValueError(
                "Bucket training currently requires one Trainer process. "
                "Run python -m segment.demo directly to use multiple visible GPUs via DataParallel."
            )

    def _get_dataloader(self, dataset, description, batch_size, sampler_fn=None,
                        is_training=False, dataloader_key=None):
        if not self.bucket_batches:
            return super()._get_dataloader(
                dataset, description, batch_size, sampler_fn, is_training, dataloader_key,
            )

        args = self.args
        sampler = BucketBatchSampler(
            dataset, batch_size, shuffle=is_training,
            drop_last=is_training and args.dataloader_drop_last,
        )
        if not len(sampler):
            raise ValueError("No batches available; check batch size and dataloader_drop_last")
        workers = args.dataloader_num_workers
        options = {}
        if workers:
            for name in ("prefetch_factor", "multiprocessing_context"):
                value = getattr(args, f"dataloader_{name}", None)
                if value is not None:
                    options[name] = value
        if hasattr(args, "dataloader_in_order"):
            options["in_order"] = args.dataloader_in_order
        loader = self.accelerator.prepare(DataLoader(
            dataset, batch_sampler=sampler, collate_fn=self.data_collator,
            num_workers=workers, pin_memory=args.dataloader_pin_memory,
            persistent_workers=bool(workers and args.dataloader_persistent_workers),
            **options,
        ))
        if dataloader_key is not None and args.dataloader_persistent_workers:
            if not hasattr(self, "_eval_dataloaders"):
                self._eval_dataloaders = {}
            self._eval_dataloaders[dataloader_key] = loader
        return loader

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        result = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        loss = result[0] if return_outputs else result
        if not torch.isfinite(loss).all():
            raise RuntimeError("Scene-change model returned a non-finite loss")
        return result

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        ignored = list(dict.fromkeys([*(ignore_keys or []), "hidden_states"]))
        return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignored)
