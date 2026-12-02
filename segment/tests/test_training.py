"""Offline Trainer, CLI layout, metrics and resumable training regressions."""

import json
import importlib.util
from contextlib import redirect_stdout
from dataclasses import fields
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import PropertyMock, patch

import numpy as np
from PIL import Image
from safetensors import safe_open
import torch
from torch.utils.data import Subset
from transformers import DINOv3ViTConfig, Dinov2Config, EvalPrediction, Trainer, TrainingArguments

from segment import SceneChangeConfig, SceneChangeForSemanticSegmentation, SceneChangeProcessor
from segment.data import CopyPasteDataset, SD1
from segment.demo import main
from segment.models.assets import resolve_local_backbone
from segment.models.scene_change.peft_utils import get_lora_config
from segment.training import DataArguments, ModelArguments, SceneChangeTrainer
from segment.training import TrainingArguments as SceneChangeTrainingArguments
from segment.training.config import DATASET_TYPES, make_backbone_processor, make_datasets, make_model_and_processor, parse_args
from segment.training.trainer import ReferenceChangeMetrics, SegmentationMetrics, prediction_masks


def tiny_model(**kwargs):
    return SceneChangeForSemanticSegmentation(SceneChangeConfig(
        backbone_config=Dinov2Config(hidden_size=32, num_hidden_layers=2,
                                     num_attention_heads=4, image_size=56),
        classifier_relu=False, dropout=0, **kwargs,
    ))


def examples():
    samples = []
    for _ in range(3):
        labels = torch.zeros(28, 28, dtype=torch.long)
        labels[7:21, 7:21] = 1
        labels[0] = 255
        samples.append({"pixel_values": torch.rand(3, 28, 28),
                        "pixel_values_pair": torch.rand(3, 28, 28), "labels": labels})
    return samples


class TrainingTests(unittest.TestCase):
    def test_sd1_copy_paste_stays_inside_training_split(self):
        class SplitDataset(list):
            def train_val_split(self):
                return Subset(self, [0, 2]), Subset(self, [1, 3])

            def spatial_size(self, index):
                return (28, 42)

        raw_sd1 = SplitDataset([None] * 4)
        raw_other = [None] * 10
        with patch.dict(DATASET_TYPES, sd1=lambda _: raw_sd1, pscd=lambda _: raw_other):
            for selection in (["sd1"], ["pscd", "sd1"]):
                with self.subTest(selection=selection):
                    options = DataArguments(dataset=selection, sd1_copy_paste_prob=0, sd1_fraction=0.4)
                    train, val = make_datasets(options, SceneChangeProcessor(), evaluate=True)
                    sd1_train = train
                    if len(selection) == 2:
                        self.assertIs(train.datasets[0].dataset, raw_other)
                        repeated = train.datasets[1]
                        self.assertEqual(repeated.indices, [0, 1] * 4)
                        sd1_train = repeated.dataset
                    wrapper = sd1_train.dataset
                    self.assertIsInstance(wrapper, CopyPasteDataset)
                    self.assertIs(wrapper.donor_dataset, wrapper.dataset)
                    self.assertEqual(wrapper.dataset.indices, [0, 2])
                    self.assertEqual(wrapper.prob, 0)
                    self.assertEqual(wrapper.spatial_size(0), (28, 42))
                    self.assertEqual(val.dataset.indices, [1, 3])

    def test_bucket_training_accepts_multiple_devices_in_one_process(self):
        class ProcessedSamples(list):
            def output_size(self, index):
                return self[index]["labels"].shape

        samples = ProcessedSamples(examples() * 2)
        with tempfile.TemporaryDirectory() as directory:
            args = SceneChangeTrainingArguments(
                output_dir=directory, use_cpu=True, per_device_train_batch_size=2, report_to=[],
            )
            with patch.object(SceneChangeTrainingArguments, "n_gpu", new_callable=PropertyMock, return_value=2):
                trainer = SceneChangeTrainer(
                    model=tiny_model(), args=args, train_dataset=samples, bucket_batches=True,
                )
                batch = next(iter(trainer.get_train_dataloader()))
                self.assertEqual(tuple(batch["labels"].shape), (4, 28, 28))

    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_root_has_only_public_entry_files(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual({p.name for p in root.glob("*.py")}, {"__init__.py", "demo.py"})

    def test_local_asset_resolution_and_missing_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            local = root / "facebook/dinov2-small"
            local.mkdir(parents=True)
            with patch("segment.models.assets.HF_CACHE_ROOT", root), patch("segment.models.assets.REPO_ROOT", root):
                self.assertEqual(resolve_local_backbone("facebook/dinov2-small"), local)
                self.assertEqual(resolve_local_backbone("dinov2_vits14"), local)
                self.assertEqual(resolve_local_backbone(local), local)
                self.assertEqual(resolve_local_backbone("./facebook/dinov2-small"), local)
                with self.assertRaises(FileNotFoundError):
                    resolve_local_backbone("facebook/missing")

    def test_smoke_does_not_require_cached_backbone(self):
        with patch("segment.training.config.resolve_local_backbone", side_effect=AssertionError("Must stay offline")):
            output = main(["--smoke", "--use-cpu"])
        self.assertEqual(tuple(output.logits.shape), (1, 2, 56, 56))
        self.assertTrue(torch.isfinite(output.loss))

    def test_streamed_metrics_ignore_padding_and_reset(self):
        metric = SegmentationMetrics(2)
        self.assertEqual(metric(EvalPrediction(
            predictions=torch.tensor([0, 1, 0, 1, 0]), label_ids=torch.tensor([0, 1, 1, 255, -100]),
        )), {})
        result = metric(EvalPrediction(predictions=np.array([1, 1]), label_ids=np.array([0, 1])),
                        compute_result=True)
        self.assertAlmostEqual(result["foreground_miou"], 0.5)
        self.assertAlmostEqual(result["pixel_accuracy"], 0.6)
        self.assertFalse(metric.confusion.any())
        ignored = metric(EvalPrediction(predictions=np.array([1]), label_ids=np.array([255])),
                         compute_result=True)
        self.assertEqual(ignored, {"foreground_miou": 0.0, "pixel_accuracy": 0.0})

    def test_prediction_masks_resize_logits_and_drop_extra_outputs(self):
        logits = torch.zeros(1, 2, 14, 14)
        logits[:, 1] = 1
        masks = prediction_masks((logits, torch.ones(1)), torch.zeros(1, 28, 28, dtype=torch.long))
        self.assertEqual(tuple(masks.shape), (1, 28, 28))
        self.assertTrue(masks.eq(1).all())

    def test_reference_metrics_match_upstream_per_image_average(self):
        reference = Path(__file__).resolve().parents[2] / "参考资料/Robust-Scene-Change-Detection/src/robust_scene_change_detect/evaluation.py"
        if not reference.is_file():
            self.skipTest("Local reference checkout is not available")
        spec = importlib.util.spec_from_file_location("reference_evaluation", reference)
        upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
        labels = np.zeros((3, 3, 3), dtype=np.int64)
        labels[:, 0, 0] = 1
        labels[2, 2, 2] = 255
        masks = np.zeros_like(labels)
        masks[0, 0, 0] = 1
        masks[1] = 1
        expected = []
        for pred, target in zip(masks, labels):
            valid = target != 255
            expected.append(upstream.change_mask_metric(pred[valid], target[valid]))
        metric = ReferenceChangeMetrics()
        self.assertEqual(metric(EvalPrediction(predictions=masks[:1], label_ids=labels[:1])), {})
        result = metric(EvalPrediction(predictions=masks[1:], label_ids=labels[1:]), compute_result=True)
        for name in ("precision", "recall", "accuracy", "f1_score"):
            self.assertAlmostEqual(result[name], np.mean([sample[name] for sample in expected]), places=14)
        self.assertNotAlmostEqual(result["precision"], 2 / 10)
        self.assertEqual(metric.image_count, 0)
        self.assertFalse(metric.confusion.any())

    def test_reference_metrics_ignore_all_padding_and_define_empty_foreground(self):
        metric = ReferenceChangeMetrics()
        labels = np.full((1, 2, 2), 255)
        result = metric(EvalPrediction(predictions=np.ones_like(labels), label_ids=labels), compute_result=True)
        for name in ("precision", "recall", "accuracy", "f1_score"):
            self.assertEqual(result[name], 0)
        zeros = np.zeros_like(labels)
        result = metric(EvalPrediction(predictions=zeros, label_ids=zeros), compute_result=True)
        self.assertEqual(result["accuracy"], 1)
        self.assertEqual(result["f1_score"], 0)  # Reference behavior, not empty-mask F1=1.

    def test_dinov3_training_processor_inherits_intensity_and_resizes_longest_edge(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = {"do_normalize": True, "do_rescale": True, "rescale_factor": 1 / 255,
                        "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225],
                        "size": {"longest_edge": 224}, "resample": 3}
            DINOv3ViTConfig().save_pretrained(directory)
            (Path(directory) / "preprocessor_config.json").write_text(json.dumps(settings))
            config = SceneChangeConfig(backbone_config=DINOv3ViTConfig(), backbone_name_or_path=directory)
            processor = make_backbone_processor(config)
            self.assertTrue(processor.do_normalize)
            self.assertEqual(processor.size, {"longest_edge": 224})
            self.assertEqual(processor.resample, 3)
            self.assertTrue(processor.antialias)
            images = np.zeros((32, 48, 3), dtype=np.uint8)
            batch = processor(images, images, segmentation_maps=np.zeros((32, 48), dtype=np.int64))
            self.assertEqual(tuple(batch.pixel_values.shape), (1, 3, 144, 224))
            expected = -torch.tensor(settings["image_mean"]) / torch.tensor(settings["image_std"])
            torch.testing.assert_close(batch.pixel_values[0, :, 0, 0], expected)

    def test_reference_training_options_select_best_f1(self):
        model, data, training = parse_args(["--use-cpu", "--lr-scheduler-type", "cosine", "--warmup-ratio", "0.1",
                                           "--class-weights", "0.025", "0.975", "--load-best-model-at-end",
                                           "--eval-strategy", "epoch", "--save-strategy", "epoch",
                                           "--metric-for-best-model", "f1_score"])
        self.assertIsInstance(model, ModelArguments)
        self.assertIsInstance(data, DataArguments)
        self.assertIsInstance(training, SceneChangeTrainingArguments)
        self.assertIsInstance(training, TrainingArguments)
        self.assertEqual(model.class_weights, [0.025, 0.975])
        self.assertEqual(training.lr_scheduler_type.value, "cosine")
        self.assertEqual(training.warmup_ratio, 0.1)
        self.assertTrue(training.load_best_model_at_end)
        self.assertEqual(training.metric_for_best_model, "f1_score")
        self.assertTrue(training.greater_is_better)

    def test_training_fields_are_inherited_and_native_spellings_are_equivalent(self):
        parent_fields = {item.name: item for item in fields(TrainingArguments)}
        self.assertEqual(len(fields(SceneChangeTrainingArguments)), len(parent_fields))
        for item in fields(SceneChangeTrainingArguments):
            self.assertIs(item, parent_fields[item.name], item.name)
        self.assertNotIn("__init__", SceneChangeTrainingArguments.__dict__)
        self.assertNotIn("__post_init__", SceneChangeTrainingArguments.__dict__)
        flags = ["--use-cpu", "--learning-rate", "0.0001", "--weight-decay", "0",
                 "--warmup-ratio", "0.1", "--seed", "123", "--per-device-train-batch-size", "4",
                 "--per-device-eval-batch-size", "4", "--num-train-epochs", "100", "--dataloader-num-workers", "1",
                 "--lr-scheduler-type", "cosine", "--load-best-model-at-end", "--eval-strategy", "epoch",
                 "--save-strategy", "epoch", "--metric-for-best-model", "f1_score"]
        _, _, hyphenated = parse_args(flags)
        _, _, native = parse_args(["--" + value[2:].replace("-", "_") if value.startswith("--") else value
                                   for value in flags])
        for name in ("per_device_train_batch_size", "per_device_eval_batch_size", "num_train_epochs",
                     "dataloader_num_workers", "dataloader_persistent_workers", "lr_scheduler_type",
                     "load_best_model_at_end", "metric_for_best_model", "greater_is_better", "learning_rate",
                     "weight_decay", "warmup_ratio", "seed", "data_seed", "max_steps"):
            self.assertEqual(getattr(hyphenated, name), getattr(native, name), name)
        self.assertEqual(native.max_steps, -1)
        self.assertIsNone(native.data_seed)  # Keep the parent's default; Trainer handles its fallback.

    def test_native_arguments_reach_trainer_without_conversion(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, args = parse_args([
                "--use_cpu", "--output_dir", directory, "--max_steps", "1", "--num_train_epochs", "2.5",
                "--per_device_train_batch_size", "2", "--per_device_eval_batch_size", "1",
                "--eval_strategy", "steps", "--eval_steps", "1", "--save_strategy", "steps", "--save_steps", "1",
                "--load_best_model_at_end", "--metric_for_best_model", "foreground_miou",
                "--warmup_steps", "1", "--optim", "adamw_torch", "--logging_steps", "1", "--report_to", "none",
                "--gradient_checkpointing", "--gradient_checkpointing_kwargs", '{"use_reentrant": false}',
                "--seed", "13", "--data_seed", "17", "--disable_tqdm", "true",
            ])
            trainer = SceneChangeTrainer(model=tiny_model(), args=args, train_dataset=examples(), eval_dataset=examples())
            self.assertIs(trainer.args, args)
            self.assertEqual(args.device.type, "cpu")
            self.assertEqual(args.num_train_epochs, 2.5)
            self.assertEqual(args.per_device_eval_batch_size, 1)
            self.assertEqual(args.data_seed, 17)
            self.assertEqual(args.gradient_checkpointing_kwargs, {"use_reentrant": False})
            self.assertEqual(args.metric_for_best_model, "foreground_miou")
            self.assertEqual(trainer.train().global_step, 1)

    def test_native_worker_and_precision_overrides(self):
        _, _, args = parse_args(["--use-cpu", "--bf16", "--dataloader-num-workers", "1",
                                "--dataloader-persistent-workers", "false", "--dataloader-pin-memory", "false"])
        self.assertTrue(args.bf16)
        self.assertFalse(args.fp16)
        self.assertFalse(args.dataloader_persistent_workers)
        self.assertFalse(args.dataloader_pin_memory)
        self.assertEqual(args.device.type, "cpu")

    def test_custom_arguments_and_parent_precision_validation(self):
        cases = [(["--init-model", "checkpoint", "--random-backbone"], "mutually exclusive"),
                 (["--class-weights", "0", "1"], "positive weights"),
                 (["--image-size", "0"], "image-size"),
                 (["--hflip-prob", "1.1"], "hflip-prob"),
                 (["--vflip-prob", "1.1"], "vflip-prob"),
                 (["--gaussian-blur-prob", "1.1"], "gaussian-blur-prob"),
                 (["--fp16", "--bf16"], "fp16.*bf16")]
        for flags, message in cases:
            with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, message):
                parse_args(["--use-cpu", *flags])

    def test_color_jitter_argument_names(self):
        for brightness, contrast in (
            ("--color-jitter-brightness", "--color-jitter-contrast"),
            ("--brightness-jitter", "--contrast-jitter"),
        ):
            with self.subTest(brightness=brightness, contrast=contrast):
                _, options, _ = parse_args([
                    "--use-cpu", "--dataset", "btad", "mvtec", "pscd", "vl-cmu-cd", "visa", "sd1",
                    "--sd1-fraction", "0.4", "--gaussian-blur-prob", "0.2", "--hflip-prob", "0.5",
                    "--color-jitter-prob", "0.2", brightness, "0.2", contrast, "0.15", "--vflip-prob", "0.5",
                ])
                self.assertEqual(options.color_jitter_prob, 0.2)
                self.assertEqual(options.color_jitter_brightness, 0.2)
                self.assertEqual(options.color_jitter_contrast, 0.15)

    def test_help_groups_model_data_and_native_training_options(self):
        output = StringIO()
        with redirect_stdout(output), self.assertRaises(SystemExit) as error:
            parse_args(["--help"])
        self.assertEqual(error.exception.code, 0)
        for text in ("Model arguments:", "Data arguments:", "Training arguments:", "--per_device_train_batch_size",
                     "--eval_strategy", "--backbone", "--image-size"):
            self.assertIn(text, output.getvalue())

    def test_dinov3_trainer_best_checkpoint_uses_native_parameter_keys(self):
        model = SceneChangeForSemanticSegmentation(SceneChangeConfig(
            backbone_config=DINOv3ViTConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                            num_attention_heads=4, patch_size=16, image_size=32),
            freeze_backbone=False, classifier_relu=False, dropout=0,
        ))
        samples = [{"pixel_values": torch.rand(3, 32, 32), "pixel_values_pair": torch.rand(3, 32, 32),
                    "labels": torch.randint(0, 2, (32, 32))} for _ in range(2)]
        with tempfile.TemporaryDirectory() as directory:
            args = TrainingArguments(output_dir=directory, use_cpu=True, max_steps=2,
                                     per_device_train_batch_size=1, per_device_eval_batch_size=1,
                                     eval_strategy="steps", eval_steps=1, save_strategy="steps", save_steps=1,
                                     load_best_model_at_end=True, metric_for_best_model="f1_score",
                                     greater_is_better=True, report_to=[], disable_tqdm=True)
            trainer = SceneChangeTrainer(model=model, args=args, train_dataset=samples, eval_dataset=samples)
            trainer.train()
            checkpoint = Path(trainer.state.best_model_checkpoint)
            with safe_open(checkpoint / "model.safetensors", framework="pt") as weights:
                self.assertEqual(set(weights.keys()), set(model.state_dict()))
                for name, value in model.state_dict().items():
                    torch.testing.assert_close(value.cpu(), weights.get_tensor(name), rtol=0, atol=0)

    def test_subclass_train_evaluate_and_predict(self):
        self.assertTrue(issubclass(SceneChangeTrainer, Trainer))
        model = tiny_model(output_size=[14, 14], output_hidden_states=True)
        samples = examples()
        before = model.classifier.weight.detach().clone()
        with tempfile.TemporaryDirectory() as directory:
            args = TrainingArguments(output_dir=directory, use_cpu=True, max_steps=1,
                                     per_device_train_batch_size=2, per_device_eval_batch_size=2,
                                     gradient_accumulation_steps=2, gradient_checkpointing=True,
                                     gradient_checkpointing_kwargs={"use_reentrant": False},
                                     report_to=[], save_strategy="no", disable_tqdm=True)
            trainer = SceneChangeTrainer(model=model, args=args, train_dataset=samples, eval_dataset=samples)
            self.assertEqual(trainer.label_names, ["labels"])
            self.assertTrue(trainer.args.batch_eval_metrics)
            result = trainer.train()
            self.assertEqual(result.global_step, 1)
            self.assertFalse(torch.equal(before, model.classifier.weight))
            first = trainer.evaluate()
            second = trainer.evaluate()
            self.assertAlmostEqual(first["eval_loss"], second["eval_loss"])
            self.assertAlmostEqual(first["eval_foreground_miou"], second["eval_foreground_miou"])
            prediction = trainer.predict(samples)
            self.assertEqual(prediction.predictions.shape, (3, 28, 28))
            self.assertIn("test_pixel_accuracy", prediction.metrics)

    def test_peft_trainer_keeps_both_images_and_labels(self):
        from peft import get_peft_model

        model = tiny_model()
        model = get_peft_model(model, get_lora_config(model, r=2))
        samples = examples()
        with tempfile.TemporaryDirectory() as directory:
            args = TrainingArguments(output_dir=directory, use_cpu=True, max_steps=1,
                                     report_to=[], save_strategy="no", disable_tqdm=True)
            trainer = SceneChangeTrainer(model=model, args=args, train_dataset=samples, eval_dataset=samples)
            self.assertEqual(trainer.train().global_step, 1)
            self.assertTrue(np.isfinite(trainer.evaluate()["eval_loss"]))

    def test_nonfinite_loss_fails_loudly(self):
        model = tiny_model()
        with torch.no_grad():
            model.classifier.weight.fill_(float("nan"))
        with tempfile.TemporaryDirectory() as directory:
            args = TrainingArguments(output_dir=directory, use_cpu=True, report_to=[])
            trainer = SceneChangeTrainer(model=model, args=args)
            batch = {key: value[None] for key, value in examples()[0].items()}
            with self.assertRaisesRegex(RuntimeError, "non-finite"):
                trainer.compute_loss(model, batch)

    def test_reloaded_processor_keeps_settings_with_new_input_size(self):
        with tempfile.TemporaryDirectory() as directory:
            tiny_model().save_pretrained(directory)
            SceneChangeProcessor(do_normalize=True, mask_value_map={0: 0, 255: 1}).save_pretrained(directory)
            args = parse_args(["--init-model", directory, "--image-size", "28"])
            _, processor = make_model_and_processor(*args)
            self.assertEqual(processor.size, {"longest_edge": 28})
            self.assertTrue(processor.do_normalize)
            self.assertEqual(processor.mask_value_map, {0: 0, 255: 1})

    def test_reload_preserves_optimizer_parameter_groups(self):
        for frozen, last_n in ((True, 0), (True, 1), (False, 0)):
            with self.subTest(frozen=frozen, last_n=last_n), tempfile.TemporaryDirectory() as directory:
                model = tiny_model(freeze_backbone=frozen, unfreeze_backbone_last_n_layers=last_n)
                expected = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
                model.save_pretrained(directory)
                restored, _ = SceneChangeForSemanticSegmentation.from_pretrained(
                    directory, local_files_only=True, output_loading_info=True,
                )
                actual = {name for name, parameter in restored.named_parameters() if parameter.requires_grad}
                self.assertEqual(expected, actual)

    def test_demo_trains_saves_and_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            root, output = Path(directory) / "data", Path(directory) / "output"
            sd1_root = Path(directory) / "sd1"
            for folder in ("good", "bad"):
                target = sd1_root / folder
                target.mkdir(parents=True)
                for index in range(4):
                    Image.new("RGB", (40, 32)).save(target / f"{index}.png")
                    if folder == "bad":
                        (target / f"{index}.json").write_text(json.dumps({
                            "imageWidth": 40,
                            "imageHeight": 32,
                            "shapes": [{"shape_type": "polygon", "points": [[7, 7], [7, 20], [20, 20]]}],
                        }))
            for split, name in (("train", "001_1_00_0.png"), ("train", "013_1_00_0.png"),
                                ("test", "000_1_00_0.png"), ("test", "002_1_00_0.png")):
                for folder in ("t0", "t1", "mask"):
                    target = root / split / folder
                    target.mkdir(parents=True, exist_ok=True)
                    size = (28, 42) if split == "train" else (42, 28)
                    shape = size if folder == "mask" else (*size, 3)
                    array = np.zeros(shape, dtype=np.uint8)
                    array[7:21, 7:21] = 255
                    Image.fromarray(array).save(target / name)
            argv = ["--random-backbone", "--use-cpu", "--per-device-train-batch-size", "2",
                "--per-device-eval-batch-size", "2", "--data-root", str(root), "--output-dir", str(output),
                "--dataloader-num-workers", "1", "--dataloader-persistent-workers",
                "--dataloader-pin-memory", "false", "--eval-strategy", "epoch", "--save-strategy", "epoch",
                "--num-train-epochs", "1", "--optim", "adamw_torch", "--report-to", "none"]
            with patch("segment.training.config.resolve_local_backbone", side_effect=AssertionError("No download")), \
                    patch.dict(DATASET_TYPES, sd1=lambda root=None: SD1(root or sd1_root)):
                train, val = make_datasets(DataArguments(dataset=["sd1"], sd1_copy_paste_prob=0),
                                           SceneChangeProcessor(), evaluate=True)
                train_subset = train.dataset.dataset
                self.assertTrue(set(train_subset.indices).isdisjoint(val.dataset.indices))
                self.assertEqual(len(train) + len(val), 4)
                result = main([*argv, "--max-steps", "1"])
                self.assertTrue(np.isfinite(result["eval"]["eval_loss"]))
                self.assertNotIn("test", result)
                for name in ("model.safetensors", "preprocessor_config.json", "trainer_state.json",
                             "train_results.json", "eval_results.json", "run_config.json",
                             "checkpoint-1/optimizer.pt"):
                    self.assertTrue((output / name).is_file(), name)
                self.assertEqual(json.loads((output / "trainer_state.json").read_text())["global_step"], 1)
                manifest = json.loads((output / "run_config.json").read_text())
                self.assertEqual(set(manifest["arguments"]), {"model", "data", "training"})
                self.assertTrue(manifest["arguments"]["model"]["random_backbone"])
                self.assertEqual(manifest["train_samples"], 4)
                self.assertEqual(manifest["eval_samples"], len(val))
                self.assertEqual(manifest["eval_source"], "sd1_val")
                self.assertEqual(manifest["arguments"]["training"]["per_device_train_batch_size"], 2)
                for stage in ("step-000001", "final-step-000001"):
                    directory = output / "eval_previews" / stage
                    self.assertEqual({path.name for path in directory.iterdir()},
                                     {f"sample-{index:04d}" for index in val.dataset.indices})
                    for sample in directory.iterdir():
                        for name in ("reference", "query", "label", "prediction"):
                            with Image.open(sample / f"{name}.png") as image:
                                self.assertEqual(image.size, (40, 32))
                                if name in {"label", "prediction"}:
                                    self.assertTrue(set(np.unique(image)) <= {0, 255})
                        self.assertTrue((sample / "comparison.png").is_file())
                # Resume is self-contained: it must not reload the original foundation model.
                resume_argv = [arg for arg in argv if arg != "--random-backbone"]
                main([*resume_argv, "--max-steps", "2", "--resume-from-checkpoint", str(output / "checkpoint-1")])
                self.assertEqual(json.loads((output / "trainer_state.json").read_text())["global_step"], 2)
                self.assertTrue((output / "checkpoint-2/scheduler.pt").is_file())
            restored = SceneChangeForSemanticSegmentation.from_pretrained(output, local_files_only=True)
            self.assertEqual(restored.config.backbone_config.hidden_size, 64)


if __name__ == "__main__":
    unittest.main()
