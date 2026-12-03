"""Typed model/data/training arguments and explicit component construction."""

from dataclasses import dataclass, field
from fractions import Fraction

from torch.utils.data import ConcatDataset, Subset
from transformers import DINOv3ViTConfig, Dinov2Config, HfArgumentParser, TrainingArguments as HFTrainingArguments

from ..data import BTAD, MVTec, PSCD, SD1, VLCMUCD, CopyPasteDataset, ProcessedDataset, VisA
from ..models.scene_change import SceneChangeConfig, SceneChangeForSemanticSegmentation, SceneChangeProcessor
from ..models.assets import HF_CACHE_ROOT, resolve_local_backbone


DEFAULT_BACKBONE = HF_CACHE_ROOT / "facebook/dinov2-small"
DATASET_TYPES = {"vl-cmu-cd": VLCMUCD, "pscd": PSCD, "btad": BTAD, "mvtec": MVTec, "sd1": SD1, "visa": VisA}


@dataclass
class ModelArguments:
    """Local model initialization and trainable model components."""

    _argument_group_name = "Model arguments"
    backbone: str = field(default=str(DEFAULT_BACKBONE), metadata={"help": "Local DINOv2/DINOv3 backbone"})
    init_model: str | None = field(default=None, metadata={"help": "Complete saved scene-change model, not an adapter"})
    decoder_type: str | None = field(default=None, metadata={
        "choices": ("bilinear", "pixelshuffle"),
        "help": "Select the decoder architecture. PixelShuffle requires DINOv3 ViT.",
    })
    random_backbone: bool = field(default=False, metadata={"help": "Tiny offline pipeline check only"})
    unfreeze_backbone: bool = False
    class_weights: list[float] | None = field(default=None, metadata={"help": "Positive loss weights, one per class"})
    loss_type: str | None = field(default=None, metadata={
        "choices": ("cross_entropy", "focal", "ce_dice"), "help": "Segmentation loss",
    })
    focal_gamma: float | None = field(default=None, metadata={"help": "Focal focusing parameter, default 2"})
    dice_weight: float | None = field(default=None, metadata={"help": "Foreground Dice coefficient in ce_dice, default 0.2"})
    smoke: bool = field(default=False, metadata={"help": "Synthetic forward/backward check without a dataset"})
    smoke_model_size: str = field(default="tiny", metadata={"choices": ("tiny", "small")})

    def __post_init__(self):
        if self.init_model and self.random_backbone:
            raise ValueError("init-model and random-backbone are mutually exclusive")
        if self.class_weights is not None and (not self.class_weights or any(x <= 0 for x in self.class_weights)):
            raise ValueError("class-weights must contain positive weights")
        if self.focal_gamma is not None and not 0 <= self.focal_gamma < float("inf"):
            raise ValueError("focal-gamma must be nonnegative and finite")
        if self.dice_weight is not None and not 0 <= self.dice_weight < float("inf"):
            raise ValueError("dice-weight must be nonnegative and finite")


@dataclass
class DataArguments:
    """Dataset selection and paired augmentations."""

    _argument_group_name = "Data arguments"
    dataset: list[str] = field(default_factory=lambda: ["vl-cmu-cd"], metadata={"choices": tuple(DATASET_TYPES)})
    data_root: str | None = field(default=None, metadata={"help": "Custom root for a single selected dataset"})
    image_size: int | None = field(default=None, metadata={"help": "Resize longest edge to this value, then align both sides to patch-size multiples"})
    hflip_prob: float = 0.0
    vflip_prob: float = field(default=0.0, metadata={"help": "Probability of synchronized vertical flipping"})
    color_jitter_prob: float = field(default=0.0, metadata={"help": "Probability of paired brightness and contrast jitter"})
    color_jitter_brightness: float = field(default=0.1, metadata={
        "help": "Maximum fractional brightness change",
        "aliases": ["--brightness-jitter", "--brightness_jitter"],
    })
    color_jitter_contrast: float = field(default=0.1, metadata={
        "help": "Maximum fractional contrast change",
        "aliases": ["--contrast-jitter", "--contrast_jitter"],
    })
    gaussian_blur_prob: float = field(default=0.0, metadata={"help": "Probability of paired Gaussian blur"})
    sd1_fraction: float = field(default=0.25, metadata={"help": "Strict lower bound on the SD1 sample fraction in mixed training"})
    sd1_copy_paste_prob: float = field(default=0.3, metadata={"help": "Copy-Paste probability for the SD1 training split"})
    sd1_copy_paste_ratio_prob: float = field(default=0.3, metadata={
        "help": "Probability of aspect-ratio jitter for each SD1 Copy-Paste donor",
    })
    sd1_copy_paste_ratio_range: list[float] = field(default_factory=lambda: [0.5, 1.5], metadata={
        "help": "Minimum and maximum aspect-ratio multiplier for an SD1 Copy-Paste donor",
    })
    sd1_copy_paste_rotation_prob: float = field(default=0.8, metadata={
        "help": "Probability of rotating each SD1 Copy-Paste donor",
    })
    sd1_copy_paste_color_prob: float = field(default=0.5, metadata={
        "help": "Probability of brightness and contrast jitter for each SD1 Copy-Paste donor",
    })
    sd1_copy_paste_opacity_range: list[float] = field(default_factory=lambda: [0.5, 1.0], metadata={
        "help": "Minimum and maximum opacity for an SD1 Copy-Paste donor",
    })
    sd1_copy_paste_blend_mode: str = field(default="gaussian", metadata={
        "choices": ("hard", "gaussian"), "help": "Edge blending mode for SD1 Copy-Paste",
    })
    sd1_copy_paste_blend_sigma_range: list[float] = field(default_factory=lambda: [0.3, 0.7], metadata={
        "help": "Minimum and maximum Gaussian feathering sigma for SD1 Copy-Paste",
    })

    def __post_init__(self):
        if isinstance(self.dataset, str):
            self.dataset = [self.dataset]
        if not self.dataset or any(name not in DATASET_TYPES for name in self.dataset):
            raise ValueError("Select at least one supported dataset")
        if self.data_root is not None and len(self.dataset) != 1:
            raise ValueError("data-root is available when training on one dataset")
        for name in ("hflip_prob", "vflip_prob", "color_jitter_prob", "color_jitter_brightness",
                     "color_jitter_contrast", "gaussian_blur_prob", "sd1_copy_paste_prob",
                     "sd1_copy_paste_ratio_prob", "sd1_copy_paste_rotation_prob", "sd1_copy_paste_color_prob"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name.replace('_', '-')} must be in [0,1]")
        if self.image_size is not None and self.image_size < 1:
            raise ValueError("image-size must be positive")
        if not 0 <= self.sd1_fraction < 1:
            raise ValueError("sd1-fraction must be in [0, 1)")
        ratio = self.sd1_copy_paste_ratio_range
        if len(ratio) != 2 or not 0 < ratio[0] <= ratio[1] < float("inf"):
            raise ValueError("sd1-copy-paste-ratio-range must contain two ordered positive, finite factors")
        opacity = self.sd1_copy_paste_opacity_range
        if len(opacity) != 2 or not 0 < opacity[0] <= opacity[1] <= 1:
            raise ValueError("sd1-copy-paste-opacity-range must contain two ordered values in (0,1]")
        sigma = self.sd1_copy_paste_blend_sigma_range
        if len(sigma) != 2 or not 0 <= sigma[0] <= sigma[1] < float("inf"):
            raise ValueError("sd1-copy-paste-blend-sigma-range must contain two ordered nonnegative finite values")


class TrainingArguments(HFTrainingArguments):
    """Inherit native Trainer fields, defaults and validation unchanged."""

    _argument_group_name = "Training arguments"


def parse_args(argv=None):
    parser = HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments),
        description="Train scene-change segmentation with a local DINOv2/DINOv3 backbone.",
    )
    return parser.parse_args_into_dataclasses(args=argv, look_for_args_file=False)


def make_model_and_processor(model_args: ModelArguments, data_args: DataArguments,
                             training_args: TrainingArguments):
    checkpoint = training_args.resume_from_checkpoint or model_args.init_model
    if checkpoint:
        checkpoint_options = {}
        if model_args.decoder_type is not None:
            config = SceneChangeConfig.from_pretrained(checkpoint, local_files_only=True)
            if training_args.resume_from_checkpoint and model_args.decoder_type != config.decoder_type:
                raise ValueError("Use --init-model to change decoder type; resume requires the saved architecture")
            config.decoder_type = model_args.decoder_type
            config.validate_architecture()
            checkpoint_options["config"] = config
        model = SceneChangeForSemanticSegmentation.from_pretrained(
            checkpoint, local_files_only=True, **checkpoint_options,
        )
        processor = SceneChangeProcessor.from_pretrained(checkpoint, local_files_only=True)
        if model_args.unfreeze_backbone:
            model.set_backbone_trainable(True)
    else:
        decoder_type = model_args.decoder_type or "bilinear"
        options = dict(classifier_relu=False, freeze_backbone=not model_args.unfreeze_backbone,
                       decoder_type=decoder_type)
        if model_args.random_backbone:
            if decoder_type == "pixelshuffle":
                backbone = DINOv3ViTConfig(hidden_size=64, num_hidden_layers=2,
                                           num_attention_heads=4, image_size=64, patch_size=16,
                                           intermediate_size=128)
            else:
                backbone = Dinov2Config(hidden_size=64, num_hidden_layers=2,
                                         num_attention_heads=4, image_size=56, patch_size=14)
            model = SceneChangeForSemanticSegmentation(SceneChangeConfig(
                backbone_config=backbone, dropout=0, **options,
            ))
        else:
            model = SceneChangeForSemanticSegmentation.from_config(SceneChangeConfig(
                backbone_name_or_path=str(resolve_local_backbone(model_args.backbone)),
                use_pretrained_backbone=True, **options,
            ))
        processor = make_backbone_processor(model.config)

    if model_args.class_weights is not None:
        if len(model_args.class_weights) != model.config.num_labels:
            raise ValueError("class-weights must contain one positive weight per class")
        model.config.class_weights = list(model_args.class_weights)
    if model_args.loss_type is not None:
        model.config.loss_type = model_args.loss_type
    if model_args.focal_gamma is not None:
        model.config.focal_gamma = model_args.focal_gamma
    if model_args.dice_weight is not None:
        model.config.dice_weight = model_args.dice_weight

    if data_args.image_size is not None:
        # Preserve normalization, mask mapping and ignore-index settings on reload.
        processor.set_input_size(data_args.image_size)
    return model, processor


def make_backbone_processor(config):
    """Initialize processor defaults from the selected backbone when possible."""
    if getattr(config, "backbone_name_or_path", None):
        return SceneChangeProcessor.from_backbone_pretrained(config.backbone_name_or_path)
    return SceneChangeProcessor(patch_size=config.backbone_config.patch_size)


def make_datasets(data_args: DataArguments, processor, *, evaluate: bool = False):
    train_augmentations = dict(
        hflip_prob=data_args.hflip_prob,
        vflip_prob=data_args.vflip_prob,
        color_jitter_prob=data_args.color_jitter_prob,
        color_jitter_brightness=data_args.color_jitter_brightness,
        color_jitter_contrast=data_args.color_jitter_contrast,
        gaussian_blur_prob=data_args.gaussian_blur_prob,
    )
    train_sources = []
    sd1_val = None
    for name in data_args.dataset:
        source = DATASET_TYPES[name](data_args.data_root)
        if name == "sd1":
            source, sd1_val = source.train_val_split()
            source = CopyPasteDataset(
                source, prob=data_args.sd1_copy_paste_prob,
                ratio_prob=data_args.sd1_copy_paste_ratio_prob,
                ratio_range=tuple(data_args.sd1_copy_paste_ratio_range),
                rotation_prob=data_args.sd1_copy_paste_rotation_prob,
                color_jitter_prob=data_args.sd1_copy_paste_color_prob,
                opacity_range=tuple(data_args.sd1_copy_paste_opacity_range),
                blend_mode=data_args.sd1_copy_paste_blend_mode,
                blend_sigma_range=tuple(data_args.sd1_copy_paste_blend_sigma_range),
            )
        train_sources.append(ProcessedDataset(source, processor=processor, **train_augmentations))

    eval_dataset = None
    if evaluate:
        if sd1_val is None:
            _, sd1_val = DATASET_TYPES["sd1"]().train_val_split()
        eval_dataset = ProcessedDataset(sd1_val, processor=processor)

    if len(train_sources) > 1 and "sd1" in data_args.dataset:
        index = data_args.dataset.index("sd1")
        sd1_train = train_sources[index]
        pretrain_count = sum(len(source) for source in train_sources) - len(sd1_train)
        fraction = Fraction(str(data_args.sd1_fraction))
        # Add one full copy even if the threshold is already an exact multiple.
        copies = pretrain_count * fraction.numerator // (
            len(sd1_train) * (fraction.denominator - fraction.numerator)
        ) + 1
        train_sources[index] = Subset(sd1_train, list(range(len(sd1_train))) * copies)

    train_dataset = ConcatDataset(train_sources) if len(train_sources) > 1 else train_sources[0]
    print(f"Training on {len(train_dataset)} pairs from {len(train_sources)} sources; "
          f"SD1 validation {len(eval_dataset) if eval_dataset is not None else 0} pairs", flush=True)
    return train_dataset, eval_dataset
