"""Typed model/data/training arguments and explicit component construction."""

from dataclasses import dataclass, field

from transformers import Dinov2Config, HfArgumentParser, TrainingArguments as HFTrainingArguments

from ..data import CroppedPSCD, VLCMUCD
from ..models.scene_change import SceneChangeConfig, SceneChangeForSemanticSegmentation, SceneChangeProcessor
from ..models.assets import HF_CACHE_ROOT, resolve_local_backbone


DEFAULT_BACKBONE = HF_CACHE_ROOT / "facebook/dinov2-small"


@dataclass
class ModelArguments:
    """Local model initialization and trainable model components."""

    _argument_group_name = "Model arguments"
    backbone: str = field(default=str(DEFAULT_BACKBONE), metadata={"help": "Local DINOv2/DINOv3 backbone"})
    init_model: str | None = field(default=None, metadata={"help": "Complete saved scene-change model, not an adapter"})
    random_backbone: bool = field(default=False, metadata={"help": "Tiny offline pipeline check only"})
    unfreeze_backbone: bool = False
    class_weights: list[float] | None = field(default=None, metadata={"help": "Positive CE weights, one per class"})
    smoke: bool = field(default=False, metadata={"help": "Synthetic forward/backward check without a dataset"})
    smoke_model_size: str = field(default="tiny", metadata={"choices": ("tiny", "small")})

    def __post_init__(self):
        if self.init_model and self.random_backbone:
            raise ValueError("init-model and random-backbone are mutually exclusive")
        if self.class_weights is not None and (not self.class_weights or any(x <= 0 for x in self.class_weights)):
            raise ValueError("class-weights must contain positive weights")


@dataclass
class DataArguments:
    """Dataset selection, synchronized geometry and evaluation splits."""

    _argument_group_name = "Data arguments"
    dataset: str = field(default="vl-cmu-cd", metadata={"choices": ("vl-cmu-cd", "pscd")})
    data_root: str | None = field(default=None, metadata={"help": "Dataset root; omitted uses segment.data defaults"})
    image_size: int | None = field(default=None, metadata={"help": "Resize longest edge to this value, then align both sides to patch-size multiples"})
    hflip_prob: float = 0.0
    evaluate_test: bool = field(default=False, metadata={"help": "Evaluate the held-out test split after training"})

    def __post_init__(self):
        if not 0 <= self.hflip_prob <= 1:
            raise ValueError("hflip-prob must be in [0,1]")
        if self.image_size is not None and self.image_size < 1:
            raise ValueError("image-size must be positive")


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
        model = SceneChangeForSemanticSegmentation.from_pretrained(checkpoint, local_files_only=True)
        processor = SceneChangeProcessor.from_pretrained(checkpoint, local_files_only=True)
        if model_args.unfreeze_backbone:
            model.set_backbone_trainable(True)
    else:
        options = dict(classifier_relu=False, freeze_backbone=not model_args.unfreeze_backbone)
        if model_args.random_backbone:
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

    if data_args.image_size is not None:
        # Preserve normalization, mask mapping and ignore-index settings on reload.
        processor.set_input_size(data_args.image_size)
    return model, processor


def make_backbone_processor(config):
    """Initialize processor defaults from the selected backbone when possible."""
    if getattr(config, "backbone_name_or_path", None):
        return SceneChangeProcessor.from_backbone_pretrained(config.backbone_name_or_path)
    return SceneChangeProcessor(patch_size=config.backbone_config.patch_size)


def get_dataset_type(data_args: DataArguments):
    return {"vl-cmu-cd": VLCMUCD, "pscd": CroppedPSCD}[data_args.dataset]


def make_datasets(data_args: DataArguments, processor):
    dataset_type = get_dataset_type(data_args)
    train_dataset = dataset_type(data_args.data_root, mode="train", processor=processor, hflip_prob=data_args.hflip_prob)
    eval_dataset = dataset_type(data_args.data_root, mode="val", processor=processor)
    if not len(train_dataset) or not len(eval_dataset):
        raise ValueError("Train and validation datasets must both be nonempty")
    return train_dataset, eval_dataset
