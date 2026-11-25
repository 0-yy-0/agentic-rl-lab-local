from pathlib import Path

from local.distillation_ops import source_args
from local.upstream import load_module, parse_original_args


def training_arguments(argv=None):
    source = load_module("pytrio-jev", "train.py")
    args = source_args(source, "pytrio-jev", argv, teacher=False, policy=False)
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.max_samples < 0
        or args.save_every < 0
    ):
        raise ValueError(
            "epochs、batch-size 必须大于 0；max-samples、save-every 必须非负"
        )
    return source, args


def inference_arguments(source, argv=None):
    def add(parser):
        parser.add_argument("--device", default="cuda:0")
        parser.add_argument(
            "--dtype", choices=("bfloat16", "float32"), default="bfloat16"
        )
        parser.add_argument("--revision", default=None)
        parser.add_argument("--logprob-chunk-size", type=int, default=64)

    return parse_original_args(source, add, argv)


def load_sampler(args):
    from peft import PeftConfig, PeftModel
    from local.sampling import make_torch_sampler
    from local.torch_runtime import adapter_revision, load_base_model

    if args.weights:
        config = PeftConfig.from_pretrained(args.weights)
        args.base_model = config.base_model_name_or_path or args.base_model
    args.revision = adapter_revision(args.weights, args.revision)
    model_locator = getattr(args, "offline_locator", None)
    if model_locator is not None:
        locator = Path(model_locator).resolve()
        if not locator.is_dir() or not locator.is_relative_to("/data"):
            raise RuntimeError("portable adapter 离线模型定位器无效")
        args.resolved_base_model_locator = str(locator)
        if locator.name != args.revision:
            raise RuntimeError("portable adapter 离线模型定位器 revision 不一致")
        model_source = str(locator)
    else:
        model_source = args.base_model
    model, tokenizer = load_base_model(
        model_source, args.revision, args.device, args.dtype
    )
    if args.weights:
        model = PeftModel.from_pretrained(
            model, args.weights, is_trainable=False, torch_device="cpu"
        )
    return (
        make_torch_sampler(model, tokenizer, args, role="single_label_probe"),
        tokenizer,
    )
