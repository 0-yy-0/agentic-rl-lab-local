"""环境章节的输入、命令行和文件辅助；算法步骤保留在章节入口。"""

import argparse
import json
import os
from pathlib import Path
import sys
from datetime import datetime

from local.upstream import load_module
from local.batch_contract import add_generation_batch_args, bind_generation_batch
from local.torch_runtime import _restore_adapter_settings

DEFAULT_TARGETS = (
    "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,"
    "in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj,lm_head"
)


def parse_chapter_args(chapter, *, entry="train.py", backend="torch", argv=None, local_options=None):
    """在原章 parser 上添加设备与文件选项，直接保留实验默认值和校验。"""
    from local.upstream import parse_original_args

    upstream = load_module(chapter, entry)

    def add_options(parser):
        parser.description = f"{chapter} · {backend} 本地 GPU 运行"
        if "--model-path" in parser._option_string_actions:
            parser._option_string_actions["--model-path"].help = (
                "本地 PEFT adapter 目录；留空评测基座模型"
            )
        parser.add_argument("--device", default="cuda:0")
        parser.add_argument(
            "--dtype", choices=["bfloat16", "float32"], default="bfloat16"
        )
        parser.add_argument("--revision", default=None)
        parser.add_argument("--lora-alpha", type=int, default=None)
        parser.add_argument("--lora-target-modules", default=DEFAULT_TARGETS)
        parser.add_argument("--adam-eps", type=float, default=1e-12)
        parser.add_argument(
            "--loss-reduction",
            choices=["sum", "token_mean"],
            default=None,
            required=entry == "train.py",
            help="整轮损失求和或按参与训练的 token 求平均",
        )
        parser.add_argument("--microbatch-size", type=int, default=1)
        parser.add_argument("--logprob-chunk-size", type=int, default=64)
        parser.add_argument(
            "--gradient-checkpointing",
            action=argparse.BooleanOptionalAction,
            default=True,
        )
        if backend == "verl":
            parser.add_argument("--optimizer-offload", action="store_true")
        else:
            parser.set_defaults(optimizer_offload=False)
        parser.add_argument("--adapter-path", type=Path, default=None)
        parser.add_argument(
            "--output-dir",
            type=Path,
            default=Path("outputs")
            / f"{chapter}-{backend}-{datetime.now():%Y%m%d-%H%M%S}",
        )
        parser.add_argument("--swanlab-workspace", default=None)
        parser.add_argument("--swanlab-logdir", type=Path, default=None)
        parser.set_defaults(chapter=chapter, backend=backend)
        if local_options is not None:
            local_options(parser)
        add_generation_batch_args(parser)

    args = parse_original_args(
        upstream, add_options, list(sys.argv[1:] if argv is None else argv)
    )
    if args.microbatch_size < 1 or args.logprob_chunk_size < 1:
        raise ValueError("microbatch-size 和 logprob-chunk-size 必须为正")
    if args.lora_alpha is not None and args.lora_alpha < 1:
        raise ValueError("lora-alpha 必须为正")
    if getattr(args, "grad_clip_norm", 0) < 0:
        raise ValueError("grad-clip-norm 不能为负数；0 表示关闭裁剪")
    if backend == "torch" and args.microbatch_size != 1:
        raise ValueError("本章 Torch 按完整轨迹逐条累积梯度，microbatch-size 使用 1")
    if not hasattr(args, "run_name"):
        args.run_name = getattr(args, "experiment_name", f"{chapter}-{backend}")
    if not hasattr(args, "seed"):
        args.seed = getattr(upstream, "EVAL_SEED", 42)
    if not hasattr(args, "lora_rank"):
        args.lora_rank = 32
    args.lora_alpha = args.lora_alpha or args.lora_rank
    if not getattr(args, "train_unembed", True):
        args.lora_target_modules = ",".join(
            name for name in args.lora_target_modules.split(",") if name != "lm_head"
        )
    if args.adapter_path is not None:
        args.model_path = str(args.adapter_path)
    return bind_generation_batch(args, chapter)


def prepare_output(args, **extra):
    """配置与 SwanLab/JSONL 共用同一套实际参数。"""
    if int(os.environ.get("RANK", 0)) != 0:
        return {}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config["upstream_commit"] = "238bc688ca7d5c994c580f732ee9c2c92483bd20"
    config.update(extra)
    (args.output_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return config


def load_policy(args, *, evaluation=False):
    """加载同一 BF16 基座与 LoRA，模型更新仍由章内 PyTorch 代码执行。"""
    import torch
    from local.torch_runtime import load_base_model, attach_lora

    torch.manual_seed(args.seed)
    adapter = getattr(args, "model_path", None) if evaluation else args.adapter_path
    _restore_adapter_settings(args, adapter)
    model, tokenizer = load_base_model(
        args.base_model, args.revision, args.device, args.dtype
    )
    # 图像 processor 和实验配置随后也使用实际加载的 commit。
    args.revision = getattr(model.config, "_commit_hash", None) or args.revision
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, str(adapter), is_trainable=not evaluation
        )
    elif not evaluation:
        targets = args.lora_target_modules
        if not getattr(args, "train_unembed", True):
            targets = ",".join(name for name in targets.split(",") if name != "lm_head")
        model, _ = attach_lora(
            model,
            args.lora_rank,
            args.lora_alpha or args.lora_rank,
            targets,
            strict=False,
        )
    if evaluation:
        model.eval()
    else:
        model.train()
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
        if args.gradient_checkpointing:
            model.enable_input_require_grads()
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        else:
            # attach_lora 默认开启重算；显式关闭选项也要作用于新建的 adapter。
            model.gradient_checkpointing_disable()
    return model, tokenizer


def _values(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    return value.data if hasattr(value, "data") else value


def datum_fields(item):
    datum = getattr(item, "datum", item)
    return {key: _values(value) for key, value in datum.loss_fn_inputs.items()}


def training_mask(fields):
    for key in ("loss_mask", "completion_mask", "action_mask"):
        if key in fields:
            return [bool(value) for value in fields[key]]
    if "weights" in fields:
        return [value != 0 for value in fields["weights"]]
    return [
        old != 0 or adv != 0
        for old, adv in zip(fields["logprobs"], fields["advantages"], strict=True)
    ]


def loss_denominator(datums, reduction):
    if reduction == "sum":
        return 1.0
    if reduction != "token_mean":
        raise ValueError(f"未知 loss reduction: {reduction}")
    count = sum(sum(training_mask(datum_fields(item))) for item in datums)
    if count == 0:
        raise ValueError("没有参与训练的 token")
    return float(count)


def score_datum(model, tokenizer, item, *, processor=None, chunk_size=64):
    """仅打分原章参与训练的位置，返回 current、old、advantage 三个 Tensor。"""
    import torch
    from local.multimodal import model_input_to_hf
    from local.torch_runtime import aligned_token_logprobs

    datum = getattr(item, "datum", item)
    fields = datum_fields(datum)
    device = next(model.parameters()).device
    inputs = model_input_to_hf(datum.model_input, tokenizer, processor, device)
    selected = [index for index, active in enumerate(training_mask(fields)) if active]
    current = aligned_token_logprobs(
        model,
        inputs["input_ids"][0],
        fields["target_tokens"],
        positions=selected,
        model_inputs=inputs,
        chunk_size=chunk_size,
    )
    old = torch.tensor(fields["logprobs"], dtype=torch.float32, device=current.device)[
        selected
    ]
    advantages = torch.tensor(
        fields["advantages"], dtype=torch.float32, device=current.device
    )[selected]
    return current, old, advantages


def write_native_metrics(logger, metrics, *, step):
    """只有 rank 0 写同一条 SwanLab / JSONL 记录。"""
    if logger is not None:
        logger.log(metrics, step=step)
