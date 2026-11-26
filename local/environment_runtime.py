"""环境章节的模型加载与 Datum 打分辅助；命令行与运行记录只在 torch_runtime 实现。

``parse_chapter_args`` / ``prepare_output`` 的唯一实现在 ``local.torch_runtime``。
这里原样再导出，章节沿用的 ``from local.environment_runtime import ...`` 不需要改；
两份实现曾经分叉过（绑定时机与 run_config 键不同），因此不再在本模块保留副本。
"""

from local.torch_runtime import (
    _restore_adapter_settings,
    parse_chapter_args,
    prepare_output,
)

__all__ = [
    "DEFAULT_TARGETS",
    "datum_fields",
    "load_policy",
    "loss_denominator",
    "parse_chapter_args",
    "prepare_output",
    "score_datum",
    "training_mask",
    "write_native_metrics",
]

DEFAULT_TARGETS = (
    "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,"
    "in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj,lm_head"
)


def load_policy(args, *, evaluation=False):
    """加载同一 BF16 基座与 LoRA，模型更新仍由章内 PyTorch 代码执行。"""
    import torch
    from local.torch_runtime import attach_lora, load_adapter, load_base_model

    torch.manual_seed(args.seed)
    adapter = getattr(args, "model_path", None) if evaluation else args.adapter_path
    _restore_adapter_settings(args, adapter)
    model, tokenizer = load_base_model(
        args.base_model, args.revision, args.device, args.dtype
    )
    # 图像 processor 和实验配置随后也使用实际加载的 commit。
    args.revision = getattr(model.config, "_commit_hash", None) or args.revision
    if adapter:
        model = load_adapter(model, str(adapter), is_trainable=not evaluation)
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
