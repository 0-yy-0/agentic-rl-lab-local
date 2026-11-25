"""DAPO / GRPO 对照：原补采流程 + PyTorch 的显式反向传播。"""

from pathlib import Path
import sys
from time import perf_counter

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.dapo.local.common import (
    collect,
    datum_logprobs,
    make_cursor,
    parse_args,
    source,
    write_config,
)
from local.sampling import make_torch_sampler
from local.torch_runtime import attach_lora, load_base_model, save_checkpoint
from local.tracking import TrainingLogger, checkpoint_metrics


def update_policy(model, optimizer, items, preset, args):
    """把 microbatch 的目标换算为整轮贡献，再执行一次 Adam 更新。"""
    import torch

    if not items:
        return {}
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_tokens = sum(item.completion_tokens for item in items)
    total_loss = 0.0
    totals = {}
    for start in range(0, len(items), args.microbatch_size):
        batch = items[start : start + args.microbatch_size]
        current = [
            datum_logprobs(model, item, args.logprob_chunk_size) for item in batch
        ]
        loss, metrics = source().make_ppo_loss_fn(batch, preset)(
            [item.forward_datum() for item in batch], current
        )
        batch_tokens = sum(item.completion_tokens for item in batch)
        weight = (
            len(batch) / len(items)
            if preset.reduction == "sample"
            else batch_tokens / total_tokens
        )
        contribution = loss * weight
        if not torch.isfinite(contribution):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("DAPO loss 包含非有限值")
        contribution.backward()
        total_loss += float(contribution.detach())
        for key in (
            "ppo/ratio_mean",
            "ppo/clip_fraction",
            "ppo/lower_clip_fraction",
            "ppo/upper_clip_fraction",
        ):
            totals[key] = (
                totals.get(key, 0.0) + metrics[key] * batch_tokens / total_tokens
            )
        totals["ppo/gradient_active_tokens"] = (
            totals.get("ppo/gradient_active_tokens", 0.0)
            + metrics["ppo/gradient_active_tokens"]
        )
    optimizer.step()
    return {
        **totals,
        "ppo/loss": total_loss,
        "ppo/train_tokens": float(total_tokens),
        "ppo/sequences": float(len(items)),
        "ppo/clip_low": preset.clip_low,
        "ppo/clip_high": preset.clip_high,
    }


def main(args):
    import torch
    from transformers import set_seed

    set_seed(args.seed)
    chapter = source()
    preset = chapter.preset_for(args.algorithm)
    cursor, size = make_cursor(args)
    model, tokenizer = load_base_model(
        args.base_model, args.revision, args.device, args.dtype
    )
    model, targets = attach_lora(
        model, args.lora_rank, args.lora_alpha, args.target_modules, strict=False
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
    )
    config = write_config(args, size, "torch", lora_target_names=targets)
    sampler = make_torch_sampler(model, tokenizer, args)
    updates = 0
    with TrainingLogger(args, config) as logger:
        for step in range(args.max_steps):
            started = perf_counter()
            rollout, items = collect(sampler, tokenizer, cursor, args, step)
            training_metrics = update_policy(model, optimizer, items, preset, args)
            updates += int(bool(items))
            metrics = chapter.rollout_metrics(
                rollout, items, data_cursor_consumed=cursor.consumed
            )
            metrics.update(training_metrics)
            metrics.update(
                {
                    "train/update_skipped": float(not items),
                    "train/learning_rate": args.learning_rate,
                }
            )
            if args.save_every and (step + 1) % args.save_every == 0:
                paths = save_checkpoint(
                    model,
                    tokenizer,
                    optimizer,
                    args.output_dir / f"step-{step + 1}",
                    outer_step=step + 1,
                    optimizer_updates=updates,
                    data_cursor_consumed=cursor.consumed,
                )
                metrics.update(checkpoint_metrics(paths))
            metrics["time/step_seconds"] = perf_counter() - started
            logger.log(metrics, step=step)
        paths = save_checkpoint(
            model,
            tokenizer,
            optimizer,
            args.output_dir / "final",
            outer_step=args.max_steps,
            optimizer_updates=updates,
            data_cursor_consumed=cursor.consumed,
        )
        logger.log(checkpoint_metrics(paths, prefix="save"), step=args.max_steps)


if __name__ == "__main__":
    main(parse_args())
