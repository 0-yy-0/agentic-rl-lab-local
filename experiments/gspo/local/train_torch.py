"""原 GSPO 章的 Torch 补充：main 展示一轮训练，update_policy 明确完整分母。

对应原 train.py / rollout.py；模型执行与 GRPO 共用 local/torch_runtime.py。
"""

from argparse import ArgumentParser
from itertools import chain
from pathlib import Path
import sys
from time import perf_counter

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from local.torch_runtime import (
    add_runtime_args,
    validate_runtime_args,
    load_base_model,
    attach_lora,
    target_token_logprobs,
    save_checkpoint,
    start_phase_measurement,
    finish_phase_measurement,
    write_run_config,
)
from local.tracking import TrainingLogger, checkpoint_metrics
from experiments.gspo.local import task, metrics as chapter_metrics


def parse_args(argv=None):
    parser = ArgumentParser(description=__doc__)
    add_runtime_args(parser, chapter="gspo")
    parser.set_defaults(
        max_steps=None,
        groups_per_step=4,
        group_size=8,
        max_tokens=4096,
        max_prompt_tokens=1024,
        lora_alpha=None,
        lora_target_modules=task.DEFAULT_LORA_TARGETS,
        save_every=20,
        strict_lora_targets=False,
    )
    parser.add_argument(
        "--data", type=Path, default=task.CHAPTER_DIR / "datasets/train.jsonl"
    )
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--rollout-concurrency", type=int, default=16)
    args = validate_runtime_args(parser, parser.parse_args(argv))
    if args.groups_per_step * args.group_size > 128:
        parser.error("按原章约束：groups-per-step * group-size <= 128")
    if args.max_train_samples < 0:
        parser.error("max-train-samples 必须非负")
    if args.rollout_concurrency < 1:
        parser.error("rollout-concurrency 必须为正")
    args.run_name = args.run_name or f"gspo-qwen35-4b-{args.max_steps}steps"
    return args


def collect_rollouts(model, tokenizer, examples, args, step, *, stop_ids):
    """对应原 collect_rollout_batch：固定采一批题，不进行 DAPO 式补采。

    返回的记录保留 batch 的全部采样组（含退化组）：过滤只作用于 backward，
    分母仍按过滤前的原始回答数计算，见 loss_denominator。
    """
    import asyncio
    from local.sampling import make_torch_sampler
    from local.upstream import load_module

    original = load_module("gspo", "train.py")
    sampler = make_torch_sampler(model, tokenizer, args)
    config = original.RolloutConfig(
        group_size=args.group_size,
        max_prompt_tokens=args.max_prompt_tokens,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        seed=args.seed + step * args.groups_per_step,
    )
    batch = asyncio.run(
        original.collect_rollout_batch(
            sampler, tokenizer, examples, config, concurrency=args.rollout_concurrency
        )
    )
    groups = [
        [
            task.RolloutSample(
                str(group.example.id),
                group.prompt_tokens,
                item.completion_tokens,
                item.sampling_logprobs,
                reward=item.reward_result.shaped_reward,
                advantage=item.advantage,
                text=item.text,
                base_reward=item.reward_result.base_reward,
                correct=item.reward_result.correct,
                valid_format=item.reward_result.valid_format,
                trainable=group.usable and not group.degenerate,
            )
            for item in group.samples
        ]
        for group in batch.train_groups
    ]
    return [sample for group in groups for sample in group], groups, batch


def loss_denominator(groups):
    """GSPO loss 的序列分母：过滤前的原始回答数 = 采样组数 × group_size。

    退化组的 advantage 全为 0、目标为 0，但它们的回答仍占分母；只有进入
    backward 的那部分被 trainable/advantage 过滤掉。分母取每组声明的
    expected_group_size（而不是实际留在样本表里的条数），因此退化组或不完整
    组都不会把分母缩小。
    """
    total = sum(int(group.expected_group_size) for group in groups)
    if total < 1:
        raise ValueError("rollout 必须至少产生一条原始回答")
    return total


def update_policy(
    model,
    optimizer,
    samples,
    *,
    normalization_sequences,
    microbatch_size,
    pad_token_id,
    logprob_chunk_size=64,
    scoring_physical_batch_size=1,
):
    """对应原 run_training 的过滤、forward_backward_custom 与 optim_step。"""
    import torch
    from experiments.gspo.local.loss import loss_for_batch

    if microbatch_size < 1:
        raise ValueError("microbatch-size 必须为正")
    model.train()  # dropout 已置零，保留 activation checkpoint。
    # 分母来自 batch（过滤前），这里只拦住“退回到过滤后条数”的写法。
    if normalization_sequences < len(samples):
        raise ValueError("分母必须是过滤前的原始回答数，不能小于本批回答数")
    active = [
        sample for sample in samples if sample.trainable and sample.advantage != 0.0
    ]
    if not active:
        return dict(
            loss=None,
            backward_calls=0,
            optimizer_updates=0,
            active_sequences=0,
            diagnostics={},
            update_measurement=None,
        )
    update_started, update_device = start_phase_measurement(
        next(model.parameters()).device
    )
    optimizer.zero_grad(set_to_none=True)
    total_loss, backward_calls = 0.0, 0
    statistics = {}
    for offset in range(0, len(active), microbatch_size):
        batch = active[offset : offset + microbatch_size]
        current = target_token_logprobs(
            model,
            batch,
            pad_token_id,
            logprob_chunk_size,
            scoring_physical_batch_size,
        )
        loss = loss_for_batch(
            current, batch, normalization_sequences=normalization_sequences
        )
        if not bool(torch.isfinite(loss)):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("loss 非有限；本次没有执行 optimizer.step")
        loss.backward()  # 本批贡献已除完整序列数，不再除 microbatch 数。
        total_loss += loss.detach().item()
        backward_calls += 1
        for key, value in chapter_metrics.loss_statistics(current, batch).items():
            statistics[key] = statistics.get(key, 0.0) + value
    optimizer.step()  # 一次完整 rollout 只更新一次；全零批不会走到这里。
    update_measurement = finish_phase_measurement(update_started, update_device)
    diagnostics = chapter_metrics.loss_metrics(
        statistics,
        normalization_sequences=normalization_sequences,
        normalization_tokens=sum(len(s.completion_tokens) for s in samples),
    )
    return dict(
        loss=total_loss,
        backward_calls=backward_calls,
        optimizer_updates=1,
        active_sequences=len(active),
        diagnostics=diagnostics,
        update_measurement=update_measurement,
    )


def main(args):
    import torch
    from transformers import set_seed

    dataset = task.load_examples(args)
    batches = iter(
        task.iter_batches(args, dataset)
    )  # 复用原 data.py 的 shuffle 与循环游标。
    first = next(batches, None)
    if not first:
        raise ValueError("训练数据为空")
    set_seed(args.seed)
    model, tokenizer = load_base_model(
        args.base_model, args.revision, args.device, args.dtype
    )
    model, targets = attach_lora(
        model,
        args.lora_rank,
        args.lora_alpha,
        args.lora_target_modules,
        strict=args.strict_lora_targets,
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
    )
    stops = task.stop_token_ids(tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stops[0]
    config = write_run_config(
        args, model, targets, dataset_size=len(dataset), effective_steps=args.max_steps
    )

    total_updates, consumed, outer_step = 0, 0, 0
    with TrainingLogger(args, config) as logger:
        for step, examples in enumerate(chain([first], batches)):
            started = perf_counter()
            samples, groups, rollout_batch = collect_rollouts(
                model, tokenizer, examples, args, step, stop_ids=stops
            )
            update = update_policy(
                model,
                optimizer,
                samples,
                normalization_sequences=loss_denominator(rollout_batch.train_groups),
                microbatch_size=args.microbatch_size,
                pad_token_id=pad_id,
                logprob_chunk_size=args.logprob_chunk_size,
                # 旧版调用方没有该属性时，保持原来的逐条物理评分。
                scoring_physical_batch_size=getattr(args, "scoring_physical_batch_size", 1),
            )
            consumed += len(examples)
            outer_step = step + 1
            total_updates += update["optimizer_updates"]
            # 只保留章节内 metrics.py 的版本；原章 rollout_metrics 的字段与
            # 本批样本对象不兼容，两套并存会互相覆盖。
            metrics = chapter_metrics.rollout_metrics(
                groups, data_cursor_consumed=consumed
            )
            metrics.update(update["diagnostics"])
            if update["update_measurement"] is not None:
                metrics.update(
                    {
                        f"performance/policy_update_{key}": value
                        for key, value in update["update_measurement"].items()
                    }
                )
            metrics.update(
                {
                    "torch/loss": update["loss"],
                    "torch/backward_calls": update["backward_calls"],
                    "train/update_skipped": float(not update["optimizer_updates"]),
                    "train/optimizer_updates": total_updates,
                    "train/learning_rate": args.learning_rate,
                    "outer_step": outer_step,
                }
            )
            if args.save_every and outer_step % args.save_every == 0:
                save_started, save_device = start_phase_measurement(args.device)
                paths = save_checkpoint(
                    model,
                    tokenizer,
                    optimizer,
                    args.output_dir / f"step-{outer_step}",
                    outer_step=outer_step,
                    optimizer_updates=total_updates,
                    data_cursor_consumed=consumed,
                )
                metrics.update(checkpoint_metrics(paths))
                metrics.update(
                    {
                        f"performance/checkpoint_{key}": value
                        for key, value in finish_phase_measurement(
                            save_started, save_device
                        ).items()
                    }
                )
            metrics["time/step_seconds"] = perf_counter() - started
            logger.log(metrics, step=step)
        save_started, save_device = start_phase_measurement(args.device)
        paths = save_checkpoint(
            model,
            tokenizer,
            optimizer,
            args.output_dir / "final",
            outer_step=outer_step,
            optimizer_updates=total_updates,
            data_cursor_consumed=consumed,
        )
        final_metrics = checkpoint_metrics(paths, prefix="save")
        final_metrics.update(
            {
                f"performance/final_checkpoint_{key}": value
                for key, value in finish_phase_measurement(
                    save_started, save_device
                ).items()
            }
        )
        logger.log(final_metrics, step=outer_step)


if __name__ == "__main__":
    main(parse_args())
