from argparse import ArgumentParser
from itertools import chain
import json
import math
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
from experiments.grpo.local import task, metrics as chapter_metrics


def parse_args(argv=None):
    parser = ArgumentParser(description="用 PyTorch 在本地训练 GRPO")
    add_runtime_args(parser, chapter="grpo")
    parser.set_defaults(
        max_steps=10,
        groups_per_step=4,
        group_size=4,
        max_tokens=1024,
        generation_physical_batch_size=None,
        swanlab_project=None,
        swanlab_mode="online",
    )
    parser.add_argument("--all-data", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument(
        "--source-script",
        choices=("01-demo-sync.py", "02-demo-async.py", "03-grpo.py"),
        default="01-demo-sync.py",
    )
    parser.add_argument(
        "--loss-fn",
        choices=("importance_sampling", "ppo", "cispo"),
        default="importance_sampling",
    )
    parser.add_argument(
        "--reduction", choices=("sum", "token_mean"), default="sum"
    )
    parser.add_argument("--ppo-clip", type=float, default=0.2, help="PPO 裁剪区间的半宽")
    parser.add_argument("--cispo-clip-low-threshold", type=float, default=0.0)
    parser.add_argument("--cispo-clip-high-threshold", type=float, default=4.0)
    args = parser.parse_args(argv)
    for name, value in vars(args).items():
        if isinstance(value, float) and not math.isfinite(value):
            parser.error(f"--{name.replace('_', '-')} 必须为有限浮点数")
    if args.generation_physical_batch_size is None:
        args.generation_physical_batch_size = args.groups_per_step * args.group_size
    args = validate_runtime_args(parser, args, require_unit_sampling=True)
    if (
        not 0 <= args.cispo_clip_low_threshold <= args.cispo_clip_high_threshold
        or args.cispo_clip_high_threshold <= 0
    ):
        parser.error("CISPO 需要 0 <= low <= high，且 high > 0")
    if args.swanlab_project is None:
        args.swanlab_project = (
            "agentic-rl-lab-grpo-tashan"
            if args.source_script == "03-grpo.py"
            else "agentic-rl-lab-grpo"
        )
    if args.max_train_samples < 0:
        parser.error("--max-train-samples 必须非负")
    if args.loss_fn == "ppo" and not 0 < args.ppo_clip < 1:
        parser.error("--ppo-clip 必须在 (0, 1) 内")
    if args.loss_fn == "cispo" and args.reduction != "sum":
        parser.error("CISPO 只支持 --reduction sum")
    return args


def sampling_config(tokenizer, args, pad_token_id):
    from transformers import GenerationConfig

    config = GenerationConfig(
        max_new_tokens=args.max_tokens, do_sample=args.temperature > 0,
        eos_token_id=task.stop_token_ids(tokenizer), pad_token_id=pad_token_id,
        stop_strings=task.stop_sequences(tokenizer),
        use_cache=True, return_dict_in_generate=True, num_beams=1, num_return_sequences=1,
        repetition_penalty=1.0, encoder_repetition_penalty=1.0,
        no_repeat_ngram_size=0, min_new_tokens=0,
    )
    if config.do_sample:
        config.update(
            temperature=args.temperature, top_p=args.top_p, top_k=max(args.top_k, 0),
            min_p=0.0, typical_p=1.0, epsilon_cutoff=0.0, eta_cutoff=0.0,
        )
    return config


def generate_rollouts(model, tokenizer, prompts, generation_config, args):
    """每道题生成 group_size 条回答，保留生成时对应的原始模型 logprob。"""
    from local.batched_generation import generate_batched, pad_text_prompts

    model.eval()
    groups = [[] for _ in prompts]
    group_size = args.group_size
    for first in range(0, len(prompts) * group_size, args.generation_physical_batch_size):
        last = min(first + args.generation_physical_batch_size, len(prompts) * group_size)
        group_ids = [row // group_size for row in range(first, last)]
        batch_prompts = [prompts[group_id] for group_id in group_ids]
        input_ids, attention_mask = pad_text_prompts(
            batch_prompts, generation_config.pad_token_id, args.device
        )
        started, device = start_phase_measurement(args.device)
        generated = generate_batched(
            model, input_ids=input_ids, attention_mask=attention_mask,
            row_seeds=None, return_raw_logprobs=True, generation_config=generation_config,
            tokenizer=tokenizer,
        )
        measurement = finish_phase_measurement(started, device)
        lengths = generated.completion_lengths.tolist()
        completions = generated.sequences[:, generated.prompt_width:].tolist()
        old_logprobs = generated.raw_logprobs.tolist()
        for group_id, length, tokens, logprobs in zip(
            group_ids, lengths, completions, old_logprobs, strict=True
        ):
            if not 0 < length <= len(tokens) == len(logprobs):
                raise RuntimeError("生成返回的回答 token 与旧策略 logprob 未对齐")
            tokens = tokens[:length]
            groups[group_id].append((tokens, logprobs[:length]))
        print("AGENTIC_TORCH_SAMPLER_PHASE " + json.dumps({
            "phase": "generation_batch",
            "physical_generation_batch": len(group_ids),
            "prompt_groups": len(set(group_ids)),
            "completion_tokens": sum(lengths),
            "request_samples": len(group_ids),
            **measurement,
        }), flush=True)
    return groups


def collect_rollouts(model, tokenizer, generation_config, examples, args):
    """同一次更新的多道题合并生成，每道题独立计算奖励和优势。"""
    from local.types import Sample

    prompts = [
        task.build_prompt(tokenizer, example.question, args.source_script) for example in examples
    ]
    if args.max_prompt_tokens is not None and any(
        len(prompt) > args.max_prompt_tokens for prompt in prompts
    ):
        raise ValueError("原 prompt 超过 --max-prompt-tokens；请提高容量")

    responses = generate_rollouts(model, tokenizer, prompts, generation_config, args)
    for index, response in enumerate(responses):
        if len(response) != args.group_size:
            # 少一条回答时优势基准就变了，而下面的 strict zip 抓不住“数量不足”，
            # 只会在长度不一致时报更难懂的错误。
            raise RuntimeError(
                f"第 {index} 题收到 {len(response)} 条回答，期望 {args.group_size} 条"
            )
    groups = []
    for example, prompt, response in zip(examples, prompts, responses, strict=True):
        texts = [tokenizer.decode(tokens, skip_special_tokens=True) for tokens, _ in response]
        rewards = [task.score_response(text, example.answer) for text in texts]
        advantages = task.group_advantages(rewards)
        groups.append(
            [
                Sample(
                    question_id=str(example.id),
                    prompt_tokens=prompt,
                    completion_tokens=tokens,
                    sampling_logprobs=old_logprobs,
                    reward=reward,
                    advantage=advantage,
                    text=text,
                )
                for (tokens, old_logprobs), text, reward, advantage in zip(
                    response, texts, rewards, advantages, strict=True
                )
            ]
        )
    return groups


def update_policy(model, optimizer, samples, args, *, pad_token_id):
    """对应原 forward_backward / optim_step：完整逻辑批反向后，只更新一次。"""
    import torch
    from experiments.grpo.local.loss import loss_for_batch

    if args.microbatch_size < 1:
        raise ValueError("microbatch-size 必须为正")
    model.train()  # LoRA 加载时已关闭 dropout；训练态启用 activation checkpoint。
    active = [sample for sample in samples if sample.advantage != 0.0]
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
    losses = []
    statistics = {}
    for offset in range(0, len(active), args.microbatch_size):
        batch = active[offset : offset + args.microbatch_size]
        current = target_token_logprobs(
            model,
            batch,
            pad_token_id,
            args.logprob_chunk_size,
            args.microbatch_size,
        )
        # PyTorch 按微批累积梯度。sum 沿用 PyTRIO 公开公式的逐 token 求和；
        # 若选择 token_mean，每个微批都使用整轮的有效 token 数作为分母。
        loss = loss_for_batch(current, batch, original_samples=samples, args=args)
        if not bool(torch.isfinite(loss)):
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("loss 非有限；本次没有执行 optimizer.step")
        loss.backward()
        losses.append(loss.detach())
        if args.loss_fn == "cispo":
            values = chapter_metrics.loss_statistics(
                current,
                batch,
                clip_low=args.cispo_clip_low_threshold,
                clip_high=args.cispo_clip_high_threshold,
                on_device=True,
            )
            for key, value in values.items():
                statistics[key] = statistics.get(key, 0.0) + value
    grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    # 只检查非有限梯度，不裁剪。
    torch.nn.utils.get_total_norm(grads, error_if_nonfinite=True)
    optimizer.step()
    update_measurement = finish_phase_measurement(update_started, update_device)
    diagnostics = (
        chapter_metrics.loss_metrics(
            statistics,
            clip_low=args.cispo_clip_low_threshold,
            clip_high=args.cispo_clip_high_threshold,
        )
        if statistics
        else {}
    )
    return dict(
        loss=torch.stack(losses).sum().item(),
        backward_calls=len(losses),
        optimizer_updates=1,
        active_sequences=len(active),
        diagnostics=diagnostics,
        update_measurement=update_measurement,
    )


def main(args):
    import torch
    from transformers import set_seed

    dataset = task.load_examples(args)
    effective_steps = task.num_steps(args, len(dataset))
    batches = iter(
        task.iter_batches(args, dataset)
    )  # GSM8K 原顺序；all-data 时保留不足额尾批。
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
    generation_config = sampling_config(tokenizer, args, pad_id)
    args.old_policy_logprob_source = "rollout_raw"
    args.sampling_eos_token_ids = generation_config.eos_token_id
    config = write_run_config(
        args, model, targets, dataset_size=len(dataset), effective_steps=effective_steps
    )

    total_updates, consumed, outer_step = 0, 0, 0
    with TrainingLogger(args, config) as logger:
        for step, examples in enumerate(chain([first], batches)):
            started = perf_counter()
            groups = collect_rollouts(model, tokenizer, generation_config, examples, args)
            samples = list(chain.from_iterable(groups))
            update = update_policy(model, optimizer, samples, args, pad_token_id=pad_id)
            consumed += len(examples)
            outer_step = step + 1
            total_updates += update["optimizer_updates"]
            metrics = chapter_metrics.rollout_metrics(groups)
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
                    "train/data_cursor_consumed": consumed,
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
            metrics["torch/time_step_seconds"] = perf_counter() - started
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
