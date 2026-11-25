"""Tournament-GRPO：原版工具、组内比赛和 PPO，使用本地 PEFT。"""

from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from importlib import import_module

parse_args = import_module("experiments.tournament-grpo.local.config").parse_args
from local.upstream import load_module
from local.tool_training import (
    datum_logprobs,
    load_policy,
    load_optimizer_state,
    make_run_config,
)
from local.torch_runtime import save_checkpoint
from local.tracking import TrainingLogger


def main(args):
    import torch
    from local.sampling import make_torch_sampler

    source = load_module("tournament-grpo", "train.py")
    examples = source.load_examples(args.data)
    if not examples or args.group_size < 2 or args.save_every < 1:
        raise ValueError("需要非空数据、group-size >= 2、save-every >= 1")
    checkpoint = json.loads(args.resume.read_text()) if args.resume else None
    model, tokenizer = load_policy(
        args, adapter=checkpoint["sampler_path"] if checkpoint else None
    )
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
    )
    start = 0
    if checkpoint:
        start = load_optimizer_state(optimizer, checkpoint["sampler_path"])[
            "outer_step"
        ]
        # 原章每次 optim_step 都传入本次命令的 Adam 参数，续训也保持这一规则。
        for group in optimizer.param_groups:
            group.update(
                lr=args.learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
            )
    sampler = make_torch_sampler(model, tokenizer, args)
    tools = source.ResearchTools.from_env(Path(source.__file__).parent / ".env")
    judge = source.JudgeClient.from_env(Path(source.__file__).parent / ".env")
    config = make_run_config(
        args,
        model,
        judge_backend=judge.backend,
        judge_model=judge.model,
        judge_long_context=judge.long_context,
        optimizer=source.trio.AdamParams(
            learning_rate=args.learning_rate,
            beta1=0.9,
            beta2=0.999,
            eps=1e-8,
            weight_decay=0.01,
            grad_clip_norm=1.0,
        ).model_dump(),
        jina_reader_base_url=tools.jina_reader_base_url,
        rollout=asdict(
            source.RolloutConfig(group_size=args.group_size, seed=args.seed)
        ),
        search_count=tools.search_count,
        ppo_old_logprobs="custom_forward_detached",
        judge_failure_policy="raise_after_3_attempts",
        tool_budget_notice=source.TOOL_BUDGET_NOTICE,
    )
    batches_per_epoch = len(examples) // args.questions_per_batch
    if not batches_per_epoch:
        raise ValueError("原章按完整问题批次训练，数据量需达到 questions-per-batch")
    with TrainingLogger(args, config) as logger:
        for step in range(start + 1, args.max_steps + 1):
            started = perf_counter()
            offset = ((step - 1) % batches_per_epoch) * args.questions_per_batch
            batch = examples[offset : offset + args.questions_per_batch]
            rollout_config = source.RolloutConfig(
                group_size=args.group_size,
                seed=args.seed + (step - 1) * args.questions_per_batch,
            )
            trajectories = source.rollout_batch(
                sampler, tokenizer, tools, batch, rollout_config, lambda count: None
            )
            sampled = perf_counter()
            details, judge_logs = source.assign_rewards(trajectories, tokenizer, judge)
            judged = perf_counter()
            source.write_jsonl(
                args.output_dir / "judge.jsonl",
                [{"step": step, **record} for record in judge_logs],
            )
            metrics = source.rollout_metrics(trajectories, details, judge_logs)
            total_actions = sum(sum(item.response_mask) for item in trajectories)
            if total_actions == 0:
                raise ValueError("整批轨迹没有 assistant token")
            optimizer.zero_grad(set_to_none=True)
            loss_metrics = {}
            sampling_diff = 0.0
            for trajectory in trajectories:
                values = datum_logprobs(
                    model,
                    tokenizer,
                    source.build_datum(trajectory),
                    chunk_size=args.logprob_chunk_size,
                )
                mask = torch.tensor(
                    trajectory.response_mask, device=values.device, dtype=torch.bool
                )
                current = values[len(trajectory.prompt_tokens) - 1 :][mask]
                if not current.numel():
                    continue
                # 原章只更新一次：训练端当前前向的 detach 值作为 PPO old。
                advantage = torch.full_like(current, trajectory.advantage)
                loss, local_metrics = source.ppo_objective(
                    current, current.detach(), advantage
                )
                weight = current.numel() / total_actions
                (loss * weight).backward()
                for key, value in local_metrics.items():
                    loss_metrics[f"trainer/{key}"] = (
                        loss_metrics.get(f"trainer/{key}", 0.0) + value * weight
                    )
                sampling = torch.tensor(trajectory.logprobs, device=current.device)[
                    mask
                ]
                sampling_diff += (
                    float((current.detach() - sampling).abs().sum()) / total_actions
                )
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            metrics.update(loss_metrics)
            metrics.update(
                {
                    "trainer/ppo/action_tokens": float(total_actions),
                    "trainer/ppo/sampling_logprob_absdiff": sampling_diff,
                    "optimizer/grad_norm": float(grad_norm),
                }
            )
            updated = perf_counter()
            save = step % args.save_every == 0 or step == args.max_steps
            if save:
                paths = save_checkpoint(
                    model,
                    tokenizer,
                    optimizer,
                    args.output_dir / f"step-{step}",
                    outer_step=step,
                    optimizer_updates=step,
                    data_cursor_consumed=offset + len(batch),
                )
                (args.output_dir / f"checkpoint-step-{step}.json").write_text(
                    json.dumps(
                        {
                            "step": step,
                            "state_path": paths["state"],
                            "sampler_path": paths["sampler_weights"],
                            "config": config,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n"
                )
            if step == start + 1 or save:
                records = [
                    source.trajectory_record(
                        t,
                        tokenizer,
                        step=step,
                        reward_details=d,
                        base_model=args.base_model,
                        config=asdict(rollout_config),
                    )
                    for t, d in zip(trajectories, details, strict=True)
                ]
                source.write_jsonl(
                    args.output_dir / f"rollout-step-{step}.jsonl", records, mode="w"
                )
            metrics.update(
                {
                    "time/rollout_seconds": sampled - started,
                    "time/reward_seconds": judged - sampled,
                    "time/update_seconds": updated - judged,
                    "time/step_seconds": perf_counter() - started,
                }
            )
            source.write_jsonl(
                args.output_dir / "train.jsonl", [{"step": step, "metrics": metrics}]
            )
            logger.log(metrics, step=step)


if __name__ == "__main__":
    main(parse_args())
