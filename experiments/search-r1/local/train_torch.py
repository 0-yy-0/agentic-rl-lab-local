"""Search-R1：搜索轨迹，Torch 前向与一次 Adam 更新。"""

from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from importlib import import_module

parse_args = import_module("experiments.search-r1.local.config").parse_args
from local.upstream import load_module
from local.tool_training import (
    datum_logprobs,
    datum_tensor,
    load_policy,
    make_run_config,
    ToolTextFallback,
)
from local.torch_runtime import save_checkpoint
from local.tracking import TrainingLogger


def main(args):
    import torch
    from local.sampling import make_torch_sampler

    source = load_module("search-r1", "train.py")
    args.search_concurrency = source.resolve_search_concurrency(
        args.search_backend, args.search_concurrency
    )
    args.search_timeout = source.resolve_search_timeout(
        args.search_backend, args.search_timeout
    )
    search = source.create_search_client(
        args.search_backend,
        Path(source.__file__).parent / ".env",
        count=args.search_count,
        timeout=args.search_timeout,
    )
    examples = source.shuffled_examples(args.data, args.seed)
    if args.max_train_samples > 0:
        examples = examples[: args.max_train_samples]
    if not examples:
        raise ValueError("训练数据为空，请运行原章 prepare_data.py")
    model, tokenizer = load_policy(args, adapter=args.resume_state)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        eps=1e-12,
        weight_decay=0.0,
    )
    # ``--resume-state`` 只加载权重；Adam 状态、训练轮次和数据游标从这里重新开始。
    updates = 0
    sampler = ToolTextFallback(
        make_torch_sampler(model, tokenizer, args)
    )
    rollout_config = source.RolloutConfig(
        **{key: getattr(args, key) for key in source.RolloutConfig.__dataclass_fields__}
    )
    config = make_run_config(args, model)
    with TrainingLogger(args, config) as logger:
        for step in range(args.max_steps):
            started = perf_counter()
            batch = source.take_batch(
                examples, step * args.questions_per_batch, args.questions_per_batch
            )
            trajectories = source.rollout_batch(
                sampler, tokenizer, search, batch, rollout_config
            )
            datums = [source.build_datum(trajectory) for trajectory in trajectories]
            metrics = source.rollout_metrics(trajectories, datums, len(batch))
            skipped = not any(trajectory.advantage != 0 for trajectory in trajectories)
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            if not skipped:
                # 每条轨迹只影响物理显存；分母始终是这轮完整 rollout 的轨迹数。
                for datum in datums:
                    current = datum_logprobs(
                        model, tokenizer, datum, chunk_size=args.logprob_chunk_size
                    )
                    old = datum_tensor(datum, "logprobs", device=current.device)
                    advantage = datum_tensor(datum, "advantages", device=current.device)
                    loss = -(torch.exp(current - old) * advantage).sum() / len(datums)
                    loss.backward()
                    loss_sum += float(loss.detach())
                optimizer.step()
                updates += 1
                metrics["trainer/loss_mean"] = loss_sum
            metrics.update(search.stats.metrics())
            if args.save_every > 0 and (step + 1) % args.save_every == 0:
                save_checkpoint(
                    model,
                    tokenizer,
                    optimizer,
                    args.output_dir / f"step-{step + 1}",
                    outer_step=step + 1,
                    optimizer_updates=updates,
                    data_cursor_consumed=(step + 1) * args.questions_per_batch,
                )
            metrics.update(
                {
                    "train/update_skipped": float(skipped),
                    "time/step_seconds": perf_counter() - started,
                }
            )
            logger.log(metrics, step=step)
        save_checkpoint(
            model,
            tokenizer,
            optimizer,
            args.output_dir / "final",
            outer_step=args.max_steps,
            optimizer_updates=updates,
            data_cursor_consumed=args.max_steps * args.questions_per_batch,
        )


if __name__ == "__main__":
    main(parse_args())
