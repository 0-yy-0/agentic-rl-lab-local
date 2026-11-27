"""ReTool：代码与观察交织的轨迹，Torch PPO 更新。"""

from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from importlib import import_module

parse_args = import_module("experiments.retool.local.config").parse_args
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

    source = load_module("retool", "train.py")
    examples = source.shuffled_examples(args.data, args.seed)
    if args.max_train_samples > 0:
        examples = examples[: args.max_train_samples]
    if not examples:
        raise ValueError("训练数据为空，请运行原章 prepare_data.py")
    model, tokenizer = load_policy(args)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        eps=1e-12,
        weight_decay=0.0,
    )
    sampler = ToolTextFallback(
        make_torch_sampler(model, tokenizer, args)
    )
    sandbox = source.LocalPythonSandbox(
        timeout=args.sandbox_timeout, max_workers=args.sandbox_workers
    )
    rollout_config = source.RolloutConfig(
        **{key: getattr(args, key) for key in source.RolloutConfig.__dataclass_fields__}
    )
    config = make_run_config(args, model)
    updates = 0
    with TrainingLogger(args, config) as logger:
        for step in range(args.max_steps):
            started = perf_counter()
            batch = source.take_batch(
                examples, step * args.questions_per_batch, args.questions_per_batch
            )
            trajectories = source.rollout_batch(
                sampler, tokenizer, sandbox, batch, rollout_config
            )
            items = source.build_training_datums(trajectories)
            # 装包统计沿用 ``source.pack_micro_batches``；各包内部逐条前向以控制显存。
            micro_batches = source.pack_micro_batches(items)
            metrics = source.rollout_metrics(
                trajectories, items, micro_batches, len(batch)
            )
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for item in (item for micro_batch in micro_batches for item in micro_batch):
                current = datum_logprobs(
                    model, tokenizer, item.datum, chunk_size=args.logprob_chunk_size
                )
                old = datum_tensor(item.datum, "logprobs", device=current.device)
                advantage = datum_tensor(
                    item.datum, "advantages", device=current.device
                )
                ratio = (current - old).exp()
                objective = torch.minimum(
                    ratio * advantage, ratio.clamp(0.8, 1.28) * advantage
                )
                # 退化组仍在完整 rollout 的分母中，拆成单条计算不会放大有效组权重。
                loss = -objective.sum() / len(trajectories)
                loss.backward()
                loss_sum += float(loss.detach())
            if items:
                optimizer.step()
                updates += 1
                metrics["trainer/loss_mean"] = loss_sum
            metrics.update(sandbox.stats.metrics())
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
                    "train/update_skipped": float(not items),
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
