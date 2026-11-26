"""OPSD：student 看题目，固定 base teacher 额外看参考解答。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import asyncio
import math
import time

from common import (
    arguments,
    checkpoint_log,
    collect,
    make_teacher,
    metrics,
    sampling_params,
)
from local.distillation_ops import (
    datum_logprobs,
    load_student,
    objective_terms,
    run_metadata,
    save_local,
    sampling_adapter_context,
    seed_everything,
    snapshot_adapter,
)
from local.sampling import make_torch_sampler
from local.tracking import TrainingLogger


async def train(source, args):
    seed_everything(args.seed)
    dataset = source.load_training_dataset(args)
    total_steps = (
        math.ceil(len(dataset) / args.batch_size) if args.steps == 0 else args.steps
    )
    model, tokenizer, optimizer, targets = load_student(args)
    sampler = make_torch_sampler(model, tokenizer, args)
    teacher = make_teacher(sampler, model)
    params = sampling_params(tokenizer, args)
    config = run_metadata(
        args,
        targets,
        dataset_size=len(dataset),
        total_steps=total_steps,
        teacher="fixed base model with privileged solution",
        objective="sampled-token reverse KL via importance_sampling",
        execution_backend="torch",
    )
    snapshot = None
    with TrainingLogger(args, config) as logger:
        for step in range(total_steps):
            started = time.perf_counter()
            snapshot_copied = False
            snapshot_started = time.perf_counter()
            if args.sampler_refresh_steps > 1 and (
                snapshot is None or step % args.sampler_refresh_steps == 0
            ):
                snapshot = snapshot_adapter(model)
                snapshot_copied = True
            snapshot_seconds = time.perf_counter() - snapshot_started
            rows = source.batch_for_step(
                dataset, step, args.batch_size, args.steps == 0
            )
            with sampling_adapter_context(
                model, snapshot, args.sampler_refresh_steps
            ):
                rollouts = await collect(
                    source, sampler, teacher, tokenizer, rows, args, params
                )
            datums = [datum for rollout in rollouts for datum in rollout.datums]
            if not datums:
                raise RuntimeError("本轮没有有效 OPSD completion")

            completion_tokens = sum(
                sum(item.completion_token_counts) for item in rollouts
            )
            denominator = (
                completion_tokens if args.loss_reduction == "token_mean" else 1.0
            )
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for start in range(0, len(datums), args.microbatch_size):
                loss = 0
                for datum in datums[start : start + args.microbatch_size]:
                    logprobs, fields = datum_logprobs(
                        model, datum, args.logprob_chunk_size
                    )
                    loss = (
                        loss
                        + objective_terms(
                            logprobs, fields, loss_fn="importance_sampling"
                        ).sum()
                        / denominator
                    )
                loss.backward()
                loss_sum += float(loss.detach())
            optimizer.step()

            completed = step + 1
            logger.log(
                {
                    **metrics(
                        args, rows, rollouts, completed, time.perf_counter() - started
                    ),
                    "torch/loss": loss_sum,
                    "sampling/snapshot_copied": float(snapshot_copied),
                    "sampling/snapshot_seconds": snapshot_seconds,
                },
                step=completed,
            )
            if completed == total_steps or (
                args.save_every_steps > 0 and completed % args.save_every_steps == 0
            ):
                paths = save_local(
                    model,
                    tokenizer,
                    optimizer,
                    args,
                    completed,
                    data_cursor=completed * args.batch_size,
                )
                checkpoint = checkpoint_log(paths, completed)
                logger.log(checkpoint, step=completed)


if __name__ == "__main__":
    asyncio.run(train(*arguments()))
