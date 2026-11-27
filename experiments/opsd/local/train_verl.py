"""用 verl TrainingWorker 执行 ``experiments/opsd/01-opsd-sync.py`` / ``01-opsd-async.py`` 的逐 token OPSD 目标。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import asyncio
from contextlib import nullcontext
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
    run_metadata,
    seed_everything,
    snapshot_adapter,
    use_snapshot,
)
from local.sampling import make_torch_sampler
from local.tracking import TrainingLogger
from local.verl_worker import (
    build_worker,
    datum_batch,
    sampling_context,
    save_worker_checkpoint,
    worker_metrics,
)


async def train(source, args):
    import torch.distributed as dist

    seed_everything(args.seed)
    dataset = source.load_training_dataset(args)
    total_steps = (
        math.ceil(len(dataset) / args.batch_size) if args.steps == 0 else args.steps
    )
    args.lora_target_modules = args.target_modules
    worker = build_worker(args)
    model, tokenizer = worker.engine.module, worker.model_config.tokenizer
    sampler = make_torch_sampler(model, tokenizer, args, device=next(model.parameters()).device)
    teacher = make_teacher(sampler, model)
    params = sampling_params(tokenizer, args)
    rank = dist.get_rank()
    config = (
        run_metadata(
            args,
            args.target_modules,
            dataset_size=len(dataset),
            total_steps=total_steps,
            teacher="fixed base model with privileged solution",
            objective="sampled-token reverse KL via importance_sampling",
            execution_backend="verl",
        )
        if rank == 0
        else {}
    )
    snapshot = None
    with TrainingLogger(args, config) if rank == 0 else nullcontext() as logger:
        for step in range(total_steps):
            started = time.perf_counter()
            rows = source.batch_for_step(
                dataset, step, args.batch_size, args.steps == 0
            )
            with sampling_context(worker, seed=args.seed):
                if snapshot is None or step % args.sampler_refresh_steps == 0:
                    snapshot = snapshot_adapter(model)
                with use_snapshot(model, snapshot):
                    rollouts = await collect(
                        source, sampler, teacher, tokenizer, rows, args, params
                    )
            datums = [datum for rollout in rollouts for datum in rollout.datums]
            if not datums:
                raise RuntimeError("本轮没有有效 OPSD completion")
            completion_tokens = sum(
                sum(item.completion_token_counts) for item in rollouts
            )
            batch = datum_batch(
                datums,
                worker,
                loss_kind="importance_sampling",
                reduction=args.loss_reduction,
                normalizer=(
                    completion_tokens if args.loss_reduction == "token_mean" else 1.0
                ),
                completion_lengths=[
                    count for item in rollouts for count in item.completion_token_counts
                ],
            )
            result = worker.train_batch(batch)
            completed = step + 1
            if logger is not None:
                logger.log(
                    {
                        **metrics(
                            args,
                            rows,
                            rollouts,
                            completed,
                            time.perf_counter() - started,
                        ),
                        **{
                            f"verl/{key}": value
                            for key, value in worker_metrics(result).items()
                        },
                    },
                    step=completed,
                )
            if completed == total_steps or (
                args.save_every_steps > 0 and completed % args.save_every_steps == 0
            ):
                folder = args.output_dir / f"step{completed:06d}"
                paths = save_worker_checkpoint(worker, folder, step=completed)
                if logger is not None:
                    logger.log(checkpoint_log(paths, completed), step=completed)


if __name__ == "__main__":
    asyncio.run(train(*arguments()))
