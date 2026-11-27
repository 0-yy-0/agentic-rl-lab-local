"""教师调度沿用 ``experiments/medical-opd`` 的分阶段脚本，用 verl 原生 worker 执行 FSDP 更新。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import asyncio
from contextlib import nullcontext
import time

from common import (
    arguments,
    checkpoint_log,
    collect,
    experiment_metadata,
    loss_metrics,
    metrics,
    prepare_data,
    sampling_params,
    teachers,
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
    datasets, schedule, total_steps = prepare_data(source, args)
    args.lora_target_modules = args.target_modules
    if args.stage == "ceval":
        # create_training_client_from_state 仅加载模型权重，Adam 从新状态开始。
        args.adapter_path = args.student_adapter_path
    worker = build_worker(args)
    model, tokenizer = worker.engine.module, worker.model_config.tokenizer
    sampler = make_torch_sampler(model, tokenizer, args, device=next(model.parameters()).device)
    teacher_by_task = teachers(args, model, tokenizer, sampler)
    if args.stage != "multi":
        tokenizer = teacher_by_task[args.stage].get_tokenizer()
        sampler.tokenizer = tokenizer
    params = sampling_params(tokenizer, args)
    rank = dist.get_rank()
    config = (
        run_metadata(
            args,
            args.target_modules,
            **experiment_metadata(source, args, datasets, schedule, total_steps),
            execution_backend="verl",
        )
        if rank == 0
        else {}
    )
    snapshot = None
    task_steps = {"medical": 0, "ceval": 0}
    with TrainingLogger(args, config) if rank == 0 else nullcontext() as logger:
        # step 0 只是初始快照：create_from_state 只载入权重、Adam 全新开始，
        # 这里因此走纯保存分支，不进入任何「更新后」证据或优化器状态校验，
        # 也不再为 ceval 重复写一份内容相同的 step000000。
        if args.stage in {"ceval", "multi"}:
            initial = args.output_dir / (
                "source-copy" if args.stage == "ceval" else "step000000"
            )
            paths = save_worker_checkpoint(worker, initial, step=0)
            if logger is not None:
                values = checkpoint_log(paths, 0)
                if args.stage == "ceval":
                    values["save/source_copy_state_path"] = paths["state"]
                logger.log(values, step=0)

        for step in range(total_steps):
            started = time.perf_counter()
            task = schedule[step % len(schedule)]
            if args.stage == "multi":
                rows = source.batch_for_task_step(
                    datasets[task], task_steps[task], args.batch_size
                )
            else:
                rows = source.batch_for_step(
                    datasets[task], step, args.batch_size, args.steps == 0
                )
            with sampling_context(worker, seed=args.seed):
                if snapshot is None or step % args.sampler_refresh_steps == 0:
                    snapshot = snapshot_adapter(model)
                with use_snapshot(model, snapshot):
                    rollouts = await collect(
                        source,
                        args,
                        sampler,
                        teacher_by_task[task],
                        tokenizer,
                        rows,
                        params,
                        task,
                    )
            datums = [datum for rollout in rollouts for datum in rollout.datums]
            if not datums:
                raise RuntimeError("本轮没有有效 OPD completion")
            completion_tokens = sum(
                sum(item.completion_token_counts) for item in rollouts
            )
            batch = datum_batch(
                datums,
                worker,
                loss_kind=args.loss_fn,
                reduction=args.loss_reduction,
                normalizer=(
                    completion_tokens if args.loss_reduction == "token_mean" else 1.0
                ),
                clip_low=1 - args.clip_ratio,
                clip_high=1 + args.clip_ratio,
                completion_lengths=[
                    count for item in rollouts for count in item.completion_token_counts
                ],
            )
            result = worker.train_batch(batch)
            completed = step + 1
            task_steps[task] += 1
            if logger is not None:
                values = metrics(
                    args,
                    rows,
                    rollouts,
                    completed,
                    time.perf_counter() - started,
                    task,
                    task_steps,
                )
                native = worker_metrics(result)
                backend_metrics = {
                    f"verl/{key}": value for key, value in native.items()
                }
                if args.stage == "multi":
                    backend_metrics = {
                        f"{task}/{key}": value for key, value in backend_metrics.items()
                    }
                values.update(backend_metrics)
                values.update(
                    loss_metrics(
                        args,
                        task,
                        native["objective_sum"],
                        completion_tokens,
                        backend="verl",
                    )
                )
                logger.log(values, step=completed)
            if completed == total_steps or (
                args.save_every_steps > 0 and completed % args.save_every_steps == 0
            ):
                folder = args.output_dir / f"step{completed:06d}"
                paths = save_worker_checkpoint(worker, folder, step=completed)
                if logger is not None:
                    logger.log(checkpoint_log(paths, completed), step=completed)


if __name__ == "__main__":
    asyncio.run(train(*arguments()))
