"""医疗 OPD、C-Eval 续训与按 step 交替的多教师蒸馏。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import asyncio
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
    datum_logprobs,
    load_student,
    objective_terms,
    run_metadata,
    save_local,
    seed_everything,
    snapshot_adapter,
    use_snapshot,
)
from local.sampling import make_torch_sampler
from local.tracking import TrainingLogger


async def train(source, args):
    seed_everything(args.seed)
    datasets, schedule, total_steps = prepare_data(source, args)
    model, tokenizer, optimizer, targets = load_student(args)
    sampler = make_torch_sampler(model, tokenizer, args)
    teacher_by_task = teachers(args, model, tokenizer, sampler)
    if args.stage != "multi":
        tokenizer = teacher_by_task[args.stage].get_tokenizer()
        sampler.tokenizer = tokenizer
    params = sampling_params(tokenizer, args)
    config = run_metadata(
        args,
        targets,
        **experiment_metadata(source, args, datasets, schedule, total_steps),
        execution_backend="torch",
    )
    snapshot = None
    task_steps = {"medical": 0, "ceval": 0}
    with TrainingLogger(args, config) as logger:
        if args.stage == "ceval":
            paths = save_local(model, tokenizer, optimizer, args, 0, tag="source-copy")
            logger.log({"save/source_copy_state_path": paths["state"]}, step=0)
        if args.stage in {"ceval", "multi"}:
            logger.log(
                checkpoint_log(save_local(model, tokenizer, optimizer, args, 0), 0),
                step=0,
            )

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

            # teacher/old logprob 已冻结；仅当前 student 的 logprob 参与求导。
            completion_tokens = sum(
                sum(item.completion_token_counts) for item in rollouts
            )
            denominator = (
                completion_tokens if args.loss_reduction == "token_mean" else 1.0
            )
            optimizer.zero_grad(set_to_none=True)
            objective_sum = 0.0
            for start in range(0, len(datums), args.microbatch_size):
                loss = 0
                for datum in datums[start : start + args.microbatch_size]:
                    logprobs, fields = datum_logprobs(
                        model, datum, args.logprob_chunk_size
                    )
                    loss = (
                        loss
                        + objective_terms(
                            logprobs,
                            fields,
                            loss_fn=args.loss_fn,
                            clip_ratio=args.clip_ratio,
                        ).sum()
                    )
                (loss / denominator).backward()
                objective_sum += float(loss.detach())
            optimizer.step()

            completed = step + 1
            task_steps[task] += 1
            values = metrics(
                args,
                rows,
                rollouts,
                completed,
                time.perf_counter() - started,
                task,
                task_steps,
            )
            values.update(
                loss_metrics(
                    args, task, objective_sum, completion_tokens, backend="torch"
                )
            )
            logger.log(values, step=completed)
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
                logger.log(checkpoint_log(paths, completed), step=completed)


if __name__ == "__main__":
    asyncio.run(train(*arguments()))
