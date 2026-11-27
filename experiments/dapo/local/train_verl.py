"""带补采的 DAPO 训练循环，用原生 verl TrainingWorker 执行 FSDP2 更新。"""

from contextlib import nullcontext
from pathlib import Path
import sys
from time import perf_counter

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiments.dapo.local.common import (
    collect,
    diagnostics,
    make_cursor,
    parse_args,
    source,
    write_config,
)
from local.sampling import make_torch_sampler
from local.tracking import TrainingLogger, checkpoint_metrics


def dapo_loss(model_output, data, dp_group=None):
    """同一 clipped objective，GRPO 回答等权，DAPO token 等权。"""
    from verl.utils import tensordict_utils as tu

    current = model_output["log_probs"].values()
    old = data["logprobs"].values().to(current)
    advantages = data["advantages"].values().to(current)
    mask = data["loss_mask"].values().to(current)
    scale = data["sequence_scale"].values().to(current)
    ratio = (current - old).exp()
    clipped = ratio.clamp(tu.get(data, "clip_low"), tu.get(data, "clip_high"))
    objective = (ratio * advantages).minimum(clipped * advantages)
    loss = (
        -(objective * mask * scale).sum()
        * int(tu.get(data, "dp_size", 1))
        / tu.get(data, "loss_normalizer")
    )
    return loss, {}


def training_batch(items, preset, worker):
    import numpy as np
    import pytrio as trio
    from local.verl_worker import datum_batch

    datums = []
    for item in items:
        scale = 1 / item.completion_tokens if preset.reduction == "sample" else 1.0
        fields = dict(item.datum.loss_fn_inputs)
        fields["completion_mask"] = item.completion_mask.astype(np.float32)
        fields["sequence_scale"] = (
            np.asarray(item.completion_mask, dtype=np.float32) * scale
        )
        datums.append(
            trio.Datum(model_input=item.datum.model_input, loss_fn_inputs=fields)
        )
    denominator = (
        len(items)
        if preset.reduction == "sample"
        else sum(item.completion_tokens for item in items)
    )
    return datum_batch(
        datums,
        worker,
        loss_kind="ppo",
        reduction="sum",
        normalizer=denominator,
        clip_low=preset.clip_low,
        clip_high=preset.clip_high,
    )


def main(args):
    import torch.distributed as dist
    from local.verl_worker import (
        build_worker,
        sampling_context,
        save_worker_checkpoint,
        worker_metrics,
    )

    chapter = source()
    preset = chapter.preset_for(args.algorithm)
    cursor, size = make_cursor(args)
    worker = build_worker(args, loss_fn=dapo_loss)
    rank = dist.get_rank()
    config = write_config(args, size, "verl") if rank == 0 else None
    dist.barrier()
    tokenizer = worker.model_config.tokenizer
    logger_context = TrainingLogger(args, config) if rank == 0 else nullcontext()
    with logger_context as logger:
        for step in range(args.max_steps):
            started = perf_counter()
            with sampling_context(worker, seed=args.seed + step) as model:
                sampler = make_torch_sampler(model, tokenizer, args)
                rollout, items = collect(sampler, tokenizer, cursor, args, step)
                metrics = diagnostics(model, items, preset, args.logprob_chunk_size)
            if items:
                output = worker.train_batch(training_batch(items, preset, worker))
                if rank == 0:
                    metrics.update(
                        {
                            "verl/" + key: value
                            for key, value in worker_metrics(output).items()
                        }
                    )
            metrics.update(
                chapter.rollout_metrics(
                    rollout, items, data_cursor_consumed=cursor.consumed
                )
            )
            metrics.update(
                {
                    "train/update_skipped": float(not items),
                    "train/learning_rate": args.learning_rate,
                }
            )
            if args.save_every and (step + 1) % args.save_every == 0:
                paths = save_worker_checkpoint(
                    worker,
                    args.output_dir / f"global_step_{step + 1}" / "actor",
                    step=step + 1,
                )
                metrics.update(checkpoint_metrics(paths))
            metrics["time/step_seconds"] = perf_counter() - started
            if logger is not None:
                logger.log(metrics, step=step)
        paths = save_worker_checkpoint(
            worker, args.output_dir / "final" / "actor", step=args.max_steps
        )
        if logger is not None:
            logger.log(checkpoint_metrics(paths, prefix="save"), step=args.max_steps)
    dist.destroy_process_group()


if __name__ == "__main__":
    main(parse_args(backend="verl"))
