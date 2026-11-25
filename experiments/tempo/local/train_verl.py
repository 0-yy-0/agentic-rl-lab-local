"""以原生 verl FSDP2 engine 完成共享生成式 actor/critic 的 TEMPO 更新。"""

from contextlib import nullcontext
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from local.environment_runtime import parse_chapter_args, prepare_output
from local.sampling import make_torch_sampler
from local.tool_training import ToolTextFallback
from local.tracking import TrainingLogger
from local.upstream import original_imports
from local.verl_worker import (
    build_worker,
    datum_batch,
    worker_metrics,
    sampling_context,
    save_worker_checkpoint,
)
from task import prepare


def parse_args(argv=None):
    return parse_chapter_args("tempo", backend="verl", argv=argv)


def main(args):
    import torch.distributed as dist

    worker = build_worker(args)
    tokenizer = worker.model_config.tokenizer
    sampler = ToolTextFallback(
        make_torch_sampler(worker.engine.module, tokenizer, args)
    )
    games, warmup, td = prepare(args)
    cursor = 0
    total = args.warmup_updates + args.td_updates
    config = prepare_output(args, tracking_tags=["alfworld", "tempo", "macro-step"])
    log_context = (
        TrainingLogger(args, config) if dist.get_rank() == 0 else nullcontext(None)
    )
    with log_context as logger:
        for step in range(total):
            started = perf_counter()
            warming_up = step < args.warmup_updates
            collector = warmup if warming_up else td
            with (
                sampling_context(worker, seed=args.seed + step * 7919),
                original_imports("tempo"),
            ):
                datums, metrics, continuation = collector.collect(
                    sampler,
                    tokenizer,
                    games,
                    cursor,
                    update_index=step,
                    seed_offset=step * 7919,
                )
            if datums:
                batch = datum_batch(
                    datums,
                    worker,
                    loss_kind="importance_sampling",
                    reduction=args.loss_reduction,
                )
                # 同一个 language_model worker 训练两种提示；没有另建标量 value head。
                result = worker.train_batch(batch)
                metrics.update(
                    {
                        f"trainer/{key}": value
                        for key, value in worker_metrics(result).items()
                    }
                )
            if warming_up:
                cursor += continuation
            else:
                td.store.add(continuation)
                cursor += int(metrics["td/fresh_states"])
                metrics["td/store_size"] = float(len(td.store))
            metrics["time/update_seconds"] = perf_counter() - started
            if logger is not None:
                logger.log(metrics, step=step)
            if (
                not warming_up
                and args.save_every > 0
                and (step + 1) % args.save_every == 0
            ):
                save_worker_checkpoint(
                    worker,
                    args.output_dir / f"global_step_{step + 1}" / "actor",
                    step=step + 1,
                )
        save_worker_checkpoint(worker, args.output_dir / "final" / "actor", step=total)
    dist.destroy_process_group()


if __name__ == "__main__":
    main(parse_args())
