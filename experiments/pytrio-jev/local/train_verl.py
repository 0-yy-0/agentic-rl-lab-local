"""verl 稀疏 SFT：独立 target_tokens 保留 marker 输入与答案标签的区别。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from contextlib import nullcontext
import random
from time import perf_counter

from common import training_arguments
from local.distillation_ops import run_metadata, seed_everything, supervised_count
from local.tracking import TrainingLogger
from local.verl_worker import (
    build_worker,
    datum_batch,
    save_worker_checkpoint,
    worker_metrics,
)
from local.jev_verl_evidence import install_update_observer


def train(source, args):
    import torch.distributed as dist
    from verl.utils import tensordict_utils as tu

    seed_everything(args.seed)
    records = source.load_jsonl(args.data)
    if args.max_samples > 0:
        records = records[: args.max_samples]
    if len(records) < args.batch_size:
        raise ValueError("原章丢弃不足一批的尾部，请使训练记录数至少等于 batch-size")
    args.lora_target_modules = args.target_modules
    worker = build_worker(args)
    observer = install_update_observer(
        worker,
        args.output_dir / "update-observations.jsonl",
        run_tag=args.weights_name,
    )
    # 轮数由 epochs × 每 epoch 完整批数决定：与原章一致，每个 epoch 原地打乱
    # 后只训练完整批，尾部不足一批的记录丢弃。换数据集或 batch-size 只换数字。
    scheduled_records = list(records)
    expected_batches = []
    for epoch in range(args.epochs):
        random.Random(args.seed + epoch).shuffle(scheduled_records)
        for start in range(0, len(scheduled_records) - args.batch_size + 1, args.batch_size):
            expected_batches.append(
                {
                    "epoch": epoch,
                    "start": start,
                    "record_ids": [record["id"] for record in scheduled_records[start : start + args.batch_size]],
                }
            )
    if not expected_batches:
        raise RuntimeError("没有可训练的完整 batch：请增加训练记录或调小 batch-size")
    total_batches = len(expected_batches)
    observer.set_expected_batches(expected_batches)
    encoder = source.Encoder(worker.model_config.tokenizer)
    rank = dist.get_rank()
    config = (
        run_metadata(
            args,
            args.target_modules,
            algorithm="masked-sft",
            dataset="typed-decisions+toolace",
            dataset_size=len(records),
            execution_backend="verl",
        )
        if rank == 0
        else {}
    )
    step = last_saved = 0
    with TrainingLogger(args, config) if rank == 0 else nullcontext() as logger:
        for epoch in range(args.epochs):
            random.Random(args.seed + epoch).shuffle(records)
            for start in range(0, len(records) - args.batch_size + 1, args.batch_size):
                preparation_started = perf_counter()
                datums = [
                    encoder.build_sft_datum(record)
                    for record in records[start : start + args.batch_size]
                ]
                tokens = supervised_count(datums)
                observer.set_batch_context(
                    epoch=epoch,
                    start=start,
                    record_ids=[record["id"] for record in records[start : start + args.batch_size]],
                    supervised_tokens=tokens,
                )
                batch = datum_batch(
                    datums,
                    worker,
                    loss_kind="cross_entropy",
                    reduction=args.loss_reduction,
                )
                input_tokens = sum(tu.get(batch, "global_token_num"))
                train_started = perf_counter()
                # TrainingWorker 完成 microbatch forward/backward 与一次 optimizer update。
                result = worker.train_batch(batch)
                train_finished = perf_counter()
                if observer.last_timing is None:
                    raise RuntimeError("原生参数更新缺少实际观察器计时")
                values = worker_metrics(result)
                step += 1
                if logger is not None:
                    logger.log(
                        {
                            "loss": values["objective_sum"] / tokens,
                            "epoch": epoch,
                            "supervised_tokens": int(tokens),
                            "training/input_tokens": int(input_tokens),
                            "performance/preparation_wall_seconds": train_started - preparation_started,
                            "performance/train_batch_wall_seconds": train_finished - train_started,
                            **{f"performance/{key}": value for key, value in observer.last_timing.items()},
                            **{f"verl/{key}": value for key, value in values.items()},
                        },
                        step=step,
                    )
                if args.save_every > 0 and step % args.save_every == 0:
                    save_worker_checkpoint(
                        worker,
                        args.output_dir / f"{args.weights_name}-step-{step}",
                        step=step,
                    )
                    last_saved = step
            if last_saved != step:
                save_worker_checkpoint(
                    worker,
                    args.output_dir / f"{args.weights_name}-step-{step}",
                    step=step,
                )
                last_saved = step
    if step != total_batches:
        raise RuntimeError(f"计划执行 {total_batches} 个完整 batch，实际为 {step}")
    observer.require_total(step)


if __name__ == "__main__":
    train(*training_arguments())
