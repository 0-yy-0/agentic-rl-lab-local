"""用 verl TrainingWorker 执行 ``experiments/medical-opd/02-medical-sft.py`` 的 assistant-only SFT。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from contextlib import nullcontext
import math
import time

from sft_common import arguments, checkpoint_log, metrics
from local.distillation_ops import run_metadata, seed_everything, supervised_count
from local.tracking import TrainingLogger
from local.verl_worker import (
    build_worker,
    datum_batch,
    save_worker_checkpoint,
    worker_metrics,
)


def train(source, args):
    import torch.distributed as dist

    seed_everything(args.seed)
    examples = source.load_examples(args)
    args.lora_target_modules = args.target_modules
    worker = build_worker(args)
    tokenizer = worker.model_config.tokenizer
    processed = source.build_processed_examples(examples, tokenizer, args)
    stats = source.analyze_dataset_tokens(processed, len(examples))
    steps_per_epoch = math.ceil(len(processed) / args.batch_size)
    total_steps = args.num_epochs * steps_per_epoch
    if args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)
    rank = dist.get_rank()
    config = (
        run_metadata(
            args,
            args.target_modules,
            dataset_size=len(processed),
            total_steps=total_steps,
            dataset_token_stats=stats,
            state_name=args.save_state_name,
            weights_name=args.save_weights_name,
            execution_backend="verl",
        )
        if rank == 0
        else {}
    )
    completed = last_saved = 0
    with TrainingLogger(args, config) if rank == 0 else nullcontext() as logger:
        for epoch in range(args.num_epochs):
            for batch in source.iter_epoch_batches(
                processed, args.batch_size, args.seed, epoch
            ):
                if completed >= total_steps:
                    break
                started = time.perf_counter()
                datums = [item.datum for item in batch]
                training_batch = datum_batch(
                    datums,
                    worker,
                    loss_kind="cross_entropy",
                    reduction=args.loss_reduction,
                )
                result = worker.train_batch(training_batch)
                values = worker_metrics(result)
                if logger is not None:
                    mean_loss = values["objective_sum"] / supervised_count(datums)
                    logger.log(
                        {
                            **metrics(
                                args,
                                batch,
                                mean_loss,
                                time.perf_counter() - started,
                                completed,
                                epoch,
                            ),
                            **{f"verl/{key}": value for key, value in values.items()},
                        },
                        step=completed,
                    )
                completed += 1
                if args.save_every_steps > 0 and completed % args.save_every_steps == 0:
                    tag = f"step{completed:06d}"
                    paths = save_worker_checkpoint(
                        worker, args.output_dir / tag, step=completed
                    )
                    if logger is not None:
                        logger.log(checkpoint_log(paths, tag), step=completed)
                    last_saved = completed
            if args.save_each_epoch and completed % steps_per_epoch == 0:
                tag = f"epoch{epoch + 1:03d}"
                paths = save_worker_checkpoint(
                    worker, args.output_dir / tag, step=completed
                )
                if logger is not None:
                    logger.log(checkpoint_log(paths, tag), step=completed)
                last_saved = completed
            if completed >= total_steps:
                break
        if last_saved != completed:
            tag = f"step{completed:06d}"
            paths = save_worker_checkpoint(
                worker, args.output_dir / tag, step=completed
            )
            if logger is not None:
                logger.log(checkpoint_log(paths, tag), step=completed)


if __name__ == "__main__":
    train(*arguments())
