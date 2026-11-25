"""DeepMath OPD：student 采样，teacher 打分，PyTorch 更新 LoRA。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import asyncio
import time

from common import arguments, collect, metrics, sampling_params
from local.distillation_ops import (
    datum_logprobs,
    load_student,
    load_teacher,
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
    dataset = source.load_deepmath(args)
    model, tokenizer, optimizer, targets = load_student(args)
    teacher_model, teacher_tokenizer = load_teacher(
        args.teacher_base_model, args.teacher_model_path, args
    )
    if tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
        raise ValueError("OPD 对同一 token ID 打分，student/teacher 词表必须一致")
    sampler = make_torch_sampler(model, tokenizer, args)
    teacher = make_torch_sampler(teacher_model, teacher_tokenizer, args, device=next(teacher_model.parameters()).device, role="teacher")
    params = sampling_params(tokenizer, args)
    config = run_metadata(
        args, targets, dataset_size=len(dataset), execution_backend="torch"
    )
    snapshot = None
    with TrainingLogger(args, config) as logger:
        for step in range(args.steps):
            started = time.perf_counter()
            if snapshot is None or step % args.sampler_refresh_steps == 0:
                snapshot = snapshot_adapter(model)
            rows = dataset.select(
                [
                    (step * args.batch_size + index) % len(dataset)
                    for index in range(args.batch_size)
                ]
            )
            with use_snapshot(model, snapshot):
                datums, reverse_kls, lengths = await collect(
                    source, sampler, teacher, tokenizer, rows, args, params
                )
            if not datums:
                raise RuntimeError("本轮没有有效 completion")

            # 所有物理分批共享逻辑 batch 的分母，整轮只更新一次参数。
            denominator = sum(lengths) if args.loss_reduction == "token_mean" else 1.0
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
            values = metrics(
                args, datums, reverse_kls, lengths, time.perf_counter() - started
            )
            if args.mode == "async":
                values["train/step"] = step
            logger.log({**values, "torch/loss": loss_sum}, step=step)
        paths = save_local(
            model,
            tokenizer,
            optimizer,
            args,
            args.steps,
            tag=args.save_weights_name,
            data_cursor=args.steps * args.batch_size,
        )
        logger.log({"save/weights_path": paths["sampler_weights"]}, step=args.steps)


if __name__ == "__main__":
    asyncio.run(train(*arguments()))
