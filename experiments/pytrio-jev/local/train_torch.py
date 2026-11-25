from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import json
import random

import torch

from common import training_arguments
from local.distillation_ops import (
    datum_logprobs,
    load_student,
    objective_terms,
    run_metadata,
    save_local,
    seed_everything,
    supervised_count,
)
from local.tracking import TrainingLogger


def capture_trainable_samples(model):
    samples = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if parameter.numel() == 0:
                raise ValueError("可训练参数不能为空: " + name)
            samples[name] = parameter.detach().reshape(-1)[0].item()
    if not samples:
        raise ValueError("训练模型没有可训练参数")
    return samples


def optimizer_event(model, samples, step):
    changed = []
    gradients_finite = True
    parameters_finite = True
    trainable = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        trainable += 1
        if parameter.grad is None or not bool(torch.isfinite(parameter.grad).all()):
            gradients_finite = False
        if not bool(torch.isfinite(parameter.detach()).all()):
            parameters_finite = False
        current = parameter.detach().reshape(-1)[0].item()
        changed.append(abs(current - samples[name]))
    if trainable != len(samples):
        raise RuntimeError("训练参数集合在优化器步骤内发生变化")
    report = {
        "event": "JEV_OPTIMIZER_STEP",
        "step": step,
        "trainable_parameters": trainable,
        "gradients_finite": gradients_finite,
        "parameters_finite": parameters_finite,
        "sampled_max_parameter_change": max(changed),
    }
    print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
    if not gradients_finite or not parameters_finite:
        raise FloatingPointError("JEV 优化器步骤出现非有限梯度或参数")
    return report


def train(source, args):
    seed_everything(args.seed)
    records = source.load_jsonl(args.data)
    if args.max_samples > 0:
        records = records[: args.max_samples]
    if len(records) < args.batch_size:
        raise ValueError("原章丢弃不足一批的尾部，请使训练记录数至少等于 batch-size")
    model, tokenizer, optimizer, targets = load_student(args)
    encoder = source.Encoder(tokenizer)
    config = run_metadata(
        args,
        targets,
        algorithm="masked-sft",
        dataset="typed-decisions+toolace",
        dataset_size=len(records),
        execution_backend="torch",
    )
    step = last_saved = 0
    with TrainingLogger(args, config) as logger:
        for epoch in range(args.epochs):
            # 与原章一致：每个 epoch 原地打乱当前列表，丢弃最后不足 batch_size 的记录。
            random.Random(args.seed + epoch).shuffle(records)
            for start in range(0, len(records) - args.batch_size + 1, args.batch_size):
                datums = [
                    encoder.build_sft_datum(record)
                    for record in records[start : start + args.batch_size]
                ]
                tokens = supervised_count(datums)
                denominator = tokens if args.loss_reduction == "token_mean" else 1.0
                optimizer.zero_grad(set_to_none=True)
                numerator = 0.0
                for offset in range(0, len(datums), args.microbatch_size):
                    loss = 0
                    for datum in datums[offset : offset + args.microbatch_size]:
                        logprobs, fields = datum_logprobs(
                            model, datum, args.logprob_chunk_size
                        )
                        loss = (
                            loss
                            + objective_terms(
                                logprobs, fields, loss_fn="cross_entropy"
                            ).sum()
                        )
                    (loss / denominator).backward()
                    numerator += float(loss.detach())
                samples = capture_trainable_samples(model)
                optimizer.step()
                step += 1
                optimizer_event(model, samples, step)
                logger.log(
                    {
                        "loss": numerator / tokens,
                        "epoch": epoch,
                        "supervised_tokens": int(tokens),
                        "torch/loss_sum": numerator,
                    },
                    step=step,
                )
                if args.save_every > 0 and step % args.save_every == 0:
                    save_local(
                        model,
                        tokenizer,
                        optimizer,
                        args,
                        step,
                        tag=f"{args.weights_name}-step-{step}",
                    )
                    last_saved = step
            if last_saved != step:
                save_local(
                    model,
                    tokenizer,
                    optimizer,
                    args,
                    step,
                    tag=f"{args.weights_name}-step-{step}",
                )
                last_saved = step


if __name__ == "__main__":
    train(*training_arguments())
