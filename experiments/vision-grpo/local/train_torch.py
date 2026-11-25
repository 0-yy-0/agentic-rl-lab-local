"""PyTorch 图文 GRPO：图像保留在模型输入，只更新回答 token。"""

import asyncio
from contextlib import nullcontext
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from local.environment_runtime import (
    parse_chapter_args,
    prepare_output,
    load_policy,
    score_datum,
    loss_denominator,
)
from local.qwen_kernel_contract import require_qwen35_fast_kernels
from local.qwen_kernel_observation import observe_qwen35_fast_kernel_execution
from local.sampling import make_torch_sampler
from local.torch_runtime import save_checkpoint
from local.tracking import TrainingLogger
from task import official, collect


def parse_args(argv=None):
    return parse_chapter_args("vision-grpo", argv=argv)


def _all_finite(tensors):
    import torch

    if not tensors:
        return True
    return bool(torch.stack([torch.isfinite(value).all() for value in tensors]).all().item())


def _before_optimizer_step(model):
    tracked = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or parameter.grad is None or not parameter.numel():
            continue
        stride = max(1, parameter.numel() // 32)
        tracked.append(
            (
                name,
                parameter,
                stride,
                parameter.detach().reshape(-1)[::stride][:32].float().clone(),
            )
        )
    gradients = [parameter.grad for _, parameter, _, _ in tracked]
    parameters = [parameter.detach() for _, parameter, _, _ in tracked]
    record = {
        "event": "before_optimizer_step",
        "parameters_with_grad": len(tracked),
        "gradients_finite": _all_finite(gradients),
        "parameters_finite_before": _all_finite(parameters),
    }
    if not record["gradients_finite"] or not record["parameters_finite_before"]:
        raise RuntimeError("实际 Vision-GRPO 更新前出现非有限梯度或参数")
    return tracked, record


def _after_optimizer_step(tracked, optimizer, record):
    deltas = []
    for _, parameter, stride, before in tracked:
        current = parameter.detach().reshape(-1)[::stride][:32].float()
        deltas.append(float((current - before).abs().max().item()))
    parameters = [parameter.detach() for _, parameter, _, _ in tracked]
    adam_steps = []
    for state in optimizer.state.values():
        step = state.get("step")
        if step is not None:
            adam_steps.append(int(step.item()) if hasattr(step, "item") else int(step))
    record.update(
        event="optimizer_step",
        time_unix=time.time(),
        sampled_max_parameter_change=max(deltas, default=0.0),
        parameters_finite_after=_all_finite(parameters),
        optimizer_state_parameters=len(optimizer.state),
        adam_steps=sorted(set(adam_steps)),
    )
    if not record["parameters_finite_after"]:
        raise RuntimeError("实际 Vision-GRPO 更新后出现非有限参数")
    return record


def _write_update_record(output_dir, record):
    path = output_dir / "optimizer-steps.jsonl"
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, sort_keys=True) + "\n")
    print("VISION_OPTIMIZER_UPDATE " + json.dumps(record, sort_keys=True), flush=True)


def _write_checkpoint_identity(folder, model, optimizer, updates):
    trainable = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    state_names = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and parameter in optimizer.state
    ]
    state_path = folder / "training_state.pt"
    digest = hashlib.sha256(state_path.read_bytes()).hexdigest()
    record = {
        "optimizer_updates": updates,
        "trainable_parameter_names": trainable,
        "optimizer_state_parameter_names": state_names,
        "optimizer_state_parameter_count": len(optimizer.state),
        "training_state_sha256": digest,
    }
    (folder / "optimizer-identity.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _save_with_identity(model, tokenizer, optimizer, output_dir, step, updates, batch_size):
    folder = output_dir / f"step-{step}"
    save_checkpoint(
        model,
        tokenizer,
        optimizer,
        folder,
        outer_step=step,
        optimizer_updates=updates,
        data_cursor_consumed=step * batch_size,
    )
    _write_checkpoint_identity(folder, model, optimizer, updates)


def main(args):
    import torch
    from transformers import AutoImageProcessor

    model, tokenizer = load_policy(args)
    fast_kernel_contract = require_qwen35_fast_kernels(model)
    print(
        "VISION_QWEN_FAST_BINDING "
        + json.dumps(fast_kernel_contract, sort_keys=True),
        flush=True,
    )
    image_processor = AutoImageProcessor.from_pretrained(
        args.base_model, revision=args.revision, backend="pil"
    )
    sampler = make_torch_sampler(model, tokenizer, args, processor=image_processor)
    train_data = official.load_geoqa_train(
        args.dataset_dir.expanduser().resolve(), args.seed, args.max_samples
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        eps=args.adam_eps,
        weight_decay=0.0,
    )
    updates = last_saved = 0
    config = prepare_output(
        args,
        algorithm="vision-grpo",
        dataset="hz2475/geoQA",
        dataset_size=len(train_data),
        pytrio_version=version("pytrio"),
        enable_thinking=False,
    )
    with TrainingLogger(args, config) as logger:
        for step in range(args.steps):
            observation = (
                observe_qwen35_fast_kernel_execution(model)
                if step == 0
                else nullcontext()
            )
            with observation:
                datums, metrics = asyncio.run(
                    collect(args, sampler, tokenizer, image_processor, train_data, step)
                )
            if datums:
                denominator = loss_denominator(datums, args.loss_reduction)
                optimizer.zero_grad(set_to_none=True)
                total_loss = 0.0
                for datum in datums:
                    current, old, advantages = score_datum(
                        model,
                        tokenizer,
                        datum,
                        processor=image_processor,
                        chunk_size=args.logprob_chunk_size,
                    )
                    loss = -((current - old).exp() * advantages).sum() / denominator
                    loss.backward()
                    total_loss += float(loss.detach())
                tracked, update_record = _before_optimizer_step(model)
                optimizer.step()
                update_record = _after_optimizer_step(
                    tracked, optimizer, update_record
                )
                updates += 1
                update_record["optimizer_updates"] = updates
                _write_update_record(args.output_dir, update_record)
                metrics["trainer/loss"] = total_loss
                metrics["trainer/optimizer_state_parameters"] = update_record[
                    "optimizer_state_parameters"
                ]
                metrics["trainer/sampled_max_parameter_change"] = update_record[
                    "sampled_max_parameter_change"
                ]
            logger.log(metrics, step=step)
            if (
                args.save_weights
                and args.save_every > 0
                and (step + 1) % args.save_every == 0
            ):
                _save_with_identity(
                    model,
                    tokenizer,
                    optimizer,
                    args.output_dir,
                    step + 1,
                    updates,
                    args.batch_size,
                )
                last_saved = step + 1
        if args.save_weights and last_saved != args.steps:
            _save_with_identity(
                model,
                tokenizer,
                optimizer,
                args.output_dir,
                args.steps,
                updates,
                args.batch_size,
            )


if __name__ == "__main__":
    main(parse_args())
