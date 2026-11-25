"""Spec-o3 SFT：完整图文轨迹，只监督 assistant 位置。"""

import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from importlib import import_module

parse_sft_args = import_module("experiments.spec-o3.local.config").parse_sft_args
from local.upstream import load_module
from local.tool_training import (
    datum_logprobs,
    datum_tensor,
    load_policy,
    make_run_config,
)
from local.torch_runtime import save_checkpoint
from local.tracking import TrainingLogger


def main(args):
    import torch
    from transformers import AutoImageProcessor

    source = load_module("spec-o3", "train_sft.py")
    train = [
        json.loads(line)
        for line in (args.data_dir / "sft_train.jsonl").read_text().splitlines()
    ]
    val = [
        json.loads(line)
        for line in (args.data_dir / "sft_val.jsonl").read_text().splitlines()
    ]
    if not train or not val:
        raise ValueError("SFT 训练集与验证集均需包含数据")
    model, tokenizer = load_policy(args)
    processor = AutoImageProcessor.from_pretrained(
        args.base_model, revision=args.model_revision, backend="pil"
    )
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-12,
        weight_decay=0.0,
    )
    config = make_run_config(args, model)
    rng, step = random.Random(args.seed), 0
    with TrainingLogger(args, config) as logger:
        for epoch in range(1, args.epochs + 1):
            rng.shuffle(train)
            for start in range(0, len(train), args.batch_size):
                datums, tokens = source.build_training_batch(
                    train[start : start + args.batch_size], tokenizer, processor
                )
                optimizer.zero_grad(set_to_none=True)
                nll = 0.0
                # 原章已按整批 assistant token 数归一化 weights，物理拆分无需再次取均值。
                for datum in datums:
                    current = datum_logprobs(
                        model,
                        tokenizer,
                        datum,
                        chunk_size=args.logprob_chunk_size,
                        image_processor=processor,
                    )
                    weights = datum_tensor(datum, "weights", device=current.device)
                    loss = -(current * weights).sum()
                    loss.backward()
                    nll += float(loss.detach())
                optimizer.step()
                step += 1
                weight = sum(
                    float(datum.loss_fn_inputs["weights"].to_numpy().sum())
                    for datum in datums
                )
                logger.log(
                    {
                        "train/loss": nll / weight,
                        "train/assistant_tokens": tokens,
                        "train/epoch": epoch,
                    },
                    step=step,
                )
            val_nll, val_tokens = 0.0, 0.0
            with torch.no_grad():
                for row in val:
                    datum = source.build_sft_datum(row, tokenizer, processor)
                    current = datum_logprobs(
                        model,
                        tokenizer,
                        datum,
                        chunk_size=args.logprob_chunk_size,
                        image_processor=processor,
                    )
                    weights = datum_tensor(datum, "weights", device=current.device)
                    val_nll -= float((current * weights).sum())
                    val_tokens += float(weights.sum())
            logger.log({"val/loss": val_nll / val_tokens}, step=step)
            folder = args.output_dir / f"epoch-{epoch}"
            save_checkpoint(
                model,
                tokenizer,
                optimizer,
                folder,
                outer_step=step,
                optimizer_updates=step,
                data_cursor_consumed=epoch * len(train),
            )
            processor.save_pretrained(folder)


if __name__ == "__main__":
    main(parse_sft_args())
