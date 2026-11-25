"""Spec-o3 SFT：原章图文 Datum 交给原生 verl TrainingWorker/FSDP2。"""

from contextlib import nullcontext
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from importlib import import_module

parse_sft_args = import_module("experiments.spec-o3.local.config").parse_sft_args
from local.upstream import load_module
from local.tool_training import make_run_config
from local.tracking import TrainingLogger
# 章内 local/verl_worker.py 是 StageActorWorker 宿主；装配函数取自仓根
# local/verl_worker.py，用显式别名避免与章内同名模块混淆。
from local import verl_worker as shared_worker


def main(args):
    import torch.distributed as dist
    from transformers import AutoImageProcessor

    args.lora_rank = args.rank
    args.grad_clip_norm = float("inf")
    worker = shared_worker.build_worker(args)
    source = load_module("spec-o3", "train_sft.py")
    tokenizer = worker.model_config.tokenizer
    processor = AutoImageProcessor.from_pretrained(
        args.base_model, revision=args.model_revision, backend="pil"
    )
    # 原章构造图像 chunk 与 worker 展开像素时使用同一预处理器。
    worker.model_config.processor.image_processor = processor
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
    config = (
        make_run_config(args, worker.engine.module, execution_backend="verl")
        if dist.get_rank() == 0
        else {}
    )
    dist.barrier()
    logging = TrainingLogger(args, config) if dist.get_rank() == 0 else nullcontext()
    rng, step = random.Random(args.seed), 0
    with logging as logger:
        for epoch in range(1, args.epochs + 1):
            rng.shuffle(train)
            for start in range(0, len(train), args.batch_size):
                datums, tokens = source.build_training_batch(
                    train[start : start + args.batch_size], tokenizer, processor
                )
                # 原章 weights 已除以全批 assistant token 数；原生 worker 拆分、反传并更新一次。
                batch = shared_worker.datum_batch(
                    datums, worker, loss_kind="cross_entropy", reduction="sum"
                )
                result = worker.train_batch(batch)
                stats = shared_worker.worker_metrics(result)
                step += 1
                if logger:
                    weight = sum(
                        float(datum.loss_fn_inputs["weights"].to_numpy().sum())
                        for datum in datums
                    )
                    logger.log(
                        {
                            "train/loss": stats["loss"] / weight,
                            "train/assistant_tokens": tokens,
                            "train/epoch": epoch,
                            **{f"backend/verl/{k}": v for k, v in stats.items()},
                        },
                        step=step,
                    )
            nll, total = 0.0, 0.0
            for start in range(0, len(val), args.batch_size):
                datums = [
                    source.build_sft_datum(row, tokenizer, processor)
                    for row in val[start : start + args.batch_size]
                ]
                tokens = sum(
                    float(d.loss_fn_inputs["weights"].to_numpy().sum()) for d in datums
                )
                result = worker.infer_batch(
                    shared_worker.datum_batch(
                        datums, worker, loss_kind="cross_entropy", reduction="sum"
                    )
                )
                nll += shared_worker.worker_metrics(result)["loss"]
                total += tokens
            if logger:
                logger.log({"val/loss": nll / total}, step=step)
            paths = shared_worker.save_worker_checkpoint(
                worker, args.output_dir / f"epoch-{epoch}", step=step
            )
            if dist.get_rank() == 0:
                processor.save_pretrained(Path(paths["sampler_weights"]))
                print(json.dumps(paths, ensure_ascii=False))


if __name__ == "__main__":
    main(parse_sft_args())
