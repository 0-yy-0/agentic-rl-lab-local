"""医疗 SFT 的 assistant-only mask、批次顺序和日志取自 ``experiments/medical-opd/02-medical-sft.py``。"""

from local.distillation_ops import source_args
from local.upstream import load_module


def arguments(argv=None):
    source = load_module("medical-opd", "02-medical-sft.py")
    return source, source_args(source, "medical-opd", argv, teacher=False, policy=False)


def metrics(args, batch, loss, elapsed, step, epoch):
    total_tokens = sum(item.total_tokens for item in batch)
    return {
        "train/loss": loss,
        "train/learning_rate": args.learning_rate,
        "train/epoch": epoch + 1,
        "train/step": step,
        "data/batch_size": len(batch),
        "data/total_tokens": total_tokens,
        "data/truncated_examples": sum(item.truncated for item in batch),
        "time/step_elapsed_time": elapsed,
        "time/tokens_per_second": total_tokens / elapsed,
    }


def checkpoint_log(paths, tag):
    return {
        f"save/{tag}_state_path": paths["state"],
        f"save/{tag}_weights_path": paths["sampler_weights"],
    }
