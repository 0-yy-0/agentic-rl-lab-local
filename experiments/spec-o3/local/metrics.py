import torch


def rollout_metrics(payloads, rewards, groups):
    """汇总真实轨迹的奖励、组退化比例和有效训练 token 指标。"""
    rewards = torch.tensor(rewards)
    active, degenerate = [], 0
    for indices in groups.values():
        if rewards[indices].max() == rewards[indices].min():
            degenerate += 1
        else:
            active.extend(indices)
    count = len(payloads)
    return {
        "train/reward": float(rewards.mean()),
        "train/accuracy": sum(p["correct"] for p in payloads) / count,
        "train/format_rate": sum(p["format_ok"] for p in payloads) / count,
        "train/degenerate_fraction": degenerate / len(groups),
        "train/trajectories": sum(payloads[i]["action_tokens"] > 0 for i in active),
        "train/assistant_tokens": sum(payloads[i]["action_tokens"] for i in active),
        "rollout/mean_turns": sum(p["num_turns"] for p in payloads) / count,
        "rollout/mean_generated_tokens": sum(p["action_tokens"] for p in payloads) / count,
        "rollout/tool_calls": sum(p["tool_calls"] for p in payloads),
    }


def training_metrics(stats, chapter_metrics, *, step, batch_seconds, epoch, updates):
    """按有效 assistant token 分母转换损失并记录批次耗时和训练进度。"""
    metrics = {
        "tutorial/step": step,
        "time/batch_seconds": batch_seconds,
        "train/epoch": epoch,
        "train/updates": updates,
    }
    if stats:
        metrics["trainer/loss_mean"] = (
            stats["loss_numerator"] / chapter_metrics["train/assistant_tokens"]
        )
    return metrics
