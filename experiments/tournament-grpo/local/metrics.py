def training_metrics(stats, chapter_metrics, timing_raw, step):
    """按全部动作 token 分母转换锦标赛损失并记录步骤耗时。"""
    metrics = {
        "tutorial/step": step,
        "time/step_seconds": timing_raw["step"],
        "time/rollout_seconds": timing_raw["gen"],
        "time/reward_seconds": timing_raw["adv"],
        "time/update_seconds": timing_raw["update_actor"],
    }
    if stats:
        denominator = chapter_metrics["train/action_tokens"]
        metrics["trainer/ppo/loss"] = stats["loss_numerator"] / denominator
        for field in ("clipfrac", "clipfrac_lower"):
            metrics[f"trainer/ppo/{field}"] = stats[field + "_count"] / denominator
        metrics["trainer/ppo/kl"] = stats["kl_sum"] / denominator
        metrics["trainer/ppo/action_tokens"] = denominator
    return metrics
