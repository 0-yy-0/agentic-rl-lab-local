from local.upstream import load_module


def rollout_metrics(trajectories, question_count):
    """沿用原章筛选、装箱和统计，仅调整 verl 日志中的三个打包指标名称。"""
    source = load_module("retool", "train.py")
    rollout = load_module("retool", "rollout.py")
    rollout.assign_group_advantages(trajectories)
    datums = source.build_training_datums(trajectories)
    metrics = source.rollout_metrics(
        trajectories, datums, source.pack_micro_batches(datums), question_count
    )
    for suffix in (
        "micro_batches_per_step",
        "padded_tokens_per_rollout_batch",
        "max_micro_batch_padded_tokens",
    ):
        metrics["tutorial/pytrio_pack/" + suffix] = metrics.pop("train/" + suffix)
    return metrics


def training_metrics(stats, config, timing_raw, global_steps):
    """按全批轨迹数归一化损失，并转换原生步骤与耗时指标。"""
    metrics = {
        "tutorial/step": global_steps - 1,
        "time/step_seconds": timing_raw["step"],
    }
    if stats:
        denominator = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        metrics["trainer/loss_mean"] = stats["loss_numerator"] / denominator
    return metrics
