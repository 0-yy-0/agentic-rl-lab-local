from local.upstream import load_module


def rollout_metrics(trajectories, question_count):
    """按原章完整 Datum 口径汇总轨迹指标，不改变原生训练批次。"""
    source = load_module("search-r1", "train.py")
    rollout = load_module("search-r1", "rollout.py")
    rollout.assign_group_advantages(trajectories)
    datums = [source.build_datum(trajectory) for trajectory in trajectories]
    return source.rollout_metrics(trajectories, datums, question_count)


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
