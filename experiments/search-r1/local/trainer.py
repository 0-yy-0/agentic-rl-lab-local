from importlib import import_module

from verl.trainer.ppo.v1 import register_trainer

from local.tool_verl import (
    ToolTrainer,
    cumulative_tool_stats,
    original_trajectory_order,
    restore_trajectory,
    tool_loss_statistics,
)
from local.upstream import load_module

chapter_metrics = import_module("experiments.search-r1.local.metrics")


@register_trainer("tool_search_r1")
class SearchTrainer(ToolTrainer):
    """接入 Search-R1 轨迹统计、原生训练指标和末步保存。"""

    chapter = "search-r1"
    use_adapter_base_model = True
    skip_zero_advantages = True

    def summarize_rollouts(self, payloads, extras, uids, groups, reward_rows):
        """恢复原题目与候选顺序，汇总轨迹及累计搜索统计。"""
        # 优势仅用于统计对象，不写入原生队列。
        trajectories = [
            restore_trajectory(payload, self.chapter) for payload in payloads
        ]
        order = original_trajectory_order(extras, self.config.actor_rollout_ref.rollout.n)
        metrics = chapter_metrics.rollout_metrics(
            [trajectories[index] for index in order], len(groups)
        )
        totals = cumulative_tool_stats(extras, self.tool_snapshots)
        stats_module = load_module(self.chapter, "search.py")
        metrics.update(stats_module.SearchStats(**totals).metrics())
        return metrics, None, None

    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        """在原生统计与共享层合并之后转换本章损失、步骤和耗时。"""
        super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
        metrics.update(
            chapter_metrics.training_metrics(
                tool_loss_statistics(metrics), self.config, timing_raw, global_steps
            )
        )

    def on_step_end(self):
        """未启用周期保存时补存末步 checkpoint，再执行原生结束回调。"""
        if (
            self.global_steps == self.total_training_steps
            and self.config.trainer.save_freq <= 0
        ):
            self._save_checkpoint()
        super().on_step_end()
