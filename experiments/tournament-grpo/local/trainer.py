from dataclasses import asdict
from pathlib import Path

from verl.trainer.ppo.v1 import register_trainer

from local.tool_verl import (
    ToolTrainer,
    original_trajectory_order,
    restore_trajectory,
    tool_loss_statistics,
)
from local.upstream import load_module
from .metrics import training_metrics
from .verl_worker import TournamentActorWorker


@register_trainer("tool_tournament_grpo")
class TournamentGRPOTrainer(ToolTrainer):
    """接入锦标赛裁判、轨迹落盘和原生训练诊断。"""

    chapter = "tournament-grpo"
    actor_worker_cls = TournamentActorWorker
    skip_zero_advantages = False

    def __init__(self, config):
        """初始化训练器并重置本次启动后的首轮轨迹保存步号。"""
        super().__init__(config)
        self.first_rollout_step = None

    def summarize_rollouts(self, payloads, extras, uids, groups, reward_rows):
        """按原候选顺序调用裁判并返回原生批次顺序的奖励、指标和待保存轨迹。"""
        source = load_module(self.chapter, "train.py")
        trajectories = [restore_trajectory(payload, self.chapter) for payload in payloads]
        expected = self.config.actor_rollout_ref.rollout.n
        order = original_trajectory_order(extras, expected)
        ordered_trajectories = [trajectories[i] for i in order]
        judge = source.JudgeClient.from_env(Path(source.__file__).parent / ".env")
        details, logs = source.assign_rewards(ordered_trajectories, self.tokenizer, judge)
        metrics = source.rollout_metrics(ordered_trajectories, details, logs)
        folder = Path(self.config.trainer.default_local_dir)
        source.write_jsonl(
            folder / "judge.jsonl",
            [{"step": self.global_steps, **record} for record in logs],
        )
        if self.first_rollout_step is None:
            self.first_rollout_step = self.global_steps
        frequency = self.config.trainer.save_freq
        save = self.global_steps == self.total_training_steps or (
            frequency > 0 and self.global_steps % frequency == 0
        )
        records = None
        if self.global_steps == self.first_rollout_step or save:
            rollout_config = source.RolloutConfig(
                **dict(self.config.tutorial.rollout),
                group_size=expected,
                seed=self.config.actor_rollout_ref.rollout.seed
                + (self.global_steps - 1) * self.config.data.train_batch_size,
                temperature=self.config.actor_rollout_ref.rollout.temperature,
                top_p=self.config.actor_rollout_ref.rollout.top_p,
            )
            records = [
                source.trajectory_record(
                    trajectory, self.tokenizer, step=self.global_steps,
                    reward_details=detail,
                    base_model=self.config.actor_rollout_ref.model.path,
                    config=asdict(rollout_config),
                )
                for trajectory, detail in zip(ordered_trajectories, details, strict=True)
            ]
        # 裁判就地更新原轨迹对象，按原生批次顺序返回奖励供基类写回。
        return metrics, [float(trajectory.reward) for trajectory in trajectories], records

    def on_step_end(self):
        """将待保存轨迹落盘并清空，再执行原生步骤结束回调。"""
        if self.chapter_records is not None:
            source = load_module(self.chapter, "train.py")
            source.write_jsonl(
                Path(self.config.trainer.default_local_dir)
                / f"rollout-step-{self.global_steps}.jsonl",
                self.chapter_records, mode="w",
            )
            self.chapter_records = None
        super().on_step_end()

    def _compute_old_log_prob(self, batch, metrics):
        """在基类计算 raw logprob 后按动作掩码统计旧值与采样值的平均绝对差。"""
        batch = super()._compute_old_log_prob(batch, metrics)
        data = self.batch_fields(batch, ["old_log_probs", "rollout_log_probs", "response_mask"])
        numerator, denominator = 0.0, 0
        for current, sampled, mask in zip(
            data["old_log_probs"].unbind(), data["rollout_log_probs"].unbind(),
            data["response_mask"].unbind(), strict=True,
        ):
            selected = mask.bool()
            numerator += float((current[selected] - sampled[selected]).abs().sum())
            denominator += int(selected.sum())
        metrics["trainer/ppo/sampling_logprob_absdiff"] = numerator / max(denominator, 1)
        return batch

    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        """在原生统计后转换本章指标并写入 train.jsonl。"""
        super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
        metrics.update(training_metrics(
            tool_loss_statistics(metrics), self.chapter_metrics, timing_raw, global_steps,
        ))
        source = load_module(self.chapter, "train.py")
        source.write_jsonl(
            Path(self.config.trainer.default_local_dir) / "train.jsonl",
            [{"step": global_steps, "metrics": metrics}],
        )
