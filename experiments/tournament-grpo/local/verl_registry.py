"""本文件不被仓库内任何代码导入；verl 只在 ``VERL_USE_EXTERNAL_MODULES`` 指名它时，于每个 worker 进程导入一次，下面的装饰器随即把本章的算法注册进 verl 的全局注册表。

本章的原生 verl 优势与损失注册。
"""

# 对照 verl 自带的 core_algos.py 与 agent loop：
#   register_adv_est("tutorial_tournament_grpo")     ↔ compute_grpo_outcome_advantage（本章沿用批内标准化）
#   register_policy_loss("tutorial_tournament_grpo") ↔ compute_policy_loss_vanilla
#   register_tool_trainer("tournament-grpo")         ↔ verl 的 AgentLoopBase 与 PPOTrainerSync 注册
#   TournamentActorWorker                            ↔ verl 的 TrainingWorker 装配

from verl.trainer.ppo.core_algos import register_adv_est, register_policy_loss
from local.verl_runtime import grouped_advantages
from local.tool_verl import register_tool_trainer, tool_loss
from .verl_worker import TournamentActorWorker


def group_advantages(rewards):
    import torch

    values = torch.tensor(rewards, dtype=torch.float32)
    return ((values - values.mean()) / (values.std(correction=1) + 1e-6)).tolist()


@register_adv_est("tutorial_tournament_grpo")
def advantages(token_level_rewards, response_mask, index, **kwargs):
    return grouped_advantages(
        token_level_rewards, response_mask, index, group_advantages
    )


@register_policy_loss("tutorial_tournament_grpo")
def policy_loss(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    loss_agg_mode="token-mean",
    config=None,
    rollout_is_weights=None,
):
    if rollout_is_weights is not None:
        raise ValueError("本章使用原有 old logprob，不额外乘 rollout correction")
    return tool_loss(
        "tournament-grpo", old_log_prob, log_prob, advantages, response_mask, config
    )


register_tool_trainer("tournament-grpo", actor_worker_cls=TournamentActorWorker)
