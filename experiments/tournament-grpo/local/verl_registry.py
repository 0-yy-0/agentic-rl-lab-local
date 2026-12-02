"""把本章的优势估计与策略损失注册进 verl 的全局注册表。

verl 通过 ``VERL_USE_EXTERNAL_MODULES`` 指定本文件，在每个 worker 进程导入一次。
"""

# 按组标准化奖励，并注册本章的工具策略损失和组级裁判训练器。

import torch

from verl.trainer.ppo.core_algos import register_adv_est, register_policy_loss
from local.verl_runtime import grouped_advantages
from local.tool_verl import reduce_tool_loss
from local.verl_trainer import install_exit_shutdown
from .trainer import TournamentGRPOTrainer

# driver 在 ray.init() 前导入本模块，native 与 custom 配置共用退出清理。
install_exit_shutdown()


def group_advantages(rewards):
    """按组内均值和样本标准差标准化奖励，返回列表。"""
    values = torch.tensor(rewards, dtype=torch.float32)
    return ((values - values.mean()) / (values.std(correction=1) + 1e-6)).tolist()


@register_adv_est("tutorial_tournament_grpo")
def advantages(token_level_rewards, response_mask, index, **kwargs):
    """按 index 分组计算优势，并按响应掩码展开到 token。"""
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
    """以当前 logprob 的 detach 值为旧值，计算双重裁剪损失并按全批 token 数归一化。"""
    if rollout_is_weights is not None:
        raise ValueError("本章使用原有 old logprob，不额外乘 rollout correction")
    mask = response_mask.bool()
    current, old, advantage = log_prob[mask], old_log_prob[mask], advantages[mask]
    old = current.detach()
    delta = current - old
    ratio = delta.clamp(-20, 20).exp()
    per_token = -ratio * advantage
    low, high = 1 - config.clip_ratio, 1 + config.clip_ratio
    clipped_loss = -ratio.clamp(low, high) * advantage
    clipped = torch.maximum(per_token, clipped_loss)
    dual = -3 * advantage
    per_token = torch.where(
        advantage < 0, torch.minimum(dual, clipped), clipped
    )
    stats = {
        "clipfrac_count": float((clipped_loss > -ratio * advantage).float().sum()),
        "clipfrac_lower_count": float(
            ((clipped > dual) & (advantage < 0)).float().sum()
        ),
        "kl_sum": float(-delta.detach().sum()),
    }
    return reduce_tool_loss(
        per_token,
        config,
        micro_batch_size=log_prob.shape[0],
        denominator=config.global_batch_info["batch_num_tokens"],
        statistics=stats,
    )
