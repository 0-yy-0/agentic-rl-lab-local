"""本文件不被仓库内任何代码导入；verl 只在 ``VERL_USE_EXTERNAL_MODULES`` 指名它时，于每个 worker 进程导入一次，下面的装饰器随即把本章的算法注册进 verl 的全局注册表。

对应 ``experiments/grpo/01-demo-sync.py``：减组均值的优势，以及 IS / PPO / CISPO 目标。

这里只接原生算法注册点；采样、权重同步和参数更新由 verl 执行。
目标函数本身在 loss.py，和 torch 入口共用同一份实现。
"""

# 对照 verl 自带的 core_algos.py / trainer：
#   register_adv_est("tutorial_grpo")           ↔ compute_grpo_outcome_advantage
#   register_policy_loss("tutorial_grpo_is")    ↔ compute_policy_loss_vanilla（本章去掉裁剪，只留 IS 比值）
#   register_policy_loss("tutorial_grpo_ppo")   ↔ compute_policy_loss_vanilla（原生的裁剪形态）
#   register_policy_loss("tutorial_grpo_cispo") ↔ compute_policy_loss_cispo（register_policy_loss 的 "cispo" 注册点）
#   register_sync_trainer()                     ↔ verl 的 PPOTrainerSync + register_trainer("...")
# 有意偏离 verl 默认行为的三处：
#   优势减均值但不除标准差；
#   每轮只做一次优化器更新；
#   整轮零优势时跳过。

from verl.trainer.ppo.core_algos import register_adv_est, register_policy_loss
from local.verl_runtime import loss_context
from local.verl_trainer import register_sync_trainer
from local.verl_logging import policy_statistics
from .task import group_advantages, grouped_advantages
from .loss import importance_sampling_loss, ppo_loss, cispo_loss


@register_adv_est("tutorial_grpo")
def advantages(token_level_rewards, response_mask, index, **kwargs):
    # 复用本章公式 r - mean(r)，不采用其他 recipe 的 std 归一化默认值。
    return grouped_advantages(
        token_level_rewards, response_mask, index, group_advantages
    )


@register_policy_loss("tutorial_grpo_is")
def policy_loss(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    loss_agg_mode="token-mean",
    config=None,
    rollout_is_weights=None,
):
    dp_size, _, token_count = loss_context(config, rollout_is_weights)
    if loss_agg_mode not in ("token-sum", "token-mean"):
        raise ValueError("Choose token-sum or token-mean explicitly")
    loss = importance_sampling_loss(
        log_prob,
        old_log_prob,
        advantages,
        mask=response_mask.bool(),
        reduction="sum" if loss_agg_mode == "token-sum" else "token_mean",
        normalizer=token_count if loss_agg_mode == "token-mean" else None,
    )
    # 抵消 FSDP 的 DP 梯度平均；已使用全局分母，不再除 microbatch 数。
    stats = policy_statistics(
        "grpo", log_prob, old_log_prob, advantages, response_mask, config
    )
    return loss * dp_size, stats


@register_policy_loss("tutorial_grpo_ppo")
def ppo_policy_loss(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    loss_agg_mode="token-mean",
    config=None,
    rollout_is_weights=None,
):
    dp_size, _, token_count = loss_context(config, rollout_is_weights)
    if loss_agg_mode not in ("token-sum", "token-mean"):
        raise ValueError("PPO reduction is token-sum or token-mean")
    loss = ppo_loss(
        log_prob,
        old_log_prob,
        advantages,
        mask=response_mask.bool(),
        clip_range=config.clip_ratio,
        reduction="sum" if loss_agg_mode == "token-sum" else "token_mean",
        normalizer=token_count if loss_agg_mode == "token-mean" else None,
    )
    stats = policy_statistics(
        "grpo", log_prob, old_log_prob, advantages, response_mask, config
    )
    return loss * dp_size, stats


@register_policy_loss("tutorial_grpo_cispo")
def cispo_policy_loss(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    loss_agg_mode="token-sum",
    config=None,
    rollout_is_weights=None,
):
    dp_size, _, _ = loss_context(config, rollout_is_weights)
    if loss_agg_mode != "token-sum":
        raise ValueError("CISPO uses the original callback's token sum")
    loss = cispo_loss(
        log_prob,
        old_log_prob,
        advantages,
        mask=response_mask.bool(),
        clip_low=config.clip_ratio_low,
        clip_high=config.clip_ratio_high,
    )
    stats = policy_statistics(
        "grpo", log_prob, old_log_prob, advantages, response_mask, config
    )
    return loss * dp_size, stats


register_sync_trainer()
