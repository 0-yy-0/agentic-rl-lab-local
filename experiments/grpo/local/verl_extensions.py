"""对应原章 01-demo-sync.py：减组均值的优势，以及 IS / PPO / CISPO 目标。

这里只接原生算法注册点；采样、权重同步和参数更新由 verl 执行。
目标函数本身在 loss.py，和 torch 入口共用同一份实现。
"""

from local.vllm_compat import install_vllm_compat

install_vllm_compat()

from verl.trainer.ppo.core_algos import register_adv_est, register_policy_loss
from local.verl_runtime import grouped_advantages, loss_context, register_sync_trainer
from local.verl_logging import policy_statistics
from .task import group_advantages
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
