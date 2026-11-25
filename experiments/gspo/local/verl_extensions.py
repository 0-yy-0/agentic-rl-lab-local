"""对应原章 rollout.py / loss.py：样本 std、序列 ratio、原始序列分母。

与 Torch 共用数学目标；本文件只适配 verl 原生张量和注册接口。
"""

from local.vllm_compat import install_vllm_compat

install_vllm_compat()

from verl.trainer.ppo.core_algos import register_adv_est, register_policy_loss
from local.verl_runtime import grouped_advantages, loss_context, register_sync_trainer
from local.verl_logging import policy_statistics
from .task import group_advantages
from .loss import CLIP_HIGH, CLIP_LOW, gspo_loss


@register_adv_est("tutorial_gspo")
def advantages(token_level_rewards, response_mask, index, **kwargs):
    return grouped_advantages(
        token_level_rewards, response_mask, index, group_advantages
    )


@register_policy_loss("tutorial_gspo")
def policy_loss(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    loss_agg_mode="seq-mean-token-mean",
    config=None,
    rollout_is_weights=None,
):
    dp_size, original_sequences, _ = loss_context(config, rollout_is_weights)
    if loss_agg_mode != "seq-mean-token-mean":
        raise ValueError("GSPO keeps the original sequence denominator")
    # 裁剪宽度的唯一定义在 loss.py；verl.yaml 必须写同一个数值，否则拒绝启动，
    # 避免两个后端各写一份常量后漂移。
    clip_low, clip_high = float(config.clip_ratio_low), float(config.clip_ratio_high)
    if abs(clip_low - CLIP_LOW) > 1e-12 or abs(clip_high - CLIP_HIGH) > 1e-12:
        raise ValueError(
            f"verl.yaml 的 clip_ratio_low/high 必须等于 loss.py 的 "
            f"{CLIP_LOW}/{CLIP_HIGH}，实际为 {clip_low}/{clip_high}"
        )
    lengths = response_mask.sum(-1)
    if not bool(lengths.gt(0).all()):
        raise ValueError("Empty completions must not enter the GSPO objective")
    sequence_advantage = (advantages * response_mask).sum(-1) / lengths
    loss = gspo_loss(
        log_prob,
        old_log_prob,
        response_mask,
        sequence_advantage,
        normalization_sequences=original_sequences,
    )
    # 本轮原始回答全部保留：退化组目标为 0，仍计入完整批的分母。
    stats = policy_statistics(
        "gspo", log_prob, old_log_prob, advantages, response_mask, config
    )
    return loss * dp_size, stats


register_sync_trainer()
