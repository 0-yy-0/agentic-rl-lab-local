"""本章的原生 verl 优势与损失注册。"""

from local.vllm_compat import install_vllm_compat

install_vllm_compat()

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
