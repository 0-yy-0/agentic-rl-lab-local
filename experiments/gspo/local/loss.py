"""Native Torch GSPO objective, corresponding to the original chapter loss.py.

The leading dimension contains complete responses. Padding is excluded before
the sequence mean; the denominator comes from the rollout before filtering.
"""

from __future__ import annotations

import torch

# GSPO 序列比率的裁剪宽度唯一定义。Torch 侧直接使用这两个常量；verl 侧
# 由 verl.yaml 的 actor.clip_ratio_low/high 提供同值，verl_extensions.policy_loss
# 在两者不一致时拒绝启动，避免两个后端各写一份常量后漂移。
CLIP_LOW = 3e-4
CLIP_HIGH = 4e-4


def gspo_loss(
    current_logprobs: torch.Tensor,
    sampling_logprobs: torch.Tensor,
    response_mask: torch.Tensor,
    advantages: torch.Tensor,
    normalization_sequences: int,
) -> torch.Tensor:
    """Return this microbatch's contribution to the original rollout objective.

    Shapes are [responses, response_tokens], except advantages: [responses].
    Call backward on each microbatch contribution, then step once. Do not divide
    again by the microbatch count or by the number of surviving responses.

    裁剪宽度不接受外部传入，只取本模块的 CLIP_LOW/CLIP_HIGH。
    """
    if current_logprobs.ndim != 2 or current_logprobs.shape[0] == 0:
        raise ValueError("expected a nonempty [responses, tokens] tensor")
    if current_logprobs.shape != sampling_logprobs.shape:
        raise ValueError("current/sampling logprob shapes must match")
    if response_mask.shape != current_logprobs.shape:
        raise ValueError("response mask must match logprob shape")
    if advantages.shape != (current_logprobs.shape[0],):
        raise ValueError("expected one advantage per complete response")
    if normalization_sequences < current_logprobs.shape[0]:
        raise ValueError("denominator must retain the original response count")

    mask = response_mask.bool()
    lengths = mask.sum(dim=-1)
    if bool((lengths == 0).any()):
        raise ValueError("empty completions must not enter the objective")

    # Mask before reduction, so padded positions do not change sequence ratios.
    delta = (current_logprobs.float() - sampling_logprobs.detach().float()).masked_fill(
        ~mask, 0.0
    )
    sequence_ratio = torch.exp(delta.sum(dim=-1) / lengths)
    advantage = advantages.detach().float()
    unclipped = sequence_ratio * advantage
    clipped = sequence_ratio.clamp(1.0 - CLIP_LOW, 1.0 + CLIP_HIGH) * advantage
    return -torch.minimum(unclipped, clipped).sum() / normalization_sequences


def loss_for_batch(
    current_logprobs, samples, original_samples=None, *, normalization_sequences=None
):
    """整理完整序列；章内更新流程显式传入过滤前的分母。

    original_samples 保留旧调用的兼容性；两种来源同时提供时必须一致。
    """
    from torch.nn.utils.rnn import pad_sequence

    if normalization_sequences is None:
        if original_samples is None:
            raise ValueError("需要过滤前的 normalization_sequences")
        normalization_sequences = len(original_samples)
    elif original_samples is not None and normalization_sequences != len(
        original_samples
    ):
        raise ValueError("显式分母与原始 rollout 数量不一致")
    current = pad_sequence(current_logprobs, batch_first=True)
    old = pad_sequence(
        [
            torch.as_tensor(
                s.sampling_logprobs, device=current.device, dtype=current.dtype
            )
            for s in samples
        ],
        batch_first=True,
    )
    lengths = torch.tensor(
        [len(s.completion_tokens) for s in samples], device=current.device
    )
    mask = (
        torch.arange(current.shape[1], device=current.device)[None, :]
        < lengths[:, None]
    )
    advantage = current.new_tensor([s.advantage for s in samples])
    return gspo_loss(
        current, old, mask, advantage, normalization_sequences=normalization_sequences
    )
