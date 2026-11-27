"""GSPO 本章任务；Torch 与 verl 两个后端共用。"""

from collections import defaultdict
from dataclasses import dataclass
import math
from pathlib import Path

import torch

from local.types import Example, Sample

CHAPTER_DIR = Path(__file__).resolve().parents[1]
QUESTION_SUFFIX = (
    "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
)
DEFAULT_LORA_TARGETS = (
    "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,"
    "in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj"
)


@dataclass
class RolloutSample(Sample):
    """本章的 rollout 记录：在共享 Sample 之上带 score_answer 的奖励字段。

    指标需要 base_reward / correct / valid_format，训练侧还需要知道该条回答
    是否属于可用且非退化的组（trainable）；这些字段由 ``experiments/gspo/reward.py`` 的判分与分组
    直接给出，不在章内重新推导。
    """

    base_reward: float | None = None
    correct: bool | None = None
    valid_format: bool | None = None
    trainable: bool = True


def prompt_messages(question):
    return [{"role": "user", "content": question.strip() + QUESTION_SUFFIX}]


def score_response(text, answer, completion_tokens=None):
    return score_response_details(text, answer, completion_tokens).shaped_reward


def score_response_details(text, answer, completion_tokens=None):
    from experiments.gspo.reward import score_answer

    return score_answer(text, answer, completion_tokens=completion_tokens or 0)


def group_advantages(rewards):
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    variance = (
        sum((reward - mean) ** 2 for reward in rewards) / (len(rewards) - 1)
        if len(rewards) > 1
        else 0.0
    )
    std = math.sqrt(variance)  # N−1 样本标准差。
    return (
        [(reward - mean) / (std + 1e-8) for reward in rewards]
        if std
        else [0.0] * len(rewards)
    )


def grouped_advantages(token_level_rewards, response_mask, index, group_fn):
    """逐组套用本章公式，再把组优势广播到每条回答的有效 token 上。"""
    # 与 verl `compute_grpo_outcome_advantage` 同签名，区别是本章除 N−1 样本标准差。
    scores = token_level_rewards.detach().sum(-1).tolist()
    groups = defaultdict(list)
    for row, uid in enumerate(index):
        groups[uid].append(row)
    values = torch.zeros_like(token_level_rewards)
    for rows in groups.values():
        if len(rows) < 2:
            raise ValueError("Incomplete response group: at least two answers required")
        for row, advantage in zip(
            rows, group_fn([scores[i] for i in rows]), strict=True
        ):
            values[row] = advantage
    values = values * response_mask
    return values, values.clone()


def load_examples(args):
    from experiments.gspo.data import shuffled_examples

    rows = shuffled_examples(args.data, args.seed)
    if getattr(args, "max_train_samples", 0):
        rows = rows[: args.max_train_samples]
    return [Example(row.id, row.question, row.answer) for row in rows]


def iter_batches(args, examples=None):
    from experiments.gspo.data import ExampleCursor

    cursor = ExampleCursor(load_examples(args) if examples is None else examples)
    for _ in range(args.max_steps):
        yield cursor.take(args.groups_per_step)


def rollout_seed(args, step, index):
    return args.seed + step * args.groups_per_step + index


def stop_token_ids(tokenizer):
    marker = tokenizer.eos_token or "<|im_end|>"  # 与 GRPO 的两种 stop 去重不同。
    ids = tokenizer.encode(marker, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError("本例需要单 token 的 chat 停止符")
    return [int(ids[0])]
