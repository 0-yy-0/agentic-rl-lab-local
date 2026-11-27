"""各章共用的原生 verl 算法适配：组优势、损失上下文与 reward hook。

这里只做主目标计算要用的东西；trainer 注册在 ``local/verl_trainer.py``。
纯 Tensor 函数可在 CPU 检查，导入本模块不需要 TransferQueue 或 verl。
"""

from collections import defaultdict
from importlib import import_module

import torch


def materialize_non_tensor_field(value, *, field):
    """将 TransferQueue 的非张量批字段按原顺序实体化为普通列表。"""
    if isinstance(value, (str, bytes, dict)):
        raise TypeError(f"TransferQueue field {field!r} must be batch-aligned")
    try:
        return list(value)
    except TypeError as error:
        raise TypeError(
            f"TransferQueue field {field!r} must be iterable, got {type(value).__name__}"
        ) from error


def grouped_advantages(token_level_rewards, response_mask, index, group_fn):
    """Use the chapter's group formula, then broadcast over completion tokens."""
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


def loss_context(config, rollout_is_weights):
    # worker 已提供完整逻辑批的信息；物理 microbatch 不再自算分母。
    if rollout_is_weights is not None:
        raise ValueError("This recipe does not add an extra rollout IS correction")
    info = config.global_batch_info
    return (
        int(info["dp_size"]),
        int(info["global_batch_size"]),
        int(info["batch_num_tokens"]),
    )


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    """原生 reward hook，同时保留 SwanLab 所需的准确率和格式字段。"""
    chapter = {"tutorial_grpo": "grpo", "tutorial_gspo": "gspo"}[data_source]
    task = import_module(f"experiments.{chapter}.local.task")
    if chapter == "gspo":
        result = task.score_response_details(solution_str, str(ground_truth))
        return dict(
            score=result.shaped_reward,
            base_reward=result.base_reward,
            correct=result.correct,
            valid_format=result.valid_format,
        )
    return task.score_response(solution_str, str(ground_truth))
