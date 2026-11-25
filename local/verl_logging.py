"""把原生 verl 张量转换为本章监控量，沿用框架的 SwanLab logger。"""

from collections import defaultdict
from importlib import import_module
import json
import math
from pathlib import Path

from local.types import Sample
from local.verl_runtime import materialize_non_tensor_field


def policy_statistics(chapter, current, old, advantages, mask, config):
    """固定大小的物理批先累加分子，再交给原生 MEAN 聚合恢复全批和。"""
    mask = mask.bool()
    micro_size = current.shape[0]
    info = config.global_batch_info
    total, dp = int(info["global_batch_size"]), int(info["dp_size"])
    if config.use_dynamic_bsz or micro_size != config.ppo_micro_batch_size_per_gpu:
        raise ValueError("诊断量使用固定大小的 ppo_micro_batch_size_per_gpu")
    if total % (dp * micro_size):
        raise ValueError("完整回答数必须能被 DP 卡数 × 每卡 microbatch 整除")
    samples, values = [], []
    for index, selected in enumerate(mask):
        count = int(selected.sum())
        if count == 0:
            raise ValueError("每条 completion 至少需要一个有效 token")
        advantage = advantages[index, selected].detach()
        if not bool((advantage == advantage[0]).all()):
            raise ValueError("本章的单轮回答使用同一个 sequence advantage")
        # 指标公式读取 token 数与 logprob；真实文本在 driver 的完整批中统计。
        samples.append(
            Sample(
                str(index),
                [0],
                [0] * count,
                old[index, selected].detach(),
                reward=0.0,
                advantage=float(advantage[0]),
            )
        )
        values.append(current[index, selected])
    chapter_metrics = import_module(f"experiments.{chapter}.local.metrics")
    stats = chapter_metrics.loss_statistics(
        values,
        samples,
        clip_low=config.clip_ratio_low,
        clip_high=config.clip_ratio_high,
    )
    # 原生 pg_metrics 对 microbatch 与 DP rank 求均值。静态完整分批时，
    # total / micro_size = microbatch 数 × DP 数，恰好把该均值还原为总和。
    return {
        f"tutorial_stats/{key}": value * total / micro_size
        for key, value in stats.items()
    }


def groups_from_batch(data, tokenizer):
    """读取原生未填充的 jagged prompt；dense 输入可提供 prompt_attention_mask。"""
    groups = defaultdict(list)
    uids = materialize_non_tensor_field(data["uid"], field="uid")
    extras = materialize_non_tensor_field(data["extra_fields"], field="extra_fields")
    for index, uid in enumerate(uids):
        mask = data["response_mask"][index].bool()
        tokens = data["responses"][index][mask].tolist()
        if not tokens:
            raise ValueError("监控需要非空 completion")
        advantage = data["advantages"][index][mask]
        details = extras[index].get("reward_extra_info", {})
        prompt = data["prompts"][index]
        prompt_masks = data.get("prompt_attention_mask")
        if prompt_masks is not None:
            prompt = prompt[prompt_masks[index].bool()]
        sample = Sample(
            str(uid),
            prompt.tolist(),
            tokens,
            data["rollout_log_probs"][index][mask].detach().cpu().tolist(),
            reward=float(data["rm_scores"][index].sum()),
            advantage=float(advantage[0]),
            text=tokenizer.decode(tokens, skip_special_tokens=False),
            base_reward=details.get("base_reward"),
            correct=details.get("correct"),
            valid_format=details.get("valid_format"),
        )
        groups[str(uid)].append(sample)
    return list(groups.values())


def chapter_metrics(
    chapter, groups, native_metrics, config, *, global_step, step_seconds
):
    """将全批统计量还原为原章同名指标，并保留执行栈的原生指标。"""
    module = import_module(f"experiments.{chapter}.local.metrics")
    samples = [sample for group in groups for sample in group]
    active = [sample for sample in samples if sample.advantage != 0.0]
    result = module.rollout_metrics(
        groups, data_cursor_consumed=global_step * config.data.train_batch_size
    )
    result.update(
        {
            "tutorial/step": global_step - 1,
            "train/update_skipped": float(not active),
            "train/learning_rate": config.actor_rollout_ref.actor.optim.lr,
            "time/step_seconds": float(step_seconds),
        }
    )
    actor = config.actor_rollout_ref.actor
    prefix = "actor/tutorial_stats/"
    stats = {
        key[len(prefix) :]: float(value)
        for key, value in native_metrics.items()
        if key.startswith(prefix)
    }
    if stats and active:
        if chapter == "gspo":
            result.update(
                module.loss_metrics(
                    stats,
                    normalization_sequences=len(samples),
                    normalization_tokens=sum(len(s.completion_tokens) for s in samples),
                )
            )
        elif actor.policy_loss.loss_mode == "tutorial_grpo_cispo":
            stats["datum_tokens"] = sum(
                len(s.prompt_tokens) - 1 + len(s.completion_tokens) for s in active
            )
            result.update(
                module.loss_metrics(
                    stats,
                    clip_low=actor.clip_ratio_low,
                    clip_high=actor.clip_ratio_high,
                )
            )
    # 原生 worker 的目标值按原生名称保留，同时给出易于跨运行方式查找的执行字段。
    for key in ("actor/actor/pg_loss", "actor/pg_loss"):
        if key in native_metrics:
            result["backend/verl/policy_loss"] = float(native_metrics[key])
            break
    return result


def write_metrics(folder, metrics, *, step):
    """SwanLab 同步的数据同时写入本地 JSONL；文本路径保持普通字符串。"""
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    serializable = {}
    for key, value in metrics.items():
        if hasattr(value, "item"):
            value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            value = None
        if isinstance(value, (int, float, str, bool)) or value is None:
            serializable[key] = value
    with (path / "metrics.jsonl").open("a", encoding="utf-8") as output:
        output.write(
            json.dumps(
                {"step": step, **serializable}, ensure_ascii=False, allow_nan=False
            )
            + "\n"
        )
