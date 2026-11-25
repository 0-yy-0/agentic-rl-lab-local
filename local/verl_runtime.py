"""两章共用的原生 verl 接入；训练循环仍由固定版本的 PPOTrainerSync 执行。

这里只处理分组张量、FSDP 缩放、完整批检查与零信号跳过。
纯 Tensor 函数可在 CPU 检查；注册原生 trainer 时才加载 TransferQueue。
"""

from collections import Counter, defaultdict
from copy import deepcopy
from importlib import import_module

import torch

VERL_COMMIT = "cfacd76a0bdd4540346f99588d3ab35b07f4fe6f"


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


def sync_config(config):
    """工厂选择 tutorial_sync；进入原框架后仍使用其 sync 生命周期。"""
    from local.vllm_compat import require_adapter_sync

    config = deepcopy(config)
    require_adapter_sync(config)
    if not config.trainer.use_v1:
        raise ValueError("This extension supports the pinned v1 trainer only")
    if config.trainer.val_before_train or config.trainer.test_freq > 0:
        raise ValueError(
            "本章评测使用独立 eval 入口；请保持 val_before_train=false、test_freq=-1"
        )
    if (
        not isinstance(config.trainer.n_gpus_per_node, int)
        or config.trainer.n_gpus_per_node < 1
    ):
        raise ValueError("Explicitly set trainer.n_gpus_per_node to your GPU count")
    if (
        not isinstance(config.trainer.total_training_steps, int)
        or config.trainer.total_training_steps < 1
    ):
        raise ValueError(
            "Explicitly set trainer.total_training_steps to the experiment step count"
        )
    actor = config.actor_rollout_ref.actor
    if actor.strategy not in ("fsdp", "fsdp2"):
        raise ValueError(
            "These chapter losses support the pinned FSDP/FSDP2 path; other engines need their own scaling review"
        )
    if actor.policy_loss.loss_mode in (
        "tutorial_grpo_is",
        "tutorial_grpo_ppo",
    ) and actor.loss_agg_mode not in ("token-sum", "token-mean"):
        raise ValueError(
            "Explicitly set actor_rollout_ref.actor.loss_agg_mode=token-sum or token-mean"
        )
    if actor.policy_loss.loss_mode == "tutorial_grpo_ppo" and (
        actor.clip_ratio is None or not 0 < actor.clip_ratio < 1
    ):
        raise ValueError("Explicitly set actor.clip_ratio in (0, 1) for PPO")
    if actor.policy_loss.loss_mode == "tutorial_grpo_cispo":
        if (
            actor.loss_agg_mode != "token-sum"
            or not 0 <= actor.clip_ratio_low <= actor.clip_ratio_high
            or actor.clip_ratio_high <= 0
        ):
            raise ValueError(
                "CISPO uses token-sum and direct ratio clip bounds, e.g. low=0 high=4"
            )
    if actor.use_dynamic_bsz or actor.use_prefix_grouper:
        raise ValueError(
            "Chapter diagnostics use fixed-size microbatches with one response per row"
        )
    config.trainer.v1.trainer_mode = "sync"
    # 零优势跳过只对这两章的纯策略目标成立；增加 KL/entropy 就改变了目标。
    if (
        actor.use_kl_loss
        or actor.entropy_coeff != 0
        or config.algorithm.use_kl_in_reward
    ):
        raise ValueError("These comparison recipes disable KL and entropy objectives")
    correction = config.algorithm.rollout_correction
    if (
        not correction.bypass_mode
        or correction.rollout_is is not None
        or correction.rollout_rs is not None
    ):
        raise ValueError(
            "Keep rollout logprobs as old logprobs, without extra rollout correction"
        )
    if config.algorithm.filter_groups.enable:
        raise ValueError(
            "These chapters use fixed sampling; dynamic filtering/refill is a separate recipe"
        )
    if config.actor_rollout_ref.actor.ppo_epochs != 1:
        raise ValueError("The tutorial performs one optimizer update per rollout")
    if (
        config.actor_rollout_ref.actor.ppo_mini_batch_size
        != config.data.train_batch_size
    ):
        raise ValueError("One PPO minibatch must contain the complete logical rollout")
    if (
        config.algorithm.adv_estimator == "tutorial_gspo"
        and config.data.train_batch_size * config.actor_rollout_ref.rollout.n > 128
    ):
        raise ValueError("按原 GSPO 参数约束：每轮题数 × 每题回答数 <= 128")
    rollout = config.actor_rollout_ref.rollout
    if rollout.temperature < 0 or not 0 < rollout.top_p <= 1:
        raise ValueError("temperature 必须非负，top_p 必须在 (0, 1] 内")
    if rollout.logprobs_mode != "raw_logprobs":
        raise ValueError("本地目标使用 raw_logprobs；采样过滤与训练 logprob 分开配置")
    prompt_limit, response_limit = (
        config.data.max_prompt_length,
        config.data.max_response_length,
    )
    if any(
        type(limit) is not int or limit < 1 for limit in (prompt_limit, response_limit)
    ):
        raise ValueError("max_prompt_length 和 max_response_length 必须是正整数")
    # vLLM 默认使用基座的完整上下文；这里按本章单轮长度校验服务的缓存预算。
    # 显式设置更小的值会使 vLLM 截短 max_tokens，从而改变章节实验。
    context_limit = prompt_limit + response_limit
    if rollout.max_model_len is None:
        rollout.max_model_len = context_limit
    elif (
        type(rollout.max_model_len) is not int or rollout.max_model_len < context_limit
    ):
        raise ValueError(
            f"rollout.max_model_len 必须至少为 max_prompt_length + max_response_length = {context_limit}"
        )
    return config


def active_loss_mask(advantages, response_mask):
    """Out-of-place: never alter response_mask (token alignment depends on it)."""
    if response_mask.is_nested:
        rows = [
            mask * adv.ne(0).to(mask.dtype)
            for adv, mask in zip(
                advantages.unbind(), response_mask.unbind(), strict=True
            )
        ]
        return torch.nested.nested_tensor(
            rows,
            layout=response_mask.layout,
            dtype=response_mask.dtype,
            device=response_mask.device,
        )
    return response_mask * advantages.ne(0).to(response_mask.dtype)


def has_signal(advantages):
    values = advantages.values() if advantages.is_nested else advantages
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite advantages")
    return bool(values.ne(0).any())


def globally_has_signal(advantages):
    """Agree on a skip before any distributed actor rank enters backward.

    A rank with no locally active completion still has to participate when a
    peer has signal; otherwise FSDP collectives diverge.  In the ordinary
    single-driver path no process group is initialized and this is exactly the
    original local predicate.  The reduction carries one boolean only and
    does not alter rewards, masks, loss values, or the upstream skip rule.
    """
    local = has_signal(advantages)
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return local
    flag = torch.tensor(int(local), dtype=torch.int32, device=(
        advantages.values().device if advantages.is_nested else advantages.device
    ))
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
    return bool(flag.item())


_registered = False


def register_sync_trainer():
    """Register once, even if both chapter modules are imported in one process."""
    global _registered
    if _registered:
        return
    from local.fsdp_compat import install_fsdp2_compat

    # Ray / vLLM 子进程也经章节 external module 进入；在 actor 建立前生效。
    install_fsdp2_compat()
    import transfer_queue as tq
    from tensordict import TensorDict
    from verl.trainer.ppo.v1 import PPOTrainerSync, register_trainer

    # 在原生 worker 中注册章内采样。
    import_module("local.single_turn_agent")

    @register_trainer("tutorial_sync")
    class TutorialSync(PPOTrainerSync):
        def __init__(self, config):
            super().__init__(sync_config(config))

        def _init_dataloader(self):
            """原游标逐题取数：跨尾部继续取，不丢弃最后几题。"""
            import math
            from omegaconf import open_dict

            super()._init_dataloader()
            self._tutorial_prompt_batch_size = self.config.data.train_batch_size
            self._tutorial_dataset_size = len(self.train_dataset)
            if self._tutorial_dataset_size < 1:
                raise ValueError("训练数据为空")
            self.steps_per_epoch = max(
                1,
                math.ceil(
                    self._tutorial_dataset_size / self._tutorial_prompt_batch_size
                ),
            )
            if self.config.get("tutorial_all_data", False):
                actor = self.config.actor_rollout_ref.actor
                world = self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes
                sequence_parallel = int(actor.get("ulysses_sequence_parallel_size", 1))
                physical_batch = (
                    world // sequence_parallel
                ) * actor.ppo_micro_batch_size_per_gpu
                tail_prompts = (
                    self._tutorial_dataset_size % self._tutorial_prompt_batch_size
                    or self._tutorial_prompt_batch_size
                )
                tail_responses = tail_prompts * self.config.actor_rollout_ref.rollout.n
                if tail_responses % physical_batch:
                    raise ValueError(
                        f"all-data 尾批有 {tail_responses} 条回答，需能整除 DP 卡数 × microbatch={physical_batch}；"
                        "请减少卡数或 microbatch，保留原实验的题数与回答数。"
                    )
            with open_dict(self.config):
                if self.config.trainer.project_name is None:
                    script = self.train_dataset[0]["extra_info"]["source_script"]
                    self.config.trainer.project_name = (
                        "agentic-rl-lab-grpo-tashan"
                        if script == "03-grpo.py"
                        else "agentic-rl-lab-grpo"
                    )
                if self.config.get("tutorial_all_data", False):
                    if self.config.algorithm.adv_estimator != "tutorial_grpo":
                        raise ValueError("all-data 对应原 GRPO 的单遍训练选项")
                    self.total_training_steps = self.steps_per_epoch
                    self.config.trainer.total_training_steps = self.total_training_steps
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = (
                        self.total_training_steps
                    )
                self.config.trainer.total_epochs = max(
                    self.config.trainer.total_epochs,
                    math.ceil(self.total_training_steps / self.steps_per_epoch) + 1,
                )

        def _next_train_batch(self, num_prompts=None):
            from tensordict import NonTensorStack

            batch = super()._next_train_batch(num_prompts)
            # 使用本轮题目序号；数据集尾部回绕时仍从本轮第 0 题计算 seed。
            batch["tutorial_group_index"] = NonTensorStack.from_list(
                list(range(len(batch)))
            )
            return batch

        def on_step_end(self):
            super().on_step_end()
            # 原章 save_every=0 只关闭周期保存，训练结束仍保存最终模型。
            if (
                self.global_steps == self.total_training_steps
                and self.config.trainer.save_freq <= 0
            ):
                self._save_checkpoint()

        def on_step_begin(self):
            super().on_step_begin()
            if self.config.get("tutorial_all_data", False):
                from omegaconf import open_dict

                consumed = (self.global_steps - 1) * self._tutorial_prompt_batch_size
                prompts = min(
                    self._tutorial_prompt_batch_size,
                    self._tutorial_dataset_size - consumed,
                )
                if prompts < 1:
                    raise RuntimeError("all-data 游标超出本轮数据集")
                with open_dict(self.config):
                    self.config.data.train_batch_size = prompts
                    self.config.actor_rollout_ref.actor.ppo_mini_batch_size = prompts

        def on_train_begin(self):
            import json
            from pathlib import Path
            from omegaconf import OmegaConf

            super().on_train_begin()
            folder = Path(self.config.trainer.default_local_dir)
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "metrics.jsonl").exists():
                raise FileExistsError(
                    f"本次实验请使用新的 trainer.default_local_dir：{folder}"
                )
            (folder / "run_config.json").write_text(
                json.dumps(
                    OmegaConf.to_container(self.config, resolve=True),
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

        def _update_actor(self, batch, metrics):
            # 保留原始完整 rollout；GSPO 的退化组仍计入序列分母。
            n = self.config.actor_rollout_ref.rollout.n
            expected = self.config.data.train_batch_size * n
            if len(batch.keys) != expected or any(
                tag.get("is_padding", False) for tag in batch.tags
            ):
                raise ValueError(
                    "Require one complete logical batch; partial/padded batches need a separate recipe"
                )
            data = tq.kv_batch_get(
                keys=batch.keys,
                partition_id=batch.partition_id,
                select_fields=["advantages", "response_mask", "uid"],
            )
            counts = Counter(materialize_non_tensor_field(data["uid"], field="uid"))
            if len(counts) != self.config.data.train_batch_size or any(
                count != n for count in counts.values()
            ):
                raise ValueError(
                    "Incomplete prompt groups; do not refill or silently change the denominator"
                )
            if not globally_has_signal(data["advantages"]):
                metrics["tutorial/skipped_zero_signal"] = 1
                return batch  # Do not call Adam or its scheduler, even with zero loss.
            actor = self.config.actor_rollout_ref.actor
            if actor.loss_agg_mode == "token-mean":
                # GRPO 只将有效组计入 token 分母，但不破坏原生 token 对齐 mask。
                fields = TensorDict(
                    {
                        "loss_mask": active_loss_mask(
                            data["advantages"], data["response_mask"]
                        )
                    },
                    batch_size=len(batch.keys),
                )
                batch = tq.kv_batch_put(
                    keys=batch.keys, partition_id=batch.partition_id, fields=fields
                )
            metrics["tutorial/skipped_zero_signal"] = 0
            rollout = self.config.actor_rollout_ref.rollout
            sampling_temperature = rollout.temperature
            try:
                # v1 把此字段作为 actor logprob 的温度；本地 loss 使用未经温度缩放的模型概率。
                # 采样的 temperature/top-p/top-k 已由 AgentLoop 单独传入 vLLM。
                rollout.temperature = 1.0
                return super()._update_actor(batch, metrics)
            finally:
                rollout.temperature = sampling_temperature

        def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
            from pathlib import Path
            from local.verl_logging import (
                groups_from_batch,
                chapter_metrics,
                write_metrics,
            )

            super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
            fields = [
                "uid",
                "prompts",
                "responses",
                "response_mask",
                "rollout_log_probs",
                "advantages",
                "rm_scores",
                "extra_fields",
            ]
            data = tq.kv_batch_get(
                keys=batch.keys, partition_id=batch.partition_id, select_fields=fields
            )
            groups = groups_from_batch(data, self.tokenizer)
            chapter = self.config.algorithm.adv_estimator.removeprefix("tutorial_")
            metrics.update(
                chapter_metrics(
                    chapter,
                    groups,
                    metrics,
                    self.config,
                    global_step=global_steps,
                    step_seconds=timing_raw["step"],
                )
            )
            if self.config.get("tutorial_all_data", False):
                metrics["train/data_cursor_consumed"] = min(
                    global_steps * self._tutorial_prompt_batch_size,
                    self._tutorial_dataset_size,
                )
            # 分子已经转换为章内可读指标，通信层的中间统计量到此即可释放。
            for key in list(metrics):
                if key.startswith("actor/tutorial_stats/"):
                    metrics.pop(key)
            folder = self.config.trainer.default_local_dir
            if global_steps == self.total_training_steps or (
                self.config.trainer.save_freq > 0
                and global_steps % self.config.trainer.save_freq == 0
            ):
                metrics["save/checkpoint/state_path"] = str(
                    Path(folder) / f"global_step_{global_steps}"
                )
                metrics["backend/verl/actor_checkpoint_path"] = str(
                    Path(folder) / f"global_step_{global_steps}" / "actor"
                )
            write_metrics(folder, metrics, step=global_steps - 1)
            if "swanlab" in self.config.trainer.logger:
                import swanlab

                for key, value in list(metrics.items()):
                    if isinstance(value, str):
                        metrics[key] = swanlab.Text(value)

    _registered = True
