"""原生 verl 的章节 trainer：``tutorial_sync`` 的注册与生命周期改写。

对照 verl：本模块对应 ``verl/trainer/ppo/v1`` 的 ``PPOTrainerSync`` 及其
``register_trainer`` 注册点。``PPOTrainerSync`` 的工作管线（取数、rollout、actor
更新、保存）原样复用；这里只放本章为了对齐章节语义所必需的覆盖。
"""

from collections import Counter
from importlib import import_module

import torch

from local.verl_runtime import materialize_non_tensor_field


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
    single-driver path no process group is initialized and this reduces to
    `has_signal`.  The reduction carries one boolean only and does
    not alter rewards, masks, loss values, or the skip rule itself.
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
    import transfer_queue as tq
    from tensordict import TensorDict
    from verl.trainer.ppo.v1 import PPOTrainerSync, register_trainer

    # 在原生 worker 中注册章内采样。
    import_module("local.single_turn_agent")

    @register_trainer("tutorial_sync")
    class TutorialSync(PPOTrainerSync):
        def __init__(self, config):
            from copy import deepcopy

            from omegaconf import open_dict
            from local.vllm_compat import require_adapter_sync

            config = deepcopy(config)
            # Qwen3.5 输入输出共享基础权重，merge 会同时改掉输入嵌入。
            require_adapter_sync(config)
            with open_dict(config):
                # yaml 里的 tutorial_sync 用于选中本类；进入框架后走原生 sync 生命周期。
                config.trainer.v1.trainer_mode = "sync"
                rollout = config.actor_rollout_ref.rollout
                if rollout.max_model_len is None:
                    rollout.max_model_len = (
                        config.data.max_prompt_length + config.data.max_response_length
                    )
            super().__init__(config)

        def _init_dataloader(self):
            """按游标逐题取数：跨尾部继续取，不丢弃最后几题。"""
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
            # save_every=0 只关闭周期保存，训练结束仍保存最终模型。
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
            from local.verl_logging import groups_from_batch, chapter_metrics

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
            if "swanlab" in self.config.trainer.logger:
                import swanlab

                for key, value in list(metrics.items()):
                    if isinstance(value, str):
                        metrics[key] = swanlab.Text(value)

    _registered = True
