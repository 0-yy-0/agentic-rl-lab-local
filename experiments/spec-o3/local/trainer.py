import json

from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from huggingface_hub import snapshot_download
from verl.trainer.ppo.v1 import register_trainer

from local.tool_verl import (
    ToolTrainer,
    copy_model_config,
    nondegenerate_group_mask,
    resolve_adapter_model,
    tool_loss_statistics,
)
from .metrics import rollout_metrics, training_metrics
from .verl_worker import StageActorWorker


@register_trainer("tool_spec_o3")
class SpecO3Trainer(ToolTrainer):
    """接入 Spec-o3 阶段初始化、轨迹指标、训练掩码和原生回调。"""

    chapter = "spec-o3"
    actor_worker_cls = StageActorWorker
    shared_tool_worker = False

    def __init__(self, config):
        """依次校验阶段状态、解析 adapter 和固定模型版本，再初始化训练器并回传配置。"""
        caller_config = config
        config = deepcopy(config)
        initial_state = config.tutorial.get("initial_optimizer_state")
        if initial_state:
            if config.trainer.resume_mode != "disable":
                raise ValueError("SFT 阶段初始化与整次 RL 续训分别运行，请只选择其中一个")
            folder = Path(initial_state).expanduser().resolve()
            state_config = json.loads((folder / "fsdp_config.json").read_text())
            world_size = config.trainer.n_gpus_per_node * config.trainer.nnodes
            if (
                state_config["FSDP_version"] != 2
                or state_config["world_size"] != world_size
                or config.actor_rollout_ref.actor.strategy != "fsdp2"
            ):
                raise ValueError("继承 SFT Adam 状态需要 FSDP2，并保持两阶段的 GPU 总数一致")
            adapter = folder / "adapter"
            adapter_config = json.loads((adapter / "adapter_config.json").read_text())
            configured = config.actor_rollout_ref.model.lora_adapter_path
            if configured and Path(configured).expanduser().resolve() != adapter:
                raise ValueError("请使用 initial_optimizer_state 同一目录中的 adapter")
            config.actor_rollout_ref.model.lora_adapter_path = str(adapter)
            config.actor_rollout_ref.model.lora_rank = adapter_config["r"]
            config.actor_rollout_ref.model.lora_alpha = adapter_config["lora_alpha"]
            config.tutorial.initial_optimizer_state = str(folder)
        adapter_config = resolve_adapter_model(config, use_adapter_base_model=True)
        model_path = config.actor_rollout_ref.model.path
        revision = config.tutorial.model_revision or adapter_config.get("revision") or "main"
        config.tutorial.model_revision = revision
        if revision != "main" and not Path(model_path).exists():
            config.actor_rollout_ref.model.path = snapshot_download(
                repo_id=model_path, revision=revision
            )
        # 继承基类的 False，避免通用元数据解析把 snapshot 改回 Hub 路径。
        super().__init__(config)
        copy_model_config(self.config, caller_config)
        caller_config.tutorial.model_revision = self.config.tutorial.model_revision
        self.chapter_epoch_end = False

    def summarize_rollouts(self, payloads, extras, uids, groups, reward_rows):
        """排除尾批填充行并汇总本章指标和 epoch 状态。"""
        real = [i for i, extra in enumerate(extras) if not extra.get("padding", False)]
        real_groups = defaultdict(list)
        for index, original_index in enumerate(real):
            real_groups[str(uids[original_index])].append(index)
        self.chapter_epoch = extras[real[0]]["epoch"]
        self.chapter_epoch_end = extras[real[0]].get("epoch_end", False)
        metrics = rollout_metrics(
            [payloads[i] for i in real],
            [float(reward_rows[i].sum()) for i in real],
            real_groups,
        )
        return metrics, None, None

    def training_mask(self, advantages, response_mask, uids):
        """返回保留非退化组全部动作的训练掩码，供基类写入 loss_mask。"""
        return nondegenerate_group_mask(advantages, response_mask, uids)

    def on_init_end(self):
        """先按需加载 SFT Adam 状态，再执行原生初始化结束回调。"""
        initial_state = self.config.tutorial.get("initial_optimizer_state")
        if initial_state:
            if self.config.trainer.resume_mode != "disable":
                raise ValueError("阶段初始化与整次 RL 续训分别运行，请只选择其中一个")
            self.actor_rollout_wg.load_stage_checkpoint(str(initial_state))
        super().on_init_end()

    def on_step_end(self):
        """在 epoch 末按需补存 checkpoint，再执行原生步骤结束回调。"""
        if self.chapter_epoch_end:
            frequency = self.config.trainer.save_freq
            already_saved = frequency > 0 and (
                self.global_steps == self.total_training_steps
                or self.global_steps % frequency == 0
            )
            if not already_saved:
                self._save_checkpoint()
        super().on_step_end()

    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        """在原生统计和章节汇总之后转换本章的损失、进度与耗时。"""
        super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
        metrics.update(training_metrics(
            tool_loss_statistics(metrics), self.chapter_metrics,
            step=global_steps, batch_seconds=self.chapter_batch_seconds,
            epoch=self.chapter_epoch, updates=self.updates,
        ))
