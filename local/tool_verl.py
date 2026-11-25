"""工具轨迹与原生 verl AgentLoop、算法注册点之间的小接口。

原章负责环境和奖励；vLLM、FSDP、权重同步与更新周期由 verl 管理。
"""

import asyncio
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from types import FunctionType, SimpleNamespace
from threading import BoundedSemaphore
from time import perf_counter
from uuid import uuid4

_TOOL_CLIENTS = {}


class SharedTool:
    """一轮内的轨迹共用原工具客户端及并发预算；异常也会释放执行名额。"""

    def __init__(self, client, concurrency=None):
        self.client = client
        self.scope = uuid4().hex
        self.gate = BoundedSemaphore(concurrency) if concurrency is not None else None

    def __getattr__(self, name):
        return getattr(self.client, name)

    def _call(self, name, *args, **kwargs):
        from contextlib import nullcontext

        with self.gate if self.gate is not None else nullcontext():
            return getattr(self.client, name)(*args, **kwargs)

    def search(self, *args, **kwargs):
        return self._call("search", *args, **kwargs)

    def execute(self, *args, **kwargs):
        return self._call("execute", *args, **kwargs)


def shared_tool(chapter, config, factory, *, concurrency=None):
    """单个 AgentLoop worker 中复用客户端，保留原章全批限流与累计统计。"""
    from omegaconf import OmegaConf

    settings = OmegaConf.to_container(config.tutorial, resolve=True)
    key = (
        chapter,
        str(config.trainer.default_local_dir),
        json.dumps(settings, sort_keys=True),
    )
    if key not in _TOOL_CLIENTS:
        _TOOL_CLIENTS[key] = SharedTool(factory(), concurrency)
    return _TOOL_CLIENTS[key]


def cumulative_tool_stats(extras, snapshots):
    """同一客户端的快照只计一次；跨轮保留原章累计计数，避免按轨迹重复相加。"""
    for extra in extras:
        scope = extra["tool_stats_scope"]
        previous = snapshots.setdefault(scope, {})
        for key, value in extra["tool_stats"].items():
            previous[key] = (
                max(previous.get(key, 0), value)
                if isinstance(value, (int, float))
                else value
            )
    totals = {}
    for snapshot in snapshots.values():
        for key, value in snapshot.items():
            totals[key] = (
                totals.get(key, 0) + value if isinstance(value, (int, float)) else value
            )
    return totals


def indexed_rollout(function, consume_name, *, question, branch):
    """单轨迹 AgentLoop 保留原批次编号，工具 call_id 也使用原来的题号和分支号。

    只给本次调用绑定消费函数；原 rollout 的代码和模块全局变量保持原样，
    并发轨迹不会相互覆盖编号。
    """
    consume = function.__globals__[consume_name]

    def indexed_consume(trajectory, *args, **kwargs):
        trajectory.question_index, trajectory.group_index = question, branch
        return consume(trajectory, *args, **kwargs)

    return FunctionType(
        function.__code__,
        {**function.__globals__, consume_name: indexed_consume},
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )


def original_trajectory_order(extras, group_size):
    """异步完成和负载均衡会重排原生批次；裁判恢复原问题、候选顺序。"""
    groups = defaultdict(list)
    for extra in extras:
        groups[int(extra["question_index"])].append(int(extra["group_index"]))
    if sorted(groups) != list(range(len(groups))) or any(
        sorted(branches) != list(range(group_size)) for branches in groups.values()
    ):
        raise ValueError("原章需要连续问题编号及每题完整、唯一的候选编号")
    return sorted(
        range(len(extras)),
        key=lambda i: (extras[i]["question_index"], extras[i]["group_index"]),
    )


@contextmanager
def raw_policy_temperature(config):
    """生成温度属于采样器；原章训练使用未经温度缩放的模型 logprob。"""
    rollout = config.actor_rollout_ref.rollout
    temperature = rollout.temperature
    rollout.temperature = 1.0
    try:
        yield
    finally:
        rollout.temperature = temperature


def model_input_parts(model_input, tokenizer):
    """保留图文 chunk 的原始 token 对齐，返回 vLLM 所需的图片对象。"""
    from PIL import Image

    ids, images = [], []
    for chunk in model_input.chunks:
        if hasattr(chunk, "tokens"):
            ids.extend(chunk.tokens)
        else:
            image = Image.open(BytesIO(chunk.data)).convert("RGB")
            images.append(image)
            ids.extend(
                [tokenizer.convert_tokens_to_ids("<|image_pad|>")]
                * chunk.expected_tokens
            )
    return ids, images


class VerlSampler:
    """原 rollout 的 sample_async 调用转交给 verl LLMServerClient。"""

    def __init__(self, server, tokenizer, *, seed_offsets=(0, 0), text_fallback=False):
        self.server, self.tokenizer = server, tokenizer
        self.loop = asyncio.get_running_loop()
        self.seed_offsets = seed_offsets
        self.calls = 0
        self.text_fallback = text_fallback
        self.extra_fields = {}

    async def sample_async(
        self, *, prompt, num_samples, sampling_params, return_text=False, **kwargs
    ):
        ids, images = model_input_parts(prompt, self.tokenizer)
        params = {
            name: getattr(sampling_params, name)
            for name in ("max_tokens", "temperature", "top_p", "top_k", "seed")
            if getattr(sampling_params, name, None) is not None
        }
        params["logprobs"] = True
        if "seed" in params:
            params["seed"] += self.seed_offsets[0 if self.calls == 0 else 1]
        self.calls += 1
        stops = getattr(sampling_params, "stop", None) or []
        if isinstance(stops, str):
            stops = [stops]
        strings = [value for value in stops if isinstance(value, str)]
        integers = [value for value in stops if isinstance(value, int)]
        if strings:
            params.update(stop=strings, include_stop_str_in_output=True)
        if integers:
            params["stop_token_ids"] = integers

        async def generate(index):
            chosen = dict(params)
            if "seed" in chosen:
                chosen["seed"] += index
            result = await self.server.generate(
                uuid4().hex,
                prompt_ids=ids,
                sampling_params=chosen,
                image_data=images or None,
            )
            for key, value in result.extra_fields.items():
                if key == "min_global_steps":
                    value = min(self.extra_fields.get(key, value), value)
                elif key == "max_global_steps":
                    value = max(self.extra_fields.get(key, value), value)
                self.extra_fields[key] = value
            if result.log_probs is None or len(result.token_ids) != len(
                result.log_probs
            ):
                raise ValueError("vLLM 必须返回与生成 token 对齐的 raw logprob")
            return SimpleNamespace(
                tokens=result.token_ids,
                logprobs=result.log_probs,
                text=(
                    None
                    if self.text_fallback
                    else self.tokenizer.decode(
                        result.token_ids, skip_special_tokens=False
                    )
                ),
                stop_reason=result.stop_reason,
            )

        async def generate_all():
            return SimpleNamespace(
                sequences=await asyncio.gather(
                    *(generate(i) for i in range(num_samples))
                )
            )

        # Search-R1 的同步状态机在线程中运行；Ray/vLLM 请求仍回到原事件循环。
        if asyncio.get_running_loop() is self.loop:
            return await generate_all()
        future = asyncio.run_coroutine_threadsafe(generate_all(), self.loop)
        return await asyncio.wrap_future(future)


def turn_output(trajectory):
    """Search-R1/ReTool 的前缀扩展 turns 转成 AgentLoop 的 response_mask。"""
    if not trajectory.turns:
        raise ValueError("工具轨迹没有 assistant turn")
    prompt = trajectory.turns[0].prompt_tokens
    full, masks, logprobs = list(prompt), [0] * len(prompt), [0.0] * len(prompt)
    for turn in trajectory.turns:
        if turn.prompt_tokens[: len(full)] != full:
            raise ValueError("工具返回没有保持原轨迹 token 前缀")
        observation = turn.prompt_tokens[len(full) :]
        full.extend(observation)
        masks.extend([0] * len(observation))
        logprobs.extend([0.0] * len(observation))
        full.extend(turn.completion_tokens)
        masks.extend([1] * len(turn.completion_tokens))
        logprobs.extend(turn.logprobs)
    return prompt, full[len(prompt) :], masks[len(prompt) :], logprobs[len(prompt) :]


def restore_trajectory(payload, chapter=None):
    data = dict(payload)
    if chapter == "tournament-grpo":
        from local.upstream import load_module

        rollout = load_module(chapter, "rollout.py")
        data["example"] = rollout.ResearchExample(**data["example"])
        data["tool_calls"] = [rollout.ToolCall(**call) for call in data["tool_calls"]]
        return rollout.Trajectory(**data)
    if "example" in data:
        data["example"] = SimpleNamespace(**data["example"])
    if "turns" in data:
        data["turns"] = [SimpleNamespace(**turn) for turn in data["turns"]]
    if "tool_calls" in data:
        data["tool_calls"] = [SimpleNamespace(**call) for call in data["tool_calls"]]
    return SimpleNamespace(**data)


def raw_stats(stats):
    from contextlib import nullcontext

    with getattr(stats, "_lock", None) or nullcontext():
        return {
            name: value
            for name, value in vars(stats).items()
            if not name.startswith("_")
        }


def nondegenerate_group_mask(advantages, response_mask, uids):
    """保留非退化组的全部动作；组内恰好零优势的轨迹仍进入 token 分母。"""
    import torch

    active = defaultdict(bool)
    rows = list(zip(advantages.unbind(), response_mask.unbind(), strict=True))
    for uid, (advantage, _) in zip(uids, rows, strict=True):
        active[str(uid)] |= bool(advantage.ne(0).any())
    masks = [
        mask if active[str(uid)] else torch.zeros_like(mask)
        for uid, (_, mask) in zip(uids, rows, strict=True)
    ]
    if response_mask.is_nested:
        return torch.nested.as_nested_tensor(masks, layout=response_mask.layout)
    return torch.stack(masks)


def tool_loss(kind, old_log_prob, log_prob, advantages, response_mask, config):
    """完整逻辑批分母由 FSDP worker 传入，microbatch 只改变执行大小。"""
    import torch

    info = config.global_batch_info
    total, dp = int(info["global_batch_size"]), int(info["dp_size"])
    mask = response_mask.bool()
    current, old, advantage = log_prob[mask], old_log_prob[mask], advantages[mask]
    if kind == "tournament-grpo":
        old = current.detach()
    delta = current - old
    ratio = delta.clamp(-20, 20).exp() if kind == "tournament-grpo" else delta.exp()
    per_token = -ratio * advantage
    stats = {}
    if kind in {"retool", "spec-o3", "tournament-grpo"}:
        low, high = (
            (0.8, 1.28)
            if kind == "retool"
            else (1 - config.clip_ratio, 1 + config.clip_ratio)
        )
        clipped_loss = -ratio.clamp(low, high) * advantage
        clipped = torch.maximum(per_token, clipped_loss)
        if kind == "tournament-grpo":
            dual = -3 * advantage
            per_token = torch.where(
                advantage < 0, torch.minimum(dual, clipped), clipped
            )
            stats.update(
                clipfrac_count=float((clipped_loss > -ratio * advantage).float().sum()),
                clipfrac_lower_count=float(
                    ((clipped > dual) & (advantage < 0)).float().sum()
                ),
                kl_sum=float(-delta.detach().sum()),
            )
        else:
            per_token = clipped
    numerator = per_token.sum()
    denominator = (
        total if kind in {"search-r1", "retool"} else int(info["batch_num_tokens"])
    )
    if denominator <= 0:
        raise ValueError("损失分母需要大于零")
    stats.update(
        loss_numerator=float(numerator.detach()), action_tokens=float(mask.sum())
    )
    # 原生框架对固定 microbatch 和 DP 的诊断量求均值；恢复成全批分子。
    micro = log_prob.shape[0]
    if config.use_dynamic_bsz or total % (dp * micro):
        raise ValueError("本章诊断量使用能整除完整 rollout 的固定 microbatch")
    statistics = {
        f"tutorial_tool/{key}": value * total / micro for key, value in stats.items()
    }
    return numerator * dp / denominator, statistics


def register_tool_trainer(chapter, *, actor_worker_cls=None):
    """只在原生生命周期接入组级裁判、全零跳过与原章日志。"""
    from local.fsdp_compat import install_fsdp2_compat

    install_fsdp2_compat()
    import torch
    import transfer_queue as tq
    from tensordict import TensorDict
    from verl.trainer.ppo.v1 import PPOTrainerSync, register_trainer
    from local.upstream import load_module
    from local.verl_runtime import has_signal
    from local.verl_logging import write_metrics
    from local.vllm_compat import require_adapter_sync

    @register_trainer("tool_" + chapter.replace("-", "_"))
    class ChapterTrainer(PPOTrainerSync):
        def __init__(self, config):
            caller_config = config
            config = deepcopy(config)
            require_adapter_sync(config)
            config.trainer.v1.trainer_mode = "sync"
            initial_state = config.tutorial.get("initial_optimizer_state")
            if initial_state:
                if chapter != "spec-o3" or config.trainer.resume_mode != "disable":
                    raise ValueError(
                        "SFT 阶段初始化与整次 RL 续训分别运行，请只选择其中一个"
                    )
                folder = Path(initial_state).expanduser().resolve()
                state_config = json.loads((folder / "fsdp_config.json").read_text())
                world_size = config.trainer.n_gpus_per_node * config.trainer.nnodes
                if (
                    state_config["FSDP_version"] != 2
                    or state_config["world_size"] != world_size
                    or config.actor_rollout_ref.actor.strategy != "fsdp2"
                ):
                    raise ValueError(
                        "继承 SFT Adam 状态需要 FSDP2，并保持两阶段的 GPU 总数一致"
                    )
                adapter = folder / "adapter"
                adapter_config = json.loads(
                    (adapter / "adapter_config.json").read_text()
                )
                configured = config.actor_rollout_ref.model.lora_adapter_path
                if configured and Path(configured).expanduser().resolve() != adapter:
                    raise ValueError(
                        "请使用 initial_optimizer_state 同一目录中的 adapter"
                    )
                config.actor_rollout_ref.model.lora_adapter_path = str(adapter)
                config.actor_rollout_ref.model.lora_rank = adapter_config["r"]
                config.actor_rollout_ref.model.lora_alpha = adapter_config["lora_alpha"]
                config.tutorial.initial_optimizer_state = str(folder)
            adapter_path = config.actor_rollout_ref.model.lora_adapter_path
            adapter_config = {}
            if adapter_path and (Path(adapter_path) / "adapter_config.json").is_file():
                # 训练端和 vLLM 的 LoRA 容量都使用同一 adapter 元数据。
                adapter_config = json.loads(
                    (Path(adapter_path) / "adapter_config.json").read_text()
                )
                config.actor_rollout_ref.model.lora_rank = adapter_config["r"]
                config.actor_rollout_ref.model.lora_alpha = adapter_config["lora_alpha"]
                config.actor_rollout_ref.model.target_modules = adapter_config[
                    "target_modules"
                ]
                if chapter in {"search-r1", "spec-o3"}:
                    config.actor_rollout_ref.model.path = adapter_config[
                        "base_model_name_or_path"
                    ]
            if chapter == "spec-o3":
                # 原章从 state 读取基模，tokenizer 与图像处理器使用同一指定 revision。
                model_path = config.actor_rollout_ref.model.path
                revision = (
                    config.tutorial.model_revision
                    or adapter_config.get("revision")
                    or "main"
                )
                config.tutorial.model_revision = revision
                if revision != "main" and not Path(model_path).exists():
                    from huggingface_hub import snapshot_download

                    config.actor_rollout_ref.model.path = snapshot_download(
                        repo_id=model_path, revision=revision
                    )
            actor = config.actor_rollout_ref.actor
            if (
                actor.ppo_epochs != 1
                or actor.ppo_mini_batch_size != config.data.train_batch_size
            ):
                raise ValueError("原章每轮完整 rollout 只做一次 optimizer 更新")
            if (
                actor.use_kl_loss
                or actor.entropy_coeff
                or config.algorithm.use_kl_in_reward
            ):
                raise ValueError("原章目标使用策略损失，KL 与 entropy 系数应为零")
            if (
                chapter in {"search-r1", "retool", "tournament-grpo"}
                and config.actor_rollout_ref.rollout.agent.num_workers != 1
            ):
                raise ValueError(
                    "原章全批轨迹共享工具限流与并发预算，请保持 agent.num_workers=1；vLLM 仍并发生成"
                )
            super().__init__(config)
            # 原生 TaskRunner 随后用调用端配置创建 AgentLoop；分词、图像处理和
            # rollout 服务必须读同一基座、版本及 adapter 元数据。
            resolved_model = config.actor_rollout_ref.model
            for key in (
                "path",
                "lora_adapter_path",
                "lora_rank",
                "lora_alpha",
                "target_modules",
            ):
                if key in resolved_model:
                    caller_config.actor_rollout_ref.model[key] = deepcopy(
                        resolved_model[key]
                    )
            if chapter == "spec-o3":
                caller_config.tutorial.model_revision = config.tutorial.model_revision
            self.chapter_metrics = {}
            self.tool_snapshots = {}
            self.updates = 0
            self.chapter_epoch_end = False
            self.first_rollout_step = None
            self.tournament_records = None

        def on_step_begin(self):
            super().on_step_begin()
            self.chapter_started = perf_counter()

        def _init_resource_pool_mgr(self):
            super()._init_resource_pool_mgr()
            if actor_worker_cls is not None:
                import ray
                from verl.trainer.ppo.utils import Role

                for role in (Role.ActorRollout, Role.ActorRolloutRef):
                    if role in self.role_worker_mapping:
                        self.role_worker_mapping[role] = ray.remote(actor_worker_cls)

        def on_init_end(self):
            initial_state = self.config.tutorial.get("initial_optimizer_state")
            if initial_state:
                if self.config.trainer.resume_mode != "disable":
                    raise ValueError(
                        "阶段初始化与整次 RL 续训分别运行，请只选择其中一个"
                    )
                if actor_worker_cls is None:
                    raise ValueError("阶段优化器初始化需要本章的 actor worker")
                self.actor_rollout_wg.load_stage_checkpoint(str(initial_state))
            super().on_init_end()

        def on_step_end(self):
            if chapter in {"search-r1", "retool"} and (
                self.global_steps == self.total_training_steps
                and self.config.trainer.save_freq <= 0
            ):
                self._save_checkpoint()
            if self.tournament_records is not None:
                source = load_module(chapter, "train.py")
                source.write_jsonl(
                    Path(self.config.trainer.default_local_dir)
                    / f"rollout-step-{self.global_steps}.jsonl",
                    self.tournament_records,
                    mode="w",
                )
                self.tournament_records = None
            if chapter == "spec-o3" and self.chapter_epoch_end:
                frequency = self.config.trainer.save_freq
                already_saved = frequency > 0 and (
                    self.global_steps == self.total_training_steps
                    or self.global_steps % frequency == 0
                )
                if not already_saved:
                    self._save_checkpoint()
            super().on_step_end()

        def on_train_begin(self):
            from omegaconf import OmegaConf

            super().on_train_begin()
            folder = Path(self.config.trainer.default_local_dir)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "run_config.json").write_text(
                json.dumps(
                    OmegaConf.to_container(self.config, resolve=True),
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n"
            )

        def _compute_advantage(self, batch, metrics):
            data = tq.kv_batch_get(
                keys=batch.keys,
                partition_id=batch.partition_id,
                select_fields=["uid", "extra_fields", "response_mask", "rm_scores"],
            )
            uids = data["uid"].tolist()
            extras = data["extra_fields"].tolist()
            groups = defaultdict(list)
            for index, uid in enumerate(uids):
                groups[str(uid)].append(index)
            expected = self.config.actor_rollout_ref.rollout.n
            if any(len(group) != expected for group in groups.values()):
                raise ValueError("需要完整的同题候选组计算奖励与优势")
            if chapter == "spec-o3":
                real = [
                    i
                    for i, extra in enumerate(extras)
                    if not extra.get("padding", False)
                ]
                payloads = [extras[i]["trajectory"] for i in real]
                rewards = torch.tensor(
                    [float(data["rm_scores"][i].sum()) for i in real]
                )
                groups = defaultdict(list)
                for index, original_index in enumerate(real):
                    groups[str(uids[original_index])].append(index)
                self.chapter_epoch = extras[real[0]]["epoch"]
                self.chapter_epoch_end = extras[real[0]].get("epoch_end", False)
                active, degenerate = [], 0
                for indices in groups.values():
                    if rewards[indices].max() == rewards[indices].min():
                        degenerate += 1
                    else:
                        active.extend(indices)
                count = len(payloads)
                self.chapter_metrics = {
                    "train/reward": float(rewards.mean()),
                    "train/accuracy": sum(p["correct"] for p in payloads) / count,
                    "train/format_rate": sum(p["format_ok"] for p in payloads) / count,
                    "train/degenerate_fraction": degenerate / len(groups),
                    "train/trajectories": sum(
                        payloads[i]["action_tokens"] > 0 for i in active
                    ),
                    "train/assistant_tokens": sum(
                        payloads[i]["action_tokens"] for i in active
                    ),
                    "rollout/mean_turns": sum(p["num_turns"] for p in payloads) / count,
                    "rollout/mean_generated_tokens": sum(
                        p["action_tokens"] for p in payloads
                    )
                    / count,
                    "rollout/tool_calls": sum(p["tool_calls"] for p in payloads),
                }
            else:
                source = load_module(chapter, "train.py")
                trajectories = [
                    restore_trajectory(extra["trajectory"], chapter) for extra in extras
                ]
                order = original_trajectory_order(extras, expected)
                ordered_trajectories = [trajectories[i] for i in order]
                if chapter == "tournament-grpo":
                    judge = source.JudgeClient.from_env(
                        Path(source.__file__).parent / ".env"
                    )
                    details, logs = source.assign_rewards(
                        ordered_trajectories, self.tokenizer, judge
                    )
                    scores = []
                    for trajectory, row in zip(
                        trajectories, data["rm_scores"].unbind(), strict=True
                    ):
                        value = torch.zeros_like(row)
                        value[-1] = trajectory.reward
                        scores.append(value)
                    fields = TensorDict(
                        {
                            "rm_scores": torch.nested.as_nested_tensor(
                                scores, layout=torch.jagged
                            )
                        },
                        batch_size=len(scores),
                    )
                    batch = tq.kv_batch_put(
                        keys=batch.keys, partition_id=batch.partition_id, fields=fields
                    )
                    self.chapter_metrics = source.rollout_metrics(
                        ordered_trajectories, details, logs
                    )
                    folder = Path(self.config.trainer.default_local_dir)
                    source.write_jsonl(
                        folder / "judge.jsonl",
                        [{"step": self.global_steps, **record} for record in logs],
                    )
                    if self.first_rollout_step is None:
                        self.first_rollout_step = self.global_steps
                    frequency = self.config.trainer.save_freq
                    save = self.global_steps == self.total_training_steps or (
                        frequency > 0 and self.global_steps % frequency == 0
                    )
                    if self.global_steps == self.first_rollout_step or save:
                        from dataclasses import asdict

                        rollout_config = source.RolloutConfig(
                            **dict(self.config.tutorial.rollout),
                            group_size=expected,
                            seed=self.config.actor_rollout_ref.rollout.seed
                            + (self.global_steps - 1)
                            * self.config.data.train_batch_size,
                            temperature=self.config.actor_rollout_ref.rollout.temperature,
                            top_p=self.config.actor_rollout_ref.rollout.top_p,
                        )
                        self.tournament_records = [
                            source.trajectory_record(
                                trajectory,
                                self.tokenizer,
                                step=self.global_steps,
                                reward_details=detail,
                                base_model=self.config.actor_rollout_ref.model.path,
                                config=asdict(rollout_config),
                            )
                            for trajectory, detail in zip(
                                ordered_trajectories, details, strict=True
                            )
                        ]
                else:
                    trajectories = ordered_trajectories
                    rollout = load_module(chapter, "rollout.py")
                    rollout.assign_group_advantages(trajectories)
                    if chapter == "search-r1":
                        datums = [source.build_datum(t) for t in trajectories]
                        self.chapter_metrics = source.rollout_metrics(
                            trajectories, datums, len(groups)
                        )
                        stats_module = load_module(chapter, "search.py")
                        factory = stats_module.SearchStats
                    else:
                        datums = source.build_training_datums(trajectories)
                        self.chapter_metrics = source.rollout_metrics(
                            trajectories,
                            datums,
                            source.pack_micro_batches(datums),
                            len(groups),
                        )
                        stats_module = load_module(chapter, "sandbox.py")
                        factory = stats_module.SandboxStats
                    totals = cumulative_tool_stats(extras, self.tool_snapshots)
                    self.chapter_metrics.update(factory(**totals).metrics())
            return super()._compute_advantage(batch, metrics)

        def _update_actor(self, batch, metrics):
            data = tq.kv_batch_get(
                keys=batch.keys,
                partition_id=batch.partition_id,
                select_fields=["uid", "advantages", "response_mask"],
            )
            signal = has_signal(data["advantages"])
            if chapter != "tournament-grpo" and not signal:
                metrics["train/update_skipped"] = 1.0
                if chapter == "spec-o3":
                    self.chapter_batch_seconds = perf_counter() - self.chapter_started
                return batch
            if chapter == "spec-o3":
                # 原章剔除退化组的训练样本；只改变 loss_mask，不改变输入或 observation mask。
                fields = TensorDict(
                    {
                        "loss_mask": nondegenerate_group_mask(
                            data["advantages"],
                            data["response_mask"],
                            data["uid"].tolist(),
                        )
                    },
                    batch_size=len(batch.keys),
                )
                batch = tq.kv_batch_put(
                    keys=batch.keys, partition_id=batch.partition_id, fields=fields
                )
            metrics["train/update_skipped"] = 0.0
            self.updates += 1
            with raw_policy_temperature(self.config):
                batch = super()._update_actor(batch, metrics)
            if chapter == "spec-o3":
                self.chapter_batch_seconds = perf_counter() - self.chapter_started
            return batch

        def _compute_old_log_prob(self, batch, metrics):
            with raw_policy_temperature(self.config):
                batch = super()._compute_old_log_prob(batch, metrics)
            if chapter == "tournament-grpo":
                data = tq.kv_batch_get(
                    keys=batch.keys,
                    partition_id=batch.partition_id,
                    select_fields=[
                        "old_log_probs",
                        "rollout_log_probs",
                        "response_mask",
                    ],
                )
                numerator, denominator = 0.0, 0
                for current, sampled, mask in zip(
                    data["old_log_probs"].unbind(),
                    data["rollout_log_probs"].unbind(),
                    data["response_mask"].unbind(),
                    strict=True,
                ):
                    selected = mask.bool()
                    numerator += float(
                        (current[selected] - sampled[selected]).abs().sum()
                    )
                    denominator += int(selected.sum())
                metrics["trainer/ppo/sampling_logprob_absdiff"] = numerator / max(
                    denominator, 1
                )
            return batch

        def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
            super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
            metrics.update(self.chapter_metrics)
            prefix = "actor/tutorial_tool/"
            stats = {
                key[len(prefix) :]: float(value)
                for key, value in metrics.items()
                if key.startswith(prefix)
            }
            if stats:
                if chapter in {"search-r1", "retool"}:
                    denominator = (
                        self.config.data.train_batch_size
                        * self.config.actor_rollout_ref.rollout.n
                    )
                elif chapter == "spec-o3":
                    denominator = self.chapter_metrics["train/assistant_tokens"]
                else:
                    denominator = self.chapter_metrics["train/action_tokens"]
                key = (
                    "trainer/ppo/loss"
                    if chapter == "tournament-grpo"
                    else "trainer/loss_mean"
                )
                metrics[key] = stats["loss_numerator"] / denominator
                if chapter == "tournament-grpo":
                    for field in ("clipfrac", "clipfrac_lower"):
                        metrics[f"trainer/ppo/{field}"] = (
                            stats[field + "_count"] / denominator
                        )
                    metrics["trainer/ppo/kl"] = stats["kl_sum"] / denominator
                    metrics["trainer/ppo/action_tokens"] = denominator
            step = (
                global_steps
                if chapter in {"spec-o3", "tournament-grpo"}
                else global_steps - 1
            )
            metrics["tutorial/step"] = step
            metrics[
                "time/batch_seconds" if chapter == "spec-o3" else "time/step_seconds"
            ] = (
                self.chapter_batch_seconds
                if chapter == "spec-o3"
                else timing_raw["step"]
            )
            if chapter == "spec-o3":
                metrics.update(
                    {"train/epoch": self.chapter_epoch, "train/updates": self.updates}
                )
            if chapter == "tournament-grpo":
                metrics.update(
                    {
                        "time/rollout_seconds": timing_raw["gen"],
                        "time/reward_seconds": timing_raw["adv"],
                        "time/update_seconds": timing_raw["update_actor"],
                    }
                )
                source = load_module(chapter, "train.py")
                source.write_jsonl(
                    Path(self.config.trainer.default_local_dir) / "train.jsonl",
                    [{"step": step, "metrics": metrics}],
                )
            write_metrics(self.config.trainer.default_local_dir, metrics, step=step)
