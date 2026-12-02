# 工具轨迹与原生 verl AgentLoop、算法注册点之间的小接口。
#
# 章节脚本负责环境和奖励；vLLM、FSDP、权重同步与更新周期由 verl 管理。

import asyncio
import json

from collections import defaultdict
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from threading import BoundedSemaphore
from time import perf_counter
from types import FunctionType, SimpleNamespace
from uuid import uuid4

import ray
import torch
import transfer_queue as tq
from omegaconf import OmegaConf
from PIL import Image
from tensordict import TensorDict
from verl.trainer.ppo.utils import Role

from local.upstream import load_module
from local.verl_runtime import materialize_non_tensor_field
from local.verl_trainer import ChapterDataTrainer, has_signal
from local.vllm_compat import require_adapter_sync

_TOOL_CLIENTS = {}


class SharedTool:
    """共享客户端和并发名额。搜索与执行共用限额，异常也会释放名额。"""

    def __init__(self, client, concurrency=None):
        """保存客户端，并在指定并发数时创建限流信号量。"""
        self.client = client
        self.scope = uuid4().hex
        self.gate = BoundedSemaphore(concurrency) if concurrency is not None else None

    def __getattr__(self, name):
        """将未定义的属性访问转发给客户端。"""
        return getattr(self.client, name)

    def _call(self, name, *args, **kwargs):
        """在可选并发限制下调用客户端的指定方法。"""
        with self.gate if self.gate is not None else nullcontext():
            return getattr(self.client, name)(*args, **kwargs)

    def search(self, *args, **kwargs):
        """通过限流入口调用客户端搜索。"""
        return self._call("search", *args, **kwargs)

    def execute(self, *args, **kwargs):
        """通过限流入口调用客户端执行方法。"""
        return self._call("execute", *args, **kwargs)


def shared_tool(chapter, config, factory, *, concurrency=None):
    """单个 AgentLoop worker 中复用客户端，保留整批共享的限流与累计统计。"""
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
    """同一客户端的快照只计一次；跨轮保留累计计数，避免按轨迹重复相加。"""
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

    只给本次调用绑定消费函数；rollout 的代码和模块全局变量保持原样，
    并发轨迹不会相互覆盖编号。
    """
    consume = function.__globals__[consume_name]

    def indexed_consume(trajectory, *args, **kwargs):
        """为轨迹附加题目和分支索引，再交给原消费函数。"""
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
        raise ValueError("需要连续问题编号及每题完整、唯一的候选编号")
    return sorted(
        range(len(extras)),
        key=lambda i: (extras[i]["question_index"], extras[i]["group_index"]),
    )


@contextmanager
def raw_policy_temperature(config):
    """生成温度属于采样器；训练使用未经温度缩放的模型 logprob。"""
    rollout = config.actor_rollout_ref.rollout
    temperature = rollout.temperature
    rollout.temperature = 1.0
    try:
        yield
    finally:
        rollout.temperature = temperature


def model_input_parts(model_input, tokenizer):
    """按 chunk 顺序拼接 token 并收集图片，返回 vLLM 所需的图片对象。"""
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
    """把章节 rollout 的 ``sample_async`` 调用转交给 verl 的 ``LLMServerClient``。"""

    def __init__(self, server, tokenizer, *, seed_offsets=(0, 0), text_fallback=False):
        """保存生成服务、tokenizer、种子偏移量和回答文本解码选项。"""
        self.server, self.tokenizer = server, tokenizer
        self.loop = asyncio.get_running_loop()
        self.seed_offsets = seed_offsets
        self.calls = 0
        self.text_fallback = text_fallback
        self.extra_fields = {}

    async def sample_async(
        self, *, prompt, num_samples, sampling_params, return_text=False, **kwargs
    ):
        """并发生成候选回答，返回 token、逐 token logprob 和停止原因。

        提供 seed 时按调用次数和候选编号调整。输出保留触发停止的字符串。
        """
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
            """生成一个候选，汇总额外字段并校验 token 与 logprob 长度。"""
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
                raise ValueError("vLLM 必须返回与生成 token 等长的 raw logprob")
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
            """并发生成全部候选并包装为 sequences。"""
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
    """将 Search-R1 或 ReTool 轨迹拆为提示、回答区间 token、动作掩码和 logprob。

    后一轮提示必须保留前面的轨迹。工具返回也进入回答区间，但其掩码和
    logprob 都填 0，不参与策略损失。
    """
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
    """恢复序列化轨迹；锦标赛使用章节类型，其他章节使用命名空间。"""
    data = dict(payload)
    if chapter == "tournament-grpo":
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
    """在可用的锁保护下复制统计对象的公开字段。"""
    with getattr(stats, "_lock", None) or nullcontext():
        return {
            name: value
            for name, value in vars(stats).items()
            if not name.startswith("_")
        }


def nondegenerate_group_mask(advantages, response_mask, uids):
    """保留非退化组的全部动作；组内恰好零优势的轨迹仍进入 token 分母。"""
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


def reduce_tool_loss(
    per_token_loss, config, *, micro_batch_size, denominator, statistics=None
):
    """按章节提供的整批分母归约动作损失，统一恢复 DP 缩放和诊断分子。

    输入为章节按动作掩码筛选后的损失；micro_batch_size 是筛选前的轨迹数。
    """
    info = config.global_batch_info
    total, dp = int(info["global_batch_size"]), int(info["dp_size"])
    numerator = per_token_loss.sum()
    denominator = int(denominator)
    if denominator <= 0:
        raise ValueError("损失分母需要大于零")
    stats = dict(statistics or {})
    stats.update(
        loss_numerator=float(numerator.detach()),
        action_tokens=float(per_token_loss.numel()),
    )
    # 原生框架对固定 microbatch 和 DP 的诊断量求均值；恢复成全批分子。
    micro = micro_batch_size
    if config.use_dynamic_bsz or total % (dp * micro):
        raise ValueError("本章诊断量使用能整除完整 rollout 的固定 microbatch")
    statistics = {
        f"tutorial_tool/{key}": value * total / micro for key, value in stats.items()
    }
    return numerator * dp / denominator, statistics


def resolve_adapter_model(config, *, use_adapter_base_model=False):
    """读取 adapter 元数据，并按需采用其基模路径。"""
    model = config.actor_rollout_ref.model
    adapter_path = model.lora_adapter_path
    adapter_config = {}
    if adapter_path and (Path(adapter_path) / "adapter_config.json").is_file():
        adapter_config = json.loads(
            (Path(adapter_path) / "adapter_config.json").read_text()
        )
        model.lora_rank = adapter_config["r"]
        model.lora_alpha = adapter_config["lora_alpha"]
        model.target_modules = adapter_config["target_modules"]
        if use_adapter_base_model:
            model.path = adapter_config["base_model_name_or_path"]
    return adapter_config


def copy_model_config(source_config, destination_config):
    """将已解析的模型字段复制到调用端配置，供原生 TaskRunner 创建 AgentLoop。"""
    source = source_config.actor_rollout_ref.model
    destination = destination_config.actor_rollout_ref.model
    for key in (
        "path",
        "lora_adapter_path",
        "lora_rank",
        "lora_alpha",
        "target_modules",
    ):
        if key in source:
            destination[key] = deepcopy(source[key])


def tool_loss_statistics(metrics):
    """提取工具损失统计量，不选择章节分母或指标字段。"""
    prefix = "actor/tutorial_tool/"
    return {
        key[len(prefix) :]: float(value)
        for key, value in metrics.items()
        if key.startswith(prefix)
    }


class ToolTrainer(ChapterDataTrainer):
    """复用原生训练流程，统一章节奖励、损失掩码与模型配置。"""

    chapter = ""
    actor_worker_cls = None
    use_adapter_base_model = False
    shared_tool_worker = True
    skip_zero_advantages = True

    def __init__(self, config):
        """复制并校验训练配置，将模型元数据回传给调用端。"""
        caller_config = config
        config = deepcopy(config)
        require_adapter_sync(config)
        config.trainer.v1.trainer_mode = "sync"
        resolve_adapter_model(
            config, use_adapter_base_model=self.use_adapter_base_model
        )
        actor = config.actor_rollout_ref.actor
        if (
            actor.ppo_epochs != 1
            or actor.ppo_mini_batch_size != config.data.train_batch_size
        ):
            raise ValueError("每轮完整 rollout 只做一次 optimizer 更新")
        if actor.use_kl_loss or actor.entropy_coeff or config.algorithm.use_kl_in_reward:
            raise ValueError("本章目标使用策略损失，KL 与 entropy 系数应为零")
        if (
            self.shared_tool_worker
            and config.actor_rollout_ref.rollout.agent.num_workers != 1
        ):
            raise ValueError(
                "全批轨迹共享工具限流与并发预算，请保持 agent.num_workers=1；vLLM 仍并发生成"
            )
        super().__init__(config)
        copy_model_config(config, caller_config)
        self.chapter_metrics = {}
        self.chapter_records = None
        self.tool_snapshots = {}
        self.updates = 0

    def on_step_begin(self):
        """先执行原生步骤初始化，再记录本轮开始时间。"""
        super().on_step_begin()
        self.chapter_started = perf_counter()

    def _init_resource_pool_mgr(self):
        """初始化原生资源池，仅替换子类指定的 actor worker。"""
        super()._init_resource_pool_mgr()
        if self.actor_worker_cls is not None:
            for role in (Role.ActorRollout, Role.ActorRolloutRef):
                if role in self.role_worker_mapping:
                    self.role_worker_mapping[role] = ray.remote(self.actor_worker_cls)

    def on_train_begin(self):
        """先执行原生训练开始回调，再保存最终训练配置。"""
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

    def batch_fields(self, batch, fields):
        """为章节方法读取原生队列中指定的批次字段。"""
        return tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=fields
        )

    def summarize_rollouts(self, payloads, extras, uids, groups, reward_rows):
        """由子类汇总指标、可选的原批次顺序奖励及待保存记录。"""
        raise NotImplementedError("章节训练器需要实现 summarize_rollouts")

    def training_mask(self, advantages, response_mask, uids):
        """默认保留原生损失掩码，允许子类返回专用 loss_mask。"""
        return None

    def _compute_advantage(self, batch, metrics):
        """校验候选组并写回章节奖励，再由原生框架计算优势。"""
        data = self.batch_fields(batch, ["uid", "extra_fields", "rm_scores"])
        uids = materialize_non_tensor_field(data["uid"], field="uid")
        extras = materialize_non_tensor_field(data["extra_fields"], field="extra_fields")
        reward_rows = list(data["rm_scores"].unbind())
        if not (len(uids) == len(extras) == len(reward_rows) == len(batch.keys)):
            raise ValueError("候选编号、轨迹与奖励行数需要一致")
        groups = defaultdict(list)
        for index, uid in enumerate(uids):
            groups[str(uid)].append(index)
        expected = self.config.actor_rollout_ref.rollout.n
        if not groups or any(len(group) != expected for group in groups.values()):
            raise ValueError("需要完整的同题候选组计算奖励与优势")
        payloads = [extra["trajectory"] for extra in extras]
        self.chapter_metrics, replacement_rewards, self.chapter_records = (
            self.summarize_rollouts(payloads, extras, uids, groups, reward_rows)
        )
        if replacement_rewards is not None:
            scores = []
            for reward, row in zip(replacement_rewards, reward_rows, strict=True):
                value = torch.zeros_like(row)
                value[-1] = reward
                scores.append(value)
            original = data["rm_scores"]
            scores = (
                torch.nested.as_nested_tensor(scores, layout=original.layout)
                if original.is_nested
                else torch.stack(scores)
            )
            batch = tq.kv_batch_put(
                keys=batch.keys,
                partition_id=batch.partition_id,
                fields=TensorDict({"rm_scores": scores}, batch_size=len(reward_rows)),
            )
        return super()._compute_advantage(batch, metrics)

    def _update_actor(self, batch, metrics):
        """按章节规则跳过全零优势或写回损失掩码，并执行原生更新。"""
        data = self.batch_fields(batch, ["uid", "advantages", "response_mask"])
        signal = has_signal(data["advantages"])
        if self.skip_zero_advantages and not signal:
            metrics["train/update_skipped"] = 1.0
            self.chapter_batch_seconds = perf_counter() - self.chapter_started
            return batch
        mask = self.training_mask(
            data["advantages"],
            data["response_mask"],
            materialize_non_tensor_field(data["uid"], field="uid"),
        )
        if mask is not None:
            batch = tq.kv_batch_put(
                keys=batch.keys,
                partition_id=batch.partition_id,
                fields=TensorDict({"loss_mask": mask}, batch_size=len(batch.keys)),
            )
        metrics["train/update_skipped"] = 0.0
        self.updates += 1
        with raw_policy_temperature(self.config):
            batch = super()._update_actor(batch, metrics)
        self.chapter_batch_seconds = perf_counter() - self.chapter_started
        return batch

    def _compute_old_log_prob(self, batch, metrics):
        """使用未经采样温度缩放的模型概率计算旧策略 logprob。"""
        with raw_policy_temperature(self.config):
            return super()._compute_old_log_prob(batch, metrics)

    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        """先计算原生指标，再合并章节汇总指标。"""
        super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
        metrics.update(self.chapter_metrics)
