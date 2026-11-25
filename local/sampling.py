"""用本地 HF 模型执行原章的采样与教师打分函数。

这里保留原 rollout 使用的输入和返回值形状；优化器、损失、更新次序仍由
章节代码直接编写。所有计算都使用传入的本地模型。
"""

from __future__ import annotations

import asyncio
import contextvars
from contextlib import nullcontext
from dataclasses import dataclass
import importlib
import json
import threading
import time
from typing import Any

from local.torch_runtime import _hidden_and_head, aligned_token_logprobs

# 生成物理批策略：原 batch_contract 只服务本地文本采样器，作为章节内联的
# 一部分放在这里，本地共享层不再单独提供 local.batch_contract。
_CAPACITY = {
    "grpo": 4, "gspo": 8, "dapo": 4, "opsd": 8, "alfworld": 8,
    "agentopsd": 8, "tempo": 4, "general-opd": 4, "medical-opd": 4,
    "search-r1": 4, "retool": 4, "tournament-grpo": 4,
    "vision-grpo": 4, "spec-o3": 2,
}


def add_generation_batch_args(parser):
    """章节 parser 增加物理批上限；已存在该拼写时只清掉隐式默认值。"""
    flag = "--generation-physical-batch-size"
    if flag not in parser._option_string_actions:
        parser.add_argument(
            flag,
            type=int,
            default=None,
            help="本地生成物理批上限；省略时按章节逻辑批与已验证上限确定",
        )
    else:
        parser.set_defaults(generation_physical_batch_size=None)


def generation_batch_plan(chapter=None, device="cuda:0", requested=None, logical_ready=None):
    if requested is not None and (type(requested) is not int or requested < 1):
        raise ValueError("generation-physical-batch-size 必须为正整数")
    if not str(device).startswith("cuda"):
        if requested not in (None, 1):
            raise ValueError("本地批量生成仅验证 CUDA；CPU 参考路径必须用单条")
        return 1, "non_cuda_reference"
    if requested is not None:
        return requested, (
            "explicit_serial_comparison" if requested == 1 else "explicit_capacity"
        )
    capacity = _CAPACITY.get(chapter, 4)
    if logical_ready is not None:
        if type(logical_ready) is not int or logical_ready < 1:
            raise ValueError("logical_ready 必须为正整数")
        # 容量至少为 2；真正只有一条就绪时由尾批自然产生 B1。
        capacity = min(capacity, max(2, logical_ready))
    return capacity, "chapter_capacity_and_logical_ready"


def runtime_generation_batch(args, target, properties=None):
    """已验证的 80 GiB A100 profile 用满容量；更小或未知 CUDA 用 B2/B4。"""
    capacity = args.generation_physical_batch_size
    reason = args.generation_batch_reason
    if reason != "chapter_capacity_and_logical_ready" or not str(target).startswith("cuda"):
        return capacity, reason, None
    profile = getattr(properties, "name", "unknown")
    memory = getattr(properties, "total_memory", 0)
    a100 = "A100" in profile.upper() and memory >= 70 * 2**30
    if a100:
        prompt_budget = (
            8 * 10528 if getattr(args, "chapter", None) == "agentopsd" else None
        )
        return capacity, "verified_A100_capacity", prompt_budget
    conservative = min(capacity, 4 if memory >= 40 * 2**30 else 2)
    return conservative, "unverified_device_conservative_capacity", None


def bind_generation_batch(args, chapter=None, *, logical_ready=None):
    chapter = chapter or getattr(args, "chapter", None)
    logical = [
        getattr(args, name, None)
        for name in (
            "group_size",
            "batch_size",
            "groups_per_step",
            "tasks_per_update",
            "rollout_concurrency",
            "max_concurrency",
        )
    ]
    logical = [v for v in [*logical, logical_ready] if type(v) is int and v > 0]
    if hasattr(args, "generation_batch_reason"):
        return args
    requested = getattr(args, "generation_physical_batch_size", None)
    size, reason = generation_batch_plan(
        chapter,
        getattr(args, "device", "cuda:0"),
        requested,
        max(logical) if logical else None,
    )
    args.generation_physical_batch_size = size
    args.generation_batch_reason = reason
    args.generation_batch_requested_capacity = requested
    args.generation_logical_ready_bound = max(logical) if logical else None
    return args



_rollout_trace = contextvars.ContextVar("agentic_rollout_trace", default=None)


def set_rollout_trace(trace):
    return _rollout_trace.set(trace)


def reset_rollout_trace(token):
    _rollout_trace.reset(token)


@dataclass
class _Completed:
    value: Any

    def result(self, timeout=None):
        return self.value


def _physical_text_batches(prompt_tokens, group_seeds, num_samples, capacity, pad_id, device, max_padded_prompt_tokens=None):
    """Expand independently seeded groups into left-padded decoder rows."""
    import torch

    total = len(prompt_tokens) * num_samples
    first = 0
    while first < total:
        count = min(capacity, total - first)
        if max_padded_prompt_tokens is not None:
            while count > 2 and count * max(len(prompt_tokens[i // num_samples]) for i in range(first, first + count)) > max_padded_prompt_tokens:
                count = max(2, count // 2)
            if count * max(len(prompt_tokens[i // num_samples]) for i in range(first, first + count)) > max_padded_prompt_tokens:
                raise ValueError("padded prompt budget exceeded; cannot silently fall back to B1")
        indices = range(first, first + count)
        group_indices = [index // num_samples for index in indices]
        row_seeds = None if group_seeds[0] is None else [
            int(group_seeds[group]) + index % num_samples
            for group, index in zip(group_indices, indices, strict=True)
        ]
        rows = [prompt_tokens[group] for group in group_indices]
        width = max(map(len, rows))
        left = [width - len(ids) for ids in rows]
        batch_inputs = torch.tensor(
            [[pad_id] * pad + ids for pad, ids in zip(left, rows, strict=True)], device=device,
        )
        batch_mask = torch.tensor(
            [[0] * pad + [1] * len(ids) for pad, ids in zip(left, rows, strict=True)], device=device,
        )
        yield first, group_indices, row_seeds, batch_inputs, batch_mask, sum(map(len, rows))
        first += count


class TorchSampler:
    """一个策略快照的采样器；同一轮采样完成后，章节才更新模型。"""

    def __init__(
        self,
        model,
        tokenizer,
        device=None,
        logprob_chunk_size=64,
        processor=None,
        generation_physical_batch_size=None,
        *,
        generation_batch_reason=None,
        max_padded_prompt_tokens=None,
        batch_shared_image_prompt=False,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or next(model.parameters()).device
        self.logprob_chunk_size = logprob_chunk_size
        self.processor = processor
        size, reason = generation_batch_plan(device=self.device, requested=generation_physical_batch_size)
        self.generation_physical_batch_size = size
        self.generation_batch_reason = generation_batch_reason or reason
        self.max_padded_prompt_tokens = max_padded_prompt_tokens
        self.batch_shared_image_prompt = batch_shared_image_prompt
        self._pending_by_loop = {}
        self.task_id = "local-step-0"
        self._lock = threading.RLock()
        import torch

        binding_model = (
            model.get_base_model()
            if hasattr(model, "get_base_model")
            else model
        )
        model_module = importlib.import_module(type(binding_model).__module__)
        optional_kernel_symbols = (
            "causal_conv1d_fn",
            "causal_conv1d_update",
            "chunk_gated_delta_rule",
            "fused_recurrent_gated_delta_rule",
            "FusedRMSNormGated",
        )
        resolved_symbols = {}
        for name in optional_kernel_symbols:
            value = getattr(model_module, name, None)
            resolved_symbols[name] = (
                f"{value.__module__}."
                f"{getattr(value, '__qualname__', type(value).__qualname__)}"
                if callable(value)
                else None
            )
        record = {
            "event": "runtime_binding",
            "model_class": f"{type(model).__module__}.{type(model).__qualname__}",
            "binding_model_class": (
                f"{type(binding_model).__module__}."
                f"{type(binding_model).__qualname__}"
            ),
            "model_type": getattr(model.config, "model_type", None),
            "configured_attention": getattr(model.config, "_attn_implementation", None),
            "fast_operator_symbols": resolved_symbols,
            "fast_operator_execution_observed": False,
            "generation_physical_batch_size": self.generation_physical_batch_size,
            "generation_batch_reason": self.generation_batch_reason,
            "max_padded_prompt_tokens": self.max_padded_prompt_tokens,
            "shared_image_prompt_enabled": self.batch_shared_image_prompt,
            "batch_contract_version": "2-text-and-shared-image",
            "torch_version": torch.__version__,
            "torch_cuda": torch.version.cuda,
        }
        print("AGENTIC_TORCH_SAMPLER_RUNTIME " + json.dumps(record, sort_keys=True), flush=True)

    def _emit_phase(self, phase: str, **fields: Any) -> None:
        record = {"event": "phase", "phase": phase, **fields}
        print("AGENTIC_TORCH_SAMPLER_PHASE " + json.dumps(record, sort_keys=True), flush=True)

    def _start_timed_phase(self):
        import torch

        device = torch.device(self.device)
        if device.type != "cuda":
            return time.perf_counter(), None
        # CUDA 操作异步执行；边界同步只用于测量，不增加模型前向或训练批次。
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        return time.perf_counter(), device

    def _finish_timed_phase(self, started, device):
        import torch

        if device is None:
            return {"seconds": time.perf_counter() - started, "cuda_device": None}
        torch.cuda.synchronize(device)
        return {
            "seconds": time.perf_counter() - started,
            "cuda_device": device.index,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "cuda_allocated_bytes_after": torch.cuda.memory_allocated(device),
        }

    def get_tokenizer(self):
        return self.tokenizer

    def _inputs(self, prompt):
        import torch

        if getattr(prompt, "has_images", False):
            from local.multimodal import model_input_to_hf

            if self.processor is None:
                from transformers import AutoProcessor

                self.processor = AutoProcessor.from_pretrained(
                    self.model.config._name_or_path,
                    revision=getattr(self.model.config, "_commit_hash", None),
                )
            return model_input_to_hf(
                prompt, self.tokenizer, self.processor, self.device
            )
        ids = prompt.to_ints() if hasattr(prompt, "to_ints") else list(prompt)
        if not ids:
            raise ValueError("采样 prompt 不能为空")
        values = torch.tensor([ids], dtype=torch.long, device=self.device)
        return {"input_ids": values, "attention_mask": torch.ones_like(values)}

    def _prompt_scores(self, inputs, topk=0):
        """第一个 token 没有前文，其 logprob 为 None；其余与原位置对齐。"""
        import torch

        ids = inputs["input_ids"][0]
        length = int(ids.numel())
        if length == 1:
            return [None], [None] if topk else []
        with torch.no_grad():
            hidden, head = _hidden_and_head(self.model, inputs)
            logprobs = [None]
            selected_logprobs = []
            candidates = [None] if topk else []
            for start in range(0, length - 1, self.logprob_chunk_size):
                end = min(start + self.logprob_chunk_size, length - 1)
                features = hidden[0, start:end]
                logits = (head(features) if head is not None else features).float()
                scores = torch.log_softmax(logits, dim=-1)
                labels = ids[start + 1 : end + 1].to(scores.device)
                selected_logprobs.append(
                    scores.gather(-1, labels[:, None]).squeeze(-1)
                )
                if topk:
                    values, tokens = torch.topk(
                        scores, min(topk, scores.shape[-1]), dim=-1
                    )
                    candidates.extend(
                        [
                            list(zip(row_ids, row_values))
                            for row_ids, row_values in zip(
                                tokens.tolist(), values.tolist(), strict=True
                            )
                        ]
                    )
            logprobs.extend(torch.cat(selected_logprobs).cpu().tolist())
        return logprobs, candidates

    def completion_logprobs(self, prompt, completion_start):
        import torch

        with self._lock:
            was_training = self.model.training
            self.model.eval()
            try:
                inputs = self._inputs(prompt)
                ids = inputs["input_ids"][0]
                length = int(ids.numel())
                if not 1 <= completion_start < length:
                    raise ValueError("completion 起点必须位于实际输入 token 区间")
                started, device = self._start_timed_phase()
                with torch.no_grad():
                    hidden, head = _hidden_and_head(self.model, inputs)
                    selected_logprobs = []
                    for start in range(
                        completion_start - 1, length - 1, self.logprob_chunk_size
                    ):
                        end = min(start + self.logprob_chunk_size, length - 1)
                        features = hidden[0, start:end]
                        logits = (head(features) if head is not None else features).float()
                        scores = torch.log_softmax(logits, dim=-1)
                        labels = ids[start + 1 : end + 1].to(scores.device)
                        selected_logprobs.append(
                            scores.gather(-1, labels[:, None]).squeeze(-1)
                        )
                    values = torch.cat(selected_logprobs).cpu().tolist()
                measurement = self._finish_timed_phase(started, device)
                self._emit_phase(
                    "teacher_completion_scoring",
                    role="teacher",
                    input_tokens=length,
                    completion_tokens=length - completion_start,
                    teacher_completion_logprob_seconds=measurement["seconds"],
                    **measurement,
                )
                return _Completed(values)
            finally:
                self.model.train(was_training)

    local_completion_logprobs = completion_logprobs

    async def local_completion_logprobs_async(self, prompt, completion_start):
        return self.completion_logprobs(prompt, completion_start).result()

    def _score_generated(self, inputs, prompt_ids, tokens, *, score_completion):
        if not score_completion:
            return [], {"seconds": 0.0}
        import torch

        started, device = self._start_timed_phase()
        values = []
        if tokens:
            score_inputs = dict(inputs)
            aligned_ids = prompt_ids + tokens[:-1]
            score_inputs["input_ids"] = torch.tensor([aligned_ids], device=self.device)
            score_inputs["attention_mask"] = torch.ones_like(score_inputs["input_ids"])
            if "mm_token_type_ids" in inputs:
                score_inputs["mm_token_type_ids"] = torch.cat(
                    (
                        inputs["mm_token_type_ids"],
                        inputs["mm_token_type_ids"].new_zeros((1, len(tokens) - 1)),
                    ),
                    dim=-1,
                )
            start = len(prompt_ids) - 1
            with torch.no_grad():
                values = aligned_token_logprobs(
                    self.model, aligned_ids, [0] * start + tokens,
                    positions=range(start, start + len(tokens)),
                    model_inputs=score_inputs, chunk_size=self.logprob_chunk_size,
                ).cpu().tolist()
        return values, self._finish_timed_phase(started, device)

    def _sample_serial(
        self,
        prompt,
        num_samples,
        sampling_params,
        include_prompt_logprobs=False,
        topk_prompt_logprobs=0,
        *,
        score_completion=True,
    ):
        import torch
        import pytrio as trio
        from transformers import GenerationConfig

        if num_samples < 1:
            raise ValueError("num_samples 必须为正")
        if sampling_params.max_tokens is None or sampling_params.max_tokens < 0:
            raise ValueError("本地采样需要非负 max_tokens")
        inputs = self._inputs(prompt)
        prompt_ids = inputs["input_ids"][0].tolist()
        stops = sampling_params.stop
        stop_strings = []
        eos = getattr(
            getattr(self.model, "generation_config", None), "eos_token_id", None
        )
        if eos is None:
            eos = self.tokenizer.eos_token_id
        if isinstance(stops, str):
            stop_strings = [stops]
        elif stops:
            if all(isinstance(value, int) for value in stops):
                eos = list(stops)
            elif all(isinstance(value, str) for value in stops):
                stop_strings = list(stops)
            else:
                raise TypeError("stop 需要同类型的 token ID 或字符串")
        eos_ids = [eos] if isinstance(eos, int) else list(eos or [])
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = eos_ids[0] if eos_ids else 0
        options = dict(
            max_new_tokens=max(sampling_params.max_tokens, 1),
            do_sample=sampling_params.temperature > 0,
            num_beams=1,
            num_return_sequences=1,
            repetition_penalty=1.0,
            encoder_repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            min_new_tokens=0,
            eos_token_id=eos,
            pad_token_id=pad_id,
            use_cache=True,
            return_dict_in_generate=False,
        )
        if sampling_params.temperature > 0:
            options.update(
                temperature=sampling_params.temperature,
                top_p=sampling_params.top_p,
                top_k=max(sampling_params.top_k, 0),
                # Transformers 5 会从模型 generation_config 补齐 None 值。
                # 显式关闭原 SamplingParams 没有要求的其他过滤器。
                min_p=0.0,
                typical_p=1.0,
                epsilon_cutoff=0.0,
                eta_cutoff=0.0,
            )
        if stop_strings:
            options["stop_strings"] = stop_strings
        sequences = []
        was_training = self.model.training
        self.model.eval()
        try:
            for index in range(num_samples):
                target = torch.device(self.device)
                cuda_devices = (
                    [
                        (
                            target.index
                            if target.index is not None
                            else torch.cuda.current_device()
                        )
                    ]
                    if target.type == "cuda"
                    else []
                )
                seeded = sampling_params.seed is not None
                with (
                    torch.random.fork_rng(devices=cuda_devices)
                    if seeded
                    else nullcontext()
                ):
                    if seeded:
                        torch.manual_seed(int(sampling_params.seed) + index)
                    with torch.no_grad():
                        generate_started, generate_device = self._start_timed_phase()
                        if sampling_params.max_tokens:
                            generated = self.model.generate(
                                **inputs,
                                generation_config=GenerationConfig(**options),
                                **(
                                    {"tokenizer": self.tokenizer}
                                    if stop_strings
                                    else {}
                                ),
                            )
                            tokens = generated[0, len(prompt_ids) :].tolist()
                        else:
                            tokens = []
                        generate_measurement = self._finish_timed_phase(
                            generate_started, generate_device
                        )
                        generate_seconds = generate_measurement["seconds"]
                        logprobs, score_measurement = self._score_generated(
                            inputs, prompt_ids, tokens, score_completion=score_completion,
                        )
                        old_policy_seconds = score_measurement["seconds"]
                text = self.tokenizer.decode(tokens, skip_special_tokens=False)
                stopped = bool(tokens and tokens[-1] in eos_ids) or any(
                    value in text for value in stop_strings
                )
                sequences.append(
                    trio.types.SampleSequence(
                        tokens=tokens,
                        logprobs=logprobs,
                        text=text,
                        stop_reason="stop" if stopped else "length",
                    )
                )
                self._emit_phase(
                    "generation",
                    sample_index=index,
                    physical_generation_batch=1,
                    prompt_tokens=len(prompt_ids),
                    completion_tokens=len(tokens),
                    seed=(int(sampling_params.seed) + index) if seeded else None,
                    **generate_measurement,
                )
                if score_completion:
                    self._emit_phase(
                        "old_policy_scoring",
                        sample_index=index,
                        completion_tokens=len(tokens),
                        **score_measurement,
                    )
                self._emit_phase(
                    "sample",
                    sample_index=index,
                    physical_generation_batch=1,
                    prompt_tokens=len(prompt_ids),
                    completion_tokens=len(tokens),
                    seed=(int(sampling_params.seed) + index) if seeded else None,
                    generate_seconds=generate_seconds,
                    old_policy_logprob_seconds=old_policy_seconds,
                )
            prompt_logprobs, topk = (
                self._prompt_scores(inputs, topk_prompt_logprobs)
                if include_prompt_logprobs or topk_prompt_logprobs
                else ([], [])
            )
            return trio.types.SampleResponse(
                sequences=sequences,
                prompt_logprobs=prompt_logprobs,
                topk_prompt_logprobs=topk,
                input_tokens=len(prompt_ids),
                output_tokens=sum(len(sequence.tokens) for sequence in sequences),
            )
        finally:
            self.model.train(was_training)

    def _sample_batched(
        self,
        prompt,
        num_samples,
        sampling_params,
        include_prompt_logprobs=False,
        topk_prompt_logprobs=0,
        *,
        score_completion=True,
    ):
        if sampling_params.max_tokens == 0:
            return self._sample_serial(
                prompt, num_samples, sampling_params,
                include_prompt_logprobs, topk_prompt_logprobs,
                score_completion=score_completion,
            )
        return self._sample_batched_groups(
            [prompt], num_samples, sampling_params,
            include_prompt_logprobs, topk_prompt_logprobs,
            score_completion=score_completion,
        )[0]

    def sample_batched_groups(self, prompts, num_samples, sampling_params, *, group_seeds, score_completion=True):
        """Generate requests with the same options but independently seeded rows."""
        with self._lock:
            self._emit_phase("generation_contract", route="batched_text", reason=self.generation_batch_reason,
                             logical_rows=len(prompts) * num_samples, configured_capacity=self.generation_physical_batch_size)
            return self._sample_batched_groups(
                prompts, num_samples, sampling_params, group_seeds=group_seeds,
                score_completion=score_completion,
            )

    def _sample_batched_groups(
        self,
        prompts,
        num_samples,
        sampling_params,
        include_prompt_logprobs=False,
        topk_prompt_logprobs=0,
        *,
        group_seeds=None,
        score_completion=True,
    ):
        import torch
        import pytrio as trio
        from local.batched_generation import generate_batched
        from transformers import GenerationConfig

        if num_samples < 1:
            raise ValueError("num_samples 必须为正")
        if sampling_params.max_tokens is None or sampling_params.max_tokens < 1:
            raise ValueError("批量生成需要正数 max_tokens")
        if not prompts:
            return []
        if group_seeds is None:
            group_seeds = [sampling_params.seed] * len(prompts)
        if len(group_seeds) != len(prompts):
            raise ValueError("group_seeds 必须与原请求等长")
        seeded = group_seeds[0] is not None
        if any((seed is not None) != seeded for seed in group_seeds):
            raise ValueError("不能混合原全局随机流与显式逐请求 seed")
        prompt_rows = [self._inputs(prompt) for prompt in prompts]
        shared_image = self.batch_shared_image_prompt and len(prompt_rows) == 1 and set(prompt_rows[0]) == {
            "input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids"}
        if not shared_image and any(set(inputs) != {"input_ids", "attention_mask"} or inputs["input_ids"].shape[0] != 1
               for inputs in prompt_rows):
            raise ValueError("批量生成仅支持独立纯文本请求或同一图文请求的多个回答")
        prompt_tokens = [inputs["input_ids"][0].tolist() for inputs in prompt_rows]
        stops = sampling_params.stop
        stop_strings = []
        eos = getattr(
            getattr(self.model, "generation_config", None), "eos_token_id", None
        )
        if eos is None:
            eos = self.tokenizer.eos_token_id
        if isinstance(stops, str):
            stop_strings = [stops]
        elif stops:
            if all(isinstance(value, int) for value in stops):
                eos = list(stops)
            elif all(isinstance(value, str) for value in stops):
                stop_strings = list(stops)
            else:
                raise TypeError("stop 需要同类型的 token ID 或字符串")
        eos_ids = [eos] if isinstance(eos, int) else list(eos or [])
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = eos_ids[0] if eos_ids else 0
        options = dict(
            max_new_tokens=sampling_params.max_tokens,
            do_sample=sampling_params.temperature > 0,
            num_beams=1,
            num_return_sequences=1,
            repetition_penalty=1.0,
            encoder_repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            min_new_tokens=0,
            eos_token_id=eos,
            pad_token_id=pad_id,
            use_cache=True,
            return_dict_in_generate=True,
        )
        if sampling_params.temperature > 0:
            options.update(
                temperature=sampling_params.temperature,
                top_p=sampling_params.top_p,
                top_k=max(sampling_params.top_k, 0),
                min_p=0.0,
                typical_p=1.0,
                epsilon_cutoff=0.0,
                eta_cutoff=0.0,
            )
        if stop_strings:
            options["stop_strings"] = stop_strings

        target = torch.device(self.device)
        cuda_devices = (
            [target.index if target.index is not None else torch.cuda.current_device()]
            if target.type == "cuda"
            else []
        )
        rows = []
        was_training = self.model.training
        self.model.eval()
        try:
            if shared_image:
                def image_batches():
                    for first in range(0, num_samples, self.generation_physical_batch_size):
                        count = min(self.generation_physical_batch_size, num_samples-first)
                        seeds = [int(group_seeds[0])+first+i for i in range(count)] if seeded else None
                        yield first, [0]*count, seeds, None, None, count*len(prompt_tokens[0])
                physical = image_batches()
            else:
                physical = _physical_text_batches(
                    prompt_tokens, group_seeds, num_samples, self.generation_physical_batch_size, pad_id, target,
                    max_padded_prompt_tokens=self.max_padded_prompt_tokens,
                )
            for first, group_indices, row_seeds, batch_inputs, batch_mask, tokens_in_batch in physical:
                count = len(group_indices)
                with (torch.random.fork_rng(devices=cuda_devices) if seeded else nullcontext()):
                    started, device = self._start_timed_phase()
                    generation_inputs = prompt_rows[0] if shared_image else {"input_ids": batch_inputs, "attention_mask": batch_mask}
                    generated = generate_batched(
                        self.model,
                        **generation_inputs,
                        row_seeds=row_seeds,
                        shared_image_batch_size=count if shared_image else None,
                        return_raw_logprobs=False,
                        generation_config=GenerationConfig(**options),
                        tokenizer=self.tokenizer if stop_strings else None,
                    )
                    measurement = self._finish_timed_phase(started, device)
                if (
                    generated.sequences is None
                    or generated.completion_lengths is None
                    or generated.prompt_width is None
                ):
                    raise RuntimeError("批量生成没有返回受核对的序列长度和 prompt 宽度")
                lengths = generated.completion_lengths.tolist()
                if len(lengths) != count:
                    raise RuntimeError("批量生成返回的回答数与请求不一致")
                for local_index, length in enumerate(lengths):
                    if length < 1:
                        raise RuntimeError("批量生成返回空 completion")
                    tokens = generated.sequences[
                        local_index,
                        generated.prompt_width : generated.prompt_width + length,
                    ].tolist()
                    rows.append((first + local_index, tokens, row_seeds[local_index] if seeded else None, count, measurement))
                self._emit_phase(
                    "generation_batch",
                    physical_generation_batch=count,
                    configured_capacity=self.generation_physical_batch_size,
                    max_padded_prompt_tokens=self.max_padded_prompt_tokens,
                    prompt_tokens=tokens_in_batch if len(prompts) > 1 else len(prompt_tokens[0]),
                    shared_image_prompt=shared_image,
                    prompt_groups=len(set(group_indices)),
                    completion_tokens=sum(lengths),
                    request_samples=count,
                    **measurement,
                )
                del generated

            grouped_sequences = [[] for _ in prompts]
            for index, tokens, seed, count, generation_measurement in rows:
                group_index, sample_index = divmod(index, num_samples)
                prompt_ids = prompt_tokens[group_index]
                inputs = prompt_rows[group_index]
                logprobs, score_measurement = self._score_generated(
                    inputs, prompt_ids, tokens, score_completion=score_completion,
                )
                text = self.tokenizer.decode(tokens, skip_special_tokens=False)
                stopped = bool(tokens and tokens[-1] in eos_ids) or any(
                    value in text for value in stop_strings
                )
                grouped_sequences[group_index].append(
                    trio.types.SampleSequence(
                        tokens=tokens,
                        logprobs=logprobs,
                        text=text,
                        stop_reason="stop" if stopped else "length",
                    )
                )
                if score_completion:
                    self._emit_phase(
                        "old_policy_scoring",
                        sample_index=sample_index,
                        completion_tokens=len(tokens),
                        **score_measurement,
                    )
                self._emit_phase(
                    "sample",
                    sample_index=sample_index,
                    physical_generation_batch=count,
                    prompt_tokens=len(prompt_ids),
                    completion_tokens=len(tokens),
                    seed=seed,
                    generation_batch_seconds=generation_measurement["seconds"],
                    old_policy_logprob_seconds=score_measurement["seconds"],
                )
            responses = []
            for inputs, ids, sequences in zip(prompt_rows, prompt_tokens, grouped_sequences, strict=True):
                prompt_logprobs, topk = (
                    self._prompt_scores(inputs, topk_prompt_logprobs)
                    if include_prompt_logprobs or topk_prompt_logprobs
                    else ([], [])
                )
                responses.append(trio.types.SampleResponse(
                    sequences=sequences,
                    prompt_logprobs=prompt_logprobs,
                    topk_prompt_logprobs=topk,
                    input_tokens=len(ids),
                    output_tokens=sum(len(sequence.tokens) for sequence in sequences),
                ))
            return responses
        finally:
            self.model.train(was_training)

    def _sample(
        self,
        prompt,
        num_samples,
        sampling_params,
        include_prompt_logprobs=False,
        topk_prompt_logprobs=0,
        *,
        score_completion=True,
    ):
        reason = self._serial_generation_reason(prompt, sampling_params, num_samples)
        if reason is not None:
            self._emit_phase("generation_contract", route="serial" if sampling_params.max_tokens != 0 else "score_only",
                             reason=reason, logical_rows=num_samples,
                             configured_capacity=self.generation_physical_batch_size)
            return self._sample_serial(
                prompt,
                num_samples,
                sampling_params,
                include_prompt_logprobs,
                topk_prompt_logprobs,
                score_completion=score_completion,
            )
        self._emit_phase("generation_contract", route="batched_shared_image" if getattr(prompt, "has_images", False) else "batched_text", reason=self.generation_batch_reason,
                         logical_rows=num_samples, configured_capacity=self.generation_physical_batch_size)
        return self._sample_batched(
            prompt,
            num_samples,
            sampling_params,
            include_prompt_logprobs,
            topk_prompt_logprobs,
            score_completion=score_completion,
        )

    def sample(
        self,
        prompt,
        num_samples,
        sampling_params,
        include_prompt_logprobs=False,
        topk_prompt_logprobs=0,
        return_text=False,
        *,
        score_completion=True,
    ):
        with self._lock:
            trace = _rollout_trace.get()
            started_at = time.time()
            if trace is not None:
                print(
                    "VISION_ROLLOUT_STARTED "
                    + json.dumps(
                        {"trace": trace, "started_at": started_at}, sort_keys=True
                    ),
                    flush=True,
                )
            try:
                response = self._sample(
                    prompt,
                    num_samples,
                    sampling_params,
                    include_prompt_logprobs,
                    topk_prompt_logprobs,
                    score_completion=score_completion,
                )
            except BaseException as error:
                if trace is not None:
                    print(
                        "VISION_ROLLOUT_ERROR "
                        + json.dumps(
                            {
                                "trace": trace,
                                "error_type": type(error).__name__,
                                "seconds": time.time() - started_at,
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                raise
            if trace is not None:
                print(
                    "VISION_ROLLOUT_FINISHED "
                    + json.dumps(
                        {
                            "trace": trace,
                            "seconds": time.time() - started_at,
                            "input_tokens": response.input_tokens,
                            "output_tokens": response.output_tokens,
                            "samples": len(response.sequences),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
            return _Completed(response)

    def _serial_generation_reason(self, prompt, sampling_params, num_samples):
        if sampling_params.max_tokens == 0:
            return "score_only_zero_completion"
        if self.generation_physical_batch_size == 1:
            return self.generation_batch_reason
        if getattr(prompt, "has_images", False):
            if self.batch_shared_image_prompt and getattr(self.model.config, "model_type", None) == "qwen3_5" and num_samples > 1:
                return None
            return "independent_image_history_not_verified" if num_samples == 1 else "shared_image_route_not_enabled"
        if getattr(self.model.config, "model_type", None) not in ("qwen3_5", "qwen3_5_text"):
            return "model_not_supported_by_verified_text_decoder"
        return None

    async def sample_async(
        self, prompt, num_samples, sampling_params, include_prompt_logprobs=False,
        topk_prompt_logprobs=0, return_text=False, *, score_completion=True,
    ):
        # One event-loop turn, not one thread per GPU request. Each request's
        # options and Python/torch seed contract are retained in original order.
        if getattr(prompt, "has_images", False) or self._serial_generation_reason(prompt, sampling_params, num_samples) is not None:
            # Do not merge unrelated multimodal histories into a packed visual cache.
            loop = asyncio.get_running_loop()
            if loop in self._pending_by_loop:
                self._flush_async_generation(loop)
            return self.sample(prompt, num_samples, sampling_params, include_prompt_logprobs,
                               topk_prompt_logprobs, return_text, score_completion=score_completion).result()
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        key = (num_samples, sampling_params.model_dump_json(exclude={"seed"}),
               sampling_params.seed is not None, include_prompt_logprobs, topk_prompt_logprobs, score_completion)
        request = (key, prompt, sampling_params, future)
        with self._lock:
            queue = self._pending_by_loop.setdefault(loop, [])
            queue.append(request)
            if len(queue) == 1:
                loop.call_soon(self._flush_async_generation, loop)
        return await future

    def _flush_async_generation(self, loop):
        with self._lock:
            pending = self._pending_by_loop.pop(loop, [])
            queue = [request for request in pending if not request[3].cancelled()]
            # Do not reorder incompatible unseeded requests or alter their options.
            while queue:
                key = queue[0][0]
                end = 1
                while end < len(queue) and queue[end][0] == key:
                    end += 1
                group, queue = queue[:end], queue[end:]
                count, _, _, include_prompt, topk_prompt, score_completion = key
                try:
                    self._emit_phase("generation_contract", route="batched_text", reason=self.generation_batch_reason,
                                     logical_rows=count * len(group), configured_capacity=self.generation_physical_batch_size,
                                     request_groups=len(group))
                    responses = self._sample_batched_groups(
                        [x[1] for x in group], count, group[0][2], include_prompt, topk_prompt,
                        group_seeds=[x[2].seed for x in group], score_completion=score_completion)
                    for request, response in zip(group, responses, strict=True):
                        if not request[3].done():
                            request[3].set_result(response)
                except Exception as exc:
                    for request in group:
                        if not request[3].done():
                            request[3].set_exception(exc)

    def compute_logprobs(self, prompt, *, _telemetry_role="student"):
        with self._lock:
            was_training = self.model.training
            self.model.eval()
            try:
                started, device = self._start_timed_phase()
                values, _ = self._prompt_scores(self._inputs(prompt))
                measurement = self._finish_timed_phase(started, device)
                self._emit_phase(
                    "teacher_scoring" if _telemetry_role == "teacher" else "prompt_logprobs",
                    role=_telemetry_role,
                    input_tokens=len(values),
                    prompt_logprob_seconds=measurement["seconds"],
                    **measurement,
                )
                return _Completed(values)
            finally:
                self.model.train(was_training)

    async def compute_logprobs_async(self, prompt, *, _telemetry_role="student"):
        return self.compute_logprobs(
            prompt, _telemetry_role=_telemetry_role
        ).result()

    async def local_action_logprobs_async(self, prompt, positions):
        """保留完整序列上下文，只返回指定 target 位置的 logprob。"""
        import torch

        if not positions:
            return []
        with self._lock:
            was_training = self.model.training
            self.model.eval()
            try:
                inputs = self._inputs(prompt)
                ids = inputs["input_ids"][0]
                if (
                    positions[0] < 1
                    or positions[-1] >= ids.numel()
                    or any(a >= b for a, b in zip(positions, positions[1:]))
                ):
                    raise ValueError("action target positions 必须递增且位于 [1, input length)")
                targets = torch.as_tensor(positions, dtype=torch.long, device=ids.device)
                started, device = self._start_timed_phase()
                with torch.no_grad():
                    hidden, head = _hidden_and_head(self.model, inputs)
                    scores = []
                    for chunk in targets.split(self.logprob_chunk_size):
                        features = hidden[0].index_select(0, (chunk - 1).to(hidden.device))
                        logits = (head(features) if head is not None else features).float()
                        labels = ids.index_select(0, chunk).to(logits.device)
                        scores.append(
                            torch.log_softmax(logits, dim=-1)
                            .gather(-1, labels[:, None])
                            .squeeze(-1)
                        )
                    result = torch.cat(scores).cpu().tolist()
                self._emit_phase(
                    "teacher_action_scoring",
                    role="teacher",
                    input_tokens=ids.numel(),
                    action_tokens=len(positions),
                    **self._finish_timed_phase(started, device),
                )
                return result
            finally:
                self.model.train(was_training)


def make_torch_sampler(model, tokenizer, args, *, processor=None, role="student", device=None):
    """Resolve a chapter's capacity once; teacher-only scoring is explicit."""
    bind_generation_batch(args)
    target = args.device if device is None else device
    if role == "student":
        import torch
        props = torch.cuda.get_device_properties(torch.device(target)) if str(target).startswith("cuda") and torch.cuda.is_available() else None
        size, reason, prompt_budget = runtime_generation_batch(args, target, props)
        args.generation_runtime_capacity = size
        args.generation_runtime_reason = reason
        args.generation_max_padded_prompt_tokens = prompt_budget
    else:
        size, reason, prompt_budget = 1, ("teacher_scoring_only" if role == "teacher" else role), None
    return TorchSampler(model, tokenizer, target, args.logprob_chunk_size, processor=processor,
                        generation_physical_batch_size=size, generation_batch_reason=reason,
                        max_padded_prompt_tokens=prompt_budget,
                        batch_shared_image_prompt=role == "student" and getattr(args, "chapter", None) in ("vision-grpo", "spec-o3"))


class _EvaluationSampler:
    """Text-only evaluation never consumes old-policy logprobs."""

    def __init__(self, sampler):
        self.sampler = sampler

    def get_tokenizer(self):
        return self.sampler.get_tokenizer()

    async def sample_async(self, *args, **kwargs):
        return await self.sampler.sample_async(*args, **kwargs, score_completion=False)


def make_evaluation_sampler(model, tokenizer, args, *, chapter, processor=None):
    args.chapter = chapter
    logical = max(getattr(args, "concurrency", 1), getattr(args, "val_n", 1))
    bind_generation_batch(args, chapter, logical_ready=logical)
    return _EvaluationSampler(make_torch_sampler(model, tokenizer, args, processor=processor))
