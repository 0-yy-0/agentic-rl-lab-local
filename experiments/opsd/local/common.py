"""复用 ``experiments/opsd/01-opsd-*.py`` 的题目、特权参考解答 prompt 和逐题蒸馏信号。"""

import argparse
import asyncio

from local.distillation_ops import BaseTeacher, source_args
from local.upstream import load_module


class PromptCompletionTeacher:
    """teacher 打分的 logprob 入口统一叫 compute_logprobs*（PyTRIO SDK 0.2.9 的名字）。

    ``experiments/opsd/01-opsd-*.py`` 以 `teacher_client.completion_logprobs*` 调用 teacher，
    而 SDK 0.2.9 的客户端只有 `compute_logprobs*`；直接用旧名会 AttributeError。
    这里把旧名保留为别名，真实实现走 compute_logprobs*，两个后端共用同一份语义。
    """

    def __init__(self, base):
        self._base = base

    def get_tokenizer(self):
        return self._base.get_tokenizer()

    def compute_logprobs(self, prompt, completion_start):
        return self._base.completion_logprobs(prompt, completion_start)

    async def compute_logprobs_async(self, prompt, completion_start):
        return await self._base.completion_logprobs_async(prompt, completion_start)

    # 训练脚本仍按旧名调用：转发到上面的 SDK 0.2.9 名字。
    completion_logprobs = compute_logprobs
    completion_logprobs_async = compute_logprobs_async


def make_teacher(sampler, model):
    """torch 与 verl 两个入口共用的 teacher 构造点。"""
    return PromptCompletionTeacher(BaseTeacher(sampler, model))


def arguments(argv=None):
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--mode", choices=("sync", "async"), default="async")
    selected, rest = selector.parse_known_args(argv)
    source = load_module("opsd", f"01-opsd-{selected.mode}.py")
    args = source_args(source, "opsd", rest, teacher=False)
    args.mode = selected.mode
    return source, args


def sampling_params(tokenizer, args):
    import pytrio as trio

    return trio.SamplingParams(
        max_tokens=args.max_tokens,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        stop=list(
            dict.fromkeys(
                token for token in (tokenizer.eos_token, "<|im_end|>") if token
            )
        ),
    )


async def collect(source, sampler, teacher, tokenizer, rows, args, params):
    if args.mode == "sync":
        return [
            source.run_prompt_rollout(sampler, teacher, tokenizer, row, args, params)
            for row in rows
        ]
    semaphore = asyncio.Semaphore(args.max_concurrency)
    return await asyncio.gather(
        *(
            source.run_prompt_rollout_async(
                sampler, teacher, tokenizer, row, args, params, semaphore
            )
            for row in rows
        )
    )


def metrics(args, rows, rollouts, step, elapsed):
    import numpy as np

    kls = [value for rollout in rollouts for value in rollout.reverse_kls]
    lengths = [
        value for rollout in rollouts for value in rollout.completion_token_counts
    ]
    student = [value for rollout in rollouts for value in rollout.student_logprobs]
    teacher = [value for rollout in rollouts for value in rollout.teacher_logprobs]
    result = {
        "train/step": step,
        "train/learning_rate": args.learning_rate,
        "data/prompts": len(rows),
        "data/datums": len(lengths),
        "data/completion_tokens_mean": float(np.mean(lengths)),
        "data/completion_tokens_total": sum(lengths),
        "opd/reverse_kl_mean": float(np.mean(kls)),
        "opd/reverse_kl_std": float(np.std(kls)),
        "opd/advantage_mean": float(-args.kl_penalty_coef * np.mean(kls)),
        "opd/student_logprob_mean": float(np.mean(student)),
        "opd/teacher_logprob_mean": float(np.mean(teacher)),
        "time/step_elapsed_time": elapsed,
    }
    if args.log_sample_every_steps > 0 and step % args.log_sample_every_steps == 0:
        sample = next(
            (rollout.sample_text for rollout in rollouts if rollout.sample_text), None
        )
        if sample is not None:
            result["sample/student_completion"] = sample
    return result


def checkpoint_log(paths, step):
    return {
        "checkpoint/step": step,
        "checkpoint/state_path": paths["state"],
        "checkpoint/sampler_weights_path": paths["sampler_weights"],
    }
