"""DeepMath 的数据、prompt 与统计直接使用 ``experiments/general-opd`` 脚本里的定义。"""

import argparse
import asyncio

from local.distillation_ops import source_args
from local.upstream import load_module

# 教师默认值：01-demo-sync.py:51 与 02-demo-async.py:58 都是 3.8。
# 这里固定成常量，未显式传 --teacher-base-model 时不会继承曾回落到 3.6 的旧默认值。
TEACHER_BASE_MODEL = "Qwen/Qwen3.8-27B"


def arguments(argv=None):
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--mode", choices=("sync", "async"), default="sync")
    selected, rest = selector.parse_known_args(argv)
    name = "01-demo-sync.py" if selected.mode == "sync" else "02-demo-async.py"
    source = load_module("general-opd", name)
    args = source_args(source, "general-opd", rest)
    args.mode = selected.mode
    if not any(
        token == "--teacher-base-model" or token.startswith("--teacher-base-model=")
        for token in rest
    ):
        args.teacher_base_model = TEACHER_BASE_MODEL
    return source, args


def sampling_params(tokenizer, args):
    import pytrio as trio

    return trio.SamplingParams(
        max_tokens=args.max_tokens,
        seed=args.seed,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        stop=[token for token in (tokenizer.eos_token, "<|im_end|>") if token],
    )


async def collect(source, sampler, teacher, tokenizer, rows, args, params):
    import numpy as np
    import pytrio as trio

    if args.mode == "async":
        results = await asyncio.gather(
            *(
                source.run_prompt_rollout(
                    sampler, teacher, tokenizer, row, args, params
                )
                for row in rows
            )
        )
        return tuple(
            [item for result in results for item in result[index]] for index in range(3)
        )

    datums, reverse_kls, lengths = [], [], []
    for row in rows:
        prompt = source.build_prompt(
            tokenizer, row["question"], args.question_suffix, args.enable_thinking
        )
        sampled = sampler.sample(
            prompt=trio.ModelInput.from_ints(prompt),
            num_samples=args.group_size,
            sampling_params=params,
            return_text=False,
        ).result()
        for sequence in sampled.sequences:
            if not sequence.tokens:
                continue
            old = list(sequence.logprobs)
            teacher_logprobs = source.completion_teacher_logprobs(
                teacher, prompt, sequence.tokens
            )
            reverse_kl = np.asarray(old) - np.asarray(teacher_logprobs)
            datums.append(
                source.build_opd_datum(
                    prompt, sequence.tokens, old, -args.kl_penalty_coef * reverse_kl
                )
            )
            reverse_kls.extend(reverse_kl.tolist())
            lengths.append(len(sequence.tokens))
    return datums, reverse_kls, lengths


def metrics(args, datums, reverse_kls, lengths, elapsed):
    import numpy as np

    return {
        "data/datums": len(datums),
        "data/completion_tokens_mean": float(np.mean(lengths)),
        "data/completion_tokens_total": sum(lengths),
        "data/completion_tokens_per_second": sum(lengths) / elapsed,
        "opd/reverse_kl_mean": float(np.mean(reverse_kls)),
        "opd/reverse_kl_std": float(np.std(reverse_kls)),
        "train/learning_rate": args.learning_rate,
        "time/step_elapsed_time": elapsed,
    }
