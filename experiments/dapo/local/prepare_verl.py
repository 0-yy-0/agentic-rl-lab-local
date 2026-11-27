"""把 DAPO-Math 训练集写成 verl 可直接读取的 JSONL。

与 ``experiments/grpo/local/prepare_verl.py`` 同一个目的：``train.py`` 在 PyTRIO 上按题取数，
verl 侧先落一份数据文件，训练时再逐题读取。区别在于 DAPO 没有自己的 AgentLoop，
prompt 必须在这里按 ``experiments/dapo/rollout.py`` 的 ``build_prompt_tokens`` 规则拼好（题面 + 输出
格式后缀），交给 verl 内置的单轮 AgentLoop 套 chat template。verl 的
``enable_thinking=false`` 由 ``local/verl_base.yaml`` 的 ``data.apply_chat_template_kwargs``
统一给出，与本文件的选择一致。

题序与 ``train.py`` 一致：先 ``shuffled_examples(args.data, args.seed)`` 再按
``--max-train-samples`` 截断，这里用同样的顺序，训练时 ``data.shuffle=false``。

只依赖 ``experiments/dapo/data.py``（纯标准库）；不导入 ``rollout.py``，因为它会拉
起 pytrio/math_verify，而本脚本只负责落数据。
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.dapo.data import shuffled_examples

# 与 experiments/dapo/rollout.py 的 QUESTION_SUFFIX 逐字相同；在此重写是为了
# 不依赖 rollout 的第三方导入。
QUESTION_SUFFIX = (
    "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
)


def main(args):
    examples = shuffled_examples(args.data, args.seed)
    if args.max_train_samples > 0:
        examples = examples[: args.max_train_samples]
    if not examples:
        raise ValueError("训练数据为空")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for index, example in enumerate(examples):
            row = {
                # 原生 default_compute_score 按这个名字分派到 math_dapo（±1）。
                "data_source": example.data_source,
                # 与 rollout.py 的 build_prompt_tokens 输出相同：question.strip() + QUESTION_SUFFIX。
                "prompt": [
                    {"role": "user", "content": example.question.strip() + QUESTION_SUFFIX}
                ],
                "reward_model": {"style": "rule", "ground_truth": example.answer},
                "extra_info": {
                    "index": index,
                    "chapter": "dapo",
                    "id": example.id,
                    "question": example.question,
                    "answer": example.answer,
                    "example": asdict(example),
                },
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(examples)} 道题，写入 {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "experiments/dapo/datasets/train.jsonl",
        help="原章 prepare_data.py 生成的训练集",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=0,
        help="只保留前 N 道题（打乱后）；0 表示整份训练集",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="与原章 train.py 的 --seed 一致，用于打乱题序",
    )
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "data/train.jsonl"
    )
    main(parser.parse_args())
