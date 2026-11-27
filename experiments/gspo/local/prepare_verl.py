"""把 GSPO 的 DAPO-Math 训练集写成 verl 可直接读取的 JSONL。

``experiments/gspo/prepare_data.py`` 产出 ``experiments/gspo/datasets/train.jsonl``，Torch 入口
直接读它；verl 需要 ``prompt`` / ``reward_model`` / ``extra_info`` 三列，所以这里
按 ``train.py`` 的题目顺序和打乱 seed 转一份。题面后缀由本章 AgentLoop 调
``experiments/gspo/rollout.py`` 的 ``build_prompt_tokens`` 重新拼装，这里只保留问题本身。
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.gspo.local.task import CHAPTER_DIR, load_examples


def main(args):
    examples = load_examples(args)
    if not examples:
        raise ValueError("训练数据为空")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for index, example in enumerate(examples):
            row = {
                "data_source": "tutorial_gspo",
                "prompt": [{"role": "user", "content": example.question}],
                "reward_model": {"style": "rule", "ground_truth": example.answer},
                "extra_info": {
                    "index": index,
                    "chapter": "gspo",
                    "question": example.question,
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
        default=CHAPTER_DIR / "datasets/train.jsonl",
        help="原章 prepare_data.py 生成的训练集；与 Torch 入口同一个文件",
    )
    parser.add_argument("--seed", type=int, default=42, help="与原章一致的打乱种子")
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=0,
        help="只保留打乱后的前 N 道题；0 表示整份训练集",
    )
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "data/train.jsonl"
    )
    main(parser.parse_args())
