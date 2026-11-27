"""把 ``train.py`` 的取题顺序（按 questions_per_batch 轮转）写成 verl 可直接读取的 JSONL。"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from local.upstream import load_module


def main(args):
    data = load_module("tournament-grpo", "data.py")
    examples = data.load_examples(args.data)
    batches = len(examples) // args.questions_per_batch
    if not batches:
        raise ValueError("数据量需达到 questions-per-batch，原章丢弃不完整尾批")
    stream = [
        examples[((step % batches) * args.questions_per_batch) + offset]
        for step in range(args.max_steps)
        for offset in range(args.questions_per_batch)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream_file:
        for index, example in enumerate(stream):
            row = {
                "data_source": "tutorial_tournament_grpo",
                "prompt": [{"role": "user", "content": example.query}],
                "reward_model": {"style": "rule", "ground_truth": ""},
                "extra_info": {"index": index, "example": asdict(example)},
            }
            stream_file.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(stream)} 道问题，{args.max_steps} 轮，写入 {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "datasets/train.jsonl",
    )
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--questions-per-batch", type=int, default=8)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "data/train.jsonl"
    )
    main(parser.parse_args())
