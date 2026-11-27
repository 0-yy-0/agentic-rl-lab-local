"""把 GSM8K 按 ``01-demo-sync.py`` / ``02-demo-async.py`` / ``03-grpo.py`` 的取题顺序写成 verl 可直接读取的 JSONL。

本章在服务端按题号取数；verl 侧由这里先落一份数据文件，训练时再逐题读取。
每行带上来源脚本名：01/02 与 03 的题面后缀和 SwanLab 项目名不同。
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.grpo.local.task import SOURCE_SCRIPTS, load_examples


def main(args):
    examples = load_examples(args)
    if not examples:
        raise ValueError("训练数据为空")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for index, example in enumerate(examples):
            row = {
                "data_source": "tutorial_grpo",
                # 题面由本章 AgentLoop 按 source_script 重新拼装；这里只保留问题本身。
                "prompt": [{"role": "user", "content": example.question}],
                "reward_model": {"style": "rule", "ground_truth": example.answer},
                "extra_info": {
                    "index": index,
                    "chapter": "grpo",
                    "source_script": args.source_script,
                    "question": example.question,
                    "example": asdict(example),
                },
            }
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(examples)} 道题，写入 {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-script",
        choices=SOURCE_SCRIPTS,
        default="01-demo-sync.py",
        help="决定题面后缀与 SwanLab 项目名；默认对齐原章主示例",
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=0,
        help="只保留前 N 道题；0 表示整份 GSM8K train",
    )
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "data/train.jsonl"
    )
    main(parser.parse_args())
