"""沿用 ``experiments/pytrio-jev/inference.py`` 的 top-k/floor 候选分布与决策格式，读取本地 PEFT adapter。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse
import json

from common import load_sampler
from local.upstream import load_module


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--logprob-chunk-size", type=int, default=64)
    return parser.parse_args()


def main(args):
    import ast

    source = load_module("pytrio-jev", "inference.py")
    sampler, tokenizer = load_sampler(args)
    encoder = source.Encoder(tokenizer)
    if args.input:
        records = source.load_jsonl(args.input)[: args.limit]
    else:
        # ``experiments/pytrio-jev/inference.py`` 把示例写在 main 内；直接读取同一字面量，避免复制示例文本。
        tree = ast.parse(Path(source.__file__).read_text(encoding="utf-8"))
        records = next(
            ast.literal_eval(node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.List)
            and any(
                isinstance(target, ast.Name) and target.id == "records"
                for target in node.targets
            )
        )
    for record in records:
        print(f"\n=== {record['id']} ===")
        print(
            json.dumps(
                source.decide(sampler, encoder, record, args.temperature),
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == "__main__":
    main(parse_args())
