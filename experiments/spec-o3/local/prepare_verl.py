"""按 ``experiments/spec-o3/train_rl.py`` 的逐 epoch 打乱顺序准备 RL 数据；尾批的空行只供分布式对齐。"""

import argparse
import json
from pathlib import Path
import random


def main(args):
    rows = [json.loads(line) for line in args.data.read_text().splitlines()]
    if not rows:
        raise ValueError("训练集为空")
    rng, records, steps = random.Random(args.seed), [], 0
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(rows)
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            for index in range(args.batch_size):
                padding = index >= len(batch)
                example = {} if padding else batch[index]
                records.append(
                    {
                        "data_source": "tutorial_spec_o3",
                        "prompt": [
                            {"role": "user", "content": "Spectrum verification"}
                        ],
                        "reward_model": {"style": "rule", "ground_truth": ""},
                        "extra_info": {
                            "index": len(records),
                            "example": example,
                            "padding": padding,
                            "epoch": epoch,
                            "epoch_end": start + args.batch_size >= len(rows),
                        },
                    }
                )
            steps += 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(
        f"trainer.total_training_steps={steps}；data.train_batch_size={args.batch_size}"
    )
    print(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "datasets/rl/bench_rl_train.jsonl",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "data/train.jsonl"
    )
    main(parser.parse_args())
