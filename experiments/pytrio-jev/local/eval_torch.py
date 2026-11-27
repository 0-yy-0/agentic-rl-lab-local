"""用 ``experiments/pytrio-jev/eval.py`` 五个 suite 的解析、accuracy、ECE 与 Brier 指标评测本地权重。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import asyncio
import json
import time

from common import inference_arguments, load_sampler
from local.upstream import load_module


async def evaluate(source, args):
    sampler, tokenizer = load_sampler(args)
    encoder = source.Encoder(tokenizer)
    temperature = (
        json.loads(args.calibration.read_text())["temperature"]
        if args.calibration
        else 1.0
    )
    names = list(source.SUITES) if args.suite == "all" else [args.suite]
    results = [
        await source.evaluate_suite(
            sampler, encoder, name, temperature, args.concurrency
        )
        for name in names
    ]
    source.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = args.tag or (f"trained-{int(time.time())}" if args.weights else "base")
    output = source.OUTPUT_DIR / f"eval-{tag}.json"
    result = {"weights": args.weights, "temperature": temperature, "results": results}
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"写出 {output}")


if __name__ == "__main__":
    original = load_module("pytrio-jev", "eval.py")
    asyncio.run(evaluate(original, inference_arguments(original)))
