"""本地 AIME25 评测：沿用原章 Average@N、Pass@N 与 boxed 解析。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import asyncio
import json

from local.sampling import make_evaluation_sampler
from local.torch_runtime import adapter_revision, load_base_model
from local.upstream import load_module, parse_original_args


def arguments(source):
    def add(parser):
        parser.add_argument("--device", default="cuda:0")
        parser.add_argument(
            "--dtype", choices=("bfloat16", "float32"), default="bfloat16"
        )
        parser.add_argument("--revision", default=None)
        parser.add_argument("--logprob-chunk-size", type=int, default=64)

    return parse_original_args(source, add)


async def evaluate(source, args):
    from peft import PeftConfig, PeftModel

    dataset = source.load_aime25(args.dataset_path, args.limit)
    if args.model_path:
        config = PeftConfig.from_pretrained(args.model_path)
        args.base_model = config.base_model_name_or_path or args.base_model
    args.revision = adapter_revision(args.model_path, args.revision)
    model, tokenizer = load_base_model(
        args.base_model, args.revision, args.device, args.dtype
    )
    if args.model_path:
        model = PeftModel.from_pretrained(model, args.model_path, is_trainable=False)
    sampler = make_evaluation_sampler(model, tokenizer, args, chapter="opsd")
    semaphore = asyncio.Semaphore(args.concurrency)
    results = await asyncio.gather(
        *(
            source.evaluate_problem(index, row, sampler, tokenizer, args, semaphore)
            for index, row in enumerate(dataset)
        )
    )
    summary = source.summarize(results, args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for record in [*results, summary]:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Results: {args.output}")


if __name__ == "__main__":
    original = load_module("opsd", "00-eval-aime25.py")
    asyncio.run(evaluate(original, arguments(original)))
