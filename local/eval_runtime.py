"""共享模型加载，AIME 的逐题评测与汇总直接调用原章函数。"""

import asyncio
import json
from pathlib import Path

from local.sampling import make_evaluation_sampler
from local.torch_runtime import load_base_model, adapter_revision
from local.upstream import load_module, parse_original_args


def run_aime(chapter, argv=None):
    original = load_module(chapter, "eval.py")

    def local_arguments(parser):
        parser.add_argument(
            "--adapter",
            dest="model_path",
            help="本地 PEFT adapter 目录；与 --model-path 同义",
        )
        parser.add_argument("--device", default="cuda:0")
        parser.add_argument(
            "--dtype", choices=("bfloat16", "float32"), default="bfloat16"
        )
        parser.add_argument("--revision", default=None)
        parser.add_argument("--logprob-chunk-size", type=int, default=64)

    args = parse_original_args(original, local_arguments, argv)
    if args.output.exists():
        raise FileExistsError(f"请选择新的 --output：{args.output}")
    if args.model_path:
        from peft import PeftConfig, PeftModel

        path = Path(args.model_path)
        if not (path / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"--model-path 需要包含 adapter_config.json 的本地目录：{path}"
            )
        config = PeftConfig.from_pretrained(str(path))
        args.base_model = config.base_model_name_or_path or args.base_model
    args.revision = adapter_revision(args.model_path, args.revision)
    model, tokenizer = load_base_model(
        args.base_model, args.revision, args.device, args.dtype
    )
    if args.model_path:
        model = PeftModel.from_pretrained(model, str(path), is_trainable=False)
    sampler = make_evaluation_sampler(model, tokenizer, args, chapter=chapter)
    dataset = original.load_aime25(args.dataset_path, args.limit)

    async def evaluate():
        semaphore = asyncio.Semaphore(args.concurrency)
        return list(
            await asyncio.gather(
                *[
                    original.evaluate_problem(
                        index, dict(row), sampler, tokenizer, args, semaphore
                    )
                    for index, row in enumerate(dataset)
                ]
            )
        )

    results = asyncio.run(evaluate())
    summary = original.summarize(results, args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        for row in [*results, summary]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"评测结果：{args.output}")
