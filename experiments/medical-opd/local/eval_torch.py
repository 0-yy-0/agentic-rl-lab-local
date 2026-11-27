"""本地 MedQA-zh / C-Eval：复用 ``experiments/medical-opd/01-eval-medical.py`` / ``01-eval-ceval.py`` 的 prompt、答案提取与分类指标。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse
import asyncio
import json
import time

import pytrio as trio

from local.sampling import make_evaluation_sampler
from local.torch_runtime import load_adapter, load_base_model
from local.upstream import load_module, parse_original_args


def arguments():
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--suite", choices=("medical", "ceval"), default="medical")
    selected, rest = selector.parse_known_args()
    source = load_module("medical-opd", f"01-eval-{selected.suite}.py")

    def add(parser):
        parser.add_argument("--adapter-path", default=None)
        parser.add_argument("--device", default="cuda:0")
        parser.add_argument(
            "--dtype", choices=("bfloat16", "float32"), default="bfloat16"
        )
        parser.add_argument("--revision", default=None)
        parser.add_argument("--logprob-chunk-size", type=int, default=64)

    args = parse_original_args(source, add, rest)
    args.suite = selected.suite
    return source, args


async def evaluate(source, args):
    from peft import PeftConfig
    from local.torch_runtime import adapter_revision

    examples = source.load_examples(args.dataset_path, args.limit)
    if not examples:
        raise ValueError("评测数据为空")
    if args.adapter_path:
        config = PeftConfig.from_pretrained(args.adapter_path)
        args.model = config.base_model_name_or_path or args.model
    args.revision = adapter_revision(args.adapter_path, args.revision)
    model, tokenizer = load_base_model(
        args.model, args.revision, args.device, args.dtype
    )
    if args.adapter_path:
        model = load_adapter(model, args.adapter_path, is_trainable=False)
    model_label = args.adapter_path or args.model
    args.output_path = args.output_path or source.default_output_path(model_label)
    stop_ids = list(
        dict.fromkeys(
            tokenizer.convert_tokens_to_ids(token)
            for token in (tokenizer.eos_token, "<|im_end|>")
            if token
        )
    )
    sampler = make_evaluation_sampler(model, tokenizer, args, chapter="medical-opd")
    sampling_params = trio.SamplingParams(
        max_tokens=args.max_tokens, temperature=args.temperature,
        top_p=args.top_p, top_k=-1, stop=stop_ids, seed=None,
    )
    semaphore = asyncio.Semaphore(args.concurrency)
    started = time.perf_counter()

    async def infer(index, row):
        prompt = source.build_prompt(row)
        messages = [
            {
                "role": "system",
                "content": getattr(
                    args, "system_message", source.CHOICE_SYSTEM_MESSAGE
                ),
            },
            {"role": "user", "content": prompt},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        tokens = tokenizer.encode(text, add_special_tokens=False)
        async with semaphore:
            response = await sampler.sample_async(
                prompt=trio.ModelInput.from_ints(tokens), num_samples=1,
                sampling_params=sampling_params,
            )
        (sequence,) = response.sequences
        completion = sequence.tokens
        if not completion:
            raise ValueError("生成返回空 completion")
        output = tokenizer.decode(completion, skip_special_tokens=False)
        prediction = source.parse_choice(output)
        answer = str(row["answer_idx"]).strip().upper()
        record = {
            "index": index,
            "question": row.get("question"),
            "answer_idx": answer,
            "prediction": prediction,
            "correct": prediction == answer,
            "output": output,
            "prompt": prompt,
            "model": model_label,
        }
        if args.suite == "ceval":
            record.update(
                row_id=row.get("row_id"),
                subject=row.get("subject"),
                source_split=row.get("source_split"),
            )
        return record

    records = await asyncio.gather(
        *(infer(index, row) for index, row in enumerate(examples))
    )
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    correct = sum(record["correct"] for record in records)
    metrics = {
        "accuracy": correct / len(records),
        "correct": correct,
        "total": len(records),
        "invalid": sum(record["prediction"] is None for record in records),
        "elapsed_seconds": time.perf_counter() - started,
        "model": model_label,
        "concurrency": args.concurrency,
        "dataset_path": str(args.dataset_path),
        "output_path": str(args.output_path),
    }
    if args.suite == "ceval":
        subjects = source.subject_metrics(records)
        metrics.update(
            by_subject=subjects,
            macro_subject_accuracy=sum(row["accuracy"] for row in subjects.values())
            / len(subjects),
        )
    else:
        metrics["system_message"] = args.system_message
    path = args.metrics_path or args.output_path.with_suffix(".metrics.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    for record in [record for record in records if not record["correct"]][
        : args.show_errors
    ]:
        print(
            f"#{record['index']} pred={record['prediction']} answer={record['answer_idx']} question={str(record['question'])[:80]}"
        )


if __name__ == "__main__":
    asyncio.run(evaluate(*arguments()))
