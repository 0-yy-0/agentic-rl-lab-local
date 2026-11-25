"""GeoQA 图文提示、选项奖励和组内优势复用原章。"""

import asyncio

from local.upstream import load_module
from local.sampling import reset_rollout_trace, set_rollout_trace

official = load_module("vision-grpo", "train.py")


async def collect(args, sampler, tokenizer, image_processor, train_data, step):
    rows = list(official.pick_batch(train_data, step, args.batch_size))
    params = official.trio.SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        stop="<|im_end|>",
    )
    async def run_group(group_index, row):
        trace_token = set_rollout_trace(
            {
                "chapter": "vision-grpo",
                "step": step,
                "group_index": group_index,
                "geoqa_id": str(row["id"]),
            }
        )
        try:
            return await official.run_rollout_group(
                sampler,
                tokenizer,
                official.build_prompt_chunks(
                    tokenizer,
                    image_processor,
                    row["image"],
                    str(row["subject"]),
                    [str(choice) for choice in row["choices"]],
                ),
                official.CHOICE_LETTERS[int(row["label"])],
                params,
                args.group_size,
            )
        finally:
            reset_rollout_trace(trace_token)

    groups = await asyncio.gather(
        *(run_group(group_index, row) for group_index, row in enumerate(rows))
    )
    datums, samples, rewards = [], [], []
    degenerate = 0
    for row, group in zip(rows, groups, strict=True):
        samples.extend(group.samples)
        group_rewards = [sample.reward for sample in group.samples]
        rewards.append(sum(group_rewards) / len(group_rewards))
        if args.show_samples:
            print(
                f"GeoQA id={row['id']} gold={official.CHOICE_LETTERS[int(row['label'])]}"
            )
            for index, sample in enumerate(group.samples):
                print(
                    f"  sample={index} predicted={sample.predicted_choice} "
                    f"reward={sample.reward:.0f} text={sample.text!r}"
                )
        if len(set(group_rewards)) == 1:
            degenerate += 1
            continue
        datums.extend(
            official.build_grpo_datum(group, sample)
            for sample in group.samples
            if sample.tokens
        )
    return datums, {
        "reward": sum(rewards) / len(rewards),
        "format_rate": sum(sample.predicted_choice is not None for sample in samples)
        / len(samples),
        "degenerate_fraction": degenerate / len(groups),
        "train_datums": len(datums),
        "rollout/completion_tokens_mean": sum(len(sample.tokens) for sample in samples)
        / len(samples),
    }
