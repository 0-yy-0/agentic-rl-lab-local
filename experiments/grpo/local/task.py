"""本章的题面、few-shot 与判分；训练循环只需要这些，其余不复制进来。"""

import re
from collections import defaultdict

import torch

from local.types import Example
from local.upstream import load_module

SOURCE_SCRIPTS = ("01-demo-sync.py", "02-demo-async.py", "03-grpo.py")


def _source(name):
    """按名字取 ``experiments/grpo/`` 下的脚本。题面、few-shot、判分都以那份为准。"""
    if name not in SOURCE_SCRIPTS:
        raise ValueError(f"未知原章脚本：{name}")
    return load_module("grpo", name)


_original = _source("03-grpo.py")

QUESTION_SUFFIX = _original.QUESTION_SUFFIX
normalize_answer = _original.normalize_answer
stop_sequences = _original.get_stop_sequences
# grade_answer：取最后一个 \boxed{}，归一化后与标准答案比较。
score_response = _original.grade_answer


def prompt_messages(question, source_script="01-demo-sync.py"):
    # 01/02 的 QUESTION_SUFFIX 自带前导空格，03 没有；各用各的原值，不复述。
    module = _source(source_script)
    return [
        *module.FEWSHOT_PREFIX,
        {"role": "user", "content": question + module.QUESTION_SUFFIX},
    ]


def build_prompt(tokenizer, question, source_script="03-grpo.py"):
    return _source(source_script).build_prompt(tokenizer, question)


def group_advantages(rewards):
    if len(rewards) < 2:
        raise ValueError(f"需要同题至少两条完整回答，实际 {len(rewards)} 条")
    mean = sum(rewards) / len(rewards)
    return [reward - mean for reward in rewards]  # 不除标准差。


def grouped_advantages(token_level_rewards, response_mask, index, group_fn):
    """逐组套用本章公式，再把组优势广播到每条回答的有效 token 上。"""
    # 与 verl `compute_grpo_outcome_advantage` 同签名，唯一区别是本章不除标准差。
    scores = token_level_rewards.detach().sum(-1).tolist()
    groups = defaultdict(list)
    for row, uid in enumerate(index):
        groups[uid].append(row)
    values = torch.zeros_like(token_level_rewards)
    for rows in groups.values():
        if len(rows) < 2:
            raise ValueError("Incomplete response group: at least two answers required")
        for row, advantage in zip(
            rows, group_fn([scores[i] for i in rows]), strict=True
        ):
            values[row] = advantage
    values = values * response_mask
    return values, values.clone()


def load_examples(args):
    from datasets import load_dataset

    rows = load_dataset("openai/gsm8k", "main", split="train")
    limit = args.max_train_samples
    if limit:
        rows = rows.select(range(min(limit, len(rows))))
    examples = []
    for index, row in enumerate(rows):
        match = re.search(r"####\s*(.+)", row["answer"])
        if match is None:
            raise ValueError(f"GSM8K row {index} 没有 #### 最终答案")
        examples.append(
            Example(str(index), row["question"], normalize_answer(match.group(1)))
        )
    if not examples:
        raise ValueError("GSM8K train 为空")
    return examples


def num_steps(args, dataset_size):
    if args.all_data:
        return (dataset_size + args.groups_per_step - 1) // args.groups_per_step
    return args.max_steps


def iter_batches(args, examples=None):
    examples = (
        load_examples(args) if examples is None else examples
    )  # 按原始数据顺序读取。
    size = args.groups_per_step
    for step in range(num_steps(args, len(examples))):
        start = step * size
        indices = (
            range(start, min(start + size, len(examples)))
            if args.all_data
            else [(start + k) % len(examples) for k in range(size)]
        )
        yield [examples[index] for index in indices]


def stop_token_ids(tokenizer):
    ids = [] if tokenizer.eos_token_id is None else [tokenizer.eos_token_id]
    if "<|im_end|>" in tokenizer.get_vocab():
        ids.append(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    if not ids:
        raise ValueError("缺少 EOS / <|im_end|> 停止 token")
    return list(dict.fromkeys(ids))
