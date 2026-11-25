import re
from local.types import Example


QUESTION_SUFFIX = "Provide a numerical answer without units, written inside \\boxed{}."
STRAWBERRY_ANSWER = (
    "<think>\n\n</think>\n\n"
    "Let's spell the word out and number all the letters: "
    "1) s 2) t 3) r 4) a 5) w 6) b 7) e 8) r 9) r 10) y. "
    "We have r's at positions 3, 8, and 9. "
    "There are three r's. \\boxed{3}"
)


def prompt_messages(question, source_script="01-demo-sync.py"):
    # 原 03 的答题后缀没有前导空格。
    suffix = QUESTION_SUFFIX if source_script == "03-grpo.py" else " " + QUESTION_SUFFIX
    return [
        {"role": "user", "content": "How many r's are in strawberry?" + suffix},
        {"role": "assistant", "content": STRAWBERRY_ANSWER},
        {"role": "user", "content": question + suffix},
    ]


def build_prompt(tokenizer, question, source_script):
    text = tokenizer.apply_chat_template(
        prompt_messages(question, source_script),
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if not tokens:
        # 原章在这里直接报错；否则空 prompt 会一路走到批处理里给出更难懂的形状错误。
        raise ValueError(f"prompt 为空（题目 {question[:40]!r}）；请检查 chat template")
    return tokens


def stop_sequences(tokenizer):
    return list(dict.fromkeys(token for token in (tokenizer.eos_token, "<|im_end|>") if token))


def normalize_answer(text):
    return text.replace(",", "").strip().rstrip(".")


def score_response(text, answer):
    found = re.findall(r"\\boxed\{([^}]+)\}", text)
    return float(
        bool(found) and normalize_answer(found[-1]) == normalize_answer(answer)
    )


def group_advantages(rewards):
    if len(rewards) < 2:
        raise ValueError(f"需要同题至少两条完整回答，实际 {len(rewards)} 条")
    mean = sum(rewards) / len(rewards)
    return [reward - mean for reward in rewards]  # 不除标准差。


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
