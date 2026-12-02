import random

from verl.utils.tokenizer import build_multimodal_processor_inputs, normalize_token_ids
from verl.utils.tokenizer.chat_template import apply_chat_template

from experiments.dapo.data import load_examples
from local.upstream import load_module
from local.verl_dataset import ChapterDataset

QUESTION_SUFFIX = load_module("dapo", "rollout.py").QUESTION_SUFFIX


class DAPODataset(ChapterDataset):
    """读取原章 DAPO-Math 数据，为 verl 内置 DAPO 提供训练记录。"""

    def load_rows(self):
        """按种子打乱题序，保留数据来源、标准答案和输出格式要求。"""
        examples = []
        for path in self.data_files:
            examples.extend(load_examples(path))
        random.Random(self.config.seed).shuffle(examples)
        if self.max_samples > 0:
            examples = examples[:self.max_samples]
        for index, example in enumerate(examples):
            yield {
                "data_source": example.data_source,
                "prompt": [
                    {"role": "user", "content": example.question.strip() + QUESTION_SUFFIX}
                ],
                "reward_model": {"style": "rule", "ground_truth": example.answer},
                "extra_info": {
                    "index": index,
                    "chapter": "dapo",
                    "id": example.id,
                    "question": example.question,
                    "answer": example.answer,
                },
            }

    def prompt_length(self, row) -> int:
        """按原生单轮 AgentLoop 的模板参数计算提示长度。"""
        if getattr(self.processor, "image_processor", None) is not None:
            text = apply_chat_template(
                self.processor,
                row["prompt"],
                tokenize=False,
                add_generation_prompt=True,
                **self.apply_chat_template_kwargs,
            )
            tokens = build_multimodal_processor_inputs(
                self.processor,
                text=[text],
                mm_processor_kwargs=self.config.get("mm_processor_kwargs"),
            )["input_ids"]
        else:
            tokens = apply_chat_template(
                self.tokenizer,
                row["prompt"],
                tokenize=True,
                add_generation_prompt=True,
                tools=None,
                **self.apply_chat_template_kwargs,
            )
        return len(normalize_token_ids(tokens))
