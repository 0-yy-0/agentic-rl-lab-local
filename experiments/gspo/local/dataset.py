import random

from experiments.gspo.data import load_examples
from local.upstream import load_module
from local.verl_dataset import ChapterDataset


class GSPODataset(ChapterDataset):
    """直接读取原章 DAPO-Math 训练集，按相同种子打乱题序。"""

    def load_rows(self):
        """返回提示、原始答案和供章节采样入口使用的题目信息。"""
        examples = []
        for path in self.data_files:
            examples.extend(load_examples(path))
        random.Random(self.config.seed).shuffle(examples)
        if self.max_samples > 0:
            examples = examples[:self.max_samples]
        for index, example in enumerate(examples):
            yield {
                "data_source": "tutorial_gspo",
                "prompt": [{"role": "user", "content": example.question}],
                "reward_model": {"style": "rule", "ground_truth": example.answer},
                "extra_info": {
                    "index": index,
                    "chapter": "gspo",
                    "question": example.question,
                },
            }

    def prompt_length(self, row) -> int:
        """按 GSPO 实际采样的题面后缀和模板计算提示长度。"""
        original = load_module("gspo", "rollout.py")
        return len(original.build_prompt_tokens(self.tokenizer, row["extra_info"]["question"]))
