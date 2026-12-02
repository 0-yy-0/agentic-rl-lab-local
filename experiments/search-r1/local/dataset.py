from collections.abc import Iterator
from dataclasses import asdict
import random

from local.upstream import load_module
from local.verl_dataset import ChapterDataset


class SearchR1Dataset(ChapterDataset):
    """直接读取原章训练题，按固定种子打乱后交给 verl 循环取题。"""

    def load_rows(self) -> Iterator[dict]:
        """逐条产出原题及其评分信息，保留原章的题序。"""
        data = load_module("search-r1", "data.py")
        examples = [
            example
            for path in self.data_files
            for example in data.load_examples(path)
        ]
        random.Random(self.config.seed).shuffle(examples)
        if self.max_samples > 0:
            examples = examples[: self.max_samples]
        if not examples:
            raise ValueError("训练数据为空，请运行 experiments/search-r1/prepare_data.py")
        for index, example in enumerate(examples):
            yield {
                "data_source": "tutorial_search_r1",
                "prompt": [{"role": "user", "content": example.question}],
                "reward_model": {"style": "rule", "ground_truth": ""},
                "extra_info": {"index": index, "example": asdict(example)},
            }

    def prompt_length(self, row) -> int:
        """按采样时的 system 消息、工具定义和生成前缀计数。"""
        protocol = load_module("search-r1", "protocol.py")
        messages = protocol.initial_messages(row["extra_info"]["example"]["question"])
        return len(protocol.build_prompt(self.tokenizer, messages))
