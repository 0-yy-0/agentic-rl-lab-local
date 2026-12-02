from collections.abc import Iterator
from dataclasses import asdict

from local.upstream import load_module
from local.verl_dataset import ChapterDataset


class TournamentDataset(ChapterDataset):
    """按原章顺序读取研究题，丢弃不完整尾批后交给 verl 循环取题。"""

    def load_rows(self) -> Iterator[dict]:
        """按样本上限截取原题，逐条产出完整批次中的题目与 rubric。"""
        data = load_module("tournament-grpo", "data.py")
        examples = [
            example
            for path in self.data_files
            for example in data.load_examples(path)
        ]
        if self.max_samples > 0:
            examples = examples[: self.max_samples]
        if self.filter_overlong_prompts:
            examples = [
                example
                for example in examples
                if self.prompt_length(
                    {"extra_info": {"example": {"query": example.query}}}
                ) <= self.max_prompt_length
            ]
        batch_size = self.config.train_batch_size
        batches = len(examples) // batch_size
        if not batches:
            raise ValueError(
                "数据量需达到 train_batch_size；原章训练丢弃不完整尾批"
            )
        examples = examples[: batches * batch_size]
        for index, example in enumerate(examples):
            yield {
                "data_source": "tutorial_tournament_grpo",
                "prompt": [{"role": "user", "content": example.query}],
                "reward_model": {"style": "rule", "ground_truth": ""},
                "extra_info": {"index": index, "example": asdict(example)},
            }

    def maybe_filter_out_long_prompts(self, dataframe=None):
        # load_rows 已先筛长再丢弃不完整尾批；最终表不能再删行，以免循环取题补齐残批。
        return dataframe

    def prompt_length(self, row) -> int:
        """按实际研究 prompt 计数，不附加仅用于 prepare_data 筛长的 schema。"""
        protocol = load_module("tournament-grpo", "protocol.py")
        return len(
            protocol.build_prompt(self.tokenizer, row["extra_info"]["example"]["query"])
        )
