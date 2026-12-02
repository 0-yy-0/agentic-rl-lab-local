from datasets import load_dataset

from experiments.grpo.local.task import SOURCE_SCRIPTS, build_prompt, load_examples
from local.verl_dataset import ChapterDataset


class GRPODataset(ChapterDataset):
    """直接加载 GSM8K，保留来源脚本及原章使用的最终答案。"""

    def load_rows(self):
        """按原始题序返回 verl 的提示、评分答案和章节信息。"""
        source_script = self.config.source_script
        if source_script not in SOURCE_SCRIPTS:
            raise ValueError(f"未知脚本：{source_script}")
        examples = load_examples(self.max_samples, dataset_names=self.data_files)
        for index, example in enumerate(examples):
            yield {
                "data_source": "tutorial_grpo",
                "prompt": [{"role": "user", "content": example.question}],
                "reward_model": {"style": "rule", "ground_truth": example.answer},
                "extra_info": {
                    "index": index,
                    "chapter": "grpo",
                    "source_script": source_script,
                    "question": example.question,
                },
            }

    def source_fingerprint(self):
        """使用 Hugging Face 数据指纹识别每个 GSM8K 输入版本。"""
        return [
            (name, load_dataset(name, "main", split="train")._fingerprint)
            for name in self.data_files
        ]

    def prompt_length(self, row):
        """使用采样入口相同的 few-shot 和题面后缀计算完整提示长度。"""
        return len(
            build_prompt(
                self.tokenizer,
                row["extra_info"]["question"],
                row["extra_info"]["source_script"],
            )
        )
