from collections.abc import Iterator
import json
from pathlib import Path
import random

from transformers.utils.hub import extract_commit_hash

from local.tool_verl import model_input_parts
from local.upstream import load_module
from local.verl_dataset import ChapterDataset
from .verl_agent import image_processor_for


class SpectrumDataset(ChapterDataset):
    """直接加载原章 RL 数据，按 epoch 打乱并补齐尾批。"""

    def load_rows(self) -> Iterator[dict]:
        """保留逐轮顺序、全局索引和 epoch_end，填充行不承载原题。"""
        rows = [
            json.loads(line)
            for path in self.data_files
            for line in Path(path).read_text(encoding="utf-8").splitlines()
        ]
        if self.max_samples > 0:
            rows = rows[: self.max_samples]
        if not rows:
            raise ValueError("训练集为空")
        if self.filter_overlong_prompts:
            rows = [
                row
                for row in rows
                if self.prompt_length({"extra_info": {"padding": False, "example": row}})
                <= self.max_prompt_length
            ]
            if not rows:
                raise ValueError("按 max_prompt_length 过滤后训练集为空")
        batch_size = self.config.train_batch_size
        epochs = self.config.epochs
        if batch_size < 1 or epochs < 1:
            raise ValueError("train_batch_size 和 epochs 必须为正整数")
        rng = random.Random(self.config.seed)
        record_index = 0
        for epoch in range(1, epochs + 1):
            rng.shuffle(rows)
            for start in range(0, len(rows), batch_size):
                batch = rows[start : start + batch_size]
                for index in range(batch_size):
                    padding = index >= len(batch)
                    yield {
                        "data_source": "tutorial_spec_o3",
                        "prompt": [
                            {"role": "user", "content": "Spectrum verification"}
                        ],
                        "reward_model": {"style": "rule", "ground_truth": ""},
                        "extra_info": {
                            "index": record_index,
                            "example": {} if padding else batch[index],
                            "padding": padding,
                            "epoch": epoch,
                            "epoch_end": start + batch_size >= len(rows),
                        },
                    }
                    record_index += 1

    def maybe_filter_out_long_prompts(self, dataframe=None):
        # load_rows 在 shuffle 和补齐尾批前过滤原题；最终表不能逐行删除，否则批次元数据会错位。
        return dataframe

    def source_fingerprint(self):
        """过滤启用时，将实际图像资源和 PIL 处理配置加入原文件指纹。"""
        sources = super().source_fingerprint()
        if self.filter_overlong_prompts:
            rows = [
                json.loads(line)
                for path in self.data_files
                for line in Path(path).read_text(encoding="utf-8").splitlines()
            ]
            if self.max_samples > 0:
                rows = rows[: self.max_samples]
            images = []
            for row in rows:
                for name in row["images"]:
                    path = Path(name).resolve()
                    state = path.stat()
                    images.append((str(path), state.st_size, state.st_mtime_ns))
            return {
                "sources": sources,
                "images": images,
                "image_processor": self._prompt_image_processor().to_dict(),
            }
        return sources

    def _prompt_image_processor(self):
        """按实际 tokenizer 路径和可用版本复用 PIL 图像处理器。"""
        model_path = self.tokenizer.name_or_path
        revision = (
            self.tokenizer.init_kwargs.get("_commit_hash")
            or getattr(self.tokenizer, "_commit_hash", None)
            or extract_commit_hash(self.tokenizer.init_kwargs.get("tokenizer_file"), None)
            or self.tokenizer.init_kwargs.get("revision")
        )
        return image_processor_for(model_path, revision)

    def prompt_length(self, row) -> int:
        """计入真实图像展开后的初始 token；填充行只使用一个 eos。"""
        if row["extra_info"]["padding"]:
            return len([self.tokenizer.eos_token_id])
        processor = self._prompt_image_processor()
        protocol = load_module("spec-o3", "protocol.py")
        example = row["extra_info"]["example"]
        prompt, _, _ = protocol.encode_messages(
            example["messages"],
            example["images"],
            self.tokenizer,
            processor,
            generation=True,
        )
        initial, _ = model_input_parts(prompt, self.tokenizer)
        return len(initial)
