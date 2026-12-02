from copy import copy
import inspect
from pathlib import Path

from datasets import Dataset
from datasets.fingerprint import Hasher
from omegaconf import OmegaConf
from verl.utils.dataset.rl_dataset import RLHFDataset


class ChapterDataset(RLHFDataset):
    """逐条整理原章数据，复用 Arrow 缓存和 verl 的样本读取。"""

    def __init__(self, data_files, tokenizer, config, processor=None, max_samples=-1):
        """保存分片位置，再按原生接口加载数据与分词配置。"""
        self._row_indices = None
        super().__init__(data_files, tokenizer, config, processor, max_samples)

    def _download(self, use_origin_parquet=False):
        """各章加载器负责读取原始文件或下载 Hub 数据，保留其缓存方式。"""

    def _read_files_and_tokenize(self):
        """将记录写入原生 Arrow 缓存，恢复过滤后的分片位置。"""
        self._row_indices = getattr(self, "_row_indices", None)
        chapter = Path(inspect.getfile(type(self))).parent
        folders = {Path(__file__).parent, chapter, chapter.parent}
        fingerprint = Hasher.hash(
            {
                "source": self.source_fingerprint(),
                "config": OmegaConf.to_container(self.config, resolve=True),
                "max_samples": max(0, self.max_samples),
                "generator": type(self).load_rows,
                "implementation": [
                    (str(path), path.read_bytes())
                    for folder in sorted(folders)
                    for path in sorted(
                        {*folder.glob("*.py"), *folder.glob("*.txt"),
                         *folder.glob("templates/*.jinja")}
                    )
                ],
                "tokenizer": self.tokenizer if self.filter_overlong_prompts else None,
                "processor": self.processor if self.filter_overlong_prompts else None,
            }
        )
        dataframe = Dataset.from_generator(
            self.load_rows, cache_dir=self.cache_dir, fingerprint=fingerprint
        )
        if not len(dataframe):
            raise ValueError("训练数据为空")
        dataframe = self.maybe_filter_out_long_prompts(dataframe)
        self.dataframe = (
            dataframe
            if self._row_indices is None
            else dataframe.select(self._row_indices)
        )

    def source_fingerprint(self):
        """按输入顺序记录原文件的位置、大小和修改时间，供缓存识别数据。"""
        sources = []
        for name in self.data_files:
            path = Path(name).resolve()
            state = path.stat()
            sources.append((str(path), state.st_size, state.st_mtime_ns))
        return sources

    def maybe_filter_out_long_prompts(self, dataframe=None):
        """按各章实际采样提示的 token 数过滤，保留原章顺序。"""
        if self.filter_overlong_prompts:
            dataframe = dataframe.filter(
                lambda row: self.prompt_length(row) <= self.max_prompt_length,
                num_proc=self.num_workers,
                desc=f"Filtering prompts longer than {self.max_prompt_length} tokens",
            )
        return dataframe

    def split(self, num_splits):
        """沿用原生等长分片和尾部舍弃规则，保留子类与恢复位置。"""
        if not isinstance(num_splits, int) or num_splits <= 0:
            raise ValueError(f"num_splits 必须为正整数，实际为 {num_splits}")
        if not len(self):
            raise ValueError("不能切分空数据集")
        size = len(self) // num_splits
        indices = (
            range(len(self)) if self._row_indices is None else self._row_indices
        )
        splits = []
        for index in range(num_splits):
            start, end = index * size, (index + 1) * size
            child = copy(self)
            child.data_files = list(self.data_files)
            child.original_data_files = list(self.original_data_files)
            child._row_indices = indices[start:end]
            child.dataframe = self.dataframe.select(range(start, end))
            splits.append(child)
        return splits
