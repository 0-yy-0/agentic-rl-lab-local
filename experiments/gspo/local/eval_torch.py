"""使用原章 AIME25 prompt、采样参数和汇总函数评测本地权重。

评测逻辑在 ``local/eval_runtime.py``；本文件只保留 ``python -m`` 入口名。
"""

from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from local.eval_runtime import run_aime

if __name__ == "__main__":
    run_aime("gspo")
