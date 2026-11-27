"""使用 ``experiments/dapo/eval.py`` 的 AIME25 prompt、采样参数和指标评测本地模型。"""

from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from local.eval_runtime import run_aime

if __name__ == "__main__":
    run_aime("dapo")
