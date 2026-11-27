"""按 ALFWorld 相同协议评测 TEMPO actor 的完整游戏成功率。"""

from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    entry = runpy.run_path(str(ROOT / "experiments/alfworld/local/eval_torch.py"))
    values = list(sys.argv[1:] if argv is None else argv)
    args = entry["parse_args"](
        [
            "--data-root",
            str(ROOT / "experiments/tempo/datasets/alfworld"),
            "--max-assistant-tokens",
            "512",
            "--swanlab-project",
            "agentic-rl-lab-tempo",
            "--run-name",
            "tempo-alfworld-qwen35-4b-eval",
            "--output",
            str(ROOT / "experiments/tempo/eval_results/eval-results.jsonl"),
            *values,
        ]
    )
    args.chapter = "tempo"
    entry["main"](args)


if __name__ == "__main__":
    main()
