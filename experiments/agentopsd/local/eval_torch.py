"""读取 Torch 或 verl 导出的 PEFT adapter，评测沿用 ``experiments/agentopsd/eval.py`` 的 seen/unseen 划分。

输出约定与 `experiments/alfworld/local/eval_torch.py` 一致：`--output` 指向单个
JSONL，冲突只由 `open(mode="x")` 判定（已存在即报错退出，不手写 exists()
预检），`--overwrite-output` 是唯一覆盖入口。冲突在加载权重和 swanlab.init
之前判定，因此没有额外的前置校验需要维护。
"""

import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from local.sampling import make_torch_sampler
from local.tool_training import ToolTextFallback, load_policy
from local.torch_runtime import parse_chapter_args
from local.upstream import load_module


def parse_args(argv=None):
    return parse_chapter_args("agentopsd", entry="eval.py", argv=argv)


# 训练脚本记录的 SDK 包名；留成常量，方便在离线环境检查版本字段。
PYTRIO_PACKAGE = "pytrio"


def installed_version(name):
    """``eval.py`` 记录的版本字段：包不在环境里时退化为 unknown，不中断评测。"""
    try:
        return version(name)
    except PackageNotFoundError:
        return "unknown"


def open_output(args):
    """用 open(mode="x") 自己做冲突判定；已存在时给可执行的提示。"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.overwrite_output else "x"
    try:
        return args.output.open(mode, encoding="utf-8")
    except FileExistsError:
        raise SystemExit(
            f"评估输出已存在: {args.output}；如需覆盖请增加 --overwrite-output"
        ) from None


def main(args):
    import swanlab

    official = load_module("agentopsd", "eval.py")
    file = open_output(args)
    model, tokenizer = load_policy(
        args, adapter=getattr(args, "model_path", None), training=False
    )
    sampler = ToolTextFallback(
        make_torch_sampler(model, tokenizer, args)
    )
    selected_splits = (
        ["valid_seen", "valid_unseen"] if args.split == "all" else [args.split]
    )
    config = official.RolloutConfig(
        group_size=1,
        max_turns=args.max_turns,
        max_trajectory_tokens=args.max_trajectory_tokens,
        max_assistant_tokens=args.max_assistant_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        include_admissible_actions=args.include_admissible_actions,
        environment_asynchronous=args.environment_asynchronous,
    )
    swanlab.init(
        project=args.swanlab_project,
        experiment_name=args.run_name,
        mode=args.swanlab_mode,
        config=official.serializable_args(args),
        tags=["alfworld", "agentopsd", "skill-free", "evaluation", *selected_splits],
        job_type="eval",
    )
    all_metrics = {}
    with file:
        try:
            for split in selected_splits:
                games = official.discover_games(args.data_root, split)
                if args.limit_per_split > 0:
                    games = games[: args.limit_per_split]
                trajectories = []
                for games_batch in official.chunks(games, args.games_per_batch):
                    batch = official.rollout_batch(
                        sampler, tokenizer, games_batch, config
                    )
                    trajectories.extend(batch.trajectories)
                    for trajectory in batch.trajectories:
                        record = official.trajectory_record(trajectory)
                        record.update(type="trajectory", evaluation_split=split)
                        file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    file.flush()
                all_metrics.update(official.split_metrics(trajectories, split))
            file.write(
                json.dumps(
                    {
                        "type": "summary",
                        "base_model": args.base_model,
                        "model_path": args.model_path,
                        "metrics": all_metrics,
                        "skill_free": True,
                        "pytrio_version": installed_version(PYTRIO_PACKAGE),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            swanlab.log(all_metrics, step=0)
        except KeyboardInterrupt:
            swanlab.finish(state="aborted")
            raise
        except Exception as error:
            swanlab.finish(state="crashed", error=f"{type(error).__name__}: {error}")
            raise
        else:
            swanlab.finish()
    print(json.dumps(all_metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(parse_args())
