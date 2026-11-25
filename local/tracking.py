"""SwanLab 与 JSONL 共用同一份训练记录；step 保留各章的轮次约定。"""

import json
from pathlib import Path


def add_tracking_args(parser, *, chapter):
    parser.add_argument(
        "--swanlab-mode",
        choices=("online", "local", "offline", "disabled"),
        default="online",
    )
    parser.add_argument("--swanlab-project", default=f"agentic-rl-lab-{chapter}")
    parser.add_argument("--swanlab-workspace", default=None)
    parser.add_argument(
        "--run-name", default=None, help="SwanLab 实验名；默认使用输出目录名"
    )
    parser.add_argument(
        "--swanlab-logdir", type=Path, default=None, help="默认写入输出目录下的 swanlog"
    )


def checkpoint_metrics(paths, *, prefix="save/checkpoint"):
    return {
        f"{prefix}/state_path": paths["state"],
        f"{prefix}/sampler_weights_path": paths["sampler_weights"],
    }


class TrainingLogger:
    """记录器只写入调用方给定的指标；各章负责定义指标的统计口径。"""

    def __init__(self, args, config):
        self.args = args
        self.config = config
        self.run = None
        self.swanlab = None
        self.file = None

    def __enter__(self):
        self.file = (self.args.output_dir / "metrics.jsonl").open("w", encoding="utf-8")
        try:
            if self.args.swanlab_mode != "disabled":
                import swanlab

                self.swanlab = swanlab
                self.run = swanlab.init(
                    project=self.args.swanlab_project,
                    workspace=self.args.swanlab_workspace,
                    experiment_name=self.args.run_name or self.args.output_dir.name,
                    mode=self.args.swanlab_mode,
                    config=self.config,
                    tags=list(
                        dict.fromkeys(
                            [
                                *self.config.get(
                                    "tracking_tags", [self.args.chapter.upper()]
                                ),
                                getattr(
                                    self.args,
                                    "backend",
                                    self.config.get("execution_backend", "torch"),
                                ).upper(),
                            ]
                        )
                    ),
                    logdir=str(
                        self.args.swanlab_logdir or self.args.output_dir / "swanlog"
                    ),
                )
        except BaseException:
            self.file.close()
            raise
        return self

    def log(self, metrics, *, step):
        record = {"tutorial/step": step, **metrics}
        line = json.dumps({"step": step, **record}, ensure_ascii=False, allow_nan=False)
        self.file.write(line + "\n")
        self.file.flush()
        print(line, flush=True)
        if self.run is not None:
            payload = {
                key: self.swanlab.Text(value) if isinstance(value, str) else value
                for key, value in record.items()
                if value is not None
            }
            self.swanlab.log(payload, step=step)

    def __exit__(self, error_type, error, traceback):
        try:
            if self.run is not None:
                if error is None:
                    self.run.finish()
                elif isinstance(error, KeyboardInterrupt):
                    self.run.finish(state="aborted")
                else:
                    self.run.finish(
                        state="crashed", error=f"{type(error).__name__}: {error}"
                    )
        finally:
            if self.file is not None:
                self.file.close()
        return False
