# 用 PyTorch 运行 GRPO

按[环境安装](../../../local/README.md)激活 PyTorch 环境。依赖已包含 SwanLab。设置指向固定 Qwen3.5-4B 快照的 `MODEL_DIR`，从仓库根目录运行。

与原教程一致，默认使用 SwanLab 在线记录，在线运行前先执行 `swanlab login`。没有 SwanLab 账户时，在命令末尾追加 `--swanlab-mode offline`：记录仍写入 `metrics.jsonl`，只不上传。

`--revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` 是本章实测用的 Qwen3.5-4B 快照提交，需事先下载到 `MODEL_DIR`。

## 快速运行：10 轮

下面定义的函数供本页命令共用。每次调用都为训练选择一个尚不存在的输出目录，因此重跑不会撞上已有目录。函数导出 `GRPO_OUTPUT_DIR`，指向本次训练的输出目录。重载指定运行时，请使用那次运行的目录。每轮取 4 道题，每题生成 8 条回答，每条最多 512 token。

```bash
run_grpo_torch() {
  local output_prefix="$1"
  shift
  GRPO_OUTPUT_DIR="$(python - "$output_prefix" <<'PYTHON'
import os
import sys
from uuid import uuid4

while True:
    path = f"{sys.argv[1]}-{uuid4().hex}"
    if not os.path.lexists(path):
        print(path)
        break
PYTHON
  )" || return
  export GRPO_OUTPUT_DIR
  python -m experiments.grpo.local.train_torch \
    --base-model "${MODEL_DIR:?请设置模型目录}" \
    --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
    --source-script 01-demo-sync.py \
    --batch-size 4 --group-size 8 --max-tokens 512 \
    --target-modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,in_proj_b,out_proj,lm_head \
    --reduction sum --output-dir "$GRPO_OUTPUT_DIR" "$@"
}

run_grpo_torch outputs/grpo-torch-quick --steps 10 --loss-fn importance_sampling
```

`--target-modules` 里的模块名在本章实测的 Qwen3.5-4B 上全部命中。默认开启严格匹配：任何一个名字在该模型上找不到都会被直接报错并列出缺失项，不会静默少挂一层 LoRA。换模型时要按实际模块名调整这个列表。

## 管线检查：1 轮

```bash
run_grpo_torch outputs/grpo-torch-smoke --steps 1 --batch-size 2 --group-size 2 --max-tokens 64 \
  --loss-fn importance_sampling --swanlab-mode offline
```

这条命令检查数据、生成和保存流程。只有同一组出现不同奖励时才产生组内优势。核验参数更新时，使用快速配置并检查 `train/optimizer_updates`；它等于 0 表示本轮整组奖励相同，看 `frac_degenerate` 决定是否加题或换配置。

## 比较损失函数：各 30 轮

```bash
run_grpo_torch outputs/grpo-torch-30-is --steps 30 --loss-fn importance_sampling
run_grpo_torch outputs/grpo-torch-30-ppo --steps 30 --loss-fn ppo --ppo-clip 0.2
run_grpo_torch outputs/grpo-torch-30-cispo --steps 30 --loss-fn cispo
```

## 看代码和训练结果

从 [train_torch.py](train_torch.py) 的 `main` 开始。`collect_rollouts` 收集生成结果、评分并计算组内优势。`update_policy` 使用当前策略的带梯度 logprob 和生成时保存的旧 logprob，计算[损失](loss.py)，累积梯度并更新一次。

生成默认将本轮回答一起提交。`--generation-physical-batch-size` 可以限制同时生成的回答数，以控制显存；它按行切分，同一题的 8 条回答可能被拆到两个批次里，但每题的回答数不变。

`--microbatch-size` 控制每次计算梯度的回答数，默认为 1。**把它调到大于 1 会切换到批量前向路径**（`local/torch_runtime.py` 的 `_batched_text_target_logprobs`）。这条路径不在本章 GPU 验收用的命令里，因此没有实测耗时和数值对照记录；要用它省显存，请先自己确认同一批回答在 `1` 与 `N` 下算出的 logprob 一致。

温度与词表截断：本章记录的旧 logprob 是在模型原始分布上算的，所以 `--temperature` 只接受 1、`--top-p` 只接受 1、`--top-k` 只接受 -1。传其它值会直接报错，而不是悄悄算出一个失真的重要性权重。

## 保存与重载

训练指标写入 `metrics.jsonl`，最终 LoRA 权重保存到输出目录中的 `final/`。在线或离线记录分别使用 `--swanlab-mode online` 或 `offline`。指标含义见[日志说明](../../../local/LOGGING.md)。

`final/` 里还有 `training_state.pt`（优化器与 RNG 状态），当前仓库没有读取它的续训入口。

要在独立进程里验证这份权重能加载并推理，按[环境说明里的重载片段](../../../local/README.md) 在运行训练命令的同一个 Shell 中执行。

三种损失的示例每轮最多更新一次，曲线不足以判断算法优劣。
