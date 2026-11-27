# 用 PyTorch 运行 GRPO

从仓库根目录运行，`MODEL_DIR` 指向 Qwen3.5-4B 快照目录。环境见[安装说明](../../../local/README.md)，SwanLab 已随环境装好。

默认在线记录，先执行 `swanlab login`；不想上传就在命令末尾加 `--swanlab-mode offline`，记录只写本地目录。

## 快速运行：10 轮

`run_grpo_torch` 每调用一次选一个尚不存在的输出目录，导出为 `GRPO_OUTPUT_DIR`。每轮 4 道题，每题 4 条回答，每条最多 1024 token。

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
    --batch-size 4 --group-size 4 --max-tokens 1024 \
    --target-modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj \
    --reduction sum --output-dir "$GRPO_OUTPUT_DIR" "$@"
}

run_grpo_torch outputs/grpo-torch-quick --steps 10 --loss-fn importance_sampling
```

`--target-modules` 里的模块名在 Qwen3.5-4B 上全部命中。默认开启严格匹配：任何一个名字找不到都会直接报错并列出缺失项，不会静默少挂一层 LoRA；换模型时按实际模块名调整。

## 管线检查：1 轮

```bash
run_grpo_torch outputs/grpo-torch-smoke --steps 1 --batch-size 2 --group-size 2 --max-tokens 64 \
  --loss-fn importance_sampling --swanlab-mode offline
```

这条命令检查数据、生成和保存流程。只有同一组出现不同奖励时才产生组内优势。核验参数更新时看 `train/optimizer_updates`，它为 0 说明本轮整组奖励相同，这时看 `frac_degenerate`。

## 比较损失函数：各 30 轮

```bash
run_grpo_torch outputs/grpo-torch-30-is --steps 30 --loss-fn importance_sampling
run_grpo_torch outputs/grpo-torch-30-ppo --steps 30 --loss-fn ppo --ppo-clip 0.2
run_grpo_torch outputs/grpo-torch-30-cispo --steps 30 --loss-fn cispo
```

## 看代码和训练结果

从 [train_torch.py](train_torch.py) 的 `main` 开始。`collect_rollouts` 收集生成结果、评分并计算组内优势。`update_policy` 使用当前策略的带梯度 logprob 和生成时保存的旧 logprob，计算[损失](loss.py)，累积梯度并更新一次。

生成默认将本轮回答一起提交。`--generation-physical-batch-size` 限制同时生成的回答数，用来控制显存；它按行切分，同一题的 4 条回答可能被拆到两个批次里，但每题的回答数不变。

`--microbatch-size` 是每次计算梯度的回答数，默认 1；大于 1 会切到批量前向路径（`local/torch_runtime.py` 的 `_batched_text_target_logprobs`）。

`--temperature` 只接受 1，`--top-p` 只接受 1，`--top-k` 只接受 -1，其它值直接报错。

## 保存与重载

指标打印到终端并同步进 SwanLab，最终 LoRA 权重保存到输出目录中的 `final/`。`--swanlab-mode` 取 `online` 或 `offline`，指标含义见[日志说明](../../../local/LOGGING.md)。

`final/` 里还有 `training_state.pt`（优化器与 RNG 状态），仓库里没有读取它的续训入口。

要在独立进程里验证这份权重能加载并推理，按[环境说明里的重载片段](../../../local/README.md)在运行训练命令的同一个 Shell 中执行。
