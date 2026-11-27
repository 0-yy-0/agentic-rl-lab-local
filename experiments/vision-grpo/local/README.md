# 在本地 GPU 上运行 Vision-GRPO

用单张 GPU 和 Qwen3.5-4B 跑 GeoQA 图文选择题：给一张几何图和四个选项，模型输出 `<boxed{A|B|C|D}>`，答对记 1、答错记 0，减去组内平均后做 GRPO。先[安装环境](../../../local/README.md)。

## 本章跑什么

图片经章节的 `build_prompt_chunks` 变成视觉 token，和题干一起进模型；视觉位置只做前向，只有回答 token 参与损失。每题采 `--group-size` 条回答，`--max-tokens` 限制回答长度。整组全对或全错的题没有组内优势，`collect` 会跳过这道题、不为它产出 Datum；`degenerate_fraction` 是这类题在本批中的占比，一批全是这种题时本轮不更新参数。题干措辞、图像处理和答案解析都调用 `experiments/vision-grpo/train.py` 的函数。

## 入口命令

图片来自 `hz2475/geoQA`，下载脚本把它拆成训练集与固定 100 条测试集：

```bash
python experiments/vision-grpo/download-dataset.py
```

产物是 `experiments/vision-grpo/datasets/train.parquet` 和 `test.parquet`。Torch 后端：

```bash
python experiments/vision-grpo/local/train_torch.py \
  --steps 10 --batch-size 4 --group-size 4 --max-tokens 64 \
  --loss-reduction sum --swanlab-mode disabled \
  --output-dir outputs/vision-grpo-torch

python experiments/vision-grpo/local/eval_torch.py \
  --model-path outputs/vision-grpo-torch/step-10 \
  --output outputs/vision-grpo-eval/eval-results.json
```

`--save-every` 控制 checkpoint 间隔，最后一步总会保存。verl 后端要用 `torchrun`，`build_worker` 依赖 `LOCAL_RANK`：

```bash
torchrun --standalone --nproc_per_node=1 \
  experiments/vision-grpo/local/train_verl.py \
  --steps 10 --batch-size 4 --group-size 4 --max-tokens 64 \
  --loss-reduction sum --swanlab-mode disabled \
  --output-dir outputs/vision-grpo-verl
```

`--loss-reduction` 两个后端都必填：`sum` 直接求和，`token_mean` 除以有训练信号的 token 数。

## 输出

Torch 训练按 `--save-every` 写 `step-<N>` 目录，评测把 accuracy 与 format_rate 写进 `--output` 的 JSON。verl 训练写 `outputs/vision-grpo-verl/global_step_<N>/actor`，评测同样走 [eval_torch.py](eval_torch.py)，用 `--model-path` 指向该目录。

## 与章节脚本的差别

`experiments/vision-grpo/train.py` 用 PyTRIO 远端训练；这里换成单卡 HF 模型加 PEFT。Torch 侧每个回答一次前向与反向，整轮一次 `optimizer.step()`。verl 侧把同一批 Datum 交给 `TrainingWorker`，损失类型是 `importance_sampling`；[train_verl.py](train_verl.py) 把 `AutoImageProcessor` 挂到 `worker.model_config.processor`，采样器用 worker 的引擎模块，训练位仍由 Datum 的 mask 决定。

## 本章文件

| 文件 | 作用 |
| --- | --- |
| [task.py](task.py) | 复用章节的取批、prompt chunk、rollout 与 Datum 构造 |
| [train_torch.py](train_torch.py) | Torch 入口：图文 rollout、IS 损失、保存 |
| [train_verl.py](train_verl.py) | verl 入口：图像处理器与引擎模块接入 |
| [eval_torch.py](eval_torch.py) | 固定测试集评测，写 accuracy / format_rate |
