# medical-opd：四阶段医疗蒸馏（本地执行）

把 `experiments/medical-opd/02-medical-sft.py` → `03-medical-opd-*` → `04-ceval-opd-async.py` → `05-interleaved-multi-teacher-opd.py` 串成一条本地流水线：先做 assistant-only mask 的 SFT，再用医疗 SFT 权重当教师做 OPD，接着用 C-Eval 续训，最后两个教师交替训练。`experiments/medical-opd/*.py` 不改，数据、prompt、调度和指标全部经 `load_module` 复用。环境见[本地运行环境](../../../local/README.md)，数据用 `experiments/medical-opd/00-download-dataset.py` 准备。

## 入口命令

```bash
python experiments/medical-opd/00-download-dataset.py

bash experiments/medical-opd/local/run_torch.sh sft
SFT_ADAPTER=outputs/medical-sft-torch/epoch003 bash experiments/medical-opd/local/run_torch.sh medical
STUDENT_STATE=outputs/medical-opd-torch/step000300 bash experiments/medical-opd/local/run_torch.sh ceval
SFT_ADAPTER=outputs/medical-sft-torch/epoch003 bash experiments/medical-opd/local/run_torch.sh multi

bash experiments/medical-opd/local/run_verl.sh sft   # 同一组阶段，输出落在 *-verl
```

第一个位置参数是 `sft|medical|ceval|multi`，不写默认 `medical`。`medical` / `multi` 必须有 `SFT_ADAPTER`，`ceval` 必须有 `STUDENT_STATE`；两者都指向某个保存出来的 adapter 目录，不是 `outputs/` 下的阶段根目录。verl 版本用 `NPROC_PER_NODE` 起 `torchrun`。

## 输出

Torch 各阶段写到 `outputs/medical-{sft,opd,ceval,multi}-torch/<tag>`，verl 写到同名的 `-verl` 目录。`<tag>` 形如 `epoch003` 或 `step000300`；SFT 每个 epoch 存一次，其余阶段按 `run_*.sh` 里的 `--save-every-steps`（300 / 300 / 50 / 50）保存，均可命令行覆盖。每个 checkpoint 目录自带 tokenizer 与 `training_state.pt`，verl 版本另带 `adapter/`。

## 教师怎么路由

`common.py` 的 `teachers` 按阶段返回：`ceval` 用 `BaseTeacher`，即学生模型关掉 adapter 的前向；`medical` / `multi` 从 `--teacher-model-path`（默认接 `--medical-teacher-model-path`）或 `--teacher-base-model` 另装一份本地权重。OPD 在同一 token ID 上作差，词表不一致时直接报「student/teacher 词表必须一致」。多教师阶段按任务把医疗题和 C-Eval 题分给对应教师。

## torch 与 verl

torch 侧各阶段自己反向与 Adam 更新；verl 侧 `train_verl.py` 只把阶段采到的 Datum 交给 `TrainingWorker`：SFT 用 `cross_entropy` 加 mask 权重，OPD 用 `importance_sampling`，`token_mean` 的分母是 completion token 数。教师打分发生在采样循环里，与后端无关。

## 与 experiments/medical-opd/*.py 的差别

`02-medical-sft.py`、`03-medical-opd-*.py` 这些脚本每个阶段新建远端 LoRA client；本地版用本地 PEFT，四个阶段靠 adapter 目录串联，SFT 的 mask 与 OPD 的逐 token 目标仍取脚本里的实现。执行选项由 `source_args` 追加，阶段超参沿用各脚本的默认值与校验。

## 评测

`eval_torch.py` 复用 `01-eval-medical.py` / `01-eval-ceval.py` 的 prompt 与指标，`--suite` 默认 `medical`；不传 `--adapter-path` 就评测基座。

```bash
python experiments/medical-opd/local/eval_torch.py --suite medical --adapter-path outputs/medical-opd-torch/step000300
python experiments/medical-opd/local/eval_torch.py --suite ceval --adapter-path outputs/medical-ceval-torch/step000300
```

## 本章文件

- `common.py`：参数装配、teacher 路由、rollout 调度、指标
- `sft_common.py`：SFT 阶段的参数与指标
- `train_sft_torch.py` / `train_sft_verl.py`：masked SFT 两后端
- `train_torch.py` / `train_verl.py`：OPD / C-Eval / 多教师三阶段两后端
- `eval_torch.py`：MedQA-zh 与 C-Eval 本地评测
- `run_torch.sh` / `run_verl.sh`：按阶段分派的启动脚本
