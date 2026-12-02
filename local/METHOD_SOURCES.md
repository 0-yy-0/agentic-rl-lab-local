# 方法来源与作者实现

本页按教程章节列出方法来源与公开实现，核对日期为 2026-12-02。章节可能是基础讲解、环境应用或多个方法的组合，不能逐章对应为一篇独立论文。

方法论文、作者公开实现和本教程采用的执行方式分别记录。公开代码使用某个框架，并不能单独证明论文实验使用同一套内部系统。「未确认」表示所列证据尚不足以确定对应训练阶段的后台。

| 章节 | 来源与公开实现 | 可以确认的范围 |
| --- | --- | --- |
| GRPO | [DeepSeekMath](https://arxiv.org/html/2402.03300v3) | 论文第 2.2.1 节的数学预训练比较使用 HAI-LLM；这段说明不能推广为第 4 节 GRPO 的后台，GRPO 阶段的框架本次未确认。 |
| GSPO | [Qwen 方法说明](https://qwenlm.github.io/blog/gspo/)；[verl 的 GSPO 配方](https://github.com/verl-project/verl/blob/main/examples/gspo_trainer/run_qwen3_8b_fsdp.sh) | verl 有现成实现；这不构成 Qwen 原实验后台的证据，原实验后台未确认。 |
| DAPO | [作者仓库](https://github.com/BytedTsinghua-SIA/DAPO) | 作者明确说明公开系统基于 verl。 |
| Vision-GRPO | [本章说明](../experiments/vision-grpo/readme.md)；[DeepSeekMath](https://arxiv.org/html/2402.03300v3) | 本章将 GRPO 用于 GeoQA 图文任务，属于教程应用示例。 |
| General OPD | [GKD 论文](https://arxiv.org/abs/2306.13649)；[MiniLLM 作者实现](https://github.com/microsoft/LMOps/tree/main/minillm) | 本章组合在线采样与 reverse KL 思路。MiniLLM 代码使用 PyTorch、DeepSpeed 和定制 Transformers；GKD 的训练后台本次未确认。 |
| Medical OPD | [本章方法说明](../experiments/medical-opd/readme.md)；[GKD](https://arxiv.org/abs/2306.13649)；[MiniLLM](https://github.com/microsoft/LMOps/tree/main/minillm) | 本章在医疗 SFT、蒸馏与评测上组织组合实验，不对应一套独立的原论文 verl 实现。 |
| OPSD | [作者仓库](https://github.com/siyan-zhao/OPSD) | 作者明确基于 TRL 的 experimental GOLD trainer。原实现的完整词表 JSD 与 sampled-token 目标需要分别理解。 |
| AgentOPSD | [作者固定提交](https://github.com/ZethWang/AgentOPSD/tree/0c478b2d7cdc201d9b1f076ec5b3dec7e88a161b) | 公开入口使用 `verl.trainer.main_opsd`，实现基于 SDAR、verl-agent 与 veRL。 |
| Search-R1 | [作者仓库](https://github.com/PeterGriffinJin/Search-R1) | 作者明确说明实现基于 veRL；仓库另列后续 Tinker、SkyRL 等实现。 |
| ReTool | [作者仓库](https://github.com/ReTool-RL/ReTool) | 作者公布了 verl 训练配方；模型使用页的推理依赖不能单独代表 RL 训练框架。 |
| ALFWorld | [环境与作者代码](https://github.com/alfworld/alfworld)；[本章说明](../experiments/alfworld/readme.md) | 官方项目提供 TextWorld 与具身环境及 DAgger 等训练入口。本教程另行组织 GRPO-style rollout 与 PPO 更新。 |
| TEMPO | [Dots 方法博客](https://studio.dots.ai/dots/tempo-blog.html)；[本章说明](../experiments/tempo/readme.md) | 本章依据博客方法构建示例。来源页本次没有可读的后台说明，官方训练框架未确认。 |
| Spec-o3 | [作者仓库](https://github.com/Maxwell-Jia/spec-o3) | 公开训练流程的 cold-start SFT 使用 LLaMA-Factory，RL 阶段使用 verl。 |
| Tournament-GRPO | [作者固定提交](https://github.com/PuffYang/Tournament_GRPO/tree/eea826cf66705cac9ec81823f746d0ccd6074228) | 作者仓库包含带有本方法修改的 verl 副本。 |
| PyTRIO-Jev | [本章方法来源](../experiments/pytrio-jev/readme.md)；[Intern-Decision](https://github.com/InternLM/Intern-Decision) | 本章为决策 SFT、校准与评测示例。参考仓库当前说明 XTuner 训练及 HF、LMDeploy 推理；不能由当前代码倒推历史论文后台。 |
| Loss Functions | [本章说明](../experiments/loss-functions/readme.md) | 基础教学章，使用固定张量解释损失与梯度，没有单一对应的论文作者仓库。 |

本地教程侧重阅读和修改训练实现。方法与数学定义见对应原章，训练配置与产物见各章本地说明，论文规模实验和作者实现见上表来源。检查两个实现时，需要分别核对采样 logprob、训练掩码、归约分母和更新次数；共享一个损失函数不能单独证明整条训练过程等价。
