"""在相同张量上调用 verl 的原生聚合、PPO 和 CISPO 函数。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

import losses


def main():
    args = losses.arguments()
    import torch
    from verl.trainer.ppo.core_algos import (
        agg_loss,
        compute_policy_loss_vanilla,
        compute_policy_loss_cispo,
    )
    from verl.workers.config.actor import ActorConfig

    current, old, advantages = losses.example_tensors()
    mask = torch.ones_like(current)
    mode = "token-sum" if args.reduction == "sum" else "token-mean"
    config = ActorConfig(
        strategy="fsdp2",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        clip_ratio_low=1 - args.clip_low,
        clip_ratio_high=args.clip_high - 1,
        # 原章展示普通 PPO；关闭 verl 默认额外的 dual-clip 分支。
        clip_ratio_c=float("inf"),
        global_batch_info={
            "dp_size": 1,
            "batch_num_tokens": current.numel(),
            "global_batch_size": current.shape[0],
        },
    )
    result = {
        "importance_sampling": agg_loss(
            -(current - old).exp() * advantages, mask, mode
        ),
        "ppo": compute_policy_loss_vanilla(
            old, current, advantages, mask, mode, config
        )[0],
        "cispo": compute_policy_loss_cispo(
            old, current, advantages, mask, mode, config
        )[0],
    }
    losses.report(result, current)


if __name__ == "__main__":
    main()
