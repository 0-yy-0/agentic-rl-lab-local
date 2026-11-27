"""三个损失公式的逐 token 写法；先看梯度，再看训练章节。"""


def token_losses(current, old, advantages, *, low=0.8, high=1.2):
    # 旧策略与优势来自固定的 rollout，只有当前策略参与反向传播。
    ratio = (current - old.detach()).exp()
    advantages = advantages.detach()
    clipped = ratio.clamp(low, high)
    return {
        "importance_sampling": -ratio * advantages,
        "ppo": -(ratio * advantages).minimum(clipped * advantages),
        # stop_gradient：clipped ratio 只作为系数，梯度只经过 current。
        "cispo": -clipped.detach() * advantages * current,
    }


def example_tensors():
    import torch

    old = torch.tensor([[-2.0, -2.0, -2.0, -2.0, -2.0]], dtype=torch.float64)
    ratios = torch.tensor([[0.5, 1.0, 1.5, 1.5, 0.5]], dtype=torch.float64)
    current = (old + ratios.log()).requires_grad_()
    advantages = torch.tensor([[1.0, 1.0, 1.0, -1.0, -1.0]], dtype=torch.float64)
    return current, old, advantages


def report(losses, current):
    import json
    import torch

    rows = []
    for name, loss in losses.items():
        (gradient,) = torch.autograd.grad(loss, current, retain_graph=True)
        rows.append(
            {
                "loss": name,
                "value": float(loss.detach()),
                "gradient_wrt_logprob": gradient.tolist()[0],
            }
        )
    print(json.dumps(rows, ensure_ascii=False, indent=2))


def arguments():
    import argparse

    parser = argparse.ArgumentParser(
        description="用一组固定张量比较原章的三个损失与梯度"
    )
    parser.add_argument("--clip-low", type=float, default=0.8)
    parser.add_argument("--clip-high", type=float, default=1.2)
    parser.add_argument("--reduction", choices=("sum", "token_mean"), default="sum")
    args = parser.parse_args()
    if not 0 <= args.clip_low <= 1 <= args.clip_high:
        parser.error("需要 0 <= clip-low <= 1 <= clip-high")
    return args
