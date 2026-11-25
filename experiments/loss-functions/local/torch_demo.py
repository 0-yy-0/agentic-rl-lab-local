"""打印 IS、PPO、CISPO 的损失和对 current logprob 的梯度。"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

import losses


def main():
    args = losses.arguments()
    current, old, advantages = losses.example_tensors()
    terms = losses.token_losses(
        current, old, advantages, low=args.clip_low, high=args.clip_high
    )
    result = {
        name: values.sum() if args.reduction == "sum" else values.mean()
        for name, values in terms.items()
    }
    losses.report(result, current)


if __name__ == "__main__":
    main()
