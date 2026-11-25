"""用同一个语言模型完成 TEMPO 的 warm-up 和 TD 两阶段更新。"""

from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from local.environment_runtime import (
    parse_chapter_args,
    prepare_output,
    load_policy,
    score_datum,
    loss_denominator,
)
from local.sampling import make_torch_sampler
from local.tool_training import ToolTextFallback
from local.torch_runtime import save_checkpoint
from local.tracking import TrainingLogger
from local.upstream import original_imports
from task import prepare


def parse_args(argv=None):
    return parse_chapter_args("tempo", argv=argv)


def main(args):
    import torch

    model, tokenizer = load_policy(args)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
    )
    sampler = ToolTextFallback(
        make_torch_sampler(model, tokenizer, args)
    )
    games, warmup, td = prepare(args)
    cursor = updates = 0
    total = args.warmup_updates + args.td_updates
    with TrainingLogger(
        args, prepare_output(args, tracking_tags=["alfworld", "tempo", "macro-step"])
    ) as logger:
        for step in range(total):
            started = perf_counter()
            warming_up = step < args.warmup_updates
            collector = warmup if warming_up else td
            with original_imports("tempo"):
                datums, metrics, continuation = collector.collect(
                    sampler,
                    tokenizer,
                    games,
                    cursor,
                    update_index=step,
                    seed_offset=step * 7919,
                )
            if datums:
                denominator = loss_denominator(datums, args.loss_reduction)
                optimizer.zero_grad(set_to_none=True)
                total_loss = 0.0
                # warm-up 只有 critic Datum；TD 的 actor 与 critic 合并更新。
                for datum in datums:
                    current, old, advantages = score_datum(
                        model,
                        tokenizer,
                        datum,
                        chunk_size=args.logprob_chunk_size,
                    )
                    loss = -((current - old).exp() * advantages).sum() / denominator
                    loss.backward()
                    total_loss += float(loss.detach())
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.grad_clip_norm or float("inf")
                )
                optimizer.step()
                updates += 1
                metrics.update(
                    {
                        "trainer/loss": total_loss,
                        "optimizer/grad_norm": float(grad_norm),
                    }
                )
            if warming_up:
                cursor += continuation
            else:
                # 先完成本轮联合更新，再把非终局 endpoint 存入下一轮起点仓库。
                td.store.add(continuation)
                cursor += int(metrics["td/fresh_states"])
                metrics["td/store_size"] = float(len(td.store))
            metrics["time/update_seconds"] = perf_counter() - started
            logger.log(metrics, step=step)
            if (
                not warming_up
                and args.save_every > 0
                and (step + 1) % args.save_every == 0
            ):
                save_checkpoint(
                    model,
                    tokenizer,
                    optimizer,
                    args.output_dir / f"step-{step + 1}",
                    outer_step=step + 1,
                    optimizer_updates=updates,
                    data_cursor_consumed=cursor,
                )
        save_checkpoint(
            model,
            tokenizer,
            optimizer,
            args.output_dir / "final",
            outer_step=total,
            optimizer_updates=updates,
            data_cursor_consumed=cursor,
        )


if __name__ == "__main__":
    main(parse_args())
