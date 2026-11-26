"""保存 → 新进程重载的 LoRA adapter 往返自检。

用途：证明 ``attach_lora`` + ``save_checkpoint`` 产出的 adapter 能被本仓库的
``load_adapter`` 无损读回。旧版检查只比较「两边都是 0」也能通过，这里额外要求
参考值本身每个张量都非零，并且逐元素 ``torch.equal``。

用法（GPU 机器上）::

    python local/check_adapter_roundtrip.py --base-model /path/to/Qwen3.5-4B

成功时最后一行是 ``ROUNDTRIP OK``，退出码 0；任何一步不满足都以非零退出。
加 ``--check-guard`` 会额外验证：用纯文本类加载多模态训练的 adapter 必须抛错。
"""

import os
import sys

# 直接 `python local/check_adapter_roundtrip.py` 时 sys.path[0] 是 local/，
# 而仓库里正好有 local/types.py，会把标准库 `types` 顶掉；先换成仓库根目录。
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_SCRIPT_DIR)
sys.path[:] = [
    entry
    for entry in sys.path
    if os.path.abspath(entry or os.curdir) != _SCRIPT_DIR
]
sys.path.insert(0, _REPO_ROOT)

import argparse  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

from local.torch_runtime import (  # noqa: E402
    TARGET_MODULES,
    AdapterLoadError,
    adapter_lora_tensors,
    attach_lora,
    load_adapter,
    load_base_model,
    save_checkpoint,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="LoRA adapter 保存→重载往返自检（新进程加载并逐元素比较）",
    )
    parser.add_argument("--base-model", required=True, help="本地基座模型目录")
    parser.add_argument("--device", default="cuda:0", help="运行设备（默认 cuda:0）")
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float32"), default="bfloat16"
    )
    parser.add_argument("--revision", default=None)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument(
        "--target-modules",
        default=TARGET_MODULES,
        help="逗号分隔的目标模块后缀；默认与章节一致",
    )
    parser.add_argument(
        "--workdir",
        default=None,
        help="保存 adapter 的目录；默认新建临时目录并在结束时删除",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--keep", action="store_true", help="保留 adapter 与参考张量，便于人工检查"
    )
    parser.add_argument(
        "--check-guard",
        action="store_true",
        help="额外验证：纯文本基座加载该 adapter 必须抛 AdapterLoadError",
    )
    # 内部阶段：父进程通过这两个开关在子进程里重跑加载。
    parser.add_argument("--_load-phase", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_guard-phase", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--adapter", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--reference", default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def _randomize(model, seed):
    """给所有 LoRA 张量赋固定种子的随机值，返回 {去 adapter 名的键: CPU 张量}。"""
    import torch

    generator_device = next(model.parameters()).device
    generator = torch.Generator(device=generator_device).manual_seed(seed)
    reference = {}
    with torch.no_grad():
        for name, parameter in adapter_lora_tensors(model).items():
            value = torch.randn(
                parameter.shape,
                dtype=parameter.dtype,
                device=parameter.device,
                generator=generator,
            )
            parameter.copy_(value * 0.02)
            reference[name] = parameter.detach().to("cpu").clone()
    return reference


def _nonzero(tensors):
    import torch

    return int(sum(torch.count_nonzero(tensor) for tensor in tensors))


def _save_phase(args):
    """建立模型 → 随机赋值 → save_checkpoint；返回 (adapter 目录, 参考张量路径)。"""
    import torch

    workdir = (
        Path(args.workdir)
        if args.workdir
        else Path(tempfile.mkdtemp(prefix="adapter-roundtrip-"))
    )
    workdir.mkdir(parents=True, exist_ok=True)
    adapter_dir = workdir / "adapter"
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    reference_path = workdir / "reference.pt"

    torch.manual_seed(args.seed)
    model, tokenizer = load_base_model(
        args.base_model, args.revision, args.device, args.dtype
    )
    alpha = args.lora_alpha or args.lora_rank
    model, targets = attach_lora(
        model, args.lora_rank, alpha, args.target_modules, strict=False
    )
    reference = _randomize(model, args.seed)
    if not reference:
        raise SystemExit("attach_lora 后没有任何 LoRA 张量，无法做往返检查")
    zero_tensors = [name for name, value in reference.items() if _nonzero([value]) == 0]
    if zero_tensors:
        raise SystemExit(
            f"参考值里有全零张量（{len(zero_tensors)} 个，如 {zero_tensors[:3]}）；"
            "全零对全零不能证明加载正确"
        )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad]
    )
    save_checkpoint(
        model,
        tokenizer,
        optimizer,
        adapter_dir,
        outer_step=1,
        optimizer_updates=1,
        data_cursor_consumed=0,
    )
    torch.save(reference, reference_path)
    print(
        f"SAVE tensors={len(reference)} targets={len(targets)} "
        f"nonzero={_nonzero(reference.values())} adapter={adapter_dir}",
        flush=True,
    )
    return adapter_dir, reference_path


def _load_phase(args):
    """子进程：全新加载基座 + load_adapter，逐张量比较参考值。"""
    import torch

    reference = torch.load(args.reference, map_location="cpu", weights_only=True)
    model, _ = load_base_model(
        args.base_model, args.revision, args.device, args.dtype
    )
    model = load_adapter(model, args.adapter, is_trainable=True)
    live = adapter_lora_tensors(model)
    missing = sorted(set(reference) - set(live))
    extra = sorted(set(live) - set(reference))
    unequal = []
    for name, expected in reference.items():
        parameter = live.get(name)
        if parameter is None:
            continue
        actual = parameter.detach().to("cpu", dtype=torch.float32).contiguous()
        if not torch.equal(expected.to(torch.float32).contiguous(), actual):
            unequal.append(name)
    loaded = {name: live[name] for name in reference if name in live}
    reference_nonzero = _nonzero(reference.values())
    loaded_nonzero = _nonzero(loaded.values())
    matched = len(reference) - len(missing) - len(unequal)
    print(
        f"LOAD tensors={len(reference)} matched={matched} "
        f"missing={len(missing)} extra={len(extra)} unequal={len(unequal)} "
        f"nonzero_saved={reference_nonzero} nonzero_loaded={loaded_nonzero}",
        flush=True,
    )
    if missing or extra or unequal:
        print(f"  missing: {missing[:3]}", flush=True)
        print(f"  extra: {extra[:3]}", flush=True)
        print(f"  unequal: {unequal[:3]}", flush=True)
        return 1
    if reference_nonzero != loaded_nonzero or reference_nonzero == 0:
        print("  非零元素计数不一致或参考值全零", flush=True)
        return 1
    print("ROUNDTRIP OK", flush=True)
    return 0


def _guard_phase(args):
    """子进程：故意用纯文本类建基座，load_adapter 必须抛错而不是静默。"""
    import transformers

    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype="auto"
    ).to(args.device)
    try:
        load_adapter(model, args.adapter, is_trainable=False)
    except AdapterLoadError as error:
        print(f"GUARD OK 纯文本基座被拒绝：{str(error)[:160]}", flush=True)
        return 0
    print("GUARD FAILED 纯文本基座没有报错，adapter 被静默丢弃", flush=True)
    return 1


def main(argv=None):
    args = parse_args(argv)
    if args._load_phase:
        return _load_phase(args)
    if args._guard_phase:
        return _guard_phase(args)

    adapter_dir, reference_path = _save_phase(args)
    child = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_load-phase",
        "--base-model",
        args.base_model,
        "--device",
        args.device,
        "--dtype",
        args.dtype,
        "--adapter",
        str(adapter_dir),
        "--reference",
        str(reference_path),
    ]
    if args.revision:
        child.extend(["--revision", args.revision])
    status = subprocess.run(child, check=False).returncode

    if status == 0 and args.check_guard:
        guard = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_guard-phase",
            "--base-model",
            args.base_model,
            "--device",
            args.device,
            "--adapter",
            str(adapter_dir),
        ]
        status = subprocess.run(guard, check=False).returncode

    if not args.keep and not args.workdir:
        shutil.rmtree(adapter_dir.parent, ignore_errors=True)
    elif not args.keep:
        print(f"adapter 保留在 {adapter_dir}", flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
