"""让原生 model_merger 导出的独立 LoRA 使用同次导出的完整基座。"""

import argparse
import json
from pathlib import Path


def _owns_binding(config, binding):
    """只重定位本 helper 写入、且使用者没有改过身份的本地绑定。"""
    return (
        isinstance(binding, dict)
        and binding.get("source") == "local.verl_export"
        and binding.get("version") == 1
        and binding.get("base_model_relative_path") == ".."
        and isinstance(binding.get("base_model_name_or_path"), str)
        and config.get("base_model_name_or_path") == binding["base_model_name_or_path"]
        and config.get("revision") == binding.get("revision")
    )


def prepare_eval_weights(weights):
    """补回固定版 merger 未写入的模型身份，不猜测远端基座或 revision。"""
    path = Path(weights).expanduser().resolve()
    config_file = path / "adapter_config.json"
    if not config_file.is_file():
        return path
    config = json.loads(config_file.read_text(encoding="utf-8"))
    binding_file = path / "local_base_binding.json"
    if binding_file.is_file():
        try:
            binding = json.loads(binding_file.read_text(encoding="utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            binding = None
        if not _owns_binding(config, binding):
            return path
        if config["base_model_name_or_path"] == str(path.parent):
            return path
    elif config.get("base_model_name_or_path"):
        # 未由本 helper 标记的现有身份（包括外部本地目录）保持原样。
        return path
    elif path.name != "lora_adapter":
        raise ValueError(f"adapter 缺少 base_model_name_or_path：{path}")

    from verl.model_merger.output_validation import validate_hf_model_output

    # 固定版 merger 把基础权重和 tokenizer 保存在 adapter 的父目录。
    # 校验完整导出后使用该目录，避免重新下载同名但已变化的 Hub 基座。
    validate_hf_model_output(path.parent)
    config["base_model_name_or_path"] = str(path.parent)
    config["revision"] = None  # 本地完整权重已经确定版本，无需再解析 Hub revision。
    config_file.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    # 绑定随完整导出目录移动；不能单凭旧路径或目录名认定所有权。
    binding_file.write_text(
        json.dumps(
            {
                "source": "local.verl_export",
                "version": 1,
                "base_model_relative_path": "..",
                "base_model_name_or_path": config["base_model_name_or_path"],
                "revision": config["revision"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def main(argv=None):
    """命令行入口：``python -m local.verl_export <weights>``。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    print(prepare_eval_weights(parser.parse_args(argv).weights))


if __name__ == "__main__":
    main()
