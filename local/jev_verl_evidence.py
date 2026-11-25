import hashlib
import json
import math
import os
from pathlib import Path
import re
from time import perf_counter


def _full_tensor(value):
    tensor = value.detach()
    if hasattr(tensor, "full_tensor"):
        tensor = tensor.full_tensor()
    return tensor


def tensor_digest(value):
    import torch

    cpu = _full_tensor(value).cpu().contiguous()
    finite = True
    if cpu.is_floating_point() or cpu.is_complex():
        finite = bool(torch.isfinite(cpu).all().item())
    raw = cpu.reshape(-1).view(torch.uint8).numpy().tobytes()
    return {
        "shape": list(cpu.shape),
        "dtype": str(cpu.dtype),
        "numel": cpu.numel(),
        "nbytes": len(raw),
        "finite": finite,
        "byte_order": "native-little-endian",
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def require_finite_tensor(value, label, *, nonempty=False):
    digest = tensor_digest(value)
    if nonempty and digest["numel"] == 0:
        raise RuntimeError(label + " 不能为空")
    if not digest["finite"]:
        raise RuntimeError(label + " 出现非有限值")
    return digest


def normalized_value(value):
    import numpy
    import torch

    if isinstance(value, torch.Tensor):
        return {"kind": "tensor", "value": tensor_digest(value)}
    if isinstance(value, numpy.ndarray):
        return {"kind": "numpy", "value": tensor_digest(torch.from_numpy(value))}
    if isinstance(value, dict):
        return {
            "kind": "dict",
            "value": {str(key): normalized_value(value[key]) for key in sorted(value, key=str)},
        }
    if isinstance(value, (list, tuple)):
        return {"kind": type(value).__name__, "value": [normalized_value(item) for item in value]}
    if isinstance(value, float):
        if not math.isfinite(value):
            raise RuntimeError("checkpoint 元数据包含非有限标量")
        return {"kind": "float", "value": value}
    if isinstance(value, (str, int, bool)) or value is None:
        return {"kind": type(value).__name__, "value": value}
    raise TypeError("不支持的 checkpoint 元数据类型: " + type(value).__qualname__)


def stable_digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def file_digest(path):
    path = Path(path)
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            value.update(block)
    return {"bytes": path.stat().st_size, "sha256": value.hexdigest()}


def candidate_identity(run_tag):
    source = os.environ.get("JEV_CANDIDATE_IDENTITY")
    if not source:
        raise RuntimeError("JEV 保存缺少冻结候选身份文件")
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError("JEV 冻结候选身份文件不存在: " + str(path))
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("run_tag") != run_tag:
        raise RuntimeError("JEV 冻结候选身份标签不一致")
    hashes = value.get("hashes")
    if not isinstance(hashes, dict) or set(hashes) != {"source", "bootstrap", "spec", "payload"}:
        raise RuntimeError("JEV 冻结候选身份缺少四项哈希")
    if not all(isinstance(item, str) and len(item) == 64 for item in hashes.values()):
        raise RuntimeError("JEV 冻结候选身份哈希格式不正确")
    return {"run_tag": run_tag, "stage": value.get("stage"), "hashes": hashes}


def _parameter_names(module):
    names = {}
    for name, parameter in module.named_parameters(remove_duplicate=False):
        names.setdefault(id(parameter), []).append(name)
    return {identity: sorted(values) for identity, values in names.items()}


def _state_step(value, name):
    import torch

    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise RuntimeError("Adam step 不是标量: " + name)
        require_finite_tensor(value, "Adam step")
        value = value.item()
    if isinstance(value, bool):
        raise RuntimeError("Adam step 不能是布尔值: " + name)
    if not isinstance(value, (int, float)):
        raise TypeError("Adam step 不是数值标量: " + name)
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        raise RuntimeError("Adam step 必须是精确整数: " + name)
    step = int(value)
    if value != step:
        raise RuntimeError("Adam step 必须是精确整数: " + name)
    if step < 0:
        raise RuntimeError("Adam step 为负数: " + name)
    return step


def optimizer_manifest(
    module,
    optimizer,
    *,
    expected_step=None,
    require_trainable_state=False,
    frozen_baseline=None,
    precomputed_trainable_digests=None,
):
    names = _parameter_names(module)
    records = {}
    groups = []
    model_identities = set(names)
    trainable_identities = {
        id(parameter)
        for parameter in module.parameters()
        if parameter.requires_grad
    }
    if (precomputed_trainable_digests is not None
            and set(precomputed_trainable_digests) != trainable_identities):
        raise RuntimeError("同次更新的参数摘要与当前可训练参数集合不一致")
    group_identities = set()
    state_identities = {id(parameter) for parameter in optimizer.state}
    for group_index, group in enumerate(optimizer.param_groups):
        settings = {key: normalized_value(value) for key, value in group.items() if key != "params"}
        members = []
        for parameter_index, parameter in enumerate(group["params"]):
            identity = id(parameter)
            aliases = names.get(identity)
            if aliases is None:
                raise RuntimeError("optimizer 参数不属于当前原生模型")
            canonical = aliases[0]
            if canonical in records:
                raise RuntimeError("optimizer 参数在多个组中重复: " + canonical)
            group_identities.add(identity)
            state = optimizer.state.get(parameter)
            trainable = bool(parameter.requires_grad)
            if trainable:
                if precomputed_trainable_digests is None:
                    parameter_digest = require_finite_tensor(parameter, "可训练参数 " + canonical, nonempty=True)
                else:
                    parameter_digest = precomputed_trainable_digests[identity]
                    if (parameter_digest["shape"] != list(parameter.shape)
                            or parameter_digest["dtype"] != str(parameter.dtype)
                            or parameter_digest["numel"] != parameter.numel()
                            or parameter_digest["nbytes"] != parameter.numel() * parameter.element_size()
                            or parameter_digest["finite"] is not True
                            or parameter_digest["numel"] == 0
                            or parameter_digest.get("byte_order") != "native-little-endian"
                            or not isinstance(parameter_digest.get("sha256"), str)
                            or re.fullmatch(r"[0-9a-f]{64}", parameter_digest["sha256"]) is None):
                        raise RuntimeError("同次更新的参数摘要元数据不一致: " + canonical)
            elif frozen_baseline is None:
                parameter_digest = require_finite_tensor(parameter, "冻结参数 " + canonical, nonempty=True)
            else:
                parameter_digest = frozen_baseline.get(canonical)
                if parameter_digest is None:
                    parameter_digest = require_finite_tensor(parameter, "冻结参数 " + canonical, nonempty=True)
                    frozen_baseline[canonical] = parameter_digest
                else:
                    for key in ("shape", "dtype", "numel", "nbytes", "finite"):
                        if key not in parameter_digest:
                            raise RuntimeError("冻结参数基线摘要不完整: " + canonical)
                    if not parameter_digest["finite"]:
                        raise RuntimeError("冻结参数基线出现非有限值: " + canonical)
            record = {
                "aliases": aliases,
                "optimizer_group": group_index,
                "optimizer_parameter_index": parameter_index,
                "requires_grad": trainable,
                "parameter": parameter_digest,
                "state_present": state is not None,
            }
            if state is None:
                if require_trainable_state and trainable:
                    raise RuntimeError("可训练参数缺少 Adam 状态: " + canonical)
                record["state_absence"] = "frozen_parameter" if not trainable else "not_initialized"
            else:
                state_identities.add(identity)
                required = ("step", "exp_avg", "exp_avg_sq")
                missing = [key for key in required if key not in state]
                if missing:
                    raise RuntimeError("Adam 状态字段不完整: " + canonical + "/" + ",".join(missing))
                step = _state_step(state["step"], canonical)
                if expected_step is not None and step != expected_step:
                    raise RuntimeError(f"Adam step 不一致: {canonical} {step} / {expected_step}")
                tensors = {}
                for key, value in state.items():
                    if hasattr(value, "shape"):
                        if key in {"exp_avg", "exp_avg_sq"} and tuple(value.shape) != tuple(parameter.shape):
                            raise RuntimeError("Adam 状态 shape 不一致: " + canonical + "/" + key)
                        digest = tensor_digest(value)
                        if not digest["finite"]:
                            raise RuntimeError("Adam 状态出现非有限值: " + canonical + "/" + key)
                        tensors[key] = digest
                    else:
                        tensors[key] = normalized_value(value)
                record["adam_step"] = step
                record["adam_step_representation"] = normalized_value(state["step"])
                record["state"] = tensors
            records[canonical] = record
            members.append(canonical)
        groups.append({"index": group_index, "settings": settings, "members": members})
    missing_groups = model_identities - group_identities
    unexpected_groups = group_identities - model_identities
    missing_trainable = trainable_identities - state_identities if require_trainable_state else set()
    isolated_states = state_identities - group_identities
    if missing_groups or unexpected_groups:
        raise RuntimeError("optimizer 参数组与模型参数集合不一致")
    if missing_trainable:
        raise RuntimeError("可训练参数缺少 Adam 状态")
    if isolated_states:
        raise RuntimeError("optimizer 包含参数组外状态")
    coverage = {
        "model_parameters": len(model_identities),
        "optimizer_group_parameters": len(group_identities),
        "trainable_parameters": len(trainable_identities),
        "state_parameters": len(state_identities),
        "frozen_parameters_without_state": len(
            [identity for identity in group_identities - state_identities if identity not in trainable_identities]
        ),
    }
    frozen_digest = stable_digest({name: frozen_baseline[name] for name in sorted(frozen_baseline)}) if frozen_baseline else None
    return {
        "groups": groups,
        "parameters": {name: records[name] for name in sorted(records)},
        "coverage": coverage,
        "frozen_parameter_baseline_digest": frozen_digest,
        "digest": stable_digest({"groups": groups, "parameters": records, "coverage": coverage, "frozen_parameter_baseline_digest": frozen_digest}),
    }


def persisted_optimizer_manifest(saved_state, live_manifest):
    if not isinstance(saved_state, dict):
        raise TypeError("原生 optimizer 文件不是字典")
    groups = saved_state.get("param_groups")
    states = saved_state.get("state")
    if not isinstance(groups, list) or not isinstance(states, dict):
        raise RuntimeError("原生 optimizer 文件缺少 state 或 param_groups")
    live_groups = live_manifest["groups"]
    live_parameters = live_manifest["parameters"]
    if len(groups) != len(live_groups):
        raise RuntimeError("原生 optimizer 文件参数组数量不一致")
    persisted = {}
    all_ids = set()
    for index, (saved_group, live_group) in enumerate(zip(groups, live_groups, strict=True)):
        saved_ids = saved_group.get("params")
        if not isinstance(saved_ids, list) or len(saved_ids) != len(live_group["members"]):
            raise RuntimeError("原生 optimizer 文件参数组成员不一致")
        settings = {key: normalized_value(value) for key, value in saved_group.items() if key != "params"}
        assert_equal(live_group["settings"], settings, "原生 optimizer 文件参数组设置")
        for parameter_id, name in zip(saved_ids, live_group["members"], strict=True):
            if parameter_id in all_ids:
                raise RuntimeError("原生 optimizer 文件参数 ID 重复")
            all_ids.add(parameter_id)
            expected = live_parameters[name]
            state = states.get(parameter_id, {})
            if not isinstance(state, dict):
                raise RuntimeError("原生 optimizer 文件状态不是字典: " + name)
            record = {
                "persisted_id": parameter_id,
                "parameter": name,
                "optimizer_group": index,
                "state_present": bool(state),
            }
            if state:
                for required in ("step", "exp_avg", "exp_avg_sq"):
                    if required not in state:
                        raise RuntimeError("原生 optimizer 文件状态字段不完整: " + name + "/" + required)
                _state_step(state["step"], name)
                actual_state = {}
                for key, value in state.items():
                    if hasattr(value, "shape"):
                        digest = require_finite_tensor(value, "原生 optimizer 文件状态 " + name + "/" + key)
                        if key in {"exp_avg", "exp_avg_sq"} and digest["shape"] != expected["parameter"]["shape"]:
                            raise RuntimeError("原生 optimizer 文件状态 shape 不一致: " + name + "/" + key)
                        actual_state[key] = digest
                    else:
                        actual_state[key] = normalized_value(value)
                assert_equal(expected.get("state"), actual_state, "原生 optimizer 文件状态与 live")
                assert_equal(expected.get("adam_step_representation"), normalized_value(state["step"]), "原生 optimizer 文件 Adam step 表示")
                record["state"] = actual_state
            else:
                if expected["requires_grad"]:
                    raise RuntimeError("原生 optimizer 文件遗漏可训练参数状态: " + name)
                if expected.get("state_present"):
                    raise RuntimeError("原生 optimizer 文件遗漏冻结参数已有状态: " + name)
                record["state_absence"] = expected.get("state_absence")
            persisted[name] = record
    if set(states) - all_ids:
        raise RuntimeError("原生 optimizer 文件包含未绑定参数状态")
    if set(persisted) != set(live_parameters):
        raise RuntimeError("原生 optimizer 文件参数身份集合不完整")
    return {
        "parameters": {name: persisted[name] for name in sorted(persisted)},
        "digest": stable_digest(persisted),
    }


def adapter_manifest(state):
    if not state:
        raise RuntimeError("adapter 状态不能为空")
    values = {
        name: require_finite_tensor(value, "adapter 张量 " + name, nonempty=True)
        for name, value in sorted(state.items())
    }
    return {"tensors": values, "digest": stable_digest(values)}


def canonical_adapter_key(name):
    value = str(name)
    for prefix in ("module.", "base_model.model."):
        if value.startswith(prefix):
            value = value[len(prefix):]
    for suffix in (
        ".lora_A.default.weight",
        ".lora_B.default.weight",
        ".lora_embedding_A.default",
        ".lora_embedding_B.default",
    ):
        if value.endswith(suffix):
            return value[: -len(suffix)] + suffix.replace(".default", "")
    return value


def native_adapter_binding(native_state, portable_state, *, live_portable_state=None):
    if not isinstance(native_state, dict):
        raise TypeError("原生 model 文件不是字典")
    native = {
        canonical_adapter_key(name): require_finite_tensor(value, "原生 model 张量 " + str(name), nonempty=True)
        for name, value in native_state.items()
    }
    portable = {
        canonical_adapter_key(name): require_finite_tensor(value, "portable adapter 张量 " + str(name), nonempty=True)
        for name, value in portable_state.items()
    }
    live_portable = None
    if live_portable_state is not None:
        live_portable = {
            canonical_adapter_key(name): require_finite_tensor(
                value, "保存前 live portable adapter 张量 " + str(name), nonempty=True
            )
            for name, value in live_portable_state.items()
        }
    if len(native) != len(native_state) or len(portable) != len(portable_state):
        raise RuntimeError("LoRA 键规范化后发生冲突")
    if live_portable is not None:
        if len(live_portable) != len(live_portable_state):
            raise RuntimeError("live portable adapter 键规范化后发生冲突")
        assert_equal(live_portable, portable, "保存前 live portable adapter 与磁盘")
    portable_lora = {
        name: digest for name, digest in portable.items()
        if ".lora_" in name or ".adapter_" in name
    }
    portable_frozen_base = {
        name: digest for name, digest in portable.items()
        if name not in portable_lora
    }
    allowed_frozen_base = {"lm_head.base_layer.weight"}
    if set(portable_frozen_base) != allowed_frozen_base:
        raise RuntimeError("portable adapter 包含未声明的冻结基座键")
    if set(native) != set(portable_lora):
        raise RuntimeError("原生 model 与 portable adapter 的 LoRA 键集合不一致")
    for name in sorted(native):
        assert_equal(native[name], portable_lora[name], "原生 model 与 portable adapter 内容 " + name)
    return {
        "lora_keys": sorted(native),
        "lora_digest": stable_digest(native),
        "frozen_base_keys": sorted(portable_frozen_base),
        "frozen_base_digest": stable_digest(portable_frozen_base),
    }


def verify_checkpoint_complete(folder, manifest, complete, *, expected_identity, expected_step):
    folder = Path(folder)
    if int(manifest.get("global_step", -1)) != expected_step:
        raise RuntimeError("checkpoint manifest 全局步数不一致")
    actual_manifest_digest = stable_digest({key: value for key, value in manifest.items() if key != "digest"})
    assert_equal(manifest.get("digest"), actual_manifest_digest, "checkpoint manifest 摘要")
    assert_equal(manifest.get("candidate_identity"), expected_identity, "checkpoint manifest 冻结候选身份")
    if int(complete.get("global_step", -1)) != expected_step:
        raise RuntimeError("checkpoint 完成标记全局步数不一致")
    assert_equal(complete.get("run_tag"), expected_identity["run_tag"], "checkpoint 完成标记标签")
    assert_equal(complete.get("candidate_identity"), expected_identity, "checkpoint 完成标记冻结候选身份")
    assert_equal(complete.get("manifest_digest"), actual_manifest_digest, "checkpoint 完成标记 manifest 摘要")
    observer = manifest.get("update_observer", {})
    assert_equal(complete.get("update_event_digest"), observer.get("last_digest"), "checkpoint 完成标记最后更新摘要")
    assert_equal(complete.get("update_events_digest"), observer.get("event_digest"), "checkpoint 完成标记更新序列摘要")
    assert_equal(complete.get("update_event_prefix_digest"), observer.get("event_prefix_digest"), "checkpoint 完成标记更新前缀摘要")
    assert_equal(complete.get("update_event_prefix_count"), observer.get("event_prefix_count"), "checkpoint 完成标记更新前缀数量")
    files = {}
    complete_path = folder / "evidence/checkpoint-complete.json"
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path != complete_path:
            files[str(path.relative_to(folder))] = file_digest(path)
    assert_equal(complete.get("files"), files, "checkpoint 完成标记文件清单")
    return files


def verify_portable_metadata(metadata, *, expected_identity, expected_step):
    if metadata.get("base_model") != "Qwen/Qwen3.5-4B":
        raise RuntimeError("portable adapter 未记录稳定仓库模型身份")
    locator = metadata.get("offline_locator")
    if not isinstance(locator, str) or not Path(locator).is_dir() or not Path(locator).resolve().is_relative_to("/data"):
        raise RuntimeError("portable adapter 离线定位器无效")
    revision = metadata.get("revision")
    expected_revision = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    if revision != expected_revision:
        raise RuntimeError("portable adapter revision 不符合固定模型契约")
    if Path(locator).resolve().name != revision:
        raise RuntimeError("portable adapter 离线定位器没有指向固定 revision 快照")
    if int(metadata.get("global_step", -1)) != expected_step:
        raise RuntimeError("portable adapter 元数据全局步数不一致")
    assert_equal(metadata.get("candidate_identity"), expected_identity, "portable adapter 冻结候选身份")
    return {
        "base_model": metadata["base_model"],
        "offline_locator": str(Path(locator).resolve()),
        "revision": revision,
    }


def checkpoint_manifest(worker, adapter_state, *, step, observer=None):
    scheduler = worker.engine.lr_scheduler.state_dict()
    rng = worker.engine.checkpoint_manager.get_rng_state()
    manifest = {
        "schema_version": 1,
        "global_step": step,
        "adapter": adapter_manifest(adapter_state),
        "optimizer": optimizer_manifest(
            worker.engine.module,
            worker.engine.optimizer,
            expected_step=step,
            require_trainable_state=True,
            frozen_baseline=observer.frozen_baseline if observer is not None else None,
        ),
        "scheduler": normalized_value(scheduler),
        "rng": normalized_value(rng),
        "candidate_identity": candidate_identity(observer.run_tag) if observer is not None else None,
    }
    if observer is not None:
        manifest["update_observer"] = observer.checkpoint_summary(step)
    manifest["digest"] = stable_digest(manifest)
    return manifest


def write_json(path, value):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def assert_equal(expected, actual, label):
    if expected != actual:
        raise RuntimeError(label + " 不一致")


class UpdateObserver:
    def __init__(self, worker, event_path, *, run_tag):
        self.worker = worker
        self.event_path = Path(event_path)
        self.run_tag = run_tag
        self.sequence = 0
        self.original = worker.engine.optimizer_step
        self.events = []
        self.batch_context = None
        self.expected_batches = None
        self.frozen_baseline = {}
        self.last_timing = None

    def set_expected_batches(self, batches):
        normalized = []
        for sequence, batch in enumerate(batches, start=1):
            record_ids = list(batch["record_ids"])
            if len(record_ids) != 16:
                raise RuntimeError("JEV 原章预期 batch 必须包含16条记录")
            normalized.append(
                {
                    "sequence": sequence,
                    "epoch": int(batch["epoch"]),
                    "start": int(batch["start"]),
                    "record_ids": record_ids,
                    "record_ids_sha256": stable_digest(record_ids),
                }
            )
        if not normalized:
            raise RuntimeError("JEV 原章预期 batch 不能为空")
        self.expected_batches = normalized

    def set_batch_context(self, *, epoch, start, record_ids, supervised_tokens):
        if len(record_ids) != 16:
            raise RuntimeError("JEV 原章每个观察 batch 必须包含16条记录")
        context = {
            "epoch": int(epoch),
            "start": int(start),
            "record_ids": list(record_ids),
            "record_ids_sha256": stable_digest(list(record_ids)),
            "supervised_tokens": int(supervised_tokens),
            "loss_denominator": 1,
        }
        if self.expected_batches is None:
            raise RuntimeError("JEV 原章没有绑定完整 batch 顺序")
        if self.sequence >= len(self.expected_batches):
            raise RuntimeError("JEV 原章出现超出计划的 batch")
        expected = self.expected_batches[self.sequence]
        for key in ("epoch", "start", "record_ids", "record_ids_sha256"):
            if context[key] != expected[key]:
                raise RuntimeError("JEV 原章实际 batch 与固定双 shuffle 顺序不一致: " + key)
        self.batch_context = context

    def _trainable_snapshot(self, parameters):
        snapshot = {}
        gradients = {}
        digests = {}
        for name, parameter in sorted(parameters.items()):
            if not parameter.requires_grad:
                continue
            current = _full_tensor(parameter)
            snapshot[name] = current.detach().cpu().clone()
            digests[name] = require_finite_tensor(snapshot[name], "optimizer_step 前参数 " + name, nonempty=True)
            if parameter.grad is None:
                gradients[name] = {"present": False}
            else:
                gradients[name] = {"present": True, "digest": tensor_digest(parameter.grad)}
        if not snapshot:
            raise RuntimeError("JEV 没有可训练参数")
        return snapshot, gradients, digests

    def step(self):
        if self.batch_context is None:
            raise RuntimeError("native optimizer_step 缺少当前 JEV batch 上下文")
        started = perf_counter()
        parameters = dict(self.worker.engine.module.named_parameters())
        before, gradients, before_digests = self._trainable_snapshot(parameters)
        missing = [name for name, value in gradients.items() if not value["present"]]
        nonfinite_gradients = [
            name for name, value in gradients.items() if value["present"] and not value["digest"]["finite"]
        ]
        if missing or nonfinite_gradients:
            raise RuntimeError("native optimizer_step 前梯度不完整或非有限")
        before_optimizer = optimizer_manifest(
            self.worker.engine.module,
            self.worker.engine.optimizer,
            expected_step=self.sequence if self.sequence else None,
            require_trainable_state=bool(self.sequence),
            frozen_baseline=self.frozen_baseline,
            precomputed_trainable_digests={id(parameters[name]): digest for name, digest in before_digests.items()},
        )
        before_finished = perf_counter()
        result = self.original()
        optimizer_finished = perf_counter()
        self.sequence += 1
        changed = {}
        after = {}
        parameters = dict(self.worker.engine.module.named_parameters())
        for name, prior in before.items():
            current = _full_tensor(parameters[name])
            current_cpu = current.detach().cpu().clone()
            changed_elements = int(torch_ne(current_cpu, prior))
            after[name] = require_finite_tensor(
                current_cpu,
                "optimizer_step 后参数 " + name,
                nonempty=True,
            )
            if changed_elements:
                changed[name] = changed_elements
        if not changed:
            raise RuntimeError("native optimizer_step 后没有任何可训练参数数值改变")
        after_optimizer = optimizer_manifest(
            self.worker.engine.module,
            self.worker.engine.optimizer,
            expected_step=self.sequence,
            require_trainable_state=True,
            frozen_baseline=self.frozen_baseline,
            precomputed_trainable_digests={id(parameters[name]): digest for name, digest in after.items()},
        )
        after_finished = perf_counter()
        event = {
            "schema_version": 1,
            "run_tag": self.run_tag,
            "sequence": self.sequence,
            "native_optimizer_calls": 1,
            "batch": self.batch_context,
            "gradients": gradients,
            "parameters_before": before_digests,
            "parameters_after": after,
            "parameter_name_digest": stable_digest(sorted(before)),
            "changed_tensor_count": len(changed),
            "changed_elements": changed,
            "optimizer_before": before_optimizer,
            "optimizer_after": after_optimizer,
            "previous_digest": self.events[-1]["digest"] if self.events else None,
        }
        event["digest"] = stable_digest(event)
        self.event_path.parent.mkdir(parents=True, exist_ok=True)
        with self.event_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
        self.events.append(event)
        self.batch_context = None
        finished = perf_counter()
        self.last_timing = {
            "before_validation_seconds": before_finished - started,
            "native_optimizer_wall_seconds": optimizer_finished - before_finished,
            "after_validation_seconds": after_finished - optimizer_finished,
            "event_serialization_write_seconds": finished - after_finished,
            "observer_wall_seconds": finished - started,
        }
        return result

    def checkpoint_summary(self, step):
        if self.sequence != step:
            raise RuntimeError(f"保存步数与真实更新观察不一致: {self.sequence} / {step}")
        return {
            "event_path": str(self.event_path),
            "events": self.sequence,
            "last_digest": self.events[-1]["digest"] if self.events else None,
            "event_digest": stable_digest(self.events),
            "event_prefix_count": self.sequence,
            "event_prefix_digest": stable_digest(self.events),
        }

    def require_total(self, expected):
        if self.sequence != expected:
            raise RuntimeError(f"真实 optimizer 更新数不一致: {self.sequence} / {expected}")


def verify_update_event_chain(events, *, run_tag, expected_batches):
    if not isinstance(events, list) or not events:
        raise RuntimeError("原生 optimizer 更新观察不能为空")
    if len(events) != len(expected_batches):
        raise RuntimeError("原生 optimizer 更新观察数量与固定 batch 计划不一致")
    previous = None
    previous_digest = None
    for sequence, (event, expected_batch) in enumerate(zip(events, expected_batches, strict=True), start=1):
        if event.get("run_tag") != run_tag or event.get("sequence") != sequence:
            raise RuntimeError("原生 optimizer 更新观察标签或序号不一致")
        assert_equal(event.get("previous_digest"), previous_digest, "原生 optimizer 更新观察前序摘要")
        digest = stable_digest({key: value for key, value in event.items() if key != "digest"})
        assert_equal(event.get("digest"), digest, "原生 optimizer 更新观察摘要")
        if event.get("native_optimizer_calls") != 1:
            raise RuntimeError("原生 optimizer 更新观察不是单次调用")
        batch = event.get("batch")
        if not isinstance(batch, dict) or batch != expected_batch:
            raise RuntimeError("原生 optimizer 更新观察没有绑定固定 batch")
        before = event.get("parameters_before")
        after = event.get("parameters_after")
        gradients = event.get("gradients")
        if not isinstance(before, dict) or not before or not isinstance(after, dict) or set(before) != set(after):
            raise RuntimeError("原生 optimizer 更新观察参数集合不完整")
        if not isinstance(gradients, dict) or set(gradients) != set(before):
            raise RuntimeError("原生 optimizer 更新观察梯度集合不完整")
        if event.get("parameter_name_digest") != stable_digest(sorted(before)):
            raise RuntimeError("原生 optimizer 更新观察参数名摘要不一致")
        if not all(value.get("finite") for value in before.values()) or not all(value.get("finite") for value in after.values()):
            raise RuntimeError("原生 optimizer 更新观察参数出现非有限值")
        if any(not value.get("present") or not value.get("digest", {}).get("finite") for value in gradients.values()):
            raise RuntimeError("原生 optimizer 更新观察梯度不完整或非有限")
        changed = event.get("changed_elements")
        if not isinstance(changed, dict) or not changed or set(changed) - set(before):
            raise RuntimeError("原生 optimizer 更新观察改变参数集合不正确")
        if event.get("changed_tensor_count") != len(changed) or any(not isinstance(value, int) or value <= 0 for value in changed.values()):
            raise RuntimeError("原生 optimizer 更新观察改变计数不正确")
        before_optimizer = event.get("optimizer_before")
        after_optimizer = event.get("optimizer_after")
        if not isinstance(before_optimizer, dict) or not isinstance(after_optimizer, dict):
            raise RuntimeError("原生 optimizer 更新观察缺少 Adam 状态")
        for optimizer, phase in ((before_optimizer, "前"), (after_optimizer, "后")):
            parameters = optimizer.get("parameters")
            if not isinstance(parameters, dict):
                raise RuntimeError("原生 optimizer 更新观察 Adam 参数集合缺失")
            trainable = {
                name: value for name, value in parameters.items() if value.get("requires_grad")
            }
            if set(trainable) != set(before):
                raise RuntimeError("原生 optimizer 更新观察 Adam 可训练参数集合不一致")
            for name, value in trainable.items():
                assert_equal(value.get("parameter"), before[name] if phase == "前" else after[name], "原生 optimizer 更新观察 Adam 参数值 " + name)
                if phase == "后":
                    if not value.get("state_present") or value.get("adam_step") != sequence:
                        raise RuntimeError("原生 optimizer 更新观察 Adam 步数不连续: " + name)
                    state = value.get("state", {})
                    for field in ("exp_avg", "exp_avg_sq"):
                        if not state.get(field, {}).get("finite"):
                            raise RuntimeError("原生 optimizer 更新观察 Adam 状态非有限: " + name + "/" + field)
        if sequence == 1:
            if any(value.get("state_present") for value in before_optimizer["parameters"].values() if value.get("requires_grad")):
                raise RuntimeError("原生 optimizer 首步前已经存在训练状态")
        else:
            assert_equal(previous["parameters_after"], before, "原生 optimizer 跨步参数连续性")
            assert_equal(previous["optimizer_after"], before_optimizer, "原生 optimizer 跨步 Adam 连续性")
        previous = event
        previous_digest = digest
    return {
        "events": len(events),
        "last_digest": previous_digest,
        "event_prefix_count": len(events),
        "event_prefix_digest": stable_digest(events),
    }


def torch_ne(current, previous):
    import torch

    if tuple(current.shape) != tuple(previous.shape) or current.dtype != previous.dtype:
        raise RuntimeError("可训练参数 shape 或 dtype 在更新后改变")
    return torch.count_nonzero(current != previous).item()


def install_update_observer(worker, event_path, *, run_tag):
    observer = UpdateObserver(worker, event_path, run_tag=run_tag)

    def observed_step():
        return observer.step()

    worker.engine.optimizer_step = observed_step
    worker.tutorial_update_observer = observer
    return observer
