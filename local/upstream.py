"""按路径加载原章脚本，保留原文件、数据路径和参数默认值。

原章入口（``experiments/<章>/*.py``）使用 ``from data import ...`` 这类同目录
裸文件名导入。本模块用一次性的 ``MetaPathFinder`` 把这些名字解析到指定章节
目录，**不修改 sys.path**，也不把章节目录留在全局导入搜索路径里。

``load_module`` 只返回模块对象；是否调用原章的远程服务由章节自己决定。
原章在模块顶层 ``import pytrio as trio``，因此缺少该包时在这里给出安装提示。
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from importlib import abc, util
from pathlib import Path
import sys
import threading
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_COMMIT = "238bc688ca7d5c994c580f732ee9c2c92483bd20"

_PYTRIO_HINT = (
    "缺少 pytrio：请执行 `pip install pytrio==0.2.9`"
    "（MIT、纯 Python wheel，CPU 机器亦可安装）。"
    "本仓只使用它的类型定义（trio.SamplingParams、trio.ModelInput、"
    "trio.types.SampleSequence/SampleResponse、trio.Datum）；"
    "无需注册账号、无需 `trio login`、不会调用任何云训练 API。"
)

_LOCK = threading.RLock()
_MODULES: dict[tuple[str, str], ModuleType] = {}
_SIBLINGS: dict[str, dict[str, ModuleType]] = {}


def _chapter_path(chapter: str) -> Path:
    path = (ROOT / "experiments" / chapter).resolve()
    if path.parent != ROOT / "experiments" or not path.is_dir():
        raise ValueError(f"未知章节：{chapter}")
    return path


def _sibling_names(directory: Path) -> dict[str, bool]:
    """本章目录下的裸模块名 -> 是否为包。"""
    names = {path.stem: False for path in directory.glob("*.py")}
    names.update(
        {
            path.name: True
            for path in directory.iterdir()
            if path.is_dir() and (path / "__init__.py").is_file()
        }
    )
    return names


class _ChapterFinder(abc.MetaPathFinder):
    """把 ``import <本章同名模块>`` 解析到章节目录，取代 sys.path 注入。"""

    def __init__(self, directory: Path, siblings: dict[str, bool]):
        self._directory = directory
        self._siblings = siblings

    def find_spec(self, fullname, path=None, target=None):
        if "." in fullname:
            return None
        is_package = self._siblings.get(fullname)
        if is_package is None:
            return None
        location = self._directory / (fullname + ("/__init__.py" if is_package else ".py"))
        if not location.is_file():
            return None
        return util.spec_from_file_location(
            fullname,
            location,
            submodule_search_locations=(
                [str(location.parent)] if is_package else None
            ),
        )


@contextmanager
def _chapter_imports(chapter: str, directory: Path):
    """临时把本章裸文件名导入接到章节目录；退出后恢复原 sys.modules。"""
    names = _sibling_names(directory)
    finder = _ChapterFinder(directory, names)
    with _LOCK:
        previous = {
            name: module
            for name, module in sys.modules.items()
            if name.split(".")[0] in names
        }
        for name in previous:
            sys.modules.pop(name, None)
        sys.modules.update(_SIBLINGS.get(chapter, {}))
        sys.meta_path.insert(0, finder)
        try:
            yield
        finally:
            loaded = {
                name: module
                for name, module in sys.modules.items()
                if name.split(".")[0] in names
            }
            _SIBLINGS[chapter] = loaded
            for name in loaded:
                sys.modules.pop(name, None)
            sys.modules.update(previous)
            if finder in sys.meta_path:
                sys.meta_path.remove(finder)


@contextmanager
def original_imports(chapter: str):
    """只在调用原章延迟导入的函数时使用此上下文。

    与 ``load_module`` 使用同一套一次性 finder：期间 ``from data import ...``
    解析到章节目录，退出后恢复原 ``sys.modules``，两个章节不会串用同名模块。
    """
    with _chapter_imports(chapter, _chapter_path(chapter)):
        yield


def _rethrow_missing(error: ModuleNotFoundError):
    missing = (error.name or "").split(".")[0]
    if missing in {"pytrio", "trio"}:
        raise ModuleNotFoundError(_PYTRIO_HINT, name=error.name) from error
    raise error


def load_module(chapter: str, filename: str) -> ModuleType:
    """按路径加载一份原章文件；不修改 sys.path，也不建立 PyTRIO 客户端。"""
    key = (chapter, filename)
    with _LOCK:
        if key in _MODULES:
            return _MODULES[key]
        directory = _chapter_path(chapter)
        path = (directory / filename).resolve()
        if path.parent != directory or not path.is_file() or path.suffix != ".py":
            raise ValueError(f"原章 Python 文件不存在：{chapter}/{filename}")
        cached = _SIBLINGS.get(chapter, {}).get(path.stem)
        if cached is not None and Path(cached.__file__).resolve() == path:
            _MODULES[key] = cached
            return cached
        module_name = "_upstream_" + chapter.replace("-", "_") + "_" + path.stem.replace("-", "_")
        spec = util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(str(path))
        module = util.module_from_spec(spec)
        sys.modules[module_name] = module  # dataclass 在定义时查询自己的模块。
        try:
            with _chapter_imports(chapter, directory):
                spec.loader.exec_module(module)
        except ModuleNotFoundError as error:
            sys.modules.pop(module_name, None)
            _rethrow_missing(error)
        except BaseException:
            sys.modules.pop(module_name, None)
            raise
        _MODULES[key] = module
        return module


def require_pytrio() -> ModuleType:
    """章节只需 PyTRIO 的数据类型时用它代替裸 ``import pytrio``。"""
    try:
        import pytrio as trio
    except ModuleNotFoundError as error:
        _rethrow_missing(error)
        raise
    return trio


def parse_original_args(module, add_arguments=None, argv=None):
    """在原 parser 上增加本地选项，保留原章的默认值和参数校验。

    ``add_arguments`` 收到的就是原章自己构建的 parser，因此新选项与原选项
    共享同一份默认值与帮助文本；返回值是原 ``module.parse_args()`` 的结果。
    """
    original = argparse.ArgumentParser.parse_args

    def parse(parser, args=None, namespace=None):
        if add_arguments is not None:
            add_arguments(parser)
        return original(parser, argv if argv is not None else args, namespace)

    with _LOCK:
        argparse.ArgumentParser.parse_args = parse
        try:
            return module.parse_args()
        finally:
            argparse.ArgumentParser.parse_args = original
