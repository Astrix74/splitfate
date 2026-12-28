"""只加载用户在命令行指定的 Python 文件，把无参工厂交给判卷入口。"""

import inspect
import sys
import traceback
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from typing import cast

from ..errors import InputError
from ..grading.analysis import check_names
from ..types import Model, ModelFactory


@contextmanager
def _import_path(folder: Path, key: str, cache: dict[str, ModuleType]) -> Iterator[None]:
    """临时让本目录的模块优先，同名辅助文件不能沿用另一份答卷的缓存。"""
    local = {p.stem for p in folder.glob("*.py")}
    local.update(p.parent.name for p in folder.glob("*/__init__.py"))
    local.add(key)
    saved = {k: v for k, v in sys.modules.copy().items() if k.partition(".")[0] in local}
    for k in saved:
        del sys.modules[k]
    sys.modules.update(cache)
    sys.path.insert(0, str(folder))
    try:
        yield
    finally:
        sys.path.remove(str(folder))
        for k in list(sys.modules):
            if k.partition(".")[0] in local:
                cache[k] = sys.modules.pop(k)
        sys.modules.update(saved)


def _load(name: str, path: Path, key: str) -> ModuleType:
    """按路径加载模块，保留同目录导入和类定义需要的模块登记，判卷后恢复。"""
    if not path.is_file():
        raise InputError(
            f"答卷「{name}」找不到 {path}，请检查 --model 的文件路径。",
            f"Cannot find {path} for entry {name}. Check the file path in --model.",
        )
    spec = spec_from_file_location(key, path, submodule_search_locations=[str(path.parent)])
    if spec is None or spec.loader is None:
        raise InputError(
            f"答卷「{name}」不能加载 {path}，请指定 Python 源文件。",
            f"Cannot load {path} for entry {name}. Choose a Python source file.",
        )
    module = module_from_spec(spec)
    try:
        sys.modules[key] = module
        spec.loader.exec_module(module)
    except (Exception, SystemExit) as exc:
        raise InputError(
            f"答卷「{name}」导入 {path} 失败，请检查文件和依赖。{exc}",
            f"Cannot import {path} for entry {name}. Check the file and its dependencies. {exc}",
        ) from exc
    return module


def _factory(name: str, path: Path, module: ModuleType, attribute: str) -> ModelFactory:
    """检查对象能否无参调用，不提前创建模型。"""
    if attribute not in vars(module):
        raise InputError(
            f"答卷「{name}」在 {path} 中找不到 {attribute}，请核对冒号后的对象名。",
            f"Entry {name} has no {attribute} in {path}. Check the object name after the colon.",
        )
    factory = vars(module)[attribute]
    if callable(factory):
        try:
            inspect.signature(factory).bind()
        except TypeError:
            pass
        except ValueError:
            # 少数扩展类型没有 Python 签名，由实际构造时检查。
            return cast(ModelFactory, factory)
        else:
            return cast(ModelFactory, factory)
    raise InputError(
        f"答卷「{name}」的 {attribute} 不能无参调用，请提供无参类、函数或 partial。",
        f"Use a callable class, function or partial that takes no arguments for {name} ({attribute}).",
    )


@contextmanager
def load_models(values: Sequence[str]) -> Iterator[dict[str, ModelFactory]]:
    """先排除重名，再按文件加载一次，多个对象共用该模块。"""
    entries = []
    for value in values:
        name, _, target = value.partition("=")
        name = name.strip()
        filename, _, attribute = target.rpartition(":")
        if not name or not filename.endswith(".py") or not attribute.isidentifier():
            raise InputError(
                f"答卷「{name}」的格式有误，请使用 --model NAME=FILE.py:OBJECT。",
                f"Invalid model entry {name}. Use --model NAME=FILE.py:OBJECT.",
            )
        entries.append((name, Path(filename).resolve(), attribute))
    check_names(tuple(name for name, _, _ in entries))
    with ExitStack() as stack:
        caches: dict[Path, dict[str, ModuleType]] = {}
        active: Path | None = None

        def activate(path: Path) -> str:
            """判卷逐个工厂训练。切换文件时一并切换导入目录和模块缓存，支持延迟导入。"""
            nonlocal active
            cache = caches.setdefault(path, {})
            key = f"_splitfate_model_{id(cache)}"
            if active != path:
                stack.close()
                stack.enter_context(_import_path(path.parent, key, cache))
                active = path
            return key

        def create(path: Path, factory: ModelFactory) -> Model:
            """从构造到预测保持当前文件的导入环境，原样返回实例供判卷检查复用。"""
            activate(path)
            return factory()

        models: dict[str, ModelFactory] = {}
        for name, path, attribute in entries:
            key = activate(path)
            module = sys.modules.get(key) or _load(name, path, key)
            models[name] = partial(create, path, _factory(name, path, module, attribute))
        try:
            yield models
        except InputError as exc:
            # 判卷层保留了原始异常链。只为模型内部的异常打印回溯，读表错误仍只显示改法。
            cause = exc.__cause__
            if (
                models
                and cause
                and any(
                    frame.f_code.co_name in ("fit", "predict")
                    for frame, _ in traceback.walk_tb(cause.__traceback__)
                )
            ):
                traceback.print_exception(cause)
            raise
