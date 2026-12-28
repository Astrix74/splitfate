"""静态检查设计稿第 10.1 节的依赖方向。只读源码，不执行外部脚本。"""

import ast
import sys
from importlib.util import resolve_name
from pathlib import Path

import pytest

_ROOT = Path(__file__).parents[1]
# 公开入口和命令行都只组装前四层。__main__ 是启动文件，只负责把控制权交给命令行。
_LAYERS = {
    "splitfate.types": 1,
    "splitfate.wording": 1,
    "splitfate.tables": 2,
    "splitfate.h5ad": 2,
    "splitfate.cells": 2,
    "splitfate.checks": 2,
    "splitfate.shares": 2,
    "splitfate.models": 2,
    "splitfate.walk": 2,
    "splitfate.demos": 2,
    "splitfate.demos.clones": 2,
    "splitfate.demos.world": 2,
    "splitfate.demos.chaos": 2,
    "splitfate.terminal": 2,
    "splitfate.overview": 2,
    "splitfate.report": 2,
    "splitfate.web": 2,
    "splitfate.web.sections": 2,
    "splitfate.web.metadata": 2,
    "splitfate.figures": 2,
    "splitfate.analysis": 3,
    "splitfate.study": 4,
    "splitfate.starter": 4,
    "splitfate.export": 4,
    "splitfate.output": 4,
    "splitfate.cli": 5,
    "splitfate": 5,
    "splitfate.__main__": 5,
}
# 同层之间只允许设计稿第 10.1 节列出的展示和读表依赖。
_PEERS = {
    ("splitfate.report", "splitfate.figures"),
    ("splitfate.report", "splitfate.web"),
    ("splitfate.report", "splitfate.web.sections"),
    ("splitfate.report", "splitfate.web.metadata"),
    ("splitfate.web.sections", "splitfate.figures"),
    ("splitfate.web.sections", "splitfate.web"),
    ("splitfate.web.metadata", "splitfate.web"),
    ("splitfate.overview", "splitfate.terminal"),
    ("splitfate.cells", "splitfate.tables"),
    ("splitfate.cells", "splitfate.h5ad"),
    ("splitfate.h5ad", "splitfate.tables"),
}
# 这两个文件夹里的脚本与使用者处境相同，只能调用公开接口。
_SCRIPTS = ("benches", "methods")


def _public_names() -> set[str]:
    """从顶层声明读取公开名称，避免测试自己再维护一份接口清单。"""
    path = _ROOT / "src/splitfate/__init__.py"
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            return set(ast.literal_eval(node.value))
    pytest.fail(f"{path}:1 缺少公开名称列表 __all__")


def _dependency(source: str, target: str) -> str | None:
    """判断核心代码可否引用目标，返回违规原因，允许时返回 None。"""
    root = target.partition(".")[0]
    if root in _SCRIPTS:
        return f"核心代码不能引用外部脚本 {root}"
    if root in sys.stdlib_module_names or root in {"numpy", "scipy", "sklearn", "h5py"}:
        return None
    if target not in _LAYERS:
        return f"未登记的模块 {target}"
    # python -m 的启动文件本身不实现业务，只允许转交给命令行入口。
    if source == "splitfate.__main__":
        return None if target == "splitfate.cli" else f"启动文件不应引用 {target}"
    if (source, target) in _PEERS:
        return None
    if _LAYERS[target] >= _LAYERS[source]:
        direction = "同层引用" if _LAYERS[target] == _LAYERS[source] else "反向引用"
        return f"{direction} {source} -> {target}"
    return None


def _check(path: Path, code: str, public: set[str]) -> list[str]:
    """逐条检查普通、相对、带别名和函数内的导入，把问题定位到文件和行号。"""
    script = path.parts[0] in _SCRIPTS
    module = ".".join(path.with_suffix("").parts[1:]).removesuffix(".__init__")
    if not script and module not in _LAYERS:
        return [f"{path}:1 未登记的模块 {module}"]
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    tree = ast.parse(code, filename=str(path))
    errors = []
    # import splitfate as sf 也只能从 sf 上取公开名称。
    aliases = {
        name.asname or name.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for name in node.names
        if name.name == "splitfate"
    }

    def check_import(node: ast.Import | ast.ImportFrom) -> None:
        """先把相对路径还原成模块名，再区分导入子模块和从模块取某个名称。"""
        if isinstance(node, ast.Import):
            targets = [name.name for name in node.names]
        else:
            prefix = "." * node.level + (node.module or "")
            if script and node.level:
                return
            try:
                base = resolve_name(prefix, package)
            except ImportError:
                errors.append(f"{path}:{node.lineno} 相对导入 {prefix} 超出包的范围")
                return
            if script and base == "splitfate":
                for name in node.names:
                    if name.name not in public:
                        errors.append(f"{path}:{node.lineno} 非公开名称 {name.name}")
                return
            if base in {"splitfate", "splitfate.demos"}:
                targets = [f"{base}.{name.name}" for name in node.names]
            else:
                targets = [
                    submodule if (submodule := f"{base}.{name.name}") in _LAYERS else base
                    for name in node.names
                ]
        for target in targets:
            if script:
                if target.startswith(("splitfate.", "src.splitfate.")) or target == "src.splitfate":
                    errors.append(f"{path}:{node.lineno} 外部脚本不能引用内部模块 {target}")
            elif reason := _dependency(module, target):
                errors.append(f"{path}:{node.lineno} {reason}")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            check_import(node)
        if (
            script
            and isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in aliases
            and node.attr not in public
        ):
            errors.append(f"{path}:{node.lineno} 非公开名称 {node.attr}")
        # 同时查找导入时改名的函数，以及 importlib 的别名调用。
        if (
            isinstance(node, ast.alias)
            and node.name in {"import_module", "__import__"}
            or isinstance(node, ast.Attribute)
            and node.attr in {"import_module", "__import__"}
            or isinstance(node, ast.Name)
            and node.id == "__import__"
        ):
            errors.append(f"{path}:{node.lineno} 不允许动态导入")
    return errors


def test_layers() -> None:
    """检查所有核心模块和外部脚本，一次列完违规位置，避免只改掉第一处。"""
    public = _public_names()
    errors = []
    for folder in ("src/splitfate", *_SCRIPTS):
        for file in sorted((_ROOT / folder).rglob("*.py")):
            errors.extend(_check(file.relative_to(_ROOT), file.read_text(encoding="utf-8"), public))
    assert not errors, "\n" + "\n".join(errors)


@pytest.mark.parametrize(
    ("path", "statement", "reason"),
    [
        ("src/splitfate/demos/chaos.py", "from ..analysis import run", "反向引用"),
        ("src/splitfate/web/metadata.py", "from . import sections", "同层引用"),
        ("src/splitfate/web/sections.py", "from .. import report", "同层引用"),
        ("src/splitfate/models.py", "from . import tables", "同层引用"),
        ("src/splitfate/tables.py", "from .cells import load_study", "同层引用"),
        ("src/splitfate/output.py", "from .study import run_study", "同层引用"),
        ("src/splitfate/cli.py", "import sys, splitfate.unknown", "未登记"),
        ("src/splitfate/extra.py", "import sys", "未登记"),
        ("src/splitfate/cli.py", "from benches.larry import run", "外部脚本"),
        ("src/splitfate/output.py", "from importlib import import_module as load", "动态导入"),
        ("src/splitfate/output.py", "import importlib as lib; lib.import_module('x')", "动态导入"),
        ("src/splitfate/output.py", "__import__('splitfate.cli')", "动态导入"),
        ("benches/example/run.py", "from splitfate.types import Bench", "内部模块"),
        ("benches/example/run.py", "from src.splitfate.models import BUILTIN", "内部模块"),
        ("methods/example.py", "from splitfate.walk import fate_probabilities", "内部模块"),
        ("benches/example/run.py", "from splitfate import tables as t", "非公开"),
        ("benches/example/run.py", "import splitfate as sf; sf.shares", "非公开"),
    ],
)
def test_forbidden_imports(path: str, statement: str, reason: str) -> None:
    """用最短的违规示例核对规则和行号，新增的未知文件从第一行提示。"""
    errors = _check(Path(path), "\n" + statement, {"run"})
    line = 1 if path.endswith("extra.py") else 2
    assert any(f"{path}:{line} " in error and reason in error for error in errors)
