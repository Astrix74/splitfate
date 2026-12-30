"""按包检查依赖方向和循环。只解析源码，不执行外部脚本。"""

import ast
import sys
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path
from symtable import symtable

import pytest

_ROOT = Path(__file__).parents[1]
_CORE = _ROOT / "src/splitfate"
# 在已知包内加文件不必改测试，新增顶层模块或改变分层则必须重新审查。
_LAYERS = {
    "types": 1,
    "errors": 1,
    "data": 2,
    "scoring": 2,
    "models": 2,
    "report": 2,
    "simulation": 2,
    "grading": 3,
    "cli": 4,
    "__main__": 4,
    "": 4,
}
_SCRIPTS = ("benches", "methods")


def _module(path: Path) -> str:
    """把包的入口和普通文件都换算为绝对模块名。"""
    return ".".join(path.with_suffix("").parts[1:]).removesuffix(".__init__")


_MODULES = {_module(path.relative_to(_ROOT)) for path in _CORE.rglob("*.py")}
# from 包 import 名称 既能取包入口里的函数，也能加载子模块。未知子模块不能当作包内字段放过。
_PACKAGE_NAMES = {
    _module(path.relative_to(_ROOT)): symtable(
        path.read_text(encoding="utf-8"), str(path), "exec"
    ).get_identifiers()
    for path in _CORE.rglob("__init__.py")
}


def _unit(module: str) -> str:
    """第一层的单文件和更高层的顶级包分别作为独立单元。"""
    return module.partition(".")[2].partition(".")[0]


def _public_names() -> set[str]:
    """从公开入口读取允许外部方法和样例使用的接口。"""
    path = _CORE / "__init__.py"
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            return set(ast.literal_eval(node.value))
    pytest.fail(f"{path}:1 缺少公开名称列表 __all__")


def _dependency(source: str, target: str) -> str | None:
    """包内依赖由环检测约束，跨包依赖必须指向更低层。"""
    root = target.partition(".")[0]
    if root in _SCRIPTS:
        return f"核心代码不能引用外部脚本 {root}"
    if root == "matplotlib" and source == "splitfate.report.print.figures":
        return None
    if root in sys.stdlib_module_names or root in {"numpy", "scipy", "sklearn", "h5py"}:
        return None
    if root == "splitfate" and any(part.startswith("_") for part in target.split(".")[1:]):
        return f"不能导入私有模块 {target}"
    if target not in _MODULES or _unit(target) not in _LAYERS:
        return f"未登记的模块 {target}"
    if source == "splitfate.__main__":
        return None if target == "splitfate.cli.main" else f"启动文件不应引用 {target}"
    a, b = _unit(source), _unit(target)
    if a == b:
        left = source.split(".")[2:3]
        right = target.split(".")[2:3]
        if a == "report":
            channels = {"text", "web", "print"}
            if right and right[0] in channels and left != right and left != ["output"]:
                return f"展示渠道交叉引用 {source} -> {target}"
        if (
            a == "models"
            and left != right
            and (left == ["folds"] or (left == ["fitting"] and right == ["baselines"]))
        ):
            return f"分折或拟合依赖了具体模型 {source} -> {target}"
        return None
    if _LAYERS[b] >= _LAYERS[a]:
        reason = "同层引用" if _LAYERS[a] == _LAYERS[b] else "反向引用"
        return f"{reason} {source} -> {target}"
    return None


def _targets(
    node: ast.Import | ast.ImportFrom,
    package: str,
    script: bool,
    public: set[str],
    modules: dict[str, str],
) -> list[str]:
    """还原相对导入。先找子模块，再判断是否只从模块取出一个名称。"""
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name in _MODULES:
                root = alias.name.partition(".")[0]
                modules[alias.asname or root] = alias.name if alias.asname else root
        return [a.name for a in node.names]
    if script and node.level:
        return []
    prefix = "." * node.level + (node.module or "")
    try:
        base = resolve_name(prefix, package)
    except ImportError:
        raise ValueError(f"相对导入 {prefix} 超出包的范围") from None
    if script and base == "splitfate":
        for a in node.names:
            if a.name not in public:
                raise ValueError(f"非公开名称 {a.name}")
        return []
    targets = []
    for alias in node.names:
        child = f"{base}.{alias.name}"
        if not script and base in _MODULES and alias.name.startswith("_"):
            raise ValueError(f"不能导入私有名称 {child}")
        if child in _MODULES:
            modules[alias.asname or alias.name] = child
        submodule = base in _PACKAGE_NAMES and alias.name not in _PACKAGE_NAMES[base]
        targets.append(child if child in _MODULES or submodule or base == "splitfate" else base)
    return targets


def _private_access(tree: ast.Module, path: Path, modules: dict[str, str]) -> list[str]:
    """按导入时取的别名识别模块的私有名称，允许对象访问自身字段。"""
    errors = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            root, dot, rest = ast.unparse(node.value).partition(".")
            module = modules.get(root, "") + dot + rest
            if module in _MODULES:
                errors.append(f"{path}:{node.lineno} 不能访问私有名称 {module}.{node.attr}")
    return errors


def _check(path: Path, code: str, public: set[str], graph: dict[str, set[str]]) -> list[str]:
    """逐条检查导入、改名和函数内引用，记录源码位置及整个包的依赖边。"""
    script = path.parts[0] in _SCRIPTS
    module = _module(path)
    if not script and (module not in _MODULES or _unit(module) not in _LAYERS):
        return [f"{path}:1 未登记的模块 {module}"]
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    tree = ast.parse(code, filename=str(path))
    aliases = {
        name.asname or name.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for name in node.names
        if name.name == "splitfate"
    }
    errors = []
    modules: dict[str, str] = {}
    package_entry = not script and path.name == "__init__.py" and module != "splitfate"
    if package_entry and (len(tree.body) != 1 or not ast.get_docstring(tree)):
        line = tree.body[0].lineno if tree.body else 1
        errors.append(f"{path}:{line} 包入口只写职责和使用说明")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            try:
                targets = _targets(node, package, script, public, modules)
            except ValueError as exc:
                errors.append(f"{path}:{node.lineno} {exc}")
                continue
            for target in targets:
                if script:
                    if (
                        target.startswith(("splitfate.", "src.splitfate."))
                        or target == "src.splitfate"
                    ):
                        errors.append(f"{path}:{node.lineno} 外部脚本不能引用内部模块 {target}")
                elif reason := _dependency(module, target):
                    errors.append(f"{path}:{node.lineno} {reason}")
                elif target in _MODULES:
                    graph.setdefault(module, set()).add(target)
        if (
            script
            and isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in aliases
            and node.attr not in public
        ):
            errors.append(f"{path}:{node.lineno} 非公开名称 {node.attr}")
        if (
            isinstance(node, ast.alias)
            and node.name in {"import_module", "__import__"}
            or isinstance(node, ast.Attribute)
            and node.attr in {"import_module", "__import__"}
            or isinstance(node, ast.Name)
            and node.id == "__import__"
        ):
            errors.append(f"{path}:{node.lineno} 不允许动态导入")
    if not script:
        errors.extend(_private_access(tree, path, modules))
    return errors


def _cycle(graph: dict[str, set[str]]) -> str | None:
    """拓扑排序遇到环时列出完整路径，含包入口和函数内的导入。"""
    try:
        TopologicalSorter(graph).prepare()
    except CycleError as exc:
        return "循环引用 " + " -> ".join(exc.args[1])
    return None


def test_responsibilities() -> None:
    """分折和拟合相互独立于具体模型，三个输出渠道只共用上级的排序和措辞。"""
    packages = ("text", "web", "print")
    for name in ("folds", "fitting", "baselines"):
        assert f"splitfate.models.{name}" in _MODULES
    for package in packages:
        assert f"splitfate.report.{package}" in _MODULES
    assert _dependency("splitfate.models.folds", "splitfate.models.baselines")
    assert _dependency("splitfate.report.web.html", "splitfate.report.print.figures")


def test_layers() -> None:
    """检查所有核心模块和外部脚本，一次报告全部非法导入和发现的环。"""
    public = _public_names()
    graph: dict[str, set[str]] = {}
    errors = []
    for folder in ("src/splitfate", *_SCRIPTS):
        for path in sorted((_ROOT / folder).rglob("*.py")):
            errors.extend(
                _check(path.relative_to(_ROOT), path.read_text(encoding="utf-8"), public, graph)
            )
    if reason := _cycle(graph):
        errors.append(reason)
    assert not errors, "\n" + "\n".join(errors)


@pytest.mark.parametrize(
    ("path", "statement", "reason"),
    [
        ("src/splitfate/simulation.py", "from .grading.analysis import run", "反向引用"),
        ("src/splitfate/report/web/metadata.py", "from ... import scoring", "同层引用"),
        ("src/splitfate/report/web/sections.py", "from ...data import tables", "同层引用"),
        ("src/splitfate/models/baselines.py", "from .. import data", "同层引用"),
        (
            "src/splitfate/data/tables.py",
            "from ..models.walk import fate_probabilities",
            "同层引用",
        ),
        ("src/splitfate/report/output.py", "from ..grading.study import run_study", "反向引用"),
        ("src/splitfate/cli/__init__.py", "import sys, splitfate.unknown", "未登记"),
        ("src/splitfate/extra.py", "import sys", "未登记"),
        ("src/splitfate/data/__init__.py", "def run(): pass", "包入口"),
        ("src/splitfate/cli/parser.py", "from .main import _score as score", "私有"),
        ("src/splitfate/cli/parser.py", "import splitfate.cli._helper", "私有"),
        ("src/splitfate/cli/parser.py", "from . import main as entry; entry._score()", "私有"),
        (
            "src/splitfate/cli/parser.py",
            "import splitfate.cli.main as entry; entry._score()",
            "私有",
        ),
        (
            "src/splitfate/cli/parser.py",
            "import splitfate.cli.main; splitfate.cli.main._score()",
            "私有",
        ),
        ("src/splitfate/cli/demo.py", "from ..models import unknown as example", "未登记"),
        ("src/splitfate/cli/parser.py", "from benches.larry import run", "外部脚本"),
        (
            "src/splitfate/report/output.py",
            "from importlib import import_module as load",
            "动态导入",
        ),
        (
            "src/splitfate/report/output.py",
            "import importlib as lib; lib.import_module('x')",
            "动态导入",
        ),
        ("src/splitfate/report/output.py", "__import__('splitfate.cli')", "动态导入"),
        ("src/splitfate/types.py", "from .errors import InputError", "同层引用"),
        ("src/splitfate/__main__.py", "from .grading import study", "启动文件"),
        ("benches/example/run.py", "from splitfate.types import Bench", "内部模块"),
        ("benches/example/run.py", "from src.splitfate.models import BUILTIN", "内部模块"),
        ("methods/example.py", "from splitfate.models.walk import fate_probabilities", "内部模块"),
        ("benches/example/run.py", "from splitfate import data as t", "非公开"),
        ("benches/example/run.py", "import splitfate as sf; sf.scoring", "非公开"),
    ],
)
def test_forbidden_imports(path: str, statement: str, reason: str) -> None:
    """最短反例核对规则和行号，未知文件从第一行提示。"""
    errors = _check(Path(path), "\n" + statement, {"run"}, {})
    line = 1 if path.endswith("extra.py") else 2
    assert any(f"{path}:{line} " in error and reason in error for error in errors)


def test_package_cycle() -> None:
    """同包导入可单向使用，补上回边后要能指出跨子包的环。"""
    graph: dict[str, set[str]] = {}
    for file, code in [
        ("web/html.py", "from . import sections"),
        ("web/sections.py", "def render():\n    from . import figures as svg"),
        ("web/figures.py", "import splitfate.report.web.html"),
    ]:
        assert _cycle(graph) is None
        assert not _check(Path("src/splitfate/report") / file, code, set(), graph)
    cycle = _cycle(graph)
    assert cycle and all(
        name in cycle for name in ("report.web.html", "report.web.sections", "report.web.figures")
    )
