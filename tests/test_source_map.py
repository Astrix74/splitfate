"""核对每个 Python 模块、类和工程索引，避免重构后留下过时路径。"""

import ast


def test_source_map() -> None:
    """逐文件检查覆盖范围，嵌套类也应能按名称和职责找到。"""
    from tools.source_map import ROOT, pages

    generated = pages()
    for path, body in generated.items():
        assert path.read_text(encoding="utf-8") == body, (
            f"请运行 python tools/source_map.py 更新 {path}"
        )
    all_text = "\n".join(generated.values())
    for folder in ("src", "benches", "methods", "tools", "tests"):
        for f in (ROOT / folder).rglob("*.py"):
            assert f"](../../{f.relative_to(ROOT).as_posix()})" in all_text
            module = ast.parse(f.read_text(encoding="utf-8"))
            for node in ast.walk(module):
                if isinstance(node, ast.ClassDef):
                    assert f"`{node.name}`" in all_text
            for node in ast.walk(module):
                if isinstance(
                    node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
                ):
                    assert ast.get_docstring(node), (f, getattr(node, "name", "module"))
