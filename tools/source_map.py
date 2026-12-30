"""从模块和类的说明生成源码索引，按职责导航，检查时不改动任何文件。"""

import argparse
import ast
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_INDEX = ROOT / "docs/code"
_SECTIONS = (
    ("library", "核心库", ("src/splitfate",)),
    ("research", "研究、外部方法和工具", ("benches", "methods", "tools")),
    ("verification", "离线验证", ("tests",)),
)


def _doc(node: ast.Module | ast.ClassDef, path: Path) -> str:
    """保留源文件里的解释，将段落排入单个表格格子。"""
    doc = ast.get_docstring(node)
    if not doc:
        raise ValueError(f"{path} 缺少说明")
    return " ".join(doc.split()).replace("|", "&#124;")


def _row(path: Path) -> str:
    """以相对路径为链接，嵌套类跟随所在模块列出。"""
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    lines = [
        f"| [`{path.name}`](../../{path.relative_to(ROOT).as_posix()}) | {_doc(module, path)} |"
    ]
    for node in ast.walk(module):
        if isinstance(node, ast.ClassDef):
            lines.append(f"| ↳ `{node.name}` | {_doc(node, path)} |")
    return "\n".join(lines)


def pages() -> dict[Path, str]:
    """按实际包目录分组，索引只含可读源码，生成 Markdown 时不导入被检查的模块。"""
    output = {}
    for slug, title, folders in _SECTIONS:
        lines = [f"# {title}", "", "[阅读路线](README.md) · [生成方式](../../tools/source_map.py)"]
        for folder in folders:
            files = sorted((ROOT / folder).rglob("*.py"), key=lambda f: (f.parent, f.name))
            for package, group in groupby(files, key=lambda f: f.parent):
                lines.extend(
                    (
                        "",
                        f"## {package.relative_to(ROOT).as_posix()}/",
                        "",
                        "| 文件和类 | 在哪一步做什么 |",
                        "|---|---|",
                        *map(_row, group),
                    )
                )
        output[_INDEX / f"{slug}.md"] = "\n".join(lines) + "\n"
    return output


def main() -> None:
    """默认更新，带 --check 时只列出缺失或不一致的页面。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只读核对")
    args = parser.parse_args()
    for path, body in pages().items():
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != body:
                raise SystemExit(f"请运行 python tools/source_map.py 更新 {path.name}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body, encoding="utf-8")


if __name__ == "__main__":
    main()
