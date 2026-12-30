"""逐篇核对文档长度、仓库内链接、规格编号、测试引用和概览中的计算。"""

import ast
import re
from itertools import combinations, product
from pathlib import Path
from statistics import mean
from urllib.parse import unquote, urlsplit

import numpy as np
import pytest

from splitfate import split_shares

_ROOT = Path(__file__).resolve().parents[1]
_SPECS = _ROOT / "docs/specs"
_MODULES = {
    "scoring": "SCO",
    "study": "STU",
    "checks": "CHK",
    "bench": "BEN",
    "models": "MOD",
    "grading": "GRA",
    "interface": "API",
    "report": "REP",
    "demos": "DEM",
}
_SECTIONS = ["负责什么", "输入和输出", "必须满足的规则", "关键参数和来源", "已知局限"]


def _documents() -> dict[Path, str]:
    """扫描仓库说明和各项目目录，不把本地环境、构建产物和缓存当作项目文档。"""
    files = list(_ROOT.glob("*.md"))
    for folder in ("docs", "benches", "methods", "tests", "src", ".github"):
        files.extend((_ROOT / folder).rglob("*.md"))
    return {path: path.read_text(encoding="utf-8") for path in files}


def test_document_lengths() -> None:
    """中英文首页各限 150 行，其余说明各限 250 行。"""
    homes = {_ROOT / name for name in ("README.md", "README.en.md")}
    docs = _documents()
    assert homes <= docs.keys()
    for path, body in docs.items():
        count = len(body.splitlines())
        assert count <= (150 if path in homes else 250), (path, count)


def test_result_commands() -> None:
    """公开汇总都要在命令总表登记，表中也不能留下已经不存在的结果。"""
    body = (_ROOT / "benches/README.md").read_text(encoding="utf-8")
    section = body.split("## 每份结果由哪条命令生成")[1]
    rows = [line.split("|") for line in section.splitlines() if line.startswith("|")]
    text = " ".join(cell for row in rows for cell in row[1:3])
    results = {path.stem for path in _ROOT.glob("benches/*/results/*.*")}
    assert results <= set(re.findall(r"`(\w+)`", text))
    assert set(re.findall(r"`(\w+)`", " ".join(row[1] for row in rows))) <= results


def _anchors(body: str) -> set[str]:
    """按标题生成小写锚点，重复标题按出现顺序编号。"""
    anchors = set()
    for title in re.findall(r"^#+ (.+)$", body, re.MULTILINE):
        base = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
        key = base
        index = 0
        while key in anchors:
            index += 1
            key = f"{base}-{index}"
        anchors.add(key)
    return anchors


def test_relative_links() -> None:
    """从引用文档所在目录解析相对路径，解码中文和页内锚点。"""
    docs = {
        path: re.sub(r"^```.*?^```[ \t]*$", "", body, flags=re.MULTILINE | re.DOTALL)
        for path, body in _documents().items()
    }
    anchors = {path: _anchors(body) for path, body in docs.items()}
    for path, body in docs.items():
        for link in re.findall(r"\]\(([^)\s]+)\)", body):
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            assert target.is_relative_to(_ROOT) and target.exists(), (path, link)
            if url.fragment:
                assert unquote(url.fragment) in anchors.get(target, set()), (path, link)


def test_spec_rules() -> None:
    """按函数名跨文件核对断言入口。每条规则必须给出测试或明确记录未覆盖。"""
    tests = {
        node.name
        for file in (_ROOT / "tests").rglob("test_*.py")
        for node in ast.parse(file.read_bytes()).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    seen = set()
    assert {p.stem for p in _SPECS.glob("*.md")} == {"README", *_MODULES}
    for module, prefix in _MODULES.items():
        body = (_SPECS / f"{module}.md").read_text(encoding="utf-8")
        sections = re.split(r"^## (.+)$", body, flags=re.MULTILINE)
        assert sections[1::2] == _SECTIONS, module
        rules = sections[6].strip().splitlines()
        assert rules, module
        for line in rules:
            match = re.fullmatch(
                r"- \*\*([A-Z]{3}-\d{2,})\*\* (.+) (未覆盖|`test_\w+`(?:、`test_\w+`)*)", line
            )
            assert match and match[1].startswith(prefix + "-"), line
            assert match[1] not in seen, line
            seen.add(match[1])
    for path, body in _documents().items():
        for name in re.findall(r"\btest_\w+\b(?!\.py\b)", body):
            assert name in tests, (path, name)


def test_four_clone_example() -> None:
    """枚举跨克隆的孔配对和逐细胞误差，独立核对概览与公开公式。"""
    pairs = ("AA", "AA", "BB", "AB")
    probs = (0.8, 0.6, 0.4, 0.6)
    agreement = mean(x == y for x, y in pairs)
    chance = [mean(x == y for x, y in product(a, b)) for a, b in combinations(pairs, 2)]
    total = 1 - mean(chance)
    loss = [
        mean(2 * (p - (x == "A")) ** 2 for x in pair) for pair, p in zip(pairs, probs, strict=True)
    ]
    ceiling = 1 - (1 - agreement) / total
    score = 1 - mean(loss) / total
    branches = [np.array([[x == "A", x == "B"] for x in pair], dtype=float) for pair in pairs]
    actual = split_shares(branches, np.array([[p, 1 - p] for p in probs]))
    assert actual == pytest.approx((score, ceiling - score, 1 - ceiling))
    overview = (_ROOT / "docs/overview.md").read_text(encoding="utf-8")
    for i, (pair, p, error) in enumerate(zip(pairs, probs, loss, strict=True), 1):
        assert f"| {i} | {pair} | {p:.1f} | {error:.2f} |" in overview
    assert f"{agreement:.0%}" in overview
    assert f"{sum(chance)}/6 ≈ {mean(chance):.1%}" in overview
    assert f"1 − {1 - agreement:.0%} ÷ {total:.1%} ≈ {100 * ceiling:.1f} 分" in overview
    assert f"1 − {mean(loss):.2f} ÷ {total:.1%} ≈ {100 * score:.1f} 分" in overview
