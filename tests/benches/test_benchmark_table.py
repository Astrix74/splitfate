"""检查中英文首页与自动生成的总表逐字一致，并独立逐项核对两列的来源、顺序和区间。"""

import json
from pathlib import Path

import pytest

from benches import benchmark_table

_ROOT = Path(__file__).parents[2]


@pytest.mark.parametrize("name", ["README.md", "README.en.md"])
def test_homepage_table(name: str) -> None:
    """读回标记内的 Markdown，防止列互换、漏交答卷或把使用全部细胞的游走混进总表。"""
    text = (_ROOT / name).read_text(encoding="utf-8")
    _, rest = text.split(benchmark_table.START)
    table, _ = rest.split(benchmark_table.END)
    assert table == f"\n\n{benchmark_table.table(english=name == 'README.en.md')}\n\n"
    rows = table.strip().splitlines()
    assert rows[0].index("LARRY") < rows[0].index("CellTag-multi")
    for column, bench in enumerate(("larry", "celltag"), start=1):
        path = _ROOT / "benches" / bench / "results/methods.json"
        report = json.loads(path.read_bytes())
        result = report["questions"][0]["result"]
        entries = result["entries"]
        intervals = [result["ceiling"]]
        for key in ("logistic", "forest"):
            intervals.append(entries[key]["score"])
            assert entries[key]["score"]["low"] > 0
            assert entries[key]["missed"]["low"] > 0
        for key in ("walk", "cellrank", "cospar", "transport"):
            intervals.extend([entries[key]["score"], entries[key + "_fit"]["score"]])
        for key in ("cellrank", "cospar", "transport"):
            assert report["versus_raw_walk"][key]["low"] > 0
            calibrated = entries[key + "_fit"]
            assert calibrated["versus_baseline"]["high"] < 0
            assert calibrated["versus_walk"]["low"] < 0 < calibrated["versus_walk"]["high"]
        for line, value in zip(rows[2:], intervals, strict=True):
            cell = line.strip("|").split("|")[column].strip()
            score, low, high = (100 * value[field] for field in ("estimate", "low", "high"))
            assert cell == f"{score:.1f} [{low:.1f}, {high:.1f}]"
