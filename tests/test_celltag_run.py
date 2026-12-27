"""用已提交的汇总核对 CellTag-multi 的体检、两种筛法、与 LARRY 的对照及双语首页。"""

import json
import re
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from benches.celltag import run

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "benches/celltag"


def report(bench: str = "celltag") -> dict[str, Any]:
    """读取判卷脚本保存的研究汇总，避免离线测试依赖原始数据。"""
    return json.loads((ROOT / "benches" / bench / "results/culture.json").read_bytes())


def shown(value: dict[str, float]) -> str:
    """从未舍入的估计值和区间端点换算成绩单分数。"""
    point, low, high = (100 * value[k] for k in ("estimate", "low", "high"))
    return f"{point:.1f} [{low:.1f}, {high:.1f}]"


def test_stop_preserves_summary(tmp_path: Path) -> None:
    """体检停止时必须显示原因并保留旧汇总，不能写入空成绩。"""
    target = tmp_path / "culture.json"
    target.write_bytes(b"before")
    with (
        patch.object(run, "load_study"),
        patch.object(run, "run_study") as grade,
        patch.object(run, "show") as show,
        pytest.raises(SystemExit) as exc,
    ):
        grade.return_value.questions = ()
        run.run(tmp_path, target)
    assert exc.value.code == 3
    show.assert_called_once_with(grade.return_value)
    assert target.read_bytes() == b"before"


def test_reference() -> None:
    """主问题的两个上限独立从克隆表核算。加入未成熟类型或筛成较大克隆时分母都要重算。"""
    data = report()
    assert (data["study"]["cells"], data["study"]["clones"]) == (82784, 5970)
    assert data["study"]["days"] == [2.5, 5]
    assert not data["accepted"]
    checks = data["checks"]
    assert {c["day"]: c["status"] for c in checks if c["code"] == "similarity"} == {
        2.5: "pass",
        5: "pass",
    }
    assert next(c for c in checks if c["code"] == "libraries")["values"]["checked"] == 9
    assert {c["question"]: c["status"] for c in checks if c["code"] == "collisions"} == {
        "fate": "skip",
        "including_immature": "skip",
    }
    main, expanded = data["questions"]
    assert shown(main["result"]["all_pairs_ceiling"]) == "49.9 [45.4, 54.2]"
    assert shown(main["result"]["ceiling"]) == "48.2 [40.5, 55.4]"
    assert set(expanded["result"]["classes"]) - set(main["result"]["classes"]) == {
        "MPP",
        "MPP/GMP",
        "MEP",
    }
    for q, expected, column, minimum in (
        (main, (1136, 382, 1197), "mature_min2", (607, 226)),
        (expanded, (1458, 432, 1333), "known_min2", (814, 272)),
    ):
        point = q["result"]
        assert "groups" not in point
        assert tuple(point["counts"][k] for k in ("pairs", "graded", "training")) == expected
        assert list(point["entries"]) == ["logistic", "forest", "walk", "walk_fit"]
        variant = next(v for v in q["variants"] if v["rule"] == "min2")
        stratum = next(s for s in q["strata"] if s["column"] == column)
        assert (variant["groups"], stratum["groups"]) == minimum
        assert stratum["scores"].keys() == point["entries"].keys()


@pytest.mark.parametrize("name", ["README.md", "README.en.md"])
def test_homepage(name: str) -> None:
    """定位首页的 CellTag 实验段落，核对采样时间、评估数、评估上限和两种早期模型。"""
    text = (ROOT / name).read_text(encoding="utf-8")
    (line,) = [s for s in text.splitlines() if "benches/celltag/results/culture.json" in s]
    data = report()
    point = data["questions"][0]["result"]
    assert re.findall(r"\d+(?:\.\d+)?", line) == [
        *(f"{day:g}" for day in data["study"]["days"]),
        str(point["counts"]["graded"]),
        *re.findall(r"\d+\.\d+", shown(point["ceiling"])),
        *(
            f"{100 * point['entries'][model]['score']['estimate']:.1f}"
            for model in ("logistic", "forest")
        ),
    ]


def test_comparisons() -> None:
    """两份培养研究都引用各自的评估上限，两个敏感性对照同时列出全部成对和有早期观测的口径。"""
    text = (FOLDER / "README.md").read_text(encoding="utf-8")
    for bench, label in (("larry", "LARRY"), ("celltag", "CellTag-multi")):
        main = report(bench)["questions"][0]["result"]
        row = [
            label,
            main["counts"]["graded"],
            shown(main["ceiling"]),
            *(shown(main["entries"][m]["score"]) for m in ("logistic", "forest")),
        ]
        assert "| " + " | ".join(map(str, row)) + " |" in text
    for q, label, column in zip(
        report()["questions"], ("七类", "十类"), ("mature_min2", "known_min2"), strict=True
    ):
        point = q["result"]
        variant = next(v for v in q["variants"] if v["rule"] == "min2")
        subset = next(s for s in q["strata"] if s["column"] == column)
        for minimum, pairs, ceiling, groups, graded, scores in [
            (
                1,
                point["counts"]["pairs"],
                point["all_pairs_ceiling"],
                point["counts"]["graded"],
                point["ceiling"],
                {k: v["score"] for k, v in point["entries"].items()},
            ),
            (
                2,
                variant["groups"],
                variant["ceiling"],
                subset["groups"],
                subset["ceiling"],
                subset["scores"],
            ),
        ]:
            row = [
                label,
                minimum,
                pairs,
                shown(ceiling),
                groups,
                shown(graded),
                *(f"{100 * v['estimate']:.1f}" for v in scores.values()),
            ]
            assert "| " + " | ".join(map(str, row)) + " |" in text
