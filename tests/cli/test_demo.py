"""核对模拟克隆的答案、对照和输出。"""

import json
import os
from pathlib import Path

import pytest

from splitfate.cli.main import main
from splitfate.simulation import exact_scores, write_study


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_default_demo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    lang: str,
) -> None:
    """缩小模拟研究。检查标答来自总体规则，估计值来自同一次判卷，学习曲线关闭。"""

    def small(folder: Path, seed: int, lang: str) -> Path:
        """缩短交叉拟合，保留真实的建图、校准和评估。"""
        path = write_study(folder, seed, lang, groups=240)
        path.write_text("folds = 2\nrepeats = 1\n" + path.read_text())
        return path

    monkeypatch.setattr("splitfate.simulation.write_study", small)
    monkeypatch.chdir(tmp_path.parent)
    monkeypatch.setattr("splitfate.grading.analysis.CLASSIFIERS", {})
    assert main(["demo", "--out", str(tmp_path), "--lang", lang]) == 0
    output = capsys.readouterr()
    assert not output.err and all(os.path.relpath(p) in output.out for p in tmp_path.iterdir())
    report = json.loads((tmp_path / "study.json").read_bytes())
    assert not report["settings"]["learning_curve"] and report["settings"]["walk"]
    point = report["questions"][0]["result"]
    assert {"walk", "walk_fit"} <= set(point["entries"])
    zh = lang == "zh"
    entries = point["entries"]
    rows = [
        ("起点上限" if zh else "Ceiling", point["ceiling"], "ceiling"),
        (
            "只看表达的最高分" if zh else "Best from expression",
            entries["只看表达" if zh else "Expression only"]["score"],
            "seen_only",
        ),
        ("同一孔内的混合" if zh else "Within wells", point["undecided_parts"]["within"], "within"),
        (
            "两个孔之间的差异" if zh else "Between wells",
            point["undecided_parts"]["between"],
            "between",
        ),
    ]
    lines = output.out.split("标准答案" if zh else "Exact")[-1].splitlines()
    for name, estimate, key in rows:
        row = next(line for line in lines if name in line)
        assert row.split()[-2:] == [
            f"{estimate['estimate'] * 100:.1f}",
            f"{exact_scores()[key] * 100:.1f}",
        ]
