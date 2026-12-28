"""核对三种离线演示的答案、对照和输出。"""

import json
import os
from pathlib import Path
from unicodedata import east_asian_width
from unittest.mock import Mock

import numpy as np
import pytest

from splitfate.cli.main import main
from splitfate.demos.clones import exact_scores, write_study
from tests.cli.examples import write_tiny_bench


@pytest.mark.parametrize(("world", "language"), [(True, "zh"), (True, "en"), (False, "zh")])
def test_demo(
    world: bool,
    language: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    render: Mock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """用两组小题隔离耗时的模拟，检查两种演示的文件名、真实判卷、对照分数和网页开关。"""

    def write_bench(folder: Path, seed: int, lang: str) -> Path:
        """生成一个时刻的成对组和参考答卷，确保演示从磁盘读取所有输入。"""
        assert folder == tmp_path and seed == 0 and lang == language
        config = write_tiny_bench(
            folder, "group,branch,outcome,time\na,A,0,1\na,B,0,1\nb,A,1,1\nb,B,1,1\n"
        )
        files = ["full_start", "row_only"] if world else ["reference"]
        for stem in files:
            (folder / f"{stem}.csv").write_text("group,0,1\na,1,0\nb,0,1\n", encoding="utf-8")
        return config

    control = Mock()
    if world:
        control.return_value = {1.0: (0.875, 0.125)}
        monkeypatch.setattr("splitfate.demos.world.write_bench", write_bench)
        monkeypatch.setattr("splitfate.demos.world.exact_scores", control)
    else:
        control.return_value = {1.0: tuple(np.tile(p, (24, 1)) for p in np.eye(2))}
        monkeypatch.setattr("splitfate.demos.chaos.write_bench", write_bench)
        monkeypatch.setattr("splitfate.demos.chaos.many_copies", control)
    args = ["demo", "world" if world else "chaos"]
    monkeypatch.chdir(tmp_path.parent)
    assert main([*args, "--out", str(tmp_path), "--view", "both", "--lang", language]) == 0
    control.assert_called_once_with(0)
    output = capsys.readouterr()
    assert "report.html" in output.out and not output.err
    assert output.out.startswith("Scores\n\n  ")
    assert all(line.startswith("  ") for line in output.out.splitlines()[2:] if line)
    for line in output.out.splitlines()[2:]:
        if os.path.relpath(tmp_path) not in line:
            assert sum(2 if east_asian_width(c) in "WF" else 1 for c in line) <= 60
    for filename in ("groups.csv", "result.json", "report.html"):
        assert "    " + os.path.relpath(tmp_path / filename) in output.out.splitlines()
    result = render.call_args.args[1]
    assert result.settings["learning_curve"] is False
    if world:
        names = ["看清起点", "只知道行号"] if language == "zh" else ["Full start", "Row only"]
        assert list(result.entries) == ["logistic", "forest", *names]
        assert all(name in output.out for name in names)
        assert "87.5" in output.out and "12.5" in output.out
    else:
        assert list(result.entries) == ["logistic", "forest", "参考模型"]
        assert "40 万个起点" in output.out and "1,500" in output.out
        assert "24 份" in output.out and output.out.count("100.0") == 2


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

    monkeypatch.setattr("splitfate.demos.clones.write_study", small)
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
