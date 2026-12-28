"""用已保存的汇总和小型明细核对静态图的读数、文件和可选依赖。"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from splitfate.cli.main import main
from tests.data.paths import HAND, QUICKSTART

_LARRY = QUICKSTART.parent / "larry/results/culture.json"


def _single(path: Path) -> dict:
    """从实测题取出绘图字段，构造带负分和题面元数据的单题。"""
    data = json.loads(_LARRY.read_text())["questions"][0]["result"]
    data.update(
        schema_version=3, bench={"name": "Example study", "question": "Test question", "unit": None}
    )
    data["entries"]["trial"] = {"score": {"estimate": -0.15, "low": -0.3, "high": -0.01, "se": 0.1}}
    path.write_text(json.dumps(data))
    return data


def _rows(path: Path, numeric: bool) -> None:
    """以逆序写入两个分支，覆盖相同一致程度时的次序和超过网页抽样上限的情形。"""
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["clone", "branches", "agreement", "forecasts", "clues"])
        for i in range(401, 0, -1):
            x = i / 401
            branches = {"a": [x], "b": [-x]} if numeric else {"a": [x, 1 - x], "b": [0, 1]}
            writer.writerow([i, json.dumps(branches), 1 if i == 401 else 0, "{}", "{}"])


def test_print_scores(tmp_path: Path) -> None:
    """逐行核对点、区间、上限带和零线，连估计值不在区间内的情况也保留原值。"""
    from splitfate.report.print_data import read_results
    from splitfate.report.print_figures import score_figure

    path = tmp_path / "result.json"
    raw = _single(path)
    raw["entries"]["trial"]["score"]["estimate"] = -0.6
    path.write_text(json.dumps(raw))
    (q,) = read_results(path)
    fig = score_figure(q, False)
    ax = fig.axes[0]
    assert ax.get_xlim()[0] < -0.6
    assert ax.get_xlim()[1] > raw["ceiling"]["high"]
    zero, ceiling, dots = ax.lines
    assert list(zero.get_xdata()) == [0, 0]
    assert list(ceiling.get_xdata()) == [raw["ceiling"]["estimate"]] * 2
    (band,) = ax.patches
    assert band.get_x() == raw["ceiling"]["low"]
    assert band.get_x() + band.get_width() == pytest.approx(raw["ceiling"]["high"])
    scores = [e["score"] for e in raw["entries"].values()]
    assert list(dots.get_xdata()) == [s["estimate"] for s in scores]
    (lines,) = ax.collections
    assert [list(segment[:, 0]) for segment in lines.get_segments()] == [
        [s["low"], s["high"]] for s in scores
    ]
    assert [t.get_text() for t in ax.get_yticklabels()] == list(raw["entries"])
    assert {f"{s['estimate'] * 100:.1f}" for s in scores} <= {t.get_text() for t in ax.texts}
    assert "0" in ax.get_xlabel() and "proportions" in ax.get_xlabel()
    assert not ax.get_title()
    assert all(
        7 <= t.get_fontsize() <= 9
        for t in [*ax.texts, *ax.get_yticklabels(), *ax.get_xticklabels(), ax.xaxis.label]
    )


@pytest.mark.parametrize("numeric", [False, True])
def test_print_outcomes(tmp_path: Path, numeric: bool) -> None:
    """两类题均保留全部克隆，分支比例或成对的点与排序后的明细逐行吻合。"""
    from splitfate.report.print_data import read_results
    from splitfate.report.print_figures import outcome_figure, score_figure

    path = tmp_path / "result.json"
    raw = _single(path)
    raw["classes"] = [] if numeric else ["A", "B"]
    raw["counts"]["graded"] = 401
    path.write_text(json.dumps(raw))
    _rows(tmp_path / "clones.csv", numeric)
    (q,) = read_results(path)
    axes = outcome_figure(q, False).axes
    expected = np.r_[1.0, np.arange(1, 401) / 401]
    if numeric:
        assert "mean" in score_figure(q, False).axes[0].get_xlabel()
        for line, values in zip(axes[0].lines, [expected, -expected], strict=True):
            np.testing.assert_array_equal(line.get_xdata(), values)
    else:
        assert len(axes) == 2
        # 两个分支的内侧刻度至少相隔一个字宽。
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        fig = axes[0].figure
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        left = axes[0].get_xticklabels()[-1].get_window_extent()
        right = axes[1].get_xticklabels()[0].get_window_extent()
        assert right.x0 - left.x1 >= 8 * fig.dpi / 72
        np.testing.assert_array_equal([p.get_width() for p in axes[0].containers[0]], expected)
        assert all(p.get_width() == 1 for p in axes[1].containers[1])
        assert axes[0].containers[1][0].get_hatch() != axes[0].containers[0][0].get_hatch()


def test_figure_files(tmp_path: Path) -> None:
    """用实际保存的单题验证无答卷时的两种图、物理尺寸、字体、元数据和重复性。"""
    assert main(["run", str(HAND / "bench.toml"), "--out", str(tmp_path), "--lang", "en"]) == 0
    folder = tmp_path / "figures"
    args = ["figure", str(tmp_path / "result.json"), "--lang", "en", "--out", str(folder)]
    assert main(args) == 0
    files = {p.name: p.read_bytes() for p in folder.iterdir()}
    assert files.keys() == {
        f"{name}.{ext}" for name in ["scores", "outcomes"] for ext in ["png", "pdf"]
    }
    for name in ("scores", "outcomes"):
        with Image.open(folder / f"{name}.png") as image:
            assert image.width == pytest.approx(180 / 25.4 * 300, abs=1)
            assert image.info["dpi"] == pytest.approx((300, 300), abs=0.01)
            assert "Title" not in image.info
        pdf = files[f"{name}.pdf"]
        assert b"/FontFile2" in pdf and b"/Type3 " not in pdf
        assert b"/Title" in pdf and b"/CreationDate" not in pdf
    assert main(args) == 0
    assert files == {p.name: p.read_bytes() for p in folder.iterdir()}


def test_figure_study(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """汇总可多出研究字段，缺明细时仅提示所选预测题，条件题不出图。"""
    path = tmp_path / "study.json"
    data = json.loads(_LARRY.read_text())
    data["questions"] = data["questions"][:2] + [
        {"key": "control", "name": "Comparison", "result": None}
    ]
    path.write_text(json.dumps(data))
    folder = tmp_path / "out"
    args = ["figure", str(path), "--out", str(folder), "--lang", "en"]
    assert main([*args, "--question", "fate"]) == 0
    error = capsys.readouterr().err
    assert "clones-fate.csv" in error and "day6" not in error
    assert len(list(folder.iterdir())) == 2
    assert main(args) == 0
    assert "clones-fate_day6.csv" in capsys.readouterr().err
    assert {p.name for p in folder.iterdir()} == {
        f"scores-{key}.{ext}" for key in ["fate", "fate_day6"] for ext in ["pdf", "png"]
    }
    assert main([*args, "--question", "control"]) == 2
    assert "--question" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["schema_version", "entries", "low", "clones.csv"])
def test_bad_figure_input(bad: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """区分版本错误、字段缺失和损坏的明细表，避免把坏数据当成零分或缺表。"""
    path = tmp_path / "result.json"
    data = _single(path)
    if bad == "schema_version":
        data[bad] = 2
    elif bad == "low":
        del data["ceiling"][bad]
    elif bad == "clones.csv":
        (tmp_path / bad).write_text("clone,branches,agreement\n1,invalid,0\n")
    else:
        del data[bad]
    path.write_text(json.dumps(data))
    for lang in ("zh", "en"):
        assert main(["figure", str(path), "--out", str(tmp_path), "--lang", lang]) == 2
        err = capsys.readouterr().err
        assert bad in err and (bad == "clones.csv" or path.name in err)
        assert err.isascii() == (lang == "en")


def test_figure_fonts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """模拟没有中文字体的系统，英文图的答卷名和类型名缺字时指出原字。"""
    from splitfate.report import print_figures

    monkeypatch.setattr(print_figures, "CHINESE_FONTS", ())
    path = tmp_path / "result.json"
    data = _single(path)
    args = ["figure", str(path), "--out", str(tmp_path / "out")]
    assert main(args) == 2
    assert "--lang en" in capsys.readouterr().err
    for key in ("classes", "entries"):
        raw = dict(data)
        raw[key] = ["雪"] if key == "classes" else {"雪": data["entries"]["trial"]}
        path.write_text(json.dumps(raw))
        assert main([*args, "--lang", "en"]) == 2
        assert "雪" in capsys.readouterr().err
    assert not list(tmp_path.rglob("*.pdf"))


def test_without_matplotlib(tmp_path: Path) -> None:
    """从新进程拦截绘图库，普通命令可用，绘图入口按语言给出 GitHub 安装命令。"""
    code = """
import sys
sys.modules["matplotlib"] = None
from splitfate.cli.main import main
assert main(["check",sys.argv[1]]) == 0
assert main(["run",sys.argv[1],"--out",sys.argv[3]]) == 0
for lang in ("zh","en"):
    assert main(["figure",sys.argv[2],"--out",sys.argv[3],"--lang",lang]) == 2
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(HAND / "bench.toml"), str(_LARRY), str(tmp_path)],
        text=True,
        capture_output=True,
        check=True,
    )
    zh, en = result.stderr.splitlines()
    for msg in zh, en:
        assert "git+https://github.com/Astrix74/splitfate" in msg and "figures" in msg
    assert not zh.isascii() and en.isascii()
