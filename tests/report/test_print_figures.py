"""用已保存的汇总和小型明细核对静态图的读数、文件和可选依赖。"""

import csv
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.colors import to_rgb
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


@pytest.mark.parametrize(
    "key,zh,en",
    [
        ("logistic_shared", "逻辑回归（共用尺度）", "Logistic (shared scale)"),
        ("ridge_shared", "岭回归（共用尺度）", "Ridge (shared scale)"),
    ],
)
def test_shared_scale_figure(
    key: str, zh: str, en: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """论文插图在两种语言中使用可读名称，保留新答卷的位置。"""
    from splitfate.report.print.data import read_results
    from splitfate.report.print.figures import score_figure

    path = tmp_path / "result.json"
    data = _single(path)
    data["entries"][key] = data["entries"].pop("trial")
    path.write_text(json.dumps(data))
    (q,) = read_results(path)
    monkeypatch.setattr("splitfate.report.print.figures._width", lambda s: len(s) * 5)
    for chinese, label in ((True, zh), (False, en)):
        assert score_figure(q, chinese).axes[0].get_yticklabels()[-1].get_text() == label


def test_print_scores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """逐行核对点、区间、上限带和零线，连估计值不在区间内的情况也保留原值。"""
    from splitfate.report.print.data import read_results
    from splitfate.report.print.figures import score_figure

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
    assert ax.get_xlabel() == "Score (0 = predicting the overall proportions for every clone)"
    # 此处只检查中文文案，宽度按全角估算，测试机器无需安装中文字体。
    monkeypatch.setattr("splitfate.report.print.figures._width", lambda s: len(s) * 8)
    assert score_figure(q, True).axes[0].get_xlabel() == "得分（0 分 = 每个克隆都猜总体比例）"
    np.testing.assert_allclose(ax.get_xticks() * 5, np.round(ax.get_xticks() * 5))
    r, g, b = to_rgb(dots.get_color())
    assert r == g == b and 0 < r < 0.3
    np.testing.assert_allclose(lines.get_colors()[0][:3], [r, g, b])
    assert not ax.get_title()
    assert all(
        7 <= t.get_fontsize() <= 9
        for t in [*ax.texts, *ax.get_yticklabels(), *ax.get_xticklabels(), ax.xaxis.label]
    )


@pytest.mark.parametrize("numeric", [False, True])
def test_print_outcomes(tmp_path: Path, numeric: bool) -> None:
    """两类题均保留全部克隆，分支比例或成对的点与排序后的明细逐行吻合。"""
    from splitfate.report.print.data import read_results
    from splitfate.report.print.figures import outcome_figure, score_figure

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
        for ax in axes:
            assert all(not p.get_hatch() and p.get_height() == 1 for p in ax.patches)
        assert [text.get_text() for legend in fig.legends for text in legend.get_texts()] == list(
            q.classes
        )
        assert [p.get_facecolor() for p in fig.legends[0].get_patches()] == [
            bars[0].get_facecolor() for bars in axes[0].containers
        ]


def test_print_palette() -> None:
    """模拟后只比较明度，避免依赖观察者分辨相近色相。15 是本项目的印刷下限。"""
    from splitfate.report.print.figures import _COLORS

    # Machado 等（2009）三种色觉缺陷的最高强度矩阵，在线性 RGB 上模拟红、绿、蓝色盲。
    # https://raw.githubusercontent.com/njsmith/colorspacious/master/colorspacious/cvd.py
    matrices = [
        np.eye(3),
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ],
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ],
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ],
    ]
    rgb = np.array([to_rgb(c) for c in _COLORS])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    for matrix in matrices:
        simulated = np.clip(linear @ np.transpose(matrix), 0, 1)
        y = simulated @ [0.2126, 0.7152, 0.0722]
        lightness = np.where(y > (6 / 29) ** 3, 116 * np.cbrt(y) - 16, (29 / 3) ** 3 * y)
        # 首尾循环使用。前三色中间一类缺失时，另外两类也可能相邻。
        assert min(abs(lightness - np.roll(lightness, 1))) >= 15
        assert abs(lightness[0] - lightness[2]) >= 15


@pytest.mark.parametrize(("estimate", "align"), [(-0.6, "left"), (0.25, "center"), (0.95, "right")])
def test_ceiling_label(tmp_path: Path, estimate: float, align: str) -> None:
    """上限标注锚定竖线，靠近左右端时向内对齐，避免撞上表头。"""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    from splitfate.report.print.data import read_results
    from splitfate.report.print.figures import score_figure

    path = tmp_path / "result.json"
    _single(path)
    (q,) = read_results(path)
    fig = score_figure(replace(q, ceiling=replace(q.ceiling, estimate=estimate)), False)
    ax = fig.axes[0]
    FigureCanvasAgg(fig).draw()
    (label,) = [t for t in ax.texts if t.get_text() == f"Ceiling {estimate * 100:.1f}"]
    assert label.get_ha() == align
    x, y = label.get_transform().transform(label.get_position())
    assert x == pytest.approx(ax.transData.transform((estimate, 0))[0])
    assert y > ax.bbox.y1
    bounds = label.get_window_extent()
    assert ax.bbox.x0 <= bounds.x0 < bounds.x1 <= ax.bbox.x1
    assert all("95%" not in t.get_text() for t in [*fig.texts, *ax.texts])


def test_clone_height(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """覆盖少量、压缩到 90 mm、每行只剩一个像素的三档图高，数量取实际行数。"""
    from splitfate.report.print.data import read_results
    from splitfate.report.print.figures import outcome_figure
    from splitfate.types import CloneResult

    path = tmp_path / "result.json"
    _single(path)
    (q,) = read_results(path)
    clone = CloneResult("id", {"A": (0.0,), "B": (1.0,)}, 0.0, {}, {})
    for n, height in [(4, 16), (89, 90 / 25.4 * 72), (1400, 1400 * 72 / 300)]:
        fig = outcome_figure(replace(q, classes=(), clones=[clone] * n), False)
        ax = fig.axes[0]
        assert ax.get_position().height * fig.get_figheight() * 72 == pytest.approx(height)
        assert f"n = {n}" in ax.get_ylabel()
        assert len(ax.lines[0].get_xdata()) == n
    monkeypatch.setattr("splitfate.report.print.figures._width", lambda s: len(s) * 8)
    ax = outcome_figure(replace(q, classes=(), clones=[clone] * 89), True).axes[0]
    assert ax.get_ylabel() == "克隆（n = 89），按两边一致程度排序"


def test_font_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """在没有系统字体的机器上也能验证回退顺序，两个字体可分担同一标签里的字。"""
    from splitfate.report.print import figures as print_figures
    from splitfate.report.print.data import read_results

    def find(name: str, **kwargs: object) -> str:
        """依次模拟英文字体缺失，保留一款中文字体。"""
        if name not in available:
            raise ValueError
        return name

    def face(name: str) -> SimpleNamespace:
        """英文字体只含 ASCII 字符，中文字体只补充其余字符。"""
        return SimpleNamespace(
            get_char_index=lambda c: (c >= 128) == (name == "Heiti SC"),
            get_sfnt_table=lambda _: {"version": (1, 0)},
        )

    latin = ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"]
    monkeypatch.setattr(print_figures.fonts, "findfont", find)
    monkeypatch.setattr(print_figures.fonts, "get_font", face)
    for i, expected in enumerate(latin):
        available = [*latin[i:], "Heiti SC"]
        assert print_figures._font(False) == [expected]
        families = print_figures._font(True)
        assert families == [expected, "Heiti SC"]
    path = tmp_path / "result.json"
    _single(path)
    (q,) = read_results(path)
    print_figures._check_text(families, [replace(q, classes=("A型",))], True)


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
    # 另起进程核对文件，也检查没有把字体内部诊断混入命令行提示。
    again = subprocess.run(
        [sys.executable, "-m", "splitfate", *args], text=True, capture_output=True, check=True
    )
    assert not again.stderr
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
    from splitfate.report.print import figures as print_figures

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


def test_study_unit(tmp_path: Path) -> None:
    """从新增的题面字段恢复单位，旧汇总仍然可以画图。"""
    from splitfate.report.print.data import read_results

    path = tmp_path / "study.json"
    data = json.loads(_LARRY.read_text())
    numeric = next(q for q in data["questions"] if not q["result"]["classes"])
    assert read_results(_LARRY, numeric["key"])[0].unit is None
    numeric["unit"] = "days"
    path.write_text(json.dumps(data))
    assert read_results(path, numeric["key"])[0].unit == "days"


def test_overlapping_colors(tmp_path: Path) -> None:
    """第十三类与第一类不能画成相同颜色。"""
    from splitfate import InputError
    from splitfate.report.print.data import read_results
    from splitfate.report.print.figures import outcome_figure

    path = tmp_path / "result.json"
    data = _single(path)
    data["classes"] = [str(i) for i in range(13)]
    data["counts"]["graded"] = 1
    path.write_text(json.dumps(data))
    with (tmp_path / "clones.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["clone", "branches", "agreement"])
        writer.writerow(["c", json.dumps({"x": [1] + [0] * 12, "y": [0] * 12 + [1]}), 0])
    with pytest.raises(InputError, match="12"):
        outcome_figure(read_results(path)[0], False)


def test_stale_outcomes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """无明细时不能让新成绩图和旧结局图混用，也不能删除用户已有的图。"""
    path = tmp_path / "result.json"
    _single(path)
    old = tmp_path / "outcomes.pdf"
    old.write_bytes(b"previous")
    assert main(["figure", str(path), "--lang", "en", "--out", str(tmp_path)]) == 2
    assert "outcomes.pdf" in capsys.readouterr().err
    assert old.read_bytes() == b"previous" and not (tmp_path / "scores.pdf").exists()
