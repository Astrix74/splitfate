"""从命令行入口读写真正的配置、分组和成绩文件，检查交卷、演示和终端参数。"""

import csv
import io
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from unicodedata import east_asian_width
from unittest.mock import Mock

import numpy as np
import pytest

from splitfate import Array, load_bench, load_study, run
from splitfate.cli import main
from splitfate.demos.clones import exact_scores, write_study

_HAND = Path(__file__).parent / "data" / "hand"
_QUICK = Path(__file__).parents[1] / "benches" / "quickstart"


@pytest.fixture
def render(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """单独核对传给终端的成绩和显示参数，排版由终端模块的测试检查。"""
    display = Mock(return_value="Scores")
    monkeypatch.setattr("splitfate.output.render_text", display)
    return display


def _csv(path: Path) -> list[dict[str, str]]:
    """按照 CSV 表头读取试题或命令导出的文件，不依赖框架内部的组号。"""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _bench(folder: Path, outcomes: str) -> Path:
    """复用手算题的描述，创建含三组观测、两折五轮的临时试题。"""
    config = folder / "bench.toml"
    text = (_HAND / "bench.toml").read_text(encoding="utf-8")
    config.write_text(text + '\nobservations = "x.csv"\nfolds = 2\nrepeats = 5\n', encoding="utf-8")
    (folder / "x.csv").write_text("group,x\na,1\nb,2\nc,3\n", encoding="utf-8")
    (folder / "outcomes.csv").write_text(outcomes, encoding="utf-8")
    return config


def test_check(capsys: pytest.CaptureFixture[str]) -> None:
    """先说能否判卷，再列组数和下一步。少量评估组只提醒一次，不输出 Python 警告。"""
    assert main(["check", str(_QUICK / "bench.toml")]) == 0
    output = capsys.readouterr()
    assert not output.err
    assert output.out.startswith("  检查通过")
    assert "评估组 89" in output.out and "训练的组 115" in output.out
    assert "全部成对组 89" in output.out and "不足 50" not in output.out
    assert "check" in output.out.splitlines()[-1] and "--out" in output.out.splitlines()[-1]
    assert "splitfate run" not in output.out
    assert "未参与评估 31 组" in output.out and "缺少观测的成对组 0" in output.out
    assert "只有观测没有结局的组 5（g0011、g0035、g0048、g0083、g0106）" in output.out
    assert main(["check", str(_HAND / "bench.toml")]) == 0
    output = capsys.readouterr()
    assert not output.err and output.out.count("评估组不足 50 个") == 1
    assert main(["check", str(_HAND / "bench.toml"), "--lang", "en"]) == 0
    output = capsys.readouterr()
    assert not output.err and output.out.count("Fewer than 50 groups qualify for scoring") == 1


@pytest.mark.parametrize(
    ("total", "rare", "warn"),
    [
        (50, 1, True),
        (50, 19, True),
        (50, 20, False),
        (100, 20, False),
        (101, 20, True),
        (246, 49, True),
        (300, 50, False),
    ],
)
def test_rare_outcomes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], total: int, rare: int, warn: bool
) -> None:
    """逐一跨过 20 组、五分之一和 50 组的边界。每组两条同类记录，上限范围窄到一个点。"""
    config = tmp_path / "bench.toml"
    config.write_bytes((_HAND / "bench.toml").read_bytes())
    labels = "a" * (total - rare) + "b" * rare
    rows = "".join(f"{i},{b},{label}\n" for i, label in enumerate(labels) for b in "AB")
    (tmp_path / "outcomes.csv").write_text("group,branch,outcome\n" + rows)
    for lang, phrase in [("zh", "五分之一"), ("en", "one fifth")]:
        assert main(["check", str(config), "--lang", lang]) == 0
        assert (phrase in capsys.readouterr().out) == warn
    point = run(load_bench(config)).timepoints[0]
    assert point.ceiling.low == point.ceiling.high == 1
    assert ("rare_outcomes" in point.warnings) == warn


def test_rare_outcomes_use_only_scored_groups(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """少见的两类出现在同一批 20 个组里，其中一组缺观测。其余每组只能算一次。"""
    rows = "".join(f"{i},A,c\n{i},B,c\n" for i in range(51))
    mixed = "".join(f"{i},A,a\n{i},A,b\n" for i in range(20))
    config = _bench(tmp_path, "group,branch,outcome\n" + rows + mixed)
    for start in (1, 0):
        (tmp_path / "x.csv").write_text("group,x\n" + "".join(f"{i},0\n" for i in range(start, 51)))
        assert main(["check", str(config)]) == 0
        assert ("五分之一" in capsys.readouterr().out) == (start == 1)


@pytest.mark.parametrize("lang", ["zh", "en"])
@pytest.mark.parametrize("width", [60, 80])
def test_check_shows_unmatched_group_ids(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    lang: str,
    width: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """部分组缺观测仍能判卷。每项只列前五个不同组号，保留前导零，不把单分支组算作缺观测。"""
    config = _bench(
        tmp_path,
        "group,branch,outcome\nsingle,A,1\n"
        + "".join(f"{i:03d},{b},{i % 2}\n" for i in range(20, 0, -1) for b in "AB"),
    )
    (tmp_path / "x.csv").write_text(
        "group,x\n101,0\n" + "".join(f"{i:03d},1\n" for i in [*range(7, 21), *range(106, 100, -1)]),
        encoding="utf-8",
    )
    monkeypatch.setenv("COLUMNS", str(width))
    assert main(["check", str(config), "--lang", lang]) == 0
    output = capsys.readouterr()
    assert not output.err
    assert all(
        sum(1 + (east_asian_width(c) in "WF") for c in line) <= width
        for line in output.out.splitlines()
    )
    joined = " ".join(output.out.split())
    if lang == "zh":
        assert "评估组 14" in output.out and "未参与评估 13 组" in output.out
        assert "缺少观测的成对组 6（001、002、003、004、005）" in output.out
        assert "只有观测没有结局的组 6（101、102、103、104、105）" in output.out
    else:
        assert "Groups to score 14" in output.out and "Not scored 13" in output.out
        assert "Pairs missing observations 6 (001, 002, 003, 004, 005)" in joined
        assert "Observations without outcomes 6 (101, 102, 103, 104, 105)" in joined
    assert "006" not in output.out and "106" not in output.out


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--predictions", "bad"], "--predictions"),
        (["--predictions", "=empty.csv"], "--predictions"),
        (["--predictions", "同名=a", "--predictions", "同名=b"], "重名"),
        (["--predictions", "forest=a"], "内置方法"),
        (["--predictions", "缺少=missing.csv"], "missing.csv"),
        (["--lang", "fr"], "--lang"),
    ],
)
def test_cli_error(
    arguments: list[str], message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """重复参数、坏文件和错误选项都只显示错误说明，返回 2，且不留下结果。"""
    assert main(["run", str(_HAND / "bench.toml"), "--out", str(tmp_path), *arguments]) == 2
    output = capsys.readouterr()
    assert not output.out and message in output.err and len(output.err.splitlines()) == 1
    assert "Traceback" not in output.err and not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("first", "second", "prediction"), [("0", "1e-200", "1"), ("1e-55", "1e-50", "1e100")]
)
def test_tiny_numeric_scale(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], first: str, second: str, prediction: str
) -> None:
    """前一题原样本就会溢出，后一题重抽两次第一组才溢出。检查和判卷都要在读表时报错。"""
    config = tmp_path / "bench.toml"
    config.write_bytes((_HAND / "bench.toml").read_bytes())
    (tmp_path / "outcomes.csv").write_text(
        f"group,branch,value\na,A,0\na,B,{first}\nb,A,{second}\nb,B,{second}\n"
    )
    answer = tmp_path / "answer.csv"
    answer.write_text(f"group,value\na,{prediction}\nb,{prediction}\n")
    out = tmp_path / "out"
    for cmd in [
        ["check", str(config)],
        ["run", str(config), "--predictions", f"p={answer}", "--out", str(out)],
    ]:
        for lang, advice in [("zh", "单位"), ("en", "unit")]:
            assert main([*cmd, "--lang", lang]) == 2
            output = capsys.readouterr()
            assert not output.out and not out.exists()
            assert "outcomes.csv" in output.err and "value" in output.err and advice in output.err
            assert "Traceback" not in output.err


def test_bad_row(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """命令行原样保留读表模块指出的文件、列名、行号和改法。"""
    path = _bench(tmp_path, "group,branch,outcome\na,A,1\nb,,0\n")
    assert main(["check", str(path)]) == 2
    output = capsys.readouterr()
    assert not output.out and "outcomes.csv 第 3 行" in output.err and "branch" in output.err
    assert "请" in output.err and "Traceback" not in output.err


@pytest.mark.parametrize(
    ("tty", "no_color", "color"), [(True, False, True), (True, True, False), (False, False, False)]
)
def test_output_options(
    tty: bool,
    no_color: bool,
    color: bool,
    render: Mock,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """检查网页开关、双语传递、列宽、管道及空值 NO_COLOR，确认没有多余的警告输出。"""
    monkeypatch.setattr(sys.stdout, "isatty", Mock(return_value=tty))
    monkeypatch.setenv("COLUMNS", "90")
    if no_color:
        monkeypatch.setenv("NO_COLOR", "")
    else:
        monkeypatch.delenv("NO_COLOR", raising=False)
    args = ["run", str(_HAND / "bench.toml"), "--out", str(tmp_path), "--lang", "en"]
    assert main(args + (["--html"] if tty else [])) == 0
    output = capsys.readouterr()
    assert output.out.startswith("Scores\n") and output.out.isascii() and not output.err
    assert "result.json" in output.out and "groups.csv" in output.out
    result, lang, width, actual_color = render.call_args.args
    assert render.call_count == 1 and (lang, width, actual_color) == ("en", 90, color)
    assert result.timepoints[0].warnings.count("few_groups") == 1
    page = tmp_path / "report.html"
    assert page.exists() == tty and ("report.html" in output.out) == tty
    if tty:
        html = page.read_text(encoding="utf-8")
        assert (
            '<html lang="en">' in html
            and html.count("Fewer than 50 groups qualify for scoring") == 1
        )


def test_multi_split(tmp_path: Path) -> None:
    """同一组在不同时刻的结局数可能不同，应按各时间点单独标记是否评估。"""
    config = _bench(
        tmp_path,
        "group,branch,outcome,time\na,A,0,1\na,B,0,1\nb,A,1,1\nb,B,1,1\n"
        "a,A,0,2\na,B,0,2\nb,A,1,2\nc,A,1,2\nc,B,1,2\n",
    )
    path = tmp_path / "nested" / "splits.csv"
    assert main(["split", str(config), "--out", str(path)]) == 0
    rows = _csv(path)
    assert list(rows[0]) == ["group", "graded", "repeat", "fold", "time"]
    assert len(rows) == 25
    assert {(float(r["time"]), r["group"]) for r in rows if r["graded"] == "1"} == {
        (1.0, "a"),
        (1.0, "b"),
        (2.0, "a"),
        (2.0, "c"),
    }


@pytest.mark.parametrize("tty", [True, False])
def test_progress(
    tty: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """交互判卷只在标准错误的同一行显示当前进度，重定向时不污染结果。"""
    monkeypatch.setattr(sys.stderr, "isatty", Mock(return_value=tty))
    config = _bench(
        tmp_path,
        "group,branch,outcome,time\na,A,0,1\na,B,0,1\nb,A,1,1\nb,B,1,1\n"
        "a,A,0,2\na,B,0,2\nb,A,1,2\nb,B,1,2\n",
    )
    assert main(["run", str(config), "--out", str(tmp_path), "--no-learning-curve"]) == 0
    output = capsys.readouterr()
    assert "正在" not in output.out and "起点" in output.out
    if tty:
        assert "1/2" in output.err and "2/2" in output.err and "判卷" in output.err
        for i in (1, 2, 3):
            assert f"第 {i}/3 步" in output.err
        assert "00:" in output.err
        assert "\n" not in output.err and output.err.endswith("\r\x1b[2K")
    else:
        assert not output.err


def test_progress_cleared_on_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """判卷遇到输入错误时也要先清除进度，避免错误提示被覆盖。"""
    monkeypatch.setattr(sys.stderr, "isatty", Mock(return_value=True))
    assert main(["run", str(tmp_path / "missing.toml"), "--out", str(tmp_path)]) == 2
    output = capsys.readouterr()
    assert not output.out and "\r\x1b[2Kmissing.toml" in output.err
    assert output.err.count("\n") == 1


class _Frequency:
    """只按训练组里的结局比例猜，可完全用分组表在框架外重做。"""

    def fit(self, x: Array, y: Array, weight: Array) -> None:
        """从训练折按组等权估计总体比例。"""
        self.p = np.average(y, axis=0, weights=weight)

    def predict(self, x: Array) -> Array:
        """为留出的每条观测返回同一份训练比例。"""
        return np.tile(self.p, (len(x), 1))


def test_external_submission(tmp_path: Path, render: Mock) -> None:
    """真实导出五轮分组，独立逐折训练并平均预测，走命令行回交 CSV，与直接交模型对分。"""
    config = _bench(tmp_path, "group,branch,outcome\na,A,0\na,B,0\nb,A,1\nb,B,1\nc,A,1\n")
    splits = tmp_path / "splits.csv"
    subprocess.run(
        [sys.executable, "-m", "splitfate", "split", str(config), "--out", str(splits)],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = _csv(splits)
    assert list(rows[0]) == ["group", "graded", "repeat", "fold"] and len(rows) == 15
    assert {r["group"] for r in rows if r["graded"] == "0"} == {"c"}
    x = {r["group"]: float(r["x"]) for r in _csv(tmp_path / "x.csv")}
    labels: dict[str, list[int]] = defaultdict(list)
    for row in _csv(tmp_path / "outcomes.csv"):
        labels[row["group"]].append(int(row["outcome"]))
    forecasts: dict[str, list[Array]] = defaultdict(list)
    for repeat in range(5):
        current = [r for r in rows if int(r["repeat"]) == repeat]
        for fold in range(2):
            training = [r["group"] for r in current if int(r["fold"]) != fold]
            held = [r["group"] for r in current if int(r["fold"]) == fold and r["graded"] == "1"]
            model = _Frequency()
            model.fit(
                np.array([[x[g]] for g in training]),
                np.stack([np.eye(2)[labels[g]].mean(axis=0) for g in training]),
                np.ones(len(training)),
            )
            for group, f in zip(held, model.predict(np.array([[x[g]] for g in held])), strict=True):
                forecasts[group].append(f)
    assert all(len(f) == 5 for f in forecasts.values())
    # 预测确实随轮次变化，误用某一轮或平均各轮得分都过不了比较。
    assert len(np.unique(forecasts["b"], axis=0)) > 1
    answer = tmp_path / "external.csv"
    with answer.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "0", "1"])
        for group, values in forecasts.items():
            writer.writerow([group, *np.mean(values, axis=0)])
    output = tmp_path / "out"
    assert (
        main(
            [
                "run",
                str(config),
                "--out",
                str(output),
                "--no-learning-curve",
                "--predictions",
                f"外部={answer}",
            ]
        )
        == 0
    )
    assert render.call_count == 1
    entries = json.loads((output / "result.json").read_bytes())["timepoints"][0]["entries"]
    direct = run(load_bench(config), models={"直接": _Frequency}, learning_curve=False)
    assert list(direct.entries) == ["logistic", "forest", "直接"]
    assert list(entries) == ["logistic", "forest", "外部"]
    assert entries["外部"]["score"]["estimate"] == pytest.approx(
        direct.entries["直接"].score.estimate, abs=1e-12
    )
    for group, exported in zip(
        direct.timepoints[0].groups, _csv(output / "groups.csv"), strict=True
    ):
        assert group.group == exported["group"]
        np.testing.assert_allclose(
            group.forecasts["直接"], json.loads(exported["forecasts"])["外部"], rtol=0, atol=1e-12
        )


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
        config = _bench(folder, "group,branch,outcome,time\na,A,0,1\na,B,0,1\nb,A,1,1\nb,B,1,1\n")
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
    assert main([*args, "--out", str(tmp_path), "--html", "--lang", language]) == 0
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
    result = render.call_args.args[0]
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


@pytest.mark.parametrize(("lang", "notice"), [("zh", "未更新"), ("en", "not updated")])
def test_stale_report(
    tmp_path: Path, lang: str, notice: str, render: Mock, capsys: pytest.CaptureFixture[str]
) -> None:
    """复用输出目录但没有要求写网页时，保留旧页并明确指出未更新。"""
    old = tmp_path / "report.html"
    old.write_bytes(b"previous")
    args = ["run", str(_HAND / "bench.toml"), "--out", str(tmp_path), "--lang", lang]
    assert main(args) == 0
    output = capsys.readouterr().out
    assert notice in output and "--html" in output and "report.html" in output
    assert old.read_bytes() == b"previous"
    assert main(args + ["--html"]) == 0
    assert notice not in capsys.readouterr().out and old.read_bytes() != b"previous"


@pytest.mark.parametrize(("lang", "message"), [("zh", "已中断"), ("en", "Interrupted")])
def test_cancel(
    lang: str,
    message: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """在演示数据准备阶段收到中断，清进度后仅提示本次成绩不完整，保留标准退出码。"""
    monkeypatch.setattr(sys.stderr, "isatty", Mock(return_value=True))
    monkeypatch.setattr("splitfate.demos.clones.write_study", Mock(side_effect=KeyboardInterrupt))
    assert main(["demo", "--lang", lang, "--out", str(tmp_path)]) == 130
    output = capsys.readouterr()
    assert not output.out and "\r\x1b[2K" + message in output.err
    assert "Traceback" not in output.err and output.err.count("\n") == 1


def test_ascii_output_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """严格 ASCII 输出时路径可以含中文，写入成功后不会因输出文件名再报错。"""
    target = tmp_path / "成绩单"
    buf = io.BytesIO()
    stream = io.TextIOWrapper(buf, encoding="ascii", write_through=True)
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(sys, "stderr", stream)
    assert main(["run", str(_HAND / "bench.toml"), "--out", str(target)]) == 0
    assert main(["check", str(tmp_path / "不存在")]) == 2
    assert (target / "result.json").is_file() and b"result.json" in buf.getvalue()
    assert b"Traceback" not in buf.getvalue()


@pytest.mark.parametrize(
    "command", [[], ["demo"], ["init"], ["export"], ["split"], ["run"], ["check"]]
)
def test_help_language(command: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    """顶层和每个命令都能用英文求助，即使语言参数放在帮助开关之后。"""
    for options in (["--help", "--lang", "en"], ["--lang=en", "-h"]):
        with pytest.raises(SystemExit) as stop:
            main(command + options)
        assert stop.value.code == 0
        help_text = capsys.readouterr().out
        assert "Output language" in help_text and help_text.isascii()
    with pytest.raises(SystemExit):
        main(command + ["--help"])
    help_text = capsys.readouterr().out
    assert "显示这份帮助" in help_text and "输出语言" in help_text


@pytest.mark.parametrize("width", [80, 100, 140])
def test_terminal_error_width(
    width: int, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """终端窄时按词折行，报告的选项和帮助命令与管道输出相同。"""
    monkeypatch.setenv("COLUMNS", str(width))
    args = ["--lang", "en", "run"]
    monkeypatch.setattr(sys.stderr, "isatty", lambda: False)
    assert main(args) == 2
    plain = capsys.readouterr().err
    assert len(plain.splitlines()) == 1 and "--out" in plain
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    assert main(args) == 2
    lines = capsys.readouterr().err.splitlines()
    assert max(map(len, lines)) < width
    assert " ".join(lines) == plain.strip()


def test_english_input_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """英文调用只显示可操作的英文一句，错误既可能发生在解析参数，也可能发生在判卷。"""
    bench = _HAND / "bench.toml"
    answer = tmp_path / "pred.csv"
    answer.write_text("group,a,b\n1,0.8,0.3\n", encoding="utf-8")
    bad = tmp_path / "invalid.toml"
    bad.write_bytes(b"name = \xff")
    cases = [
        (["check", str(bad)], ["invalid.toml", "UTF-8", "line 1"]),
        (["check", str(tmp_path / "missing.toml")], ["missing.toml", "path"]),
        (["run", str(bench)], ["--out"]),
        (
            ["run", str(bench), "--out", str(tmp_path), "--predictions", "forest=x.csv"],
            ["forest", "built-in"],
        ),
        (
            ["run", str(bench), "--out", str(tmp_path), "--predictions", f"trial={answer}"],
            ["pred.csv", "line 2", "sum to 1"],
        ),
    ]
    for args, expected in cases:
        assert main(["--lang", "en", *args]) == 2
        msg = capsys.readouterr().err
        assert msg.isascii() and msg.count("\n") == 1 and all(s in msg for s in expected)


def test_distinct_time_labels(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """相邻的大整数应在检查、成绩单和时间轴上保持可区分。"""
    config = tmp_path / "bench.toml"
    config.write_bytes((_HAND / "bench.toml").read_bytes())
    labels = ["1000000", "1000001"]
    (tmp_path / "outcomes.csv").write_text(
        "group,branch,outcome,time\n"
        + "".join(f"{g},{b},{g},{t}\n" for t in labels for g in "ab" for b in "12"),
        encoding="utf-8",
    )
    assert main(["check", str(config)]) == 0
    checked = capsys.readouterr().out
    assert main(["run", str(config), "--html", "--out", str(tmp_path)]) == 0
    terminal = capsys.readouterr().out
    webpage = (tmp_path / "report.html").read_text(encoding="utf-8")
    for text in (checked, terminal, webpage):
        assert "1e+06" not in text and all(t in text for t in labels)


@pytest.mark.parametrize(("seed", "valid"), [(5, False), (2, True), (1, False)])
def test_check_empty_training_fold(
    seed: int, valid: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """四组只有前两组有观测，种子 5 首轮就无组可训，种子 1 到学习曲线第二轮才遇到。"""
    config = tmp_path / "bench.toml"
    config.write_text(
        (_HAND / "bench.toml").read_text(encoding="utf-8")
        + f'\nobservations="x.csv"\nseed={seed}\nfolds=2\nrepeats=1\n',
        encoding="utf-8",
    )
    (tmp_path / "outcomes.csv").write_text(
        "group,branch,outcome\n1,A,a\n1,B,a\n2,A,b\n2,B,b\n3,A,a\n3,B,b\n4,A,b\n4,B,a\n",
        encoding="utf-8",
    )
    (tmp_path / "x.csv").write_text("group,x\n1,1\n2,2\n", encoding="utf-8")
    code = main(["check", str(config)])
    output = capsys.readouterr()
    target = tmp_path / "split.csv"
    assert main(["split", str(config), "--out", str(target)]) == code
    assert target.exists() == valid
    assert capsys.readouterr().err == output.err
    if valid:
        assert code == 0 and not output.err
    else:
        assert main(["run", str(config), "--out", str(tmp_path)]) == code
        assert capsys.readouterr().err == output.err
        assert code == 2 and not output.out
        assert "折" in output.err and "训练组" in output.err and "请" in output.err
        assert "Traceback" not in output.err
        if seed == 1:
            assert "学习曲线" in output.err
            assert main(["run", str(config), "--no-learning-curve", "--out", str(tmp_path)]) == 0


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_misplaced_cells(tmp_path: Path, capsys: pytest.CaptureFixture[str], lang: str) -> None:
    """把 cells 写在题目里时仍能认出谱系研究，给出把它移回顶层的示例。"""
    path = tmp_path / "study.toml"
    path.write_text('name="Study"\nsame_start="Start"\n[[questions]]\ncells="cells.csv"\n')
    assert main(["check", str(path), "--lang", lang]) == 2
    error = capsys.readouterr().err
    assert 'cells = "cells.csv"\n[[questions]]' in error
    assert ("顶层" if lang == "zh" else "top level") in error


@pytest.mark.parametrize("start", [".1", "0.12345678901234567"])
def test_time_round_trip(start: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """分组表写出的时刻应能原样交回，不能往返的时刻在检查和导出时就要拒绝。"""
    config = tmp_path / "bench.toml"
    config.write_text((_HAND / "bench.toml").read_text() + "\nrepeats=1\n", encoding="utf-8")
    (tmp_path / "outcomes.csv").write_text(
        "group,branch,outcome,time\n"
        + "".join(f"{g},{b},{g},{t}\n" for t in (start, "+0.20") for g in "ab" for b in "12"),
        encoding="utf-8",
    )
    split = tmp_path / "split.csv"
    checked = main(["check", str(config)])
    exported = main(["split", str(config), "--out", str(split)])
    if start != ".1":
        assert checked == exported == 2 and not split.exists()
        assert capsys.readouterr().err.count("相对时间") == 2
        return
    assert checked == exported == 0
    answer = tmp_path / "answer.csv"
    answer.write_text(
        "group,time,a,b\n" + "".join(f"{r['group']},{r['time']},.5,.5\n" for r in _csv(split)),
        encoding="utf-8",
    )
    assert (
        main(["run", str(config), "--predictions", f"trial={answer}", "--out", str(tmp_path)]) == 0
    )
    assert not capsys.readouterr().err


@pytest.mark.parametrize(
    ("column", "code", "word"),
    [("value", "dominant_group", "四分之一"), ("outcome", "numeric_classes", "改为 value")],
)
def test_check_and_run_warnings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], column: str, code: str, word: str
) -> None:
    """检查命令与正式判卷应同时提示异常大组或误用数字类别，不能自动替出题人改题型。"""
    config = tmp_path / "bench.toml"
    config.write_bytes((_HAND / "bench.toml").read_bytes())
    values = [0] * 11 + [100] if column == "value" else range(12)
    rows = "".join(f"{i},{b},{x}\n" for i, x in enumerate(values) for b in "AB")
    (tmp_path / "outcomes.csv").write_text(f"group,branch,{column}\n" + rows)
    assert main(["check", str(config)]) == 0
    assert word in capsys.readouterr().out
    point = run(load_bench(config)).timepoints[0]
    assert code in point.warnings
    assert bool(point.classes) == (column == "outcome")


@pytest.fixture
def study_path(tmp_path: Path) -> Path:
    """故意把三道题的研究命名为 bench.toml，覆盖预测、只算上限和比较条件三种题。"""
    for name in ["cells.csv.gz", "features.npz"]:
        (tmp_path / name).write_bytes((_QUICK / name).read_bytes())
    config = tmp_path / "bench.toml"
    config.write_text(
        "folds = 2\nrepeats = 1\n"
        + (_QUICK / "study.toml").read_text(encoding="utf-8")
        + """
[[questions]]
key = "limit"
name = "只算上限"
question = "起点能决定多少？"
shared = "同一个祖先"
fate_days = [6]
branch = "well"
drop = ["未分化"]

[[questions]]
key = "pair"
name = "比较两孔"
question = "两个孔的结局有多相似？"
shared = "同一个祖先"
fate_days = [6]
branch = "well"
repeat = "library"
drop = ["未分化"]
""",
        encoding="utf-8",
    )
    return config


def test_study_commands(
    tmp_path: Path,
    study_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """检查列出全部题，判卷按配置顺序只跑所选题，计分题和条件对照共用一份网页。"""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("splitfate.analysis.cross_fit", Mock(side_effect=AssertionError))
    assert main(["check", str(study_path)]) == 0
    checks = capsys.readouterr().out
    assert "数据体检" in checks and "训练的组 115" in checks and checks.count("评估组 89") == 2
    assert checks.count("早晚细胞相邻") == 1 and "1.58%" in checks
    assert "3 / 3  比较两孔" in checks and "115 个克隆，2 个条件" in checks
    assert "比较两孔" in checks.split("1 / 3")[0] and "pair" not in checks.split("1 / 3")[0]
    assert main(["check", str(study_path), "--question", "limit", "--lang", "en"]) == 0
    checks = capsys.readouterr().out
    assert "Data checks" in checks and "Groups to score 89" in checks and "1 / 1" in checks
    assert "Early-late mixing" not in checks
    assert "(fate)" not in checks and "(pair)" not in checks

    out = tmp_path / "results"
    args = ["run", str(study_path), "--question", "pair", "--question", "limit", "--out", str(out)]
    monkeypatch.setattr(sys.stderr, "isatty", Mock(return_value=True))
    assert main([*args, "--html"]) == 0
    output = capsys.readouterr()
    assert "第 1/2 题  只算上限" in output.err and "第 2/2 题  比较两孔" in output.err
    assert output.err.endswith("\r\x1b[2K") and "\n" not in output.err
    assert {p.name for p in out.iterdir()} == {
        "study.json",
        "groups-limit.csv",
        "report.html",
    }
    assert (
        all(os.path.relpath(p) in output.out for p in out.iterdir())
        and "report-pair" not in output.out
    )
    assert "groups-pair.csv" not in output.out and "groups-<key>" not in output.out
    limit, pair = json.loads((out / "study.json").read_bytes())["questions"]
    assert limit["key"] == "limit" and len(_csv(out / "groups-limit.csv")) == 89
    assert "branch" not in limit
    assert pair["key"] == "pair" and pair["conditions"] and pair["result"] is None

    page = out / "report.html"
    saved = page.read_bytes()
    assert b"<span>well 1</span><span>well 2</span>" in saved
    assert main([*args, "--lang", "en"]) == 0
    assert "report.html was not updated" in capsys.readouterr().out
    assert page.read_bytes() == saved


def test_report_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """当前目录、主目录及其他位置各用最短的明确路径，旧网页的检查仍用实际目录。"""
    home = tmp_path / "home"
    project = home / "project"
    project.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.chdir(project)
    for folder, label in (
        (project / "out", "out"),
        (Path("../results"), "~/results"),
        (tmp_path / "public", str(tmp_path / "public")),
    ):
        folder.mkdir()
        (folder / "report.html").touch()
        assert main(["run", str(_HAND / "bench.toml"), "--out", str(folder)]) == 0
        lines = capsys.readouterr().out
        assert f"    {label}/result.json" in lines.splitlines()
        assert "report.html 未更新" in lines and "../" not in lines


def test_study_split(tmp_path: Path, study_path: Path) -> None:
    """同一题两种输入导出的全部折号应逐字节相同，多题时指明一道即可。"""
    for name in ("study", "bench"):
        assert main(["split", str(_QUICK / f"{name}.toml"), "--out", str(tmp_path / name)]) == 0
    assert (tmp_path / "study").read_bytes() == (tmp_path / "bench").read_bytes()
    path = tmp_path / "selected.csv"
    assert main(["split", str(study_path), "--question", "fate", "--out", str(path)]) == 0
    rows = _csv(path)
    assert len(rows) == 115 and sum(int(row["graded"]) for row in rows) == 89


def test_question_errors(
    tmp_path: Path, study_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """未选、选错或选多了都应在读答卷之前拦住，并列出可选的题。"""
    out = tmp_path / "output"
    for options in [
        ["split"],
        ["run", "--predictions", "x=missing"],
        ["run", "--fates", "x=missing"],
        ["run", "--question", "missing"],
        ["run", "--question", "limit", "--question", "fate", "--predictions", "x=missing"],
    ]:
        for lang in ("zh", "en"):
            assert main([*options, str(study_path), "--out", str(out), "--lang", lang]) == 2
            errors = capsys.readouterr().err
            assert "fate, limit, pair" in errors and "--question" in errors
            assert errors.isascii() == (lang == "en")
    for options in [
        ["split", str(study_path), "--question", "pair"],
        ["run", str(study_path), "--question", "fate", "--fates", "bad"],
        ["run", str(study_path), "--question", "fate", "--fates", "x=a", "--fates", "x=b"],
        ["run", str(_QUICK / "bench.toml"), "--fates", "x=a"],
    ]:
        assert main([*options, "--out", str(out)]) == 2
        assert ("--question" if options[0] == "split" else "--fates") in capsys.readouterr().err
    assert not out.exists()


def test_study_submissions(
    tmp_path: Path,
    study_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """同时交逐组预测和两份逐细胞概率，关闭游走后仍要逐折校准两份概率。"""
    monkeypatch.setattr("splitfate.analysis.CLASSIFIERS", {})
    monkeypatch.setattr("splitfate.study.fate_probabilities", Mock(side_effect=AssertionError))
    cells = load_study(study_path).cells
    ids = cells.cell[(cells.day == 2) & (cells.clone != "")]
    fates = tmp_path / "fates.csv"
    fates.write_text(
        "cell,A,B,C\n"
        + "".join(
            f"{cell},{0.75 * (i % 2)},{0.5 * (1 - i % 2)},{0.5 - 0.25 * (i % 2)}\n"
            for i, cell in enumerate(ids)
        )
    )
    out = tmp_path / "out"
    args = [
        "run",
        str(study_path),
        "--out",
        str(out),
        "--question",
        "fate",
        "--no-walk",
        "--predictions",
        f"trial={_QUICK / 'predictions.csv'}",
        "--fates",
        f"mine={fates}",
        "--fates",
        f"other={fates}",
        "--no-learning-curve",
    ]
    assert main(args) == 0
    assert not capsys.readouterr().err
    report = json.loads((out / "study.json").read_bytes())
    assert not report["settings"]["walk"] and not report["settings"]["learning_curve"]
    (question,) = report["questions"]
    assert "poor_mixing" in question["result"]["warnings"]
    assert report["checks"][-1]["code"] == "mixing"
    assert report["checks"][-1]["values"]["late_fraction"] == 57 / 3600
    entries = question["result"]["entries"]
    assert {name: e["source"] for name, e in entries.items()} == {
        "trial": "predictions",
        "mine": "fates",
        "mine_fit": "fates",
        "other": "fates",
        "other_fit": "fates",
    }


def test_stop_before_writing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """注入错行，两个命令都打印体检并退出。写理由后保留停止原判，再打印组数和成绩。"""
    config = write_study(tmp_path, 0, groups=400, fault="shift")
    out = tmp_path / "scores"
    # 去掉预测，只查阅上限。
    text = (
        config.read_text().replace("start_days = [2]", "").replace('strata = ["start_cells"]', "")
    )
    config.write_text(text)
    check = ["check", str(config)]
    score = ["run", str(config), "--out", str(out), "--html"]
    for args, word in [(check, "停止"), ([*score, "--lang", "en"], "Stop")]:
        assert main(args) == 3
        output = capsys.readouterr()
        assert word in output.out and not output.err
        assert "第 6 天的成熟类型" in output.out and "fate" not in output.out
        assert "评估组" not in output.out and "study.json" not in output.out and not out.exists()
    config.write_text('accepted = { similarity = "专门核对错行影响" }\n' + text)
    # 错行也把同一条码分到了不同批次。只放行相似性检查时仍应停止。
    assert main(score) == 3 and not out.exists()
    partial = capsys.readouterr().out
    assert "已放行" in partial and "停止" in partial
    config.write_text(
        'accepted = { similarity = "专门核对错行影响", collisions = "错行导致跨批次混合" }\n' + text
    )
    for args in [check, score]:
        assert main(args) == 0
        assert "专门核对错行影响" in capsys.readouterr().out
    report = json.loads((out / "study.json").read_bytes())
    assert any(c["status"] == "stop" for c in report["checks"]) and report["questions"]
    assert [c["question"] for c in report["checks"] if c["code"] == "collisions"] == ["fate"]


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
    monkeypatch.setattr("splitfate.analysis.CLASSIFIERS", {})
    assert main(["demo", "--out", str(tmp_path), "--lang", lang]) == 0
    output = capsys.readouterr()
    assert not output.err and all(os.path.relpath(p) in output.out for p in tmp_path.iterdir())
    report = json.loads((tmp_path / "study.json").read_bytes())
    assert not report["settings"]["learning_curve"] and report["settings"]["walk"]
    point = report["questions"][0]["result"]
    assert {"walk", "walk_fit"} <= set(point["entries"])
    assert "poor_mixing" in point["warnings"]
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
