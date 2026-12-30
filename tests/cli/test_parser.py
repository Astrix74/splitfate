"""核对参数错误、双语用法和帮助文字。"""

from pathlib import Path

import pytest

from splitfate.cli.main import main
from tests.data.paths import HAND, QUICKSTART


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
    assert main(["run", str(HAND / "bench.toml"), "--out", str(tmp_path), *arguments]) == 2
    output = capsys.readouterr()
    assert not output.out and message in output.err and len(output.err.splitlines()) == 1
    assert "Traceback" not in output.err and not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "command", [[], ["demo"], ["init"], ["export"], ["split"], ["run"], ["check"], ["figure"]]
)
def test_help_language(command: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    """顶层和每个命令都能用英文求助，即使语言参数放在帮助开关之后。"""
    for options in (["--help", "--lang", "en"], ["--lang=en", "-h"]):
        with pytest.raises(SystemExit) as stop:
            main(command + options)
        assert stop.value.code == 0
        help_text = capsys.readouterr().out
        assert "Output language" in help_text and help_text.isascii()
        if command == ["run"]:
            assert "--shared-scale" in help_text and "shared scale" in help_text
        if command in (["run"], ["demo"]):
            assert "--view" in help_text and "browser" in help_text and "--html" not in help_text
    with pytest.raises(SystemExit):
        main(command + ["--help"])
    help_text = capsys.readouterr().out
    assert "显示这份帮助" in help_text and "输出语言" in help_text
    if command == ["run"]:
        assert "--shared-scale" in help_text and "共用尺度" in help_text
    if command in (["run"], ["demo"]):
        assert "--view" in help_text and "浏览器" in help_text and "--html" not in help_text


def test_english_input_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """英文调用只显示可操作的英文一句，错误既可能发生在解析参数，也可能发生在判卷。"""
    bench = HAND / "bench.toml"
    answer = tmp_path / "pred.csv"
    answer.write_text("clone,a,b\n1,0.8,0.3\n", encoding="utf-8")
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


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_misplaced_cells(tmp_path: Path, capsys: pytest.CaptureFixture[str], lang: str) -> None:
    """把 cells 写在题目里时仍能认出谱系研究，给出把它移回顶层的示例。"""
    path = tmp_path / "study.toml"
    path.write_text('name="Study"\n[[questions]]\ncells="cells.csv"\n')
    assert main(["check", str(path), "--lang", lang]) == 2
    error = capsys.readouterr().err
    assert 'cells = "cells.csv"\n[[questions]]' in error
    assert ("顶层" if lang == "zh" else "top level") in error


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
        ["run", str(QUICKSTART / "bench.toml"), "--fates", "x=a"],
    ]:
        assert main([*options, "--out", str(out)]) == 2
        assert ("--question" if options[0] == "split" else "--fates") in capsys.readouterr().err
    assert not out.exists()


def test_demo_has_no_selector(capsys: pytest.CaptureFixture[str]) -> None:
    """演示固定使用模拟克隆，帮助中没有数据集选择项。"""
    with pytest.raises(SystemExit):
        main(["demo", "--help"])
    assert "clones" not in capsys.readouterr().out
