"""检查命令行选择的阅读方式、浏览器触发条件和体检提醒。"""

import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from splitfate import load_study
from splitfate.cli.main import main
from splitfate.types import Check
from tests.data.paths import HAND, QUICKSTART
from tests.data.samples import study_result


@pytest.mark.parametrize("tty", [True, False])
@pytest.mark.parametrize("view", ["terminal", "web", "both"])
def test_view_modes(
    view: str,
    tty: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    browser: Mock,
    render: Mock,
) -> None:
    """交互终端才打开已写好的网页。路径含空格和特殊字符时交给浏览器的仍是本地文件地址。"""
    monkeypatch.setattr(sys.stdout, "isatty", lambda: tty)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: not tty)
    monkeypatch.chdir(tmp_path)
    out = Path("成绩 #1")
    page = out / "report.html"
    assert main(["run", str(HAND / "bench.toml"), "--out", str(out), "--view", view]) == 0
    output = capsys.readouterr().out
    assert (out / "result.json").is_file() and (out / "clones.csv").is_file()
    assert page.is_file() == ("report.html" in output) == (view != "terminal")
    if view == "web":
        assert output.splitlines() == [str(page)]
        render.assert_not_called()
    else:
        assert "Scores" in output and "clones.csv" in output
    if tty and view != "terminal":
        browser.assert_called_once_with(page.resolve().as_uri())
    else:
        browser.assert_not_called()


@pytest.mark.parametrize("command", ["run", "demo"])
@pytest.mark.parametrize("view", ["web", "both"])
def test_view_requires_output(
    command: str, view: str, tmp_path: Path, browser: Mock, capsys: pytest.CaptureFixture[str]
) -> None:
    """缺输出目录、使用旧开关或填写未知阅读方式时先提示，不能写出文件或启动浏览器。"""
    args = [command] if command == "demo" else ["run", str(HAND / "bench.toml")]
    for options, flag in [
        (["--view", view], "--out"),
        (["--out", str(tmp_path), "--html"], "--html"),
        (["--out", str(tmp_path), "--view", "other"], "--view"),
    ]:
        assert main(args + options) == 2
        assert flag in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
    browser.assert_not_called()


@pytest.mark.parametrize("stop", [True, False])
def test_web_checks(
    stop: bool,
    tmp_path: Path,
    browser: Mock,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """网页模式只列异常体检项，未放行的停止不打开目录中已有的旧网页。"""
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    page = tmp_path / "report.html"
    page.write_text("previous")
    study = study_result()
    issue = Check("collisions", "stop" if stop else "warn", "fate", values={"phi": 0.15})
    result = replace(
        study, checks=(*study.checks[:3], issue), questions=() if stop else study.questions
    )
    monkeypatch.setattr("splitfate.cli.main.run_study", Mock(return_value=result))
    assert main(
        ["run", str(QUICKSTART / "study.toml"), "--out", str(tmp_path), "--view", "web"]
    ) == (3 if stop else 0)
    text = capsys.readouterr().out
    assert "条码撞车" in text and "个别文库" not in text and "起点上限" not in text
    if stop:
        assert "停止" in text and "report.html" not in text and page.read_text() == "previous"
        browser.assert_not_called()
    else:
        assert "提醒" in text and "report.html" in text and page.read_text() != "previous"
        browser.assert_called_once_with(page.resolve().as_uri())


def test_demo_web(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    browser: Mock,
) -> None:
    """演示只看网页时保留数据和答卷，不在终端插入标准答案。"""
    study = study_result()
    monkeypatch.setattr(
        "splitfate.cli.main.prepare_demo",
        Mock(return_value=(load_study(QUICKSTART / "study.toml"), {})),
    )
    monkeypatch.setattr("splitfate.cli.main.run_study", Mock(return_value=study))
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    assert main(["demo", "--out", str(tmp_path), "--view", "web", "--lang", "en"]) == 0
    assert capsys.readouterr().out.splitlines() == [str(tmp_path / "report.html")]
    assert (tmp_path / "study.json").is_file()
    browser.assert_not_called()


def test_browser_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    browser: Mock,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """系统无法启动浏览器时保留成功状态和可手动打开的路径。"""
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    browser.side_effect = OSError("No browser available")
    assert main(["run", str(HAND / "bench.toml"), "--out", str(tmp_path), "--view", "web"]) == 0
    page = tmp_path / "report.html"
    assert page.is_file() and capsys.readouterr().out.strip() == str(page)
    browser.assert_called_once_with(page.resolve().as_uri())
