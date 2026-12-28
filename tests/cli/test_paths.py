"""核对终端字符集、显示宽度与本轮文件列表。"""

import io
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from splitfate.cli.main import main
from tests.data.paths import HAND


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
    args = ["run", str(HAND / "bench.toml"), "--out", str(tmp_path), "--lang", "en"]
    assert main(args + (["--view", "both"] if tty else [])) == 0
    output = capsys.readouterr()
    assert output.out.startswith("Scores\n") and output.out.isascii() and not output.err
    assert "result.json" in output.out and "groups.csv" in output.out
    _, result, lang, width, actual_color = render.call_args.args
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


@pytest.mark.parametrize(("lang", "notice"), [("zh", "未更新"), ("en", "not updated")])
def test_stale_report(
    tmp_path: Path, lang: str, notice: str, render: Mock, capsys: pytest.CaptureFixture[str]
) -> None:
    """复用输出目录但没有要求写网页时，保留旧页并明确指出未更新。"""
    old = tmp_path / "report.html"
    old.write_bytes(b"previous")
    args = ["run", str(HAND / "bench.toml"), "--out", str(tmp_path), "--lang", lang]
    assert main(args) == 0
    output = capsys.readouterr().out
    assert notice in output and "--view both" in output and "report.html" in output
    assert old.read_bytes() == b"previous"
    assert main(args + ["--view", "both"]) == 0
    assert notice not in capsys.readouterr().out and old.read_bytes() != b"previous"


def test_ascii_output_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """严格 ASCII 输出时路径可以含中文，写入成功后不会因输出文件名再报错。"""
    target = tmp_path / "成绩单"
    buf = io.BytesIO()
    stream = io.TextIOWrapper(buf, encoding="ascii", write_through=True)
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(sys, "stderr", stream)
    assert main(["run", str(HAND / "bench.toml"), "--out", str(target)]) == 0
    assert main(["check", str(tmp_path / "不存在")]) == 2
    assert (target / "result.json").is_file() and b"result.json" in buf.getvalue()
    assert b"Traceback" not in buf.getvalue()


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


def test_distinct_time_labels(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """相邻的大整数应在检查、成绩单和时间轴上保持可区分。"""
    config = tmp_path / "bench.toml"
    config.write_bytes((HAND / "bench.toml").read_bytes())
    labels = ["1000000", "1000001"]
    (tmp_path / "outcomes.csv").write_text(
        "group,branch,outcome,time\n"
        + "".join(f"{g},{b},{g},{t}\n" for t in labels for g in "ab" for b in "12"),
        encoding="utf-8",
    )
    assert main(["check", str(config)]) == 0
    checked = capsys.readouterr().out
    assert main(["run", str(config), "--view", "both", "--out", str(tmp_path)]) == 0
    terminal = capsys.readouterr().out
    webpage = (tmp_path / "report.html").read_text(encoding="utf-8")
    for text in (checked, terminal, webpage):
        assert "1e+06" not in text and all(t in text for t in labels)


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
        assert main(["run", str(HAND / "bench.toml"), "--out", str(folder)]) == 0
        lines = capsys.readouterr().out
        assert f"    {label}/result.json" in lines.splitlines()
        assert "report.html 未更新" in lines and "../" not in lines
