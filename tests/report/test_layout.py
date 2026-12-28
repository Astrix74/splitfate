"""检验终端的列宽、字符集、颜色、控制序列与进度计时。"""

import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from splitfate.report.layout import Progress
from splitfate.report.terminal import render
from splitfate.scoring.rules import RULES
from splitfate.types import Language
from tests.data.samples import multi_result, single_result
from tests.report.layout_samples import (
    BAR_PATTERN,
    STYLE_PATTERN,
    display_width,
    eleven_entries,
    score_bars,
)


@pytest.mark.parametrize("lang", ["zh", "en"])
@pytest.mark.parametrize("columns", [60, 80, 100, 140])
def test_width_and_color(columns: int, lang: Language, monkeypatch: pytest.MonkeyPatch) -> None:
    """窄屏不漏条目，宽屏不撑破边界。控制台颜色不应改变任何缩进或文字。"""
    monkeypatch.delenv("NO_COLOR", raising=False)
    for result in single_result(), multi_result(), eleven_entries():
        plain = render(RULES, result, lang, columns, False)
        color = render(RULES, result, lang, columns, True)
        assert "\x1b[" in color and STYLE_PATTERN.sub("", color) == plain
        assert all(c == "\n" or c.isprintable() for c in plain)
        assert all(display_width(line) <= columns for line in plain.splitlines())
        assert all(line == line.rstrip() for line in plain.splitlines())
        assert not plain.endswith("\n")
        n = len(result.timepoints)
        rows = score_bars(plain)
        guide = "横条表示起点上限。" if lang == "zh" else "Each bar shows the ceiling."
        assert plain.count(guide) == int(n > 1)
        if n > 1:
            assert plain.index(guide) > plain.index(rows[-1])
        assert len(rows) == (3 if n == 1 else n)
        assert len({display_width(row[: BAR_PATTERN.search(row).start()]) for row in rows}) == 1
        assert len({display_width(row) for row in rows}) == 1
        assert "result.json" in plain.splitlines()[-1] and "groups.csv" in plain.splitlines()[-1]


def test_progress_clock_and_width(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """模拟超过一分钟的长题，检查计时进位、双列题名截断和最后的清行。"""
    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    now = 10.0
    monkeypatch.setattr("splitfate.report.layout.monotonic", lambda: now)
    status = Progress(4, False)
    try:
        now += 65.9
        status.update(2, "长题名" * 30)
    finally:
        status.close()
    error = capsys.readouterr().err
    assert "Elapsed 01:05  Step 2/4" in error and error.endswith("\r\x1b[2K")
    assert max(display_width(line) for line in error.split("\r\x1b[2K")) < 80


def test_names_and_control_sequences(monkeypatch: pytest.MonkeyPatch) -> None:
    """输入中的终端指令、换行和双向控制符不能生效，混排和缩写重名时仍可区分。"""
    monkeypatch.delenv("NO_COLOR", raising=False)
    attack = "\x1b[31m\x1b]0;hidden\x07\r\n\t\x9b2J\u202e\x00"
    r = single_result()
    p = r.timepoints[0]
    long = "A中e\u0301" * 30
    entries = {long + x + long: e for x, e in zip("甲乙丙", p.entries.values(), strict=True)}
    r = replace(
        r,
        bench=replace(r.bench, question=attack + "问题", shared=attack + "条件"),
        timepoints=(
            replace(
                p,
                classes=(attack + long + "蓝", long + "红"),
                by_class=(
                    replace(p.by_class[0], name=attack + long + "蓝"),
                    replace(p.by_class[1], name=long + "红"),
                ),
                entries={attack + k: e for k, e in entries.items()},
            ),
        ),
        software={"splitfate": attack + "1"},
        settings={"seed": attack + "2", "draws": 500},
    )
    plain = render(RULES, r, "zh", 80, False)
    assert "hidden" not in plain and long not in plain and "蓝" in plain and "红" in plain
    assert all(c == "\n" or c.isprintable() for c in plain)
    assert len({row.split()[0] for row in score_bars(plain)}) == 3
    assert all(display_width(line) <= 80 for line in plain.splitlines())
    assert STYLE_PATTERN.sub("", render(RULES, r, "zh", 80, True)) == plain
    monkeypatch.setenv("NO_COLOR", "1")
    assert render(RULES, r, "zh", 80, True) == plain


def test_ascii_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """模拟只能写单字节字符的管道。方块、中文输入和样式都不能妨碍重定向。"""
    result = single_result()
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(encoding="ascii"))
    page = render(RULES, result, "zh", 80, False)
    assert page.isascii() and "\x1b" not in page
    assert "Ceiling" in page and "35.7" in page and "##" in page and "==" in page


@pytest.mark.parametrize(
    ("count", "with_model", "zh", "en"),
    [(7, True, "最后 7 份", "last 7 entries"), (5, False, "全部 5 份", "all 5 entries")],
)
def test_many_prediction_tables_fit_one_line(
    count: int, with_model: bool, zh: str, en: str
) -> None:
    """窄屏列不下表名时，只有混交模型和表格才用“最后几份”。"""
    r = single_result()
    point = r.timepoints[0]
    entry = point.entries["跟着试抽猜"]
    entries = {"forest": point.entries["forest"]} if with_model else {}
    entries.update({f"external-model-{i}": entry for i in range(count)})
    result = replace(r, timepoints=(replace(point, entries=entries),))
    for lang, label in [("zh", zh), ("en", en)]:
        lines = render(RULES, result, lang, 60, False).splitlines()
        assert sum(label in line.lower() for line in lines) == 1
        assert all(display_width(line) <= 60 for line in lines)
