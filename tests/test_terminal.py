"""从调用者收到的整张成绩单检验列宽、原始分数、跨时刻归纳及不可信输入。"""

import re
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unicodedata import category, east_asian_width

import pytest

from splitfate import load_bench, run
from splitfate.report import html as report
from splitfate.report import wording
from splitfate.report.layout import Progress
from splitfate.report.terminal import render
from splitfate.scoring.rules import RULES
from splitfate.types import Interval, Language, Result, WarningCode
from tests.data.samples import multi_result, single_result, study_result

# 只认可基本色、粗体和重置。其他转义序列即使在彩色模式下也必须被发现。
_STYLE = re.compile(r"\x1b\[(?:0|1|2|3[0-7])m")
_BAR = re.compile(r"[█▒·▏▎▍▌▋▊▉├┤│]{5,}")


def _width(text: str) -> int:
    """独立按显示单元计数，检查英文、中文和带组合附标的名称是否在同一列结束。"""
    return (
        len(text)
        + sum(east_asian_width(c) in {"W", "F"} for c in text)
        - sum(category(c) in {"Mn", "Me"} for c in text)
    )


def _bars(text: str) -> list[str]:
    """只挑出连续的成绩条，排除条下的单字符图例。"""
    return [line for line in text.splitlines() if _BAR.search(line)]


def _eleven() -> Result:
    """按十一时刻、四份答卷构造两段相同结论，中间有一个不同的时刻，避免跨段误并。"""
    result = multi_result()
    times = []
    for i in range(11):
        p = result.timepoints[int(i == 5)]
        entries = {
            key: replace(e, learning_curve=None)
            for key, e in {**p.entries, "观察者": p.entries["forest"]}.items()
        }
        times.append(
            replace(
                p,
                time=i * 1.5,
                entries=entries,
                undecided_parts=None,
                warnings=("few_replicates", "branch_order_suspect"),
            )
        )
    return replace(result, timepoints=tuple(times))


@pytest.mark.parametrize("lang", ["zh", "en"])
@pytest.mark.parametrize("columns", [60, 80, 100, 140])
def test_width_and_color(columns: int, lang: Language, monkeypatch: pytest.MonkeyPatch) -> None:
    """窄屏不漏条目，宽屏不撑破边界。控制台颜色不应改变任何缩进或文字。"""
    monkeypatch.delenv("NO_COLOR", raising=False)
    for result in single_result(), multi_result(), _eleven():
        plain = render(RULES, result, lang, columns, False)
        color = render(RULES, result, lang, columns, True)
        assert "\x1b[" in color and _STYLE.sub("", color) == plain
        assert all(c == "\n" or c.isprintable() for c in plain)
        assert all(_width(line) <= columns for line in plain.splitlines())
        assert all(line == line.rstrip() for line in plain.splitlines())
        assert not plain.endswith("\n")
        n = len(result.timepoints)
        rows = _bars(plain)
        guide = "横条表示起点上限。" if lang == "zh" else "Each bar shows the ceiling."
        assert plain.count(guide) == int(n > 1)
        if n > 1:
            assert plain.index(guide) > plain.index(rows[-1])
        assert len(rows) == (3 if n == 1 else n)
        assert len({_width(row[: _BAR.search(row).start()]) for row in rows}) == 1
        assert len({_width(row) for row in rows}) == 1
        assert "result.json" in plain.splitlines()[-1] and "groups.csv" in plain.splitlines()[-1]


def test_main_numbers_and_reproduction() -> None:
    """样例得分不按高低重排，区间属于这一行的答卷。脚注要随实际运行参数变化。"""
    r = single_result()
    r = replace(
        r,
        software={"splitfate": "1.2.3"},
        settings={**r.settings, "seed": 123, "draws": 5000},
    )
    page = render(RULES, r, "zh", 80, False)
    assert "60 个起点，每个起点 2 份结局，共 120 份" in page and r.bench.shared in page
    assert "40.6" in page and "[20.0, 59.1]" in page
    a, b, c = _bars(page)
    assert "logistic" in a and "20.8" in a and "[14.6, 25.0]" in a and a.endswith("19.8")
    assert "forest" in b and "32.7" in b and b.endswith("7.9")
    assert "跟着试抽猜" in c and "35.7" in c and c.endswith("4.9")
    assert "起点决定不了 59.4" in page and "分支内混合 39.6" in page and "分支间差异 19.8" in page
    assert "4.2  [3.1, 5.4]" in page and "提醒" not in page
    assert "splitfate 1.2.3  种子 123  抽样 5000 次" in page.splitlines()[-1]
    wide = _bars(render(RULES, r, "zh", 120, False))[0]
    assert wide.count("█") > a.count("█")
    # 区间端点占一格。得分尾端的细分块仍与真实分数相符。
    bar = _BAR.search(a).group()
    length = round(0.208 * 8 * len(bar))
    assert bar[length // 8] == " ▏▎▍▌▋▊▉"[length % 8]
    assert "├" in bar and "┤" in bar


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
    assert max(_width(line) for line in error.split("\r\x1b[2K")) < 80


def test_time_scope_and_codes() -> None:
    """相同结论只出现一次，时间范围不得跨过例外。答卷序号必须能回查到名字。"""
    result = _eleven()
    page = render(RULES, result, "zh", 60, False)
    assert "时刻 0 至 6, 9 至 15" in page and "时刻 7.5  全部答卷" in page
    assert page.count("得分超过了起点上限") == 1
    assert page.count("各分支的条件可能不同") == 1
    assert "所有时刻" in page and "训练量" not in page
    for i, name in enumerate(result.timepoints[0].entries, 1):
        assert f"[{i}] {name}" in page
    exceptional = _bars(page)[5]
    assert "-39.5" in exceptional and "[-60.0, -19.7]" in exceptional
    assert "-4.6" in exceptional and "█" not in exceptional


def test_scores_on_both_sides_of_scale() -> None:
    """越界分数不能截断，微小的差距和其他数值一样只显示一位小数。"""
    result = single_result()
    p = result.timepoints[0]
    ceiling = Interval(0.5, 0.4, 0.6, 0.05)
    entries = {
        name: replace(
            p.entries["logistic"],
            score=Interval(v, v - 0.1, v + 0.1, 0.05),
            missed=replace(ceiling, estimate=0.5 - v),
        )
        for name, v in [("high", 1.25), ("low", -0.25), ("narrow", 0.49999)]
    }
    p = replace(p, entries=entries, ceiling=ceiling)
    page = render(RULES, replace(result, timepoints=(p,)), "en", 80, False)
    high, low, narrow = _bars(page)
    assert "125.0" in high and "135.0" in high and high.endswith("-75.0")
    assert "-25.0" in low and "█" not in low
    assert narrow.endswith(" 0.0") and "clipped" in page
    negative = multi_result().timepoints[-1]
    page = render(RULES, replace(result, timepoints=(negative,)), "zh", 80, False)
    assert "139.5" in page and "-39.5" in page and "-43.9" in page


def test_timeline_rounding() -> None:
    """四舍五入到零时清除负号，接近百分之百和略低于零的值也使用相同精度。"""
    result = multi_result()
    point, other = result.timepoints
    entries = {
        name: replace(entry, score=replace(entry.score, estimate=value))
        for (name, entry), value in zip(
            point.entries.items(), [0.00019, -0.00011, 1.00004], strict=True
        )
    }
    page = render(
        RULES, replace(result, timepoints=(replace(point, entries=entries), other)), "zh", 80, False
    )
    assert _bars(page)[0].split()[-3:] == ["0.0", "0.0", "100.0"]


def test_ceiling_only_and_unequal_branches() -> None:
    """一组有三份结局时总数随之改变，没有答卷不能推荐模型或打印空表。"""
    result = single_result()
    p = result.timepoints[0]
    g = p.groups[0]
    groups = (replace(g, branches={**g.branches, "C": (1.0, 0.0)}), *p.groups[1:])
    p = replace(p, entries={}, groups=groups, warnings=("weighted",), undecided_parts=None)
    page = render(RULES, replace(result, timepoints=(p,)), "zh", 80, False)
    assert "2-3 份结局，共 121 份" in page
    assert "起点上限" in page and "没有提交答卷" in page and "权重" in page
    assert not _bars(page) and "训练量" not in page and "分支内混合" not in page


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
    assert len({row.split()[0] for row in _bars(plain)}) == 3
    assert all(_width(line) <= 80 for line in plain.splitlines())
    assert _STYLE.sub("", render(RULES, r, "zh", 80, True)) == plain
    monkeypatch.setenv("NO_COLOR", "1")
    assert render(RULES, r, "zh", 80, True) == plain


def test_ascii_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """模拟只能写单字节字符的管道。方块、中文输入和样式都不能妨碍重定向。"""
    result = single_result()
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(encoding="ascii"))
    page = render(RULES, result, "zh", 80, False)
    assert page.isascii() and "\x1b" not in page
    assert "Ceiling" in page and "35.7" in page and "##" in page and "==" in page


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_wording_agrees_with_web(lang: Language) -> None:
    """两种排版逐条核对结论、警告和学习涨幅，换行和 HTML 标记以外不得改写。"""
    r = multi_result()
    a, b = r.timepoints
    codes: tuple[WarningCode, ...] = (
        "few_groups",
        "weighted",
        "few_replicates",
        "branch_order_unchecked",
        "branch_order_suspect",
    )
    entries = {**a.entries, "forest": replace(a.entries["forest"], conclusion="no_evidence")}
    r = replace(r, timepoints=(replace(a, entries=entries, warnings=codes), b))
    web = report.render(RULES, r, lang)
    plain = "".join(render(RULES, r, lang, 80, False).split())
    zh = lang == "zh"
    messages = [
        *(wording.conclusion(e.conclusion, zh) for p in r.timepoints for e in p.entries.values()),
        *(wording.warning(c, zh) for c in codes),
        wording.gain_note(True, zh),
        wording.gain_note(False, zh),
    ]
    for message in messages:
        assert message in web and "".join(message.split()) in plain


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_score_guide_and_negative_between(lang: Language) -> None:
    """读者先看到统一的评分口径。抽样算出负的分支差异时，两处都要说明含义。"""
    r = single_result()
    point = r.timepoints[0]
    parts = point.undecided_parts
    point = replace(point, undecided_parts=replace(parts, between=Interval(-0.017, -0.1, 0.1, 0.1)))
    result = replace(r, timepoints=(point,))
    web = report.render(RULES, result, lang)
    page = render(RULES, result, lang, 80, False)
    for clue in (
        ("命中率", "没有测出稳定的分支间差异")
        if lang == "zh"
        else ("reduce prediction error", "accuracy", "no clear difference between branches")
    ):
        assert clue in web and clue.replace(" ", "") in "".join(page.split())
    assert "-1.7" in web and "-1.7" in page
    assert "No additional warnings." not in page


@pytest.mark.parametrize(
    ("lang", "definition"),
    [("zh", "指起点完全相同时结局仍可能有的差异"), ("en", "variation that can remain")],
)
def test_uncertainty_when_start_determines_everything(lang: Language, definition: str) -> None:
    """上限是满分时仍可解释“起点决定不了”的含义，不能断言一定存在这种差异。"""
    bench = load_bench(Path(__file__).parent / "data/hand/bench.toml")
    outcomes = {"group": list("aabb"), "branch": list("1212"), "outcome": list("xxyy")}
    result = run(replace(bench, outcomes=outcomes))
    assert result.ceiling.estimate == 1
    assert definition in report.render(RULES, result, lang)
    assert "".join(definition.split()) in "".join(render(RULES, result, lang, 60, False).split())


@pytest.mark.parametrize(
    ("lang", "detail"), [("zh", "不必与上面的总数相等"), ("en", "may differ from the total above")]
)
def test_breakdown_explains_different_groups(lang: Language, detail: str) -> None:
    """拆分会另外筛选有重复记录的组，不能要求它们的和等于主表总分。"""
    page = render(RULES, single_result(), lang, 80, False)
    assert "".join(detail.split()) in "".join(page.split())


@pytest.mark.parametrize(
    ("value", "negative"), [(-1e-9, False), (-2.22e-16, False), (-1.01e-9, True)]
)
def test_zero_tolerance_in_notes(value: float, negative: bool) -> None:
    """终端和网页只为超出判词容差的负上限解释原因，零附近不提示截断或零线。"""
    r = single_result()
    p = r.timepoints[0]
    zero = Interval(0, 0, 0, 0)
    limit = Interval(value, value, value, 0)
    entry = replace(p.entries["forest"], score=zero, missed=limit, conclusion="no_evidence")
    p = replace(
        p, ceiling=limit, entries={"forest": entry}, undecided=replace(zero, estimate=1 - value)
    )
    for times in [(p,), (replace(p, time=1), replace(p, time=2))]:
        result = replace(r, timepoints=times)
        page = render(RULES, result, "zh", 80, False)
        web = report.render(RULES, result, "zh")
        assert ("图形只画" in page) == negative
        assert ("上限为负" in page) == negative
        assert ("上限为负" in web) == negative
        assert ("竖线表示零分" in web) == negative
        if len(times) > 1:
            assert ("上限低于零" in web) == negative
        assert result.timepoints[0].ceiling.estimate == value


@pytest.mark.parametrize(("lang", "note"), [("zh", "未核验"), ("en", "unverified")])
def test_one_prediction_source_line(lang: Language, note: str) -> None:
    """多时刻和多份外来答卷共用一行来源说明，只交模型时这一行消失。"""
    r = multi_result()
    for external in (True, False):
        times = []
        for p in r.timepoints:
            entries = {"forest": p.entries["forest"]}
            if external:
                entries.update(dict.fromkeys(["trial", "other"], p.entries["跟着试抽猜"]))
            times.append(replace(p, entries=entries))
        text = render(RULES, replace(r, timepoints=tuple(times)), lang, 60, False)
        lines = [line for line in text.splitlines() if note in line]
        assert len(lines) == int(external)
        if external:
            assert "trial" in lines[0] and "other" in lines[0] and "forest" not in lines[0]
            assert ("预测表" if lang == "zh" else "table") in lines[0].lower()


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
        assert all(_width(line) <= 60 for line in lines)


@pytest.mark.parametrize(
    ("lang", "guide", "label"),
    [("zh", "每次都猜平均值", "通常差多少（s）"), ("en", "Guessing the mean", "Typical error (s)")],
)
def test_numeric_reports(
    lang: Language, guide: str, label: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """按手算值核对单位、误差的顺序和中英文说明。窄屏和非 UTF-8 管道也应保留每个数字。"""
    folder = Path(__file__).parent / "data" / "numeric"
    bench = replace(load_bench(folder / "bench.toml"), observations=None, unit="s")
    result = run(bench, predictions={"fixed": folder / "predictions.csv"})
    web = report.render(RULES, result, lang)
    page = render(RULES, result, lang, 80, False)
    line = next(line for line in page.splitlines() if label in line)
    for content in (line, web.split(label)[1]):
        assert content.index("2.52") < content.index("fixed 2.24") < content.index("1.41")
    for content in (page, web):
        assert guide in content
        assert ("再开平方" if lang == "zh" else "square root") in content
        assert ("结局类别" if lang == "zh" else "Hit rate") not in content
    narrow = render(RULES, result, lang, 38, False)
    assert all(_width(line) <= 38 for line in narrow.splitlines())
    assert "fixed 2.24" in narrow and "1.41" in narrow
    # 单位很长时标题独占一行，数字紧跟在下面，中间不能出现空行。
    long = replace(result, bench=replace(result.bench, unit="mg per kg of body weight per day"))
    rows = [row.strip() for row in render(RULES, long, lang, 60, False).splitlines()]
    start = next(i for i, row in enumerate(rows) if row.endswith(("per day）", "per day)")))
    assert "2.52" in rows[start + 1] and "fixed 2.24" in rows[start + 1]
    attack = replace(result, bench=replace(result.bench, unit="<em>秒</em>"))
    html = report.render(RULES, attack, lang)
    assert "&lt;em&gt;秒&lt;/em&gt;" in html and "<em>秒</em>" not in html
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(encoding="ascii"))
    ascii_page = render(RULES, result, lang, 80, False)
    assert ascii_page.isascii() and "Typical error (s)" in ascii_page and "2.52" in ascii_page


def test_numeric_multi_time_and_ceiling_only() -> None:
    """多时刻终端只列分数，网页各时刻和结果对象保留两种参照误差，即使没有答卷。"""
    bench = load_bench(Path(__file__).parent / "data" / "numeric" / "bench.toml")
    outcomes = {
        "group": list("aabbaabb"),
        "branch": list("AB" * 4),
        "value": [2, 4, 3, 5, 4, 8, 6, 10],
        "time": [1] * 4 + [2] * 4,
    }
    result = run(replace(bench, observations=None, outcomes=outcomes))
    a, b = result.timepoints
    assert b.typical_errors.full_start == 2 * a.typical_errors.full_start
    assert "通常差多少" not in render(RULES, result, "zh", 80, False)
    assert report.render(RULES, result, "zh").count("通常差多少") == 2
    assert "通常差多少" in render(RULES, replace(result, timepoints=(a,)), "zh", 80, False)


def test_bench_controls_and_tracks() -> None:
    """两张通用表也能显示逐类上限和对照。只有确有晚期来源时才解释细胞及其赛道。"""
    ordinary = single_result()
    page = render(RULES, ordinary, "zh", 80, False)
    assert "细胞" not in page and "克隆" not in page
    assert page.index("█") < page.index("每种类型") < page.index("打乱组号")
    assert "扣除环境差异后的上限" in page and "0.50%" in page
    result = study_result().questions[0].result
    point = result.timepoints[0]
    entries = {**point.entries, "提交方法": replace(point.entries["walk"], source="fates")}
    page = render(
        RULES, replace(result, timepoints=(replace(point, entries=entries),)), "zh", 80, False
    )
    assert (
        page.index("只学早期细胞")
        < page.index("logistic")
        < page.index("看得到晚期细胞")
        < page.index("提交方法")
    )
    assert "程序无法核验是否用过带条码的晚期细胞" in "".join(page.split())
    assert len(_bars(page)) == 5 and "-14.8  [-22.0, -8.0]" in page
