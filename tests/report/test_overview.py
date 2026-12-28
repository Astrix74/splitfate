"""按读者看到的整份研究检查总表、体检、两条赛道、分层和条件对照。"""

import re
import sys
from dataclasses import replace
from types import SimpleNamespace
from unicodedata import category, east_asian_width

import pytest

from splitfate.report.overview import render, render_checks
from splitfate.scoring.rules import RULES
from splitfate.types import Check, ConditionPair, Language, Variant
from tests.data.samples import large_study_result, study_result

_STYLE = re.compile(r"\x1b\[(?:0|1|2|3[0-7])m")


def _width(line: str) -> int:
    """独立按字符占用的终端列数检查缩进、表头和数据。"""
    return sum(1 + (east_asian_width(c) in "WF") for c in line if category(c) not in ("Mn", "Me"))


@pytest.mark.parametrize("width", [80, 100, 140])
@pytest.mark.parametrize("lang", ["zh", "en"])
@pytest.mark.parametrize("encoding", ["utf-8", "ascii"])
def test_large_study_width(
    width: int, lang: Language, encoding: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """中英文名称混排后仍可按列读。去掉颜色应逐字相同，窄屏不能折断成绩条。"""
    study = large_study_result()
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(encoding=encoding))
    page = render(RULES, study, lang, width, False)
    color = render(RULES, study, lang, width, True)
    assert "\x1b[" in color and _STYLE.sub("", color) == page
    assert page.isascii() == (encoding == "ascii")
    assert all(_width(line) <= width and line == line.rstrip() for line in page.splitlines())
    bars = [line for line in page.splitlines() if re.search(r"[█▒·▏▎▍▌▋▊▉├┤│#=.]{8,}", line)]
    assert len(bars) == 36
    assert len({_width(line) for line in bars}) == 1
    assert len({_width(re.split(r"[█▒·▏▎▍▌▋▊▉├┤│#=.]{8,}", line)[0]) for line in bars}) == 1
    if encoding == "utf-8":
        rows = [line for line in page.splitlines() if "类型-" in line]
        assert len(rows) == 60
        assert "类型-10" in rows[0] and "forest" in rows[0]
        assert "类型-01" in rows[9] and "walk_fit" in rows[9]
        assert len({_width(line) for line in rows}) == 1
    monkeypatch.setenv("NO_COLOR", "1")
    assert render(RULES, study, lang, width, True) == page


def test_order_and_values() -> None:
    """读表从总数和主上限到答卷、分层与对照。各自的上限不能混用，拆分后行列仍要对应。"""
    study = study_result()
    page = render(RULES, study, "zh", 80, False)
    order = [
        "数据体检",
        "题目",
        "最高得分",
        "只看第 2 天",
        "起点上限  40.6",
        "只学早期细胞",
        "█",
        "看得到晚期细胞",
        "每种类型",
        "训练量从",
        "早期细胞数",
        "其余差距未能归因",
        "换一种筛法",
        "扣除环境差异后的上限",
        "打乱克隆",
        "其他分层",
        "条件对照 · 一致程度",
        "study.json",
    ]
    offsets = [page.index(item) for item in order]
    assert offsets == sorted(offsets)
    assert "35.7  walk_fit" in page and "40.1  [19.7, 59.6]" in page
    assert "训练组校准" in page and "打乱克隆 200 次" in page
    assert "标准差 10.9" in page and "0.50%" in page
    assert "同一条件的不同重复" in page and "— 11 个" in page
    assert "标准    40.1     40.6" in page and "加因子  40.6" in page
    assert "result.json" not in page and page.count("splitfate ") == 1
    assert "groups-fate.csv" in page and "groups-conditions" not in page
    assert re.search(r"培养条件\s+见条件对照\s+-\s+-", page)
    assert "各类上限按份额加权平均，就是总上限，得分也是这样。" in page
    assert re.search(r"logistic +参照 +-14.8", page)
    assert re.search(r"walk_fit +14.8 .* +参照", page)
    early = page.split("早期细胞数")[2].split("其余差距")[0]
    assert "19.8" in early and "20.8" not in early and "12" in early
    assert all(_width(line) <= 80 for line in page.splitlines())


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_condition_overview_and_headers(lang: Language) -> None:
    """两道条件题都进入总表。多词表头按空格折行，过长且前缀相同的单词仍能辨认。"""
    study = study_result()
    compare = study.questions[1]
    labels = ["Epo", "full cocktail", "longcondition" * 3 + "A", "longcondition" * 3 + "B", "SCF"]
    pairs = tuple(ConditionPair(a, a, 11, None) for a in labels)
    questions = tuple(
        replace(compare, name=f"改变培养条件，第 {d} 天", key=f"day{d}", conditions=pairs)
        for d in (4, 6)
    )
    checks = tuple(replace(study.checks[-1], question=q.key) for q in questions)
    page = render(RULES, replace(study, questions=questions, checks=checks), lang, 80, False)
    summary = page.split("1 / 2")[0]
    for q in questions:
        assert summary.count(q.name) == 2 and q.key not in summary
    assert summary.count("见条件对照" if lang == "zh" else "See condition comparison") == 2
    assert "groups-" not in page and "study.json" in page
    assert re.search(r"full .*\n +cocktail", page)
    assert "full…" not in page and "…3" in page and "…4" in page
    assert all(label in page.split("— 11")[-1] for label in labels[2:4])
    assert all(_width(line) <= 80 for line in page.splitlines())


def test_long_check_name_and_missing_ceilings() -> None:
    """长题名在体检里完整换行。样本太少与满 20 组仍无变异要分开说明。"""
    study = study_result()
    fate = replace(
        study.questions[0],
        name="成熟血细胞的类型" * 8,
        variants=(Variant("min2", 19, None), Variant("split_batch", 20, None)),
    )
    point = fate.result.timepoints[0]
    point = replace(point, by_class=point.by_class[:1], rare_classes=point.classes[1:])
    fate = replace(fate, result=replace(fate.result, timepoints=(point,)))
    page = render(
        RULES, replace(study, questions=(fate,), checks=study.checks[:-1]), "zh", 80, False
    )
    checks = page.split("题目")[0]
    assert fate.name in "".join(checks.split()) and "fate" not in checks
    assert "每个分支至少 2 个细胞" in page and "19 组，不足 20 组，未计算" in page
    assert "20 组，结局没有差异，未计算" in page
    assert "加权平均用的是全部类型" in page
    assert all(_width(line) <= 80 for line in page.splitlines())


def test_condition_labels_stay_distinct_in_ascii(monkeypatch: pytest.MonkeyPatch) -> None:
    """纯英文终端不能直接显示中文条件名，列头和行名须共用能区分两种条件的序号。"""
    study = study_result()
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(encoding="ascii"))
    page = render(RULES, replace(study, questions=study.questions[1:]), "en", 80, False)
    assert page.isascii() and re.search(r"Condition +#1 +#2", page)
    assert re.search(r"#1 +40.1 +40.6", page) and re.search(r"#2 +40.6 +- 11", page)


def test_check_stop_and_acceptance() -> None:
    """两种停止均给出异常、可能原因和回查步骤。放行一项不应掩盖另一项。"""
    checks = (
        Check("similarity", "stop", day=6, values={"pairs": 120, "probability": 0.501, "p": 0.49}),
        Check("libraries", "warn", names=("D6-1", "D6-3")),
        Check("collisions", "stop", question="fate", values={"phi": 0.37}),
    )
    study = replace(study_result(), checks=checks, questions=())
    for lang in ("zh", "en"):
        page = render(RULES, study, lang, 80, False)
        summary = render_checks(checks, {}, lang, 80, False)
        assert page.endswith(summary) and "study.json" not in page
        assert "50.1%" in page and "49.00%" in page and "37.0%" in page
        assert "D6-1, D6-3" in page and "batch" in page
        assert all(_width(line) <= 80 for line in page.splitlines())
        accepted = render_checks(checks, {"similarity": "Matched original IDs"}, lang, 80, False)
        assert accepted.count("Matched original IDs") == 1
        if lang == "zh":
            assert all(word in page for word in ("错行", "细胞编号", "原始条码", "串样", "独立加"))
            assert "已放行" in accepted and accepted.count("停止") == 1
        else:
            assert "cell ID" in page and "independently" in page
            assert "Accepted" in accepted and accepted.count("Stop") == 1


def test_skips_and_untrusted_text() -> None:
    """数据缺失与通过分开，过滤文库名和放行理由中的控制字符，宽度包括续行。"""
    payload = "\x1b[31m\x1b]0;hidden\x07\n\r" + "文库" * 70
    checks = (
        Check("similarity", "skip", day=2, values={"pairs": 245, "same_type": 0.98}),
        Check("libraries", "warn", names=(payload,)),
        Check("collisions", "skip", question="first"),
        Check("collisions", "skip", question="second", values={"rate": 0, "overlap": 0}),
    )
    page = render_checks(checks, {"similarity": payload}, "zh", 80, False)
    assert "98.0%" in page and page.count("未检查") == 3
    assert "独立批次" in page and "没有同名克隆" in page
    assert "hidden" not in page and "\x1b" not in page
    assert all(_width(line) <= 80 for line in page.splitlines())


def test_only_ceiling_and_rare_classes() -> None:
    """只有上限时不推荐答卷。未达到门槛的类型只列一次名称，不假装得了零分。"""
    study = study_result()
    fate = study.questions[0]
    result = fate.result
    point = result.timepoints[0]
    point = replace(
        point, entries={}, by_class=(), rare_classes=point.classes, adjusted=None, shuffled=None
    )
    fate = replace(fate, result=replace(result, timepoints=(point,)), strata=(), variants=())
    page = render(RULES, replace(study, questions=(fate,)), "zh", 80, False)
    assert "起点上限" in page and "不足 20 组的类型" in page and page.count("粒细胞") == 1
    for absent in (
        "最高得分",
        "差距从哪里来",
        "打乱克隆",
        "换一种筛法",
        "扣除环境",
        "每份答卷",
        "只学早期",
    ):
        assert absent not in page
