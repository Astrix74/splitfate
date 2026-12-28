"""从完整成绩单核对阅读顺序、结论、可选内容和不可信输入的处理，测试只用本地样例。"""

import re
from dataclasses import replace
from pathlib import Path

import pytest

from splitfate import save
from splitfate.report import overview, terminal, wording
from splitfate.report.html import render
from splitfate.scoring.rules import RULES
from splitfate.types import Check, Interval, Language
from tests.data.samples import single_result, study_result


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_excessive_collisions(lang: Language, tmp_path: Path) -> None:
    """撞车近似失效时两端都只说超过 100%，仍可在汇总里查到原值。"""
    study = study_result()
    check = Check("collisions", "stop", question="fate", values={"phi": 1.75})
    study = replace(study, checks=(check,), accepted={"collisions": "checked"})
    save(study, tmp_path, html=True, lang=lang)
    assert '"phi": 1.75' in (tmp_path / "study.json").read_text()
    for page in (
        overview.render(RULES, study, lang, 160, False),
        (tmp_path / "report.html").read_text(),
    ):
        assert "175.0%" not in page and "batch" in page
        assert (
            "估计超过 100%，同名克隆大多来自不同祖先" if lang == "zh" else "exceeds 100%"
        ) in page
    exact = replace(check, values={"phi": 1.0})
    assert "100.0%" in overview.render_checks([exact], {}, lang, 160, False)


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_sparse_class_warning(lang: Language) -> None:
    """逐类表只提醒已显示数字又不足五分之一的类型，组数不足 20 的另列，名称须转义。"""
    result = single_result()
    base = result
    for total, count, warn in (
        (100, 20, False),
        (101, 20, True),
        (250, 49, True),
        (300, 50, False),
    ):
        first, second = base.by_class
        point = replace(
            base,
            counts=replace(base.counts, graded=total),
            by_class=(replace(first, name="A<B", groups=count), replace(second, groups=total)),
            rare_classes=("Other",),
        )
        changed = point
        phrase = "误差范围可能过窄" if lang == "zh" else "intervals may be too narrow"
        for page, name in [
            (terminal.render(RULES, changed, lang, 140, False), "A<B"),
            (render(RULES, changed, lang), "A&lt;B"),
        ]:
            assert (phrase in page) == warn
            assert page.count(name) == 1 + int(warn)
            assert page.count("Other") == 1


def test_single_report_in_reading_order() -> None:
    """首句说出最高分答卷，条形图仍按交卷顺序列全，基准不能跟着最高分变。"""
    result = single_result()
    page = render(RULES, result, "zh")
    assert page.index(result.bench.question) < page.index("「跟着试抽猜」得分最高")
    assert (
        page.index("起点上限")
        < page.index("40.6")
        < page.index("35.7")
        < page.index(result.bench.shared)
    )
    assert re.findall(r'<div class="entry" data-entry="([^"]+)"', page) == [
        "logistic",
        "forest",
        "跟着试抽猜",
    ]
    assert "以第一份答卷「logistic」为基准" in page
    assert "14.8 <small>[8.0, 22.0]" in page and "80.0%" in page
    assert "提交者声明" not in page and "训练过程由提交者负责" in page and "没有核验" in page
    assert "不含重新训练" in page and "样本很少" in page
    assert "主表用 1 轮" in page and "曲线每档用 3 轮" in page
    assert "起点里还有信息没有预测到" in page and "得分已经接近起点上限" in page
    assert "增加训练数据仍在提高得分" in page
    assert "换模型或加数据也未必补得上" in page
    assert page.count('class="chart"') == 1
    sections = [
        "各方法离上限还有多远",
        "<h2>起点上限</h2>",
        "共同条件",
        "同一起点的两份结局",
        "各份答卷的成绩",
        "增加训练数据有用吗",
        "每种类型",
        "与基准的比较",
        "分支内混合",
        "最值得看的 10 组",
        "这些数字不能说明什么",
        "计算设置与数据指纹",
    ]
    assert [page.index(s) for s in sections] == sorted(page.index(s) for s in sections)
    assert '<section data-slide="overview"' not in page
    assert '<details class="settings"><summary>' in page and result.inputs[0].sha256 in page
    assert (
        result.bench.same_start in page
        and result.bench.source in page
        and result.bench.license in page
    )


def test_study_overview_and_reading_order() -> None:
    """多题总览复用阅读页的链接，单题从问题开始。英文阅读也先看得分，再看上限与分支。"""
    study = study_result()
    page = render(RULES, study, "en")
    assert page.count('<section data-slide="overview"') == 1
    assert page.index('<section data-slide="overview"') < page.index('data-slide="question"')
    assert (
        page.index("How close does each method get to the ceiling?")
        < page.index("Shared conditions")
        < page.index("Two outcomes from the same start")
    )
    assert 'id="overview"' in page and "<kbd>O</kbd>" in page
    one = render(RULES, replace(study, questions=study.questions[:1]), "en")
    assert '<section data-slide="overview"' not in one and 'id="overview"' not in one


def test_no_submissions_or_breakdown() -> None:
    """没有答卷时仍可读上限，缺观测组的补充上限和跳过拆分的原因不能丢失。"""
    result = single_result()
    p = result
    p = replace(
        p,
        entries={},
        undecided_parts=None,
        counts=replace(p.counts, pairs=82, unobserved_pairs=22),
        all_pairs_ceiling=Interval(0.555, 0.3, 0.7, 0.1),
        warnings=("weighted", "branch_order_unchecked"),
    )
    page = render(RULES, p, "zh")
    assert "没有答卷" in page and "全部成对组 (82)" in page and "55.5" in page and "40.6" in page
    assert "权重" in page and "没有检查各分支" in page
    assert "分支内混合" not in page and "<article>" not in page and "每种类型" in page
    assert "最高得分" not in page and "blue" in page and "red" in page
    assert "还没预测到" not in page and "最值得看的" not in page


def test_conclusion_and_gain_use_different_rules() -> None:
    """采用判卷给出的结论，涨幅则要求下限严格大于零，不能只看点估计。"""
    result = single_result()
    p = result
    e = p.entries["logistic"]
    assert e.learning_curve is not None
    curve = replace(e.learning_curve, gain=Interval(0.03, 0, 0.06, 0.01))
    p = replace(
        p,
        entries={
            "logistic": replace(e, learning_curve=curve, source="model", conclusion="no_evidence")
        },
        warnings=("branch_order_suspect", "few_replicates", "few_groups"),
        undecided_parts=None,
    )
    result = p
    page = render(RULES, result, "zh")
    assert "没有证据表明起点能决定结局" in page and "提交的模型" in page
    assert "这次没有测出涨幅" in page and "增加训练数据仍在提高得分" not in page
    assert "各分支的条件可能不同" in page and "无法拆分" in page and "评估组不足" in page
    assert "换模型或加数据也未必补得上" in page
    english = render(RULES, result, "en")
    assert "no clear evidence" in english and "Conditions may differ" in english


def test_clues_are_ranked_per_entry() -> None:
    """倒序输入大量并列组，并让不同答卷各有一个高分组，检查截取前十和编号排序。"""
    result = single_result()
    p = result
    groups = []
    for group in reversed(p.groups):
        clues = {name: 0.0 for name in p.entries}
        clues["forest"] = float(group.group == "bag59")
        clues["logistic"] = float(group.group == "bag60")
        groups.append(replace(group, clues=clues))
    page = render(RULES, replace(p, groups=tuple(groups)), "zh")
    ids = re.findall(r'<th scope="row">(bag\d+)', page)
    first = [f"bag{i:02}" for i in range(1, 11)]
    assert ids == ["bag60", *first[:9], "bag59", *first[:9], *first]


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_shared_conclusion_and_tied_scores(lang: Language) -> None:
    """相同结论只在摘要说一次。另交与基准相同的答卷仍显示实际零分差。"""
    result = single_result()
    point = result
    baseline = point.entries["logistic"]
    entries = {"logistic": baseline, "forest": baseline}
    point = replace(point, entries=entries, by_class=point.by_class[:1], rare_classes=("red",))
    page = render(RULES, point, lang)
    zh = lang == "zh"
    common = wording.conclusion(baseline.conclusion, zh)
    assert page.count(common) == 1 and common in page.split("<article>")[0]
    assert ("全部答卷" if zh else "All entries") in page.split("<article>")[0]
    assert page.count(">参照<" if zh else ">reference<") == 1
    assert "0.0 <small>[0.0, 0.0]" in page
    assert ("加权平均用的是全部类型" if zh else "all classes") in page
