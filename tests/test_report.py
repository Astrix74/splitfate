"""从完整成绩单核对阅读顺序、结论、可选内容和不可信输入的处理，测试只用本地样例。"""

import re
from base64 import b64encode
from dataclasses import replace
from hashlib import sha256
from html import escape
from html.parser import HTMLParser
from pathlib import Path

import pytest

from splitfate import save
from splitfate.report import overview, terminal, wording
from splitfate.report.html import render
from splitfate.scoring.rules import RULES
from splitfate.types import Check, InputFile, Interval, Language
from tests.data.samples import multi_result, single_result, study_result


class _OfflinePage(HTMLParser):
    """按浏览器会读到的标签检查可执行内容、外部资源和对输入的转义。"""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """普通文本即使含有标签片段，也不能变成额外的元素或事件属性。"""
        assert tag not in {"img", "link", "iframe", "object", "embed", "audio", "video"}
        if tag == "script":
            assert not attrs
        for attr, value in attrs:
            if attr == "href":
                assert tag == "a" and value and re.fullmatch(r"#(?:top|q[0-9]+)", value)
                continue
            assert not attr.startswith("on") and attr not in {"href", "src", "srcset"}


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
    base = result.timepoints[0]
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
        changed = replace(result, timepoints=(point,))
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


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_multiple_times_and_save(tmp_path: Path, lang: Language) -> None:
    """两个时刻先给曲线，异常时刻保留负数和排查提示。直接渲染与重新计算后保存必须相同。"""
    page = render(RULES, multi_result(), lang)
    save(multi_result(), tmp_path, html=True, lang=lang)
    assert (tmp_path / "report.html").read_bytes() == page.encode()
    assert f'<html lang="{lang}">' in page and "40.6 → -39.5" in page
    assert page.index('class="chart"') < page.index('<details class="time">')
    assert (
        page.index('class="chart"')
        < page.index('<section data-slide="ceiling"')
        < page.index('<section data-slide="pairs"')
    )
    assert page.count('<details class="time">') == 2
    assert page.count("<article>") == 6
    assert "-4.6" in page and "139.5" in page
    if lang == "zh":
        assert "得分超过了起点上限" in page and "这次没有测出涨幅" in page
        assert "模型是否见过答案" in page and "各分支的条件是否相同" in page
    else:
        assert (
            "The score exceeds the estimated ceiling" in page and "More data may still help" in page
        )
        assert "We could not detect a gain" in page and "Scores by entry" in page


def test_time_headings_with_ignored_groups() -> None:
    """前一时刻忽略的预测表名字不能覆盖下一时刻的组数标题。"""
    result = multi_result()
    first, last = result.timepoints
    first = replace(first, counts=replace(first.counts, ignored_predictions={"skipped": 3}))
    page = render(RULES, replace(result, timepoints=(first, last)), "zh")
    assert "忽略的预测组 · skipped" in page and "<h3>各类组数 · 时刻 1.5</h3>" in page


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_endpoint_estimates_and_group_ids(lang: Language) -> None:
    """首尾只列估计值。组数相等但有一个编号变化时也应提醒，改变组的排列则不用。"""
    result = multi_result()
    first, last = result.timepoints
    for changed in (False, True):
        groups = list(reversed(last.groups))
        if changed:
            groups[0] = replace(groups[0], group="other")
        times = (first, replace(last, groups=tuple(groups)))
        page = render(RULES, replace(result, timepoints=times), lang)
        lead = page.split('<p class="lead">')[1].split("</p>")[0]
        if lang == "zh":
            assert lead.startswith("时刻 0 的起点上限估计为 40.6 分，时刻 1.5 为 -39.5 分。")
            assert ("评估组不完全相同" in lead) == changed
        else:
            assert lead.startswith("The estimated ceiling is 40.6 at time 0 and -39.5 at time 1.5.")
            assert ("different sets of groups" in lead) == changed


def test_eleven_times_and_no_learning() -> None:
    """按演示规模检查折叠层级，关闭学习曲线不能删掉任一答卷的时序线或明细。"""
    result = single_result()
    p = result.timepoints[0]
    entries = {name: replace(e, learning_curve=None) for name, e in p.entries.items()}
    times = tuple(replace(p, time=i * 1.5, entries=entries) for i in range(11))
    page = render(RULES, replace(result, timepoints=times), "en")
    assert page.count('<details class="time">') == 11
    assert page.count("<polyline ") == 4 and page.count("<article>") == 33
    assert "Time 0 → Time 15" in page and "Time 13.5" in page
    assert "Scores by training size" not in page
    assert not re.search(r"<details[^>]*\bopen\b", page)


def test_no_submissions_or_breakdown() -> None:
    """没有答卷时仍可读上限，缺观测组的补充上限和跳过拆分的原因不能丢失。"""
    result = single_result()
    p = result.timepoints[0]
    p = replace(
        p,
        entries={},
        undecided_parts=None,
        counts=replace(p.counts, pairs=82, unobserved_pairs=22),
        all_pairs_ceiling=Interval(0.555, 0.3, 0.7, 0.1),
        warnings=("weighted", "branch_order_unchecked"),
    )
    page = render(RULES, replace(result, timepoints=(p,)), "zh")
    assert "没有答卷" in page and "全部成对组 (82)" in page and "55.5" in page and "40.6" in page
    assert "权重" in page and "没有检查各分支" in page
    assert "分支内混合" not in page and "<article>" not in page and "每种类型" in page
    assert "最高得分" not in page and "blue" in page and "red" in page
    assert "还没预测到" not in page and "最值得看的" not in page


def test_conclusion_and_gain_use_different_rules() -> None:
    """采用判卷给出的结论，涨幅则要求下限严格大于零，不能只看点估计。"""
    result = single_result()
    p = result.timepoints[0]
    e = p.entries["logistic"]
    assert e.learning_curve is not None
    curve = replace(e.learning_curve, gain=Interval(0.03, 0, 0.06, 0.01))
    p = replace(
        p,
        time=0.5,
        entries={
            "logistic": replace(e, learning_curve=curve, source="model", conclusion="no_evidence")
        },
        warnings=("branch_order_suspect", "few_replicates", "few_groups"),
        undecided_parts=None,
    )
    result = replace(result, timepoints=(p,))
    page = render(RULES, result, "zh")
    assert "没有证据表明起点能决定结局" in page and "提交的模型" in page
    assert "这次没有测出涨幅" in page and "增加训练数据仍在提高得分" not in page
    assert "各分支的条件可能不同" in page and "无法拆分" in page and "评估组不足" in page
    assert "时刻 0.5" in page and "换模型或加数据也未必补得上" in page
    english = render(RULES, result, "en")
    assert "no clear evidence" in english and "Conditions may differ" in english


def test_clues_are_ranked_per_entry() -> None:
    """倒序输入大量并列组，并让不同答卷各有一个高分组，检查截取前十和编号排序。"""
    result = single_result()
    p = result.timepoints[0]
    groups = []
    for group in reversed(p.groups):
        clues = {name: 0.0 for name in p.entries}
        clues["forest"] = float(group.group == "bag59")
        clues["logistic"] = float(group.group == "bag60")
        groups.append(replace(group, clues=clues))
    page = render(RULES, replace(result, timepoints=(replace(p, groups=tuple(groups)),)), "zh")
    ids = re.findall(r'<th scope="row">(bag\d+)', page)
    first = [f"bag{i:02}" for i in range(1, 11)]
    assert ids == ["bag60", *first[:9], "bag59", *first[:9], *first]


def test_all_input_surfaces_are_plain_text() -> None:
    """把标签放入试题、答卷、组、分支、类别、文件和复现设置，确保没有请求入口。"""
    result = multi_result()
    payload = '<img src=x onerror="1"> & \''
    bench = replace(
        result.bench,
        name="title" + payload,
        question="question" + payload,
        same_start="start" + payload,
        shared="shared" + payload,
        source="source" + payload,
        license="license" + payload,
    )
    times = []
    name = "answer" + payload
    for p in result.timepoints:
        g = replace(
            p.groups[0],
            group="group" + payload,
            branches={"branch" + payload: (0.75, 0.25)},
            forecasts={name: (0.5, 0.5)},
            clues={name: 1.0},
        )
        times.append(
            replace(
                p,
                groups=(g,),
                classes=("class" + payload, "red"),
                entries={name: p.entries["logistic"]},
                counts=replace(p.counts, ignored_predictions={"ignored" + payload: 3}),
            )
        )
    result = replace(
        result,
        bench=bench,
        inputs=(InputFile("file" + payload, "hash" + payload, 1),),
        settings={"setting" + payload: "value" + payload},
        software={"version" + payload: payload},
        timepoints=tuple(times),
    )
    page = render(RULES, result, "zh")
    _OfflinePage().feed(page)
    assert "default-src 'none'" in page and "@import" not in page and "url(" not in page
    assert payload not in page
    for field in (
        "title",
        "question",
        "start",
        "shared",
        "source",
        "license",
        "answer",
        "group",
        "branch",
        "class",
        "file",
        "hash",
        "setting",
        "value",
        "version",
        "ignored",
    ):
        assert escape(field + payload) in page


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_study_sections(lang: Language) -> None:
    """网页展示本题的体检、赛道、配对比较、分层及参考上限，不混入其他题的撞车结果。"""
    study = study_result()
    fate = study.questions[0]
    page = render(RULES, replace(study, questions=(fate,)), lang)
    _OfflinePage().feed(page)
    assert "2.0%" in page and "假姐妹约占 3.0%" not in page and "pairs  3.0%" not in page
    assert "40.1 <small>[19.7, 59.6]" in page and "0.50%" in page
    assert "-14.8 <small>[-22.0, -8.0]" in page
    assert page.count(">参照<" if lang == "zh" else ">reference<") == 2
    assert ("条码撞车 · 成熟类型" if lang == "zh" else "Barcode collisions · 成熟类型") in page
    assert ("不足 20 组，未计算" if lang == "zh" else "fewer than 20 groups") in page
    assert re.findall(r'<div class="entry" data-entry="([^"]+)"', page) == [
        "logistic",
        "forest",
        "walk",
        "walk_fit",
    ]
    assert page.count('class="track"') == 2
    labels = (
        [
            "数据体检",
            "只看第 2 天",
            "只学早期细胞",
            "看得到晚期细胞",
            "早期细胞数",
            "其余差距未能归因",
            "每种类型",
            "换一种筛法",
            "打乱克隆",
            "其他分层",
        ]
        if lang == "zh"
        else [
            "Data checks",
            "只看第 2 天",
            "Early cells only",
            "Late cells available",
            "Gaps by early cell count",
            "remains unexplained",
            "By class",
            "Alternative filters",
            "Shuffle clones",
            "Other subgroups",
        ]
    )
    positions = [page.index(label) for label in labels]
    assert positions == sorted(positions)


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_shared_conclusion_and_tied_scores(lang: Language) -> None:
    """相同结论只在摘要说一次。另交与基准相同的答卷仍显示实际零分差。"""
    result = single_result()
    point = result.timepoints[0]
    baseline = point.entries["logistic"]
    entries = {"logistic": baseline, "forest": baseline}
    point = replace(point, entries=entries, by_class=point.by_class[:1], rare_classes=("red",))
    page = render(RULES, replace(result, timepoints=(point,)), lang)
    zh = lang == "zh"
    common = wording.conclusion(baseline.conclusion, zh)
    assert page.count(common) == 1 and common in page.split("<article>")[0]
    assert ("全部答卷" if zh else "All entries") in page.split("<article>")[0]
    assert page.count(">参照<" if zh else ">reference<") == 1
    assert "0.0 <small>[0.0, 0.0]" in page
    assert ("加权平均用的是全部类型" if zh else "all classes") in page


def test_conclusions_within_each_time() -> None:
    """首个时刻逐份解释不同结论，第二个时刻才把共同结论放到该时刻的开头。"""
    first, last = render(RULES, multi_result(), "zh").split('<details class="time">')[1:]
    assert all("<p>" in article for article in re.findall("<article>(.*?)</article>", first))
    assert "全部答卷" not in first
    assert "全部答卷" in last.split("<article>")[0]
    assert last.count("得分超过了起点上限") == 1


def test_study_inputs_escaped() -> None:
    """文库名、放行理由、类型、分层的列名与值都只能作为文本出现。"""
    study = study_result()
    question = study.questions[0]
    payload = '<script>alert("x")</script>'
    check = replace(study.checks[2], status="warn", names=("library" + payload,))
    study = replace(study, checks=(check,), accepted={"libraries": "reason" + payload})
    layer = replace(question.strata[-1], column="col" + payload, value="value" + payload)
    point = question.result.timepoints[0]
    item = replace(point.by_class[0], name="type" + payload)
    result = replace(
        question.result,
        timepoints=(replace(point, by_class=(item,), rare_classes=("rare" + payload,)),),
    )
    page = render(
        RULES, replace(study, questions=(replace(question, result=result, strata=(layer,)),)), "zh"
    )
    assert payload not in page
    for label in ["library", "reason", "col", "value", "type", "rare"]:
        assert escape(label + payload) in page
    _OfflinePage().feed(page)


def test_trusted_script_digest() -> None:
    """只放行随包的那一段脚本。数据、题数和语言都不能影响它的内容。"""
    scripts = set()
    for page in (render(RULES, single_result(), "zh"), render(RULES, study_result(), "en")):
        _OfflinePage().feed(page)
        (script,) = re.findall(r"<script>(.*?)</script>", page, re.DOTALL)
        scripts.add(script)
        digest = b64encode(sha256(script.encode()).digest()).decode()
        assert f"script-src 'sha256-{digest}';" in page
        assert "script-src 'unsafe-inline'" not in page
        assert 'data-slide="question"' in page and 'data-slide="scores"' in page
    assert len(scripts) == 1
