"""检查网页章节的转义、投影内容和可信脚本摘要。"""

import re
from base64 import b64encode
from dataclasses import replace
from hashlib import sha256
from html import escape
from html.parser import HTMLParser

import pytest

from splitfate.report.html import render
from splitfate.scoring.rules import RULES
from splitfate.types import InputFile, Language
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
