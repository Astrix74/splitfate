"""检查图形的几何位置、数字和读屏文本，确保三者始终对应同一份判卷结果。"""

from dataclasses import replace
from xml.etree import ElementTree as ET

import pytest

from splitfate.report import wording
from splitfate.report.figures import line_chart, outcomes, ruler
from splitfate.types import Interval
from tests.data.samples import single_result


def test_shared_interval_format() -> None:
    """终端与网页共用百分制区间，负值舍入为零时不留负号。"""
    assert wording.span(-0.0001, 1.025) == "[0.0, 102.5]"


def test_time_spacing_and_accessible_values() -> None:
    """不等间隔的时间点不能等距画，读屏说明须包含各线名称、时刻及未截断的分数。"""
    chart = ET.fromstring(
        line_chart("A & B", [0, 1, 10], [("上限", [1, 0.8, -0.2]), ("<模型>", [0.8, 0.5, 0])])
    )
    svg = chart.find(".//svg[@role='img']")
    assert svg is not None and svg.findtext("title") == "A & B"
    desc = svg.findtext("desc") or ""
    assert "10: -20.0" in desc and "<模型>" in desc
    a, b = svg.findall("polyline")
    assert a.get("stroke-dasharray") != b.get("stroke-dasharray")
    coords = [tuple(map(float, xy.split(","))) for xy in a.attrib["points"].split()]
    assert [x for x, y in coords] == [0, 10, 100]
    assert 0 <= coords[0][1] < coords[1][1] < coords[2][1] <= 100


def test_flat_learning_curve() -> None:
    """分数完全不涨时，纵轴仍有跨度，训练量仍以百分比标明。"""
    chart = ET.fromstring(line_chart("成绩", [0.75, 1], [("模型", [0, 0])], percent=True))
    assert "75%" in "".join(chart.itertext())
    assert chart.find(".//polyline").attrib["points"] == "0.0,50.0 100.0,50.0"


def test_ceiling_style_and_numbered_entries() -> None:
    """黑白打印时粗实线只代表上限，样式重复的答卷可按图上编号在图例中找到。"""
    series = [("上限", [1, 0.8])] + [(str(i), [0.2, i / 10]) for i in range(1, 10)]
    chart = ET.fromstring(line_chart("多份答卷", [0, 1], series))
    ceiling, *answers = chart.findall(".//polyline")
    assert ceiling.get("stroke-dasharray") == "none"
    for answer in answers:
        assert answer.get("stroke-dasharray") != "none"
        assert float(answer.attrib["stroke-width"]) < float(ceiling.attrib["stroke-width"])
    ids = [str(i) for i in range(1, 10)]
    assert [el.text for el in chart.findall(".//li/b")] == ids
    assert [el.text for el in chart.findall(".//span[@class='marker']")] == ids
    learning = ET.fromstring(line_chart("学习", [0.5, 1], series[1:], percent=True))
    assert all(line.get("stroke-dasharray") != "none" for line in learning.findall(".//polyline"))


def test_tiny_changes_use_the_display_precision() -> None:
    """得分只差千分之一分时不能把变化夸大到整张图，纵轴刻度也要与显示精度一致。"""
    chart = ET.fromstring(line_chart("得分", [0, 1], [("上限", [0.5, 0.50001])]))
    marks = [node.text for node in chart.findall(".//div[@class='grid']/span")]
    assert "50.0" in marks and len(set(marks)) == len(marks)
    y = [float(pair.split(",")[1]) for pair in chart.find(".//polyline").attrib["points"].split()]
    assert 0 < y[0] - y[1] < 1


def test_large_negative_flat_curve() -> None:
    """极端预测可产生绝对值很大的负分。水平线的坐标必须有限，原值仍可读取。"""
    chart = ET.fromstring(line_chart("成绩", [1, 2], [("模型", [-1e18, -1e18])]))
    assert "-100000000000000000000.0" in chart.findtext(".//desc")
    y = [float(pair.split(",")[1]) for pair in chart.find(".//polyline").attrib["points"].split()]
    assert 0 < y[0] == y[1] < 100


@pytest.mark.parametrize(
    ("value", "top"), [(0.31999, 0.32), (-0.1, 0.3), (-0.05, -0.4), (1.1, 1.05), (0, 0)]
)
def test_shared_ruler(value: float, top: float) -> None:
    """上限、区间和越界得分使用同一坐标。极小差距不能扩大，零分不能变成实条。"""
    point = single_result().timepoints[0]
    limit = Interval(top, top - 0.05, top + 0.05, 0.02)
    score = Interval(value, value - 0.1, value + 0.1, 0.05)
    entry = replace(
        point.entries["forest"], score=score, missed=replace(score, estimate=top - value)
    )
    point = replace(point, ceiling=limit, entries={'A < "B" & C': entry, "other": entry})
    chart = ET.fromstring(ruler(point, True, False))
    low, high = min(0, score.low, limit.low), max(1, score.high, limit.high)

    def coordinate(x: float) -> float:
        """用端点验算 SVG 的横坐标。"""
        return (x - low) * 100 / (high - low)

    def number(element: ET.Element, key: str) -> float:
        """读取一个百分比属性。"""
        return float(element.get(key).rstrip("%"))

    assert len(chart.findall(".//svg[@class='field boundary']/line")) == 1
    assert number(chart.find(".//svg[@class='field boundary']/line"), "x1") == pytest.approx(
        coordinate(top)
    )
    assert number(chart.find(".//rect[@class='band']"), "x") == pytest.approx(coordinate(limit.low))
    rows = chart.findall(".//div[@class='entry']")
    assert len(rows) == 2 and rows[0].get("data-entry") == 'A < "B" & C'
    for row in rows:
        assert row.findtext("strong") == wording.points(value)
        assert row.findtext("span") == wording.points(top - value)
        assert number(row.find("svg/circle"), "cx") == pytest.approx(coordinate(value))
        assert number(row.find("svg/line"), "x1") == pytest.approx(coordinate(score.low))
        assert number(row.find("svg/line"), "x2") == pytest.approx(coordinate(score.high))
        if top < 1:
            assert number(row.find("svg/rect[@class='rest']"), "x") == pytest.approx(
                coordinate(top)
            )
        if value < top:
            assert number(row.find("svg/rect[@class='missed']"), "width") == pytest.approx(
                coordinate(top) - coordinate(value)
            )


def test_branch_labels() -> None:
    """谱系题显示原列名和值，独立试题给数字加上分支说明，列名按纯文本处理。"""
    point = single_result().timepoints[0]
    pair = replace(point.groups[0], branches={"1": (1.0, 0.0), "2": (0.0, 1.0)})
    point = replace(point, groups=(pair,))
    for zh, label in [(True, "分支"), (False, "Branch")]:
        assert f"<span>{label} 1</span><span>{label} 2</span>" in outcomes(point, zh)
        assert "<span>well 1</span><span>well 2</span>" in outcomes(point, zh, branch="well")
        assert "&lt;x&gt; 1" in outcomes(point, zh, branch="<x>")


def test_outcome_sample_and_order() -> None:
    """超过四百组时保留一致程度最高与最低的行，数值题用点和线代替比例。"""
    point = single_result().timepoints[0]
    groups = tuple(replace(point.groups[0], group=f"g<{i}", agreement=i / 800) for i in range(801))
    chart = ET.fromstring(outcomes(replace(point, groups=groups), True))
    rows = chart.findall(".//svg[@class='samples']/svg")
    assert len(rows) == 400 and "400 组" in chart.findtext("p")
    assert rows[0].get("data-tip").startswith("g<800 ") and rows[-1].get("data-tip").startswith(
        "g<0 "
    )
    assert sum(row.get("tabindex") == "0" for row in rows) == 1
    numeric = replace(groups[0], branches={"A": (-2.0,), "B": (12.0,)})
    dots = ET.fromstring(outcomes(replace(point, classes=(), groups=(numeric,)), False))
    assert len(dots.findall(".//circle")) == 2 and dots.find(".//line") is not None
    assert "A · -2.0 / B · 12.0" in dots.findtext(".//title")
