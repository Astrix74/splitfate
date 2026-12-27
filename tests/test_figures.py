"""检查图形的几何位置、数字和读屏文本，确保三者始终对应同一份判卷结果。"""

from xml.etree import ElementTree as ET

import pytest

from splitfate import wording
from splitfate.figures import line_chart, score_bar
from splitfate.types import Interval


def _bar(values: tuple[float, float, float]) -> ET.Element:
    """构造总和为一、误差范围故意跨过估计值的三段成绩，按节点读取实际输出。"""
    score, missed, undecided = [Interval(v, v - 0.1, v + 0.1, 0.05) for v in values]
    markup = score_bar(
        ("得分", "还没预测到", "起点决定不了"), (score, missed, undecided), 'A < "B" & C', "零线"
    )
    return ET.fromstring(markup)


def test_shared_interval_format() -> None:
    """终端与网页共用百分制区间，负值舍入为零时不留负号。"""
    assert wording.span(-0.0001, 1.025) == "[0.0, 102.5]"


def test_labels_are_independent_of_segment_width() -> None:
    """极窄的一段仍应有完整数字和误差范围，不能用最小宽度夸大它。"""
    bar = _bar((0.31999, 0.00001, 0.68))
    svg = bar.find("svg")
    assert svg is not None and svg.get("role") == "img" and svg.get("aria-label") == 'A < "B" & C'
    assert svg.findtext("title") == 'A < "B" & C'
    assert "还没预测到 0.0" in (svg.findtext("desc") or "")
    assert [el.text for el in bar.findall("dl/div/dd/strong")] == ["32.0", "0.0", "68.0"]
    assert bar.findtext("dl/div/dd/small") == "[22.0, 42.0]"
    assert len(bar.findall("dl/div/dt")) == 3
    assert not svg.findall(".//text")
    assert float(svg.findall("rect")[1].attrib["width"].rstrip("%")) == pytest.approx(0.001)
    assert bar.find("p") is None


@pytest.mark.parametrize(
    ("values", "labels"),
    [
        ((-0.1, 0.4, 0.7), ["-10.0", "40.0", "70.0"]),
        ((-0.05, -0.35, 1.4), ["-5.0", "-35.0", "140.0"]),
        ((1.1, -0.05, -0.05), ["110.0", "-5.0", "-5.0"]),
        ((0, -0.0001, 1.0001), ["0.0", "0.0", "100.0"]),
    ],
)
def test_out_of_range(values: tuple[float, float, float], labels: list[str]) -> None:
    """越界时分别检查数字、零线两侧的方向、相邻边界和整条宽度，避免裁掉负值。"""
    bar = _bar(values)
    assert [el.text for el in bar.findall("dl/div/dd/strong")] == labels
    assert bar.findtext("p") == "零线"
    zero = float(bar.findall("svg/line")[-1].attrib["x1"].rstrip("%"))
    segments = []
    for rect, v in zip(bar.findall("svg/rect"), values, strict=True):
        start = float(rect.attrib["x"].rstrip("%"))
        end = start + float(rect.attrib["width"].rstrip("%"))
        assert start <= end
        if v < 0:
            assert end <= zero + 1e-10
        else:
            assert start >= zero - 1e-10
        segments.append((start, end))
    first, middle, last = sorted(segments)
    assert (first[0], first[1], middle[1], last[1]) == pytest.approx((0, middle[0], last[0], 100))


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
