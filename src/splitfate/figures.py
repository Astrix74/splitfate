"""把判好的分数画成内嵌图。图形使用相对坐标，标签由网页排版，窄屏也能保持字号。"""

from bisect import bisect_left
from html import escape
from math import floor, log10

from .types import Interval
from .wording import ZERO_TOLERANCE, points, span, time_label


def _segment(kind: str, start: float, width: float) -> str:
    """用实色、带虚线的实色和空心条区分三项，图例也用同一套标记。"""
    shape = f'<rect class="{kind}" x="{start}%" width="{width}%" height="100%"/>'
    if kind == "missed":
        shape += (
            f'<line x1="{start}%" x2="{start + width}%" y1="50%" y2="50%" '
            'stroke="var(--paper)" stroke-width="3" stroke-dasharray="6 4"/>'
        )
    return shape


def score_bar(
    labels: tuple[str, str, str],
    values: tuple[Interval, Interval, Interval],
    title: str,
    zero_note: str,
) -> str:
    """在同一把尺子上从零向两边画正负分数，数字和误差范围独立排在图下。"""
    # 当估计值越界时，总宽度可能超过 100 分。先按绝对值定比例，负值在零线左边。
    total = sum(abs(v.estimate) for v in values)
    zero = sum(-v.estimate for v in values if v.estimate < 0) * 100 / total
    left = right = zero
    shapes, keys, description = [], [], []
    for kind, label, value in zip(("score", "missed", "undecided"), labels, values, strict=True):
        width = abs(value.estimate) * 100 / total
        if value.estimate < 0:
            left -= width
            start = left
        else:
            start = right
            right += width
        shapes.append(_segment(kind, max(0, start), width))
        name = escape(label)
        number = points(value.estimate)
        description.append(f"{name} {number}")
        keys.append(
            f'<div><dt><svg aria-hidden="true">{_segment(kind, 0, 100)}</svg>{name}</dt>'
            f"<dd><strong>{number}</strong><small>{span(value.low, value.high)}</small></dd></div>"
        )
    note = ""
    if any(v.estimate < -ZERO_TOLERANCE for v in values):
        shapes.append(
            f'<line x1="{zero}%" x2="{zero}%" y2="100%" stroke="currentColor" stroke-width="2"/>'
        )
        note = f'<p class="note">{escape(zero_note)}</p>'
    return (
        f'<figure><svg class="bar" role="img" aria-label="{escape(title)}">'
        f"<title>{escape(title)}</title><desc>{', '.join(description)}</desc>{''.join(shapes)}</svg>"
        f'<dl class="labels">{"".join(keys)}</dl>{note}</figure>'
    )


# 粗实线只画上限。答卷用不同节奏的虚线，重复使用时再沿线标号。
_STYLES = (("sea", "9 4"), ("rust", "2 4"), ("iris", "10 4 2 4"), ("muted", "5 3 2 3 2 3"))


def _ticks(low: float, high: float) -> list[float]:
    """按分数跨度选择整齐的刻度，让微小的学习涨幅和跨过零的变化都看得清。"""
    # 显示分数只保留一位小数。微小变化不能占满纵轴或产生重复的刻度标签。
    if high - low < 0.4:
        # 特别大的负分加减一分后可能仍是原数，按量级给水平线留出空间。
        margin = max(1.0, abs(low) * 0.1)
        low, high = low - margin, high + margin
    target = (high - low) / 4
    unit = 10.0 ** floor(log10(target))
    step = next(m * unit for m in (1, 2, 2.5, 5, 10) if m * unit >= target)
    first = floor(low / step)
    last = -floor(-high / step)
    return [i * step for i in range(first, last + 1)]


def line_chart(
    title: str, times: list[float], series: list[tuple[str, list[float]]], *, percent: bool = False
) -> str:
    """时间和训练量共用折线图，横坐标按实际间距排列。读屏说明逐点列出每条线的值。"""
    values = [v * 100 for _, row in series for v in row]
    ticks = _ticks(min(values), max(values))
    scale = ticks[-1] - ticks[0]

    def height(value: float) -> float:
        """把百分制分数换算成离图顶的距离，网格线和曲线共用同一个坐标系。"""
        return 100 * (ticks[-1] - value) / scale

    distance = times[-1] - times[0]
    xs = [100 * (t - times[0]) / distance for t in times]
    labels = [f"{t * 100:g}%" if percent else time_label(t) for t in times]
    # 纵轴空间固定，千分以上用科学记数。读屏文字与分数表仍保留完整分数。
    tick_format = ".1e" if max(map(abs, ticks)) >= 1000 else "z.1f"
    grid = "".join(
        f'<span style="top:{height(mark)}%">{mark:{tick_format}}</span>' for mark in ticks
    )
    # 只在相邻文字有足够间隔时加中间刻度，两端固定保留。
    axis = [f"<span>{labels[0]}</span>"]
    last = 0.0
    for x, label in zip(xs[1:-1], labels[1:-1], strict=True):
        if x - last >= 20 and x <= 80 and len(label) <= 5:
            axis.append(f'<span style="left:{x}%">{label}</span>')
            last = x
    axis.append(f"<span>{labels[-1]}</span>")
    curves, legend, description, markers = [], [], [], []
    # 时间图首列是上限，学习曲线的每列都是答卷。
    entries = len(series) if percent else len(series) - 1
    for i, (name, row) in enumerate(series):
        number = i + 1 if percent else i
        color, dash = _STYLES[(number - 1) % len(_STYLES)] if number else ("ink", "none")
        width = 2 if number else 4
        style = f'stroke="var(--{color})" stroke-dasharray="{dash}" stroke-width="{width}"'
        marker = ""
        if number and entries > len(_STYLES):
            # 按横坐标错开编号，在线段上插值定位，重合的曲线也能分别标出。
            x = 100 * number / (entries + 1)
            j = bisect_left(xs, x)
            fraction = (x - xs[j - 1]) / (xs[j] - xs[j - 1])
            y = height(100 * (row[j - 1] + fraction * (row[j] - row[j - 1])))
            marker = f"<b>{number}</b> "
            markers.append(
                f'<span class="marker" aria-hidden="true" style="left:{x}%;top:{y}%">{number}</span>'
            )
        coords = " ".join(f"{x},{height(y * 100)}" for x, y in zip(xs, row, strict=True))
        curves.append(
            f'<polyline points="{coords}" {style} fill="none" vector-effect="non-scaling-stroke"/>'
        )
        legend.append(
            f'<li><svg aria-hidden="true"><line x2="100%" y1="50%" y2="50%" {style}/></svg>'
            f"{marker}{escape(name)}</li>"
        )
        data = ", ".join(f"{x}: {points(y)}" for x, y in zip(labels, row, strict=True))
        description.append(f"{escape(name)} ({data})")
    return (
        f'<figure class="chart"><ul>{"".join(legend)}</ul>'
        f'<div class="plot"><div class="grid" aria-hidden="true">{grid}</div>'
        f'<svg viewBox="0 0 100 100" preserveAspectRatio="none" role="img" '
        f'aria-label="{escape(title)}"><title>{escape(title)}</title>'
        f"<desc>{'; '.join(description)}</desc>{''.join(curves)}</svg>"
        f'{"".join(markers)}<div class="axis" aria-hidden="true">{"".join(axis)}</div></div></figure>'
    )
