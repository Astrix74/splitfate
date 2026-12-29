"""把判好的成绩排成内嵌 SVG。坐标在写文件时确定，浏览器只负责排版和联动。"""

from bisect import bisect_left
from collections.abc import Callable, Iterable
from html import escape
from math import floor, log10

from ..types import CloneResult, Interval, Result
from . import wording
from .wording import points, span


def _range(value: Interval) -> str:
    """为图中标记配上与正文相同的点估计和区间。"""
    return f"{points(value.estimate)} {span(value.low, value.high)}"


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


def _score_strips(
    point: Result,
    zh: bool,
    study: bool,
    labels: tuple[str, ...],
    ceiling: float,
    x: Callable[[float], float],
) -> list[str]:
    """沿用主图的横轴绘制每份答卷，标出得分、差距和误差线。"""

    def strip(kind: str, start: float, end: float) -> str:
        """在两个真实端点间填色，保留极窄差距，不给零宽条添最小宽度。"""
        return (
            f'<rect class="{kind}" x="{x(min(start, end))}%" width="{abs(x(end) - x(start))}%" '
            'height="52%" y="40%"/>'
        )

    tracks = wording.track_titles({k: e.source for k, e in point.entries.items()}, zh, study)
    rows = []
    for name, entry in point.entries.items():
        title = f'<h3 class="track">{tracks[name]}</h3>' if name in tracks else ""
        value = entry.score
        estimate = value.estimate
        # 上限可低于零，灰底仍从上限延伸到满分。负分用虚线框叠在底色上，保留完整差距。
        shapes = strip("rest", ceiling, 1.0) if ceiling < 1 else ""
        if ceiling > estimate:
            shapes += strip("missed", estimate, ceiling)
        shapes += strip("score" if estimate >= 0 else "negative", 0, estimate)
        # 误差线放在条的上方，避免遮盖很小的差距。区间两端和点估计各有独立标记。
        a, b = x(value.low), x(value.high)
        whisker = (
            f'<line x1="{a}%" x2="{b}%" y1="19%" y2="19%"/>'
            + "".join(f'<line x1="{v}%" x2="{v}%" y1="7%" y2="31%"/>' for v in (a, b))
            + f'<circle cx="{x(estimate)}%" cy="19%" r="3"/>'
        )
        label = escape(name)
        tip = f"{label} · {labels[1]} {_range(value)} · {labels[2]} {_range(entry.missed)}"
        rows.append(
            f'{title}<div class="entry" data-entry="{label}" data-tip="{tip}" tabindex="0">'
            f'<b>{label}</b><svg role="img" aria-label="{tip}"><title>{tip}</title>{shapes}{whisker}</svg>'
            f"<strong>{points(estimate)}</strong><span>{points(entry.missed.estimate)}</span></div>"
        )
    return rows


def ruler(point: Result, zh: bool, study: bool) -> str:
    """所有答卷共享同一横轴。越界时扩展整幅图，零分、满分、上限和误差线都保持原位。"""
    limit = point.ceiling
    scores = [limit, *(entry.score for entry in point.entries.values())]
    low = min(0.0, *(min(v.low, v.estimate) for v in scores))
    high = max(1.0, *(max(v.high, v.estimate) for v in scores))

    def x(value: float) -> float:
        """把数值换成占绘图区宽度的百分比，标记与数据条共用。"""
        return 100 * (value - low) / (high - low)

    score, missed, rest = (
        ("预测到了", "还没预测到", "起点决定不了") if zh else ("Predicted", "Missed", "Uncertain")
    )
    labels = ("答卷", "得分", "差距", "起点上限") if zh else ("Entry", "Score", "Gap", "Ceiling")
    legend = (
        f'<span class="score">{score}</span><span class="missed">{missed}</span>'
        f'<span class="rest">{rest} · {_range(point.undecided)}</span>'
    )
    ci = "色带和横线标出 95% 误差范围。" if zh else "The band and whiskers show 95% intervals."
    # 负分或越过满分的区间可能很长，扩展的轴也保持刻度稀疏。
    ticks = _ticks(low * 100, high * 100)
    marks = [m / 100 for m in ticks if low <= m / 100 <= high]
    ticks_html = "".join(
        f'<span class="{"edge" if x(m) > 96 else "tick"}" style="left:{x(m)}%">{m * 100:g}</span>'
        for m in marks
    )
    grid = "".join(
        f'<line class="{"zero" if m == 0 else "rule"}" x1="{x(m)}%" x2="{x(m)}%" y2="100%"/>'
        for m in marks
    )
    ceiling = limit.estimate
    background = (
        f'<svg class="field" aria-hidden="true">{grid}'
        f'<rect class="band" x="{x(limit.low)}%" width="{x(limit.high) - x(limit.low)}%" height="100%"/></svg>'
        f'<svg class="field boundary" aria-hidden="true"><line x1="{x(ceiling)}%" x2="{x(ceiling)}%" y2="100%"/></svg>'
    )
    rows = _score_strips(point, zh, study, labels, ceiling, x)
    return (
        f'<figure class="comparison"><figcaption><b>{labels[3]} {_range(limit)}</b>'
        f'<span>{ci}</span></figcaption><div class="ruler">{background}'
        f'<div class="head"><span>{labels[0]}</span><div>{ticks_html}</div>'
        f"<span>{labels[1]}</span><span>{labels[2]}</span></div>{''.join(rows)}</div>"
        f'<div class="key">{legend}</div></figure>'
    )


# 蓝、橙、紫等通道区别于计分用色。名称与色块始终同时出现。
_COLORS = 12
_SAMPLE = 400


def _mix(clone: CloneResult, classes: tuple[str, ...], columns: int) -> tuple[str, str]:
    """一列一个分支，用同样的分母画满各列，文字保留分支名称和每种非零比例。"""
    shapes, labels = [], []
    for j, (name, values) in enumerate(clone.branches.items()):
        parts = []
        left = 0.0
        for i, (label, value) in enumerate(zip(classes, values, strict=True)):
            if value:
                pos = (j + 0.012 + 0.976 * left) * 100 / columns
                shapes.append(
                    f'<rect class="c{i % _COLORS}" x="{pos:.5f}%" width="{97.6 * value / columns:.5f}%" height="100%"/>'
                )
                parts.append(f"{escape(label)} {points(value)}%")
            left += value
        labels.append(f"{escape(name)} · {', '.join(parts)}")
    return "".join(shapes), " / ".join(labels)


def _dots(clone: CloneResult, low: float, high: float) -> tuple[str, str]:
    """数值题把同一克隆各分支的均值用线相连，点的颜色按分支次序固定。"""
    xs = [
        2 + 96 * (v[0] - low) / (high - low) if high > low else 50 for v in clone.branches.values()
    ]
    line = f'<line x1="{min(xs)}%" x2="{max(xs)}%" y1="50%" y2="50%"/>'
    dots = "".join(
        f'<circle class="c{i % _COLORS}" cx="{x}%" cy="50%" r="2.6"/>' for i, x in enumerate(xs)
    )
    labels = " / ".join(f"{escape(k)} · {v[0]}" for k, v in clone.branches.items())
    return line + dots, labels


def branch_labels(
    clones: list[CloneResult], branch: str | None, total: int, zh: bool
) -> tuple[tuple[str, ...], str, str]:
    """按各克隆实际的分支名选择列标题，注明省略的克隆数。"""
    n = len(clones)
    branch_names = max((tuple(g.branches) for g in clones), key=len)
    constant = all(tuple(g.branches) == branch_names for g in clones)
    cols = len(branch_names)
    # 名称不统一时，列序仅表示每个克隆内的次序，各克隆原值保留在浮层里。
    prefix = "分支" if zh else "Branch"
    if branch in ("well", "culture", "mouse"):
        prefix = (
            {"well": "孔", "culture": "培养", "mouse": "小鼠"}[branch] if zh else branch.title()
        )
    elif constant and branch:
        prefix = branch
    branches = tuple(
        f"{prefix} {name if constant else i}" for i, name in enumerate(branch_names, 1)
    )
    heading = (
        ("同一克隆的两份结局" if cols == 2 else "同一克隆的多份结局")
        if zh
        else (
            "Two outcomes from the same clone"
            if cols == 2
            else "Repeated outcomes from the same clone"
        )
    )
    caption = (
        f"每行一个克隆，越靠上，各分支的结局越一致。共 {total:,} 个克隆。"
        if zh
        else f"Each row is one clone. The closest matches are at the top. {total:,} clones in all."
    )
    if total > n:
        caption += f"图中等距选取了 {n} 个克隆。" if zh else f" Showing {n} evenly spaced clones."
    return branches, heading, caption


def ordered_clones(clones: Iterable[CloneResult]) -> list[CloneResult]:
    """网页和论文插图共用一致程度降序，同分时按分支结局和克隆编号确定顺序。"""
    return sorted(clones, key=lambda g: (-g.agreement, tuple(g.branches.values()), g.clone))


def outcomes(
    point: Result,
    zh: bool,
    *,
    unit: str | None = None,
    branch: str | None = None,
) -> str:
    """按一致程度从高到低排列评估克隆。大样本等距选取含首尾的 400 个克隆，只缩减图面。"""
    clones = ordered_clones(point.clones)
    total = len(clones)
    if not total:
        return ""
    if total > _SAMPLE:
        clones = [clones[round(i * (total - 1) / (_SAMPLE - 1))] for i in range(_SAMPLE)]
    n = len(clones)
    branches, heading, caption = branch_labels(clones, branch, total, zh)
    cols = len(branches)
    if point.classes:
        axis = "".join(f"<span>{escape(s)}</span>" for s in branches)
        colors = point.classes
        low = high = 0.0
    else:
        values = [v[0] for g in clones for v in g.branches.values()]
        low, high = min(values), max(values)
        if unit:
            caption += f" {'单位' if zh else 'Unit'} · {escape(unit)}"
        axis = f"<span>{low:.4g}</span><span>{high:.4g}</span>"
        colors = branches
    keys = "".join(
        f'<span class="c{i % _COLORS}">{escape(name)}</span>' for i, name in enumerate(colors)
    )
    rows = []
    label = "一致率" if zh else "Agreement"
    if not point.classes:
        label = "一致得分" if zh else "Agreement score"
    for i, g in enumerate(clones):
        shapes, desc = _mix(g, point.classes, cols) if point.classes else _dots(g, low, high)
        tip = f"{escape(g.clone)} · {label} {points(g.agreement)}{'%' if point.classes else ''} / {desc}"
        # 每行都是独立的 SVG 视口，键盘只需进入图一次就能上下查看各行。
        rows.append(
            f'<svg y="{100 * i / n:.6f}%" height="{100 / n:.6f}%" tabindex="{-1 if i else 0}" '
            f'role="img" aria-label="{tip}" data-tip="{tip}"><title>{tip}</title>'
            f'<rect width="100%" height="100%" fill="transparent"/>{shapes}</svg>'
        )
    tag = ' data-slide="pairs"'
    scale = "branches" if point.classes else "numeric"
    density = " separated" if n < 140 and point.classes else ""
    return (
        f"<section{tag}><h2>{heading}</h2><p>{caption}</p>"
        f'<figure class="pairs"><div class="{scale}">{axis}</div>'
        f'<svg class="samples{density}" style="--rows:{n}" role="group" aria-label="{heading}">{"".join(rows)}</svg>'
        f'<figcaption class="key">{keys}</figcaption></figure></section>'
    )


# 粗实线只画上限。答卷用不同节奏的虚线，重复使用时再沿线标号。
_STYLES = (("sea", "9 4"), ("rust", "2 4"), ("iris", "10 4 2 4"), ("muted", "5 3 2 3 2 3"))


def _axes(
    ticks: list[float], height: Callable[[float], float], xs: list[float], labels: list[str]
) -> tuple[str, list[str]]:
    """在分数轴上画网格，横轴按相邻文字的间隔选择刻度。"""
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
    return grid, axis


def line_chart(title: str, fractions: list[float], series: list[tuple[str, list[float]]]) -> str:
    """学习曲线按训练量画折线，横坐标按实际间距排列。读屏说明逐点列出每条线的值。"""
    values = [v * 100 for _, row in series for v in row]
    ticks = _ticks(min(values), max(values))
    scale = ticks[-1] - ticks[0]

    def height(value: float) -> float:
        """把百分制分数换算成离图顶的距离，网格线和曲线共用同一个坐标系。"""
        return 100 * (ticks[-1] - value) / scale

    distance = fractions[-1] - fractions[0]
    xs = [100 * (t - fractions[0]) / distance for t in fractions]
    labels = [f"{t * 100:g}%" for t in fractions]
    grid, axis = _axes(ticks, height, xs, labels)
    curves, legend, description, markers, dots = [], [], [], [], []
    entries = len(series)
    for number, (name, row) in enumerate(series, 1):
        color, dash = _STYLES[(number - 1) % len(_STYLES)]
        style = f'stroke="var(--{color})" stroke-dasharray="{dash}" stroke-width="2"'
        marker = ""
        if entries > len(_STYLES):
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
        link = f' data-entry="{escape(name)}"'
        for x, label, value in zip(xs, labels, row, strict=True):
            tip = f"{escape(name)} · {label} · {points(value)}"
            dots.append(
                f'<circle cx="{x}%" cy="{height(value * 100)}%" r="3.5" fill="var(--{color})" tabindex="0" data-tip="{tip}" aria-label="{tip}"{link}/>'
            )
        curves.append(
            f'<polyline points="{coords}"{link} {style} fill="none" vector-effect="non-scaling-stroke"/>'
        )
        legend.append(
            f'<li{link} tabindex="0" data-tip="{escape(name)}"><svg aria-hidden="true"><line x2="100%" y1="50%" y2="50%" {style}/></svg>'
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
        f'<svg class="dots" aria-label="{escape(title)}">{"".join(dots)}</svg>'
        f'{"".join(markers)}<div class="axis" aria-hidden="true">{"".join(axis)}</div></div></figure>'
    )
