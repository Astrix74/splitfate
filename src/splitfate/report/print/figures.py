"""把已保存的成绩画成论文插图。只有 figure 命令加载 matplotlib，不启动图形窗口。"""

import logging
from math import ceil
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager as fonts
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.textpath import TextToPath
from matplotlib.ticker import MultipleLocator

from ...errors import InputError
from ...types import Language
from ..order import branch_labels
from ..wording import entry_name, points
from .data import PlotData, read_results

# 排版长度统一用磅，保存时才换算为像素。印刷配色取网页浅色主题。
_WIDTH = 180 / 25.4 * 72
_INK = "#303030"
# 在网页浅色主题基础上交替安排明暗，加深紫色，让前三类中任两类也能分清。
_COLORS = (
    "#236da4",
    "#e99741",
    "#432963",
    "#9dae63",
    "#9463a9",
    "#eab7d5",
    "#cc5963",
    "#d8ce7e",
    "#30948d",
    "#68bee1",
    "#a3522c",
    "#80a4ce",
)
_ENGLISH_FONTS = ("Helvetica", "Arial", "Liberation Sans", "DejaVu Sans")
CHINESE_FONTS = (
    "PingFang SC",
    "Microsoft YaHei",
    "Heiti SC",
    "Noto Sans SC",
    "Noto Sans CJK SC",
    "WenQuanYi Zen Hei",
    "SimHei",
    "Songti SC",
    "Arial Unicode MS",
)


def _first_font(candidates: tuple[str, ...], sample: str) -> str:
    """按指定顺序选取有样字且能以 TrueType 嵌入 PDF 的字体。"""
    for name in candidates:
        try:
            font = fonts.get_font(fonts.findfont(name, fallback_to_default=False))
        except (ValueError, OSError, RuntimeError):
            continue
        # maxp 1.0 对应 TrueType 轮廓。仅含 CFF 轮廓的同名字体不能嵌入为 TrueType。
        table = font.get_sfnt_table("maxp")
        if table and table["version"] == (1, 0) and font.get_char_index(ord(sample)):
            return name
    if sample == "中":
        raise InputError(
            "未找到中文 TrueType 字体，请安装 Noto Sans SC 的 TTF 版或改用 --lang en。",
            "Install a Chinese TrueType font such as Noto Sans SC (TTF), or use --lang en.",
        )
    raise InputError("请安装英文字体 DejaVu Sans。", "Install DejaVu Sans for Latin text.")


def _font(zh: bool) -> list[str]:
    """两种语言共用数字和拉丁字体，中文图的汉字由下一款字体补足。"""
    families = [_first_font(_ENGLISH_FONTS, "A")]
    if zh:
        families.append(_first_font(CHINESE_FONTS, "中"))
    return families


def _check_text(families: list[str], questions: list[PlotData], zh: bool) -> None:
    """按绘图时的回退列表逐字检查固定标注和输入名称，避免输出缺字方框。"""
    faces = [fonts.get_font(fonts.findfont(name, fallback_to_default=False)) for name in families]
    labels = [
        "0123456789.%-=()n",
        "答卷得分起点上限每个克隆都猜总体比例平均值分支（），按两边一致程度排序" if zh else "",
    ]
    for q in questions:
        labels.extend(entry_name(key, zh) for key in q.scores)
        labels.extend(q.classes)
        if q.clones:
            labels.extend(branch_labels(q.clones, None, len(q.clones), zh)[0])
            if q.unit and not q.classes:
                labels.append(q.unit)
    for char in dict.fromkeys("".join(labels)):
        if not any(font.get_char_index(ord(char)) for font in faces):
            name = ", ".join(families)
            raise InputError(
                f"字体 {name} 无法显示「{char}」(U+{ord(char):04X})，请更换字体或名称。",
                f"Font {name} cannot display '{char}' (U+{ord(char):04X}). Change the font or name.",
            )


def _width(text: str) -> float:
    """按实际字体度量标签宽度，为长名称换行和图例分行留出空间。"""
    return TextToPath().get_text_width_height_descent(text, fonts.FontProperties(size=8), False)[0]


def _wrap(text: str, limit: float) -> str:
    """在可用宽度内逐字换行，保留没有空格的长答卷名和类型名。"""
    lines = []
    while len(text) > 1 and _width(text) > limit:
        left, right = 1, len(text)
        while right - left > 1:
            middle = (left + right) // 2
            if _width(text[:middle]) <= limit:
                left = middle
            else:
                right = middle
        lines.append(text[:left])
        text = text[left:]
    return "\n".join([*lines, text])


def score_figure(q: PlotData, zh: bool) -> Figure:
    """用原始分数定位点、区间和上限，刻度和旁注才换成百分制。"""
    names = [_wrap(entry_name(s, zh), 120) for s in q.scores]
    scores = list(q.scores.values())
    limit = q.ceiling
    values = [0.0, *(x for s in [limit, *scores] for x in (s.estimate, s.low, s.high))]
    low, high = min(values), max(values)
    # 极小分差也保留一个完整刻度，跨度很大时改用更稀疏的 20 分倍数。
    if high - low < 0.2:
        if -low > high:
            low = -0.2
        else:
            high = 0.2
    margin = (high - low) * 0.04
    row = 21 + 11 * max((s.count("\n") for s in names), default=0)
    body = max(2, len(names)) * row
    height = body + 68
    left = max(
        62.0, max((_width(line) for s in names for line in s.splitlines()), default=0.0) + 19
    )
    right = _WIDTH - max(46.0, max((_width(points(s.estimate)) for s in scores), default=0.0) + 18)
    fig = Figure(figsize=(_WIDTH / 72, height / 72))
    ax = fig.add_axes((left / _WIDTH, 39 / height, (right - left) / _WIDTH, body / height))
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.set_xlim(low - margin, high + margin)
    ax.set_ylim(max(1, len(names)) - 0.5, -0.5)
    ax.axvspan(limit.low, limit.high, color="#e5e5e5", linewidth=0)
    ax.axvline(0, color="#506163", lw=0.5)
    ax.axvline(limit.estimate, color=_INK, lw=1.1)
    rows = range(len(names))
    ax.hlines(rows, [v.low for v in scores], [v.high for v in scores], color=_INK, lw=1.25)
    ax.plot([v.estimate for v in scores], rows, "o", ms=5, color=_INK)
    ax.set_yticks(rows, names)
    ax.tick_params(axis="y", length=0, pad=8, labelsize=8)
    ax.tick_params(axis="x", length=3, labelsize=8)
    ax.xaxis.set_major_locator(MultipleLocator(0.2 * ceil((high - low) / 1.6)))
    ax.xaxis.set_major_formatter(lambda x, pos: f"{100 * x:g}")
    for i, s in enumerate(scores):
        ax.text(
            1 + 9 / (right - left),
            i,
            points(s.estimate),
            va="center",
            transform=ax.get_yaxis_transform(),
            fontsize=8,
        )
    header = 1 - 14 / height
    fig.text(
        (left - 8) / _WIDTH, header, "答卷" if zh else "Entry", ha="right", va="center", fontsize=8
    )
    fig.text((right + 9) / _WIDTH, header, "得分" if zh else "Score", va="center", fontsize=8)
    # 标注锚定在上限线上。只有居中会越过绘图区边界时，才向内对齐。
    label = ("起点上限" if zh else "Ceiling") + f" {points(limit.estimate)}"
    x0, x1 = ax.get_xlim()
    offset = (limit.estimate - x0) / (x1 - x0) * (right - left)
    half_width = _width(label) / 2 + 3
    align = (
        "left"
        if offset < half_width
        else "right"
        if right - left - offset < half_width
        else "center"
    )
    ax.text(
        limit.estimate,
        1 + 15 / body,
        label,
        transform=ax.get_xaxis_transform(),
        ha=align,
        va="center",
        fontsize=8,
    )
    if zh:
        label = "得分（0 分 = 每个克隆都猜" + ("总体比例" if q.classes else "平均值") + "）"
    else:
        label = (
            "Score (0 = predicting the overall "
            + ("proportions" if q.classes else "mean")
            + " for every clone)"
        )
    ax.set_xlabel(label, labelpad=5, fontsize=8)
    return fig


def _legend_rows(labels: tuple[str, ...]) -> list[list[str]]:
    """根据实际文字宽度分配图例行，每项另留色块和左右间隔。"""
    rows: list[list[str]] = [[]]
    width = 0.0
    for name in labels:
        label = _wrap(name, _WIDTH - 60)
        size = max(map(_width, label.splitlines())) + 34
        if width + size > _WIDTH - 20:
            rows.append([])
            width = 0
        rows[-1].append(label)
        width += size
    return rows


def _check_palette(q: PlotData) -> None:
    """印刷图只使用能够区分的颜色，避免两种结局共用一种图例。"""
    limit = len(_COLORS)
    if len(q.classes) > limit or (
        not q.classes and any(len(row.branches) > limit for row in q.clones)
    ):
        raise InputError(
            f"结局图最多区分 {limit} 个类别或数值分支，请改用明细表。",
            f"Outcome figures support up to {limit} classes or numeric branches. Use the detail table.",
        )


def outcome_figure(q: PlotData, zh: bool) -> Figure:
    """按网页的降序逐行画出所有克隆。类别题各分支并列，数值题把同一克隆的点相连。"""
    _check_palette(q)
    n = len(q.clones)
    branches = branch_labels(q.clones, None, n, zh)[0]
    legend = _legend_rows(q.classes or branches)
    heights = [16 + 11 * max(s.count("\n") for s in row) for row in legend]
    # 每行至少留一个输出像素，超过常用版高时仍保留每个克隆。
    body = max(min(4 * n, 90 / 25.4 * 72), n * 72 / 300)
    title = f"克隆（n = {n}）" if zh else f"Clones (n = {n})"
    order = "按两边一致程度排序" if zh else "ordered by agreement"
    caption = title + ("，" if zh else ", ") + order
    # 只有几行时，竖排文字会超出整张图，改在左侧横排两行。
    short = body < _width(caption) + 6
    left = max(_width(title), _width(order)) + 28 if short else 34
    width = _WIDTH - left - 24
    # 给相邻的 100% 和 0% 刻度留出一个字宽。分支太多时只标首列刻度。
    gap = 30 if len(branches) <= 6 else 4
    column = (width + gap) / len(branches) - gap
    if q.classes and column < 10:
        raise InputError("分支过多，180 mm 内无法排下。", "Too many branches to fit in 180 mm.")
    labels = [_wrap(s, column) for s in branches] if q.classes else []
    top = 24 + 11 * max(s.count("\n") for s in labels) if q.classes else 10
    bottom = sum(heights) + 32 + (14 if q.unit and not q.classes else 0)
    height = top + body + bottom
    fig = Figure(figsize=(_WIDTH / 72, height / 72))
    rows = np.arange(n)
    handles: list[Artist] = []
    if q.classes:
        for j, label in enumerate(labels):
            ax = fig.add_axes(
                (
                    (left + j * (column + gap)) / _WIDTH,
                    bottom / height,
                    column / _WIDTH,
                    body / height,
                )
            )
            ax.set_title(label, fontsize=8, pad=6)
            ax.set_xlim(0, 1)
            if len(branches) <= 6:
                ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
            elif j == 0 and column >= 36:
                ax.set_xticks([0, 1], ["0%", "100%"])
            else:
                ax.set_xticks([])
            ax.set_ylim(n - 0.5, -0.5)
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=8)
            start = np.zeros(n)
            # 不同克隆的分支数可能不同，缺失的列保留空白。
            matrix = np.array(
                [
                    list(g.branches.values())[j] if j < len(g.branches) else (0.0,) * len(q.classes)
                    for g in q.clones
                ]
            )
            for i, widths in enumerate(matrix.T):
                color = _COLORS[i]
                if not j:
                    handles.append(Patch(facecolor=color, lw=0))
                ax.barh(
                    rows,
                    widths,
                    left=start,
                    height=1.0,
                    color=color,
                    antialiased=False,
                    lw=0,
                )
                start += widths
    else:
        ax = fig.add_axes((left / _WIDTH, bottom / height, width / _WIDTH, body / height))
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_yticks([])
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.tick_params(labelsize=8)
        if q.unit:
            ax.set_xlabel(q.unit, fontsize=8)
        values = [[v[0] for v in g.branches.values()] for g in q.clones]
        ax.hlines(rows, [min(v) for v in values], [max(v) for v in values], color="#c6cece", lw=0.7)
        for i in range(len(branches)):
            marker = "os^D"[i % 4]
            color = _COLORS[i]
            xs = [v[i] if i < len(v) else np.nan for v in values]
            ax.plot(xs, rows, marker, ms=min(4.0, body / n * 0.85), color=color)
            handles.append(Line2D([], [], marker=marker, ls="", color=color, ms=4))
    if short:
        fig.axes[0].set_ylabel(
            f"{title}\n{order}", rotation=0, ha="right", va="center", fontsize=8, labelpad=15
        )
    else:
        fig.axes[0].set_ylabel(caption, fontsize=8, labelpad=9)
    offset = 0
    y = sum(heights) + 6
    for row, h in zip(legend, heights, strict=True):
        fig.legend(
            handles[offset : offset + len(row)],
            row,
            ncols=len(row),
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, y / height),
            fontsize=8,
            borderaxespad=0,
            borderpad=0,
            columnspacing=1.6,
            handlelength=1.7,
            handletextpad=0.6,
        )
        offset += len(row)
        y -= h
    return fig


def export_figures(path: Path, out: Path, key: str | None, lang: Language) -> list[Path]:
    """固定字体、物理尺寸和 PDF 元数据，按题写出双格式并返回缺少的明细路径。"""
    questions = read_results(path, key)
    zh = lang == "zh"
    for q in questions:
        if q.clones:
            _check_palette(q)
        else:
            for ext in ("png", "pdf"):
                previous = out / f"outcomes{q.suffix}.{ext}"
                if previous.exists():
                    raise InputError(
                        f"缺少明细，无法更新 {previous}。请改用新目录。",
                        f"Missing clone table. Cannot update {previous}. Choose a new directory.",
                    )
    families = _font(zh)
    _check_text(families, questions, zh)
    out.mkdir(parents=True, exist_ok=True)
    missing = []
    with mpl.rc_context(
        {
            "font.family": families,
            "font.size": 8,
            "pdf.fonttype": 42,
            "text.parse_math": False,
            "text.usetex": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.unicode_minus": False,
            "text.color": _INK,
            "axes.labelcolor": _INK,
            "xtick.color": _INK,
            "ytick.color": _INK,
        }
    ):
        for q in questions:
            for stem, draw in (("scores", score_figure), ("outcomes", outcome_figure)):
                if stem == "outcomes" and not q.clones:
                    missing.append(path.with_name(f"clones{q.suffix}.csv"))
                    continue
                fig = draw(q, zh)
                target = out / f"{stem}{q.suffix}"
                # Helvetica 的字形表和创建时间会触发内部日志，保留给已配置的日志系统。
                tables = logging.getLogger("fontTools.ttLib.tables")
                handler = logging.NullHandler()
                tables.addHandler(handler)
                try:
                    fig.savefig(
                        target.with_suffix(".pdf"),
                        metadata={"Title": q.title, "CreationDate": None},
                    )
                finally:
                    tables.removeHandler(handler)
                fig.savefig(target.with_suffix(".png"), dpi=300)
    return missing
