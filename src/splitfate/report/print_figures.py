"""把已保存的成绩画成论文插图。只有 figure 命令加载 matplotlib，不启动图形窗口。"""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager as fonts
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.textpath import TextToPath
from matplotlib.ticker import MaxNLocator

from ..errors import InputError
from ..types import Language
from .figures import branch_labels
from .print_data import PlotData, read_results
from .wording import points, span

# 排版长度统一用磅，保存时才换算为像素。印刷配色取网页浅色主题。
_WIDTH = 180 / 25.4 * 72
_INK = "#162629"
_SEA = "#007355"
_COLORS = (
    "#236da4",
    "#e99741",
    "#9463a9",
    "#68bee1",
    "#cc5963",
    "#30948d",
    "#eab7d5",
    "#574e81",
    "#9dae63",
    "#a3522c",
    "#80a4ce",
    "#d8ce7e",
)
_HATCHES = ("", "//", r"\\", "..", "xx", "--", "++", "oo", "||", "**", "OO", "++//")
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


def _font(zh: bool) -> str:
    """依次选取能以 TrueType 嵌入 PDF 的字体，英文使用绘图库自带的字体。"""
    if not zh:
        return "DejaVu Sans"
    for name in CHINESE_FONTS:
        try:
            font = fonts.get_font(fonts.findfont(name, fallback_to_default=False))
        except (ValueError, OSError, RuntimeError):
            continue
        # maxp 1.0 对应 TrueType 轮廓。仅含 CFF 轮廓的同名字体不能嵌入为 TrueType。
        table = font.get_sfnt_table("maxp")
        if table and table["version"] == (1, 0) and font.get_char_index(ord("中")):
            return name
    raise InputError(
        "未找到中文 TrueType 字体，请安装 Noto Sans SC 的 TTF 版或改用 --lang en。",
        "Install a Chinese TrueType font such as Noto Sans SC (TTF), or use --lang en.",
    )


def _check_text(name: str, questions: list[PlotData], zh: bool) -> None:
    """导出前逐字检查固定标注和输入名称，防止 PDF 和 PNG 留下缺字方框。"""
    font = fonts.get_font(fonts.findfont(name))
    labels = [
        "0123456789.%-=,[]",
        "答卷得分起点上限区间每个克隆都猜总体比例平均值分支" if zh else "",
    ]
    for q in questions:
        labels.extend(q.scores)
        labels.extend(q.classes)
        if q.clones:
            labels.extend(branch_labels(q.clones, None, len(q.clones), zh)[0])
            if q.unit and not q.classes:
                labels.append(q.unit)
    for char in dict.fromkeys("".join(labels)):
        if not font.get_char_index(ord(char)):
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
    names = [_wrap(s, 120) for s in q.scores]
    scores = list(q.scores.values())
    limit = q.ceiling
    values = [0.0, *(x for s in [limit, *scores] for x in (s.estimate, s.low, s.high))]
    low, high = min(values), max(values)
    margin = max(0.01, high - low) * 0.04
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
    ax.hlines(rows, [v.low for v in scores], [v.high for v in scores], color=_SEA, lw=1.25)
    ax.plot([v.estimate for v in scores], rows, "o", ms=5, color=_SEA)
    ax.set_yticks(rows, names)
    ax.tick_params(axis="y", length=0, pad=8, labelsize=8)
    ax.tick_params(axis="x", length=3, labelsize=8)
    ax.xaxis.set_major_locator(MaxNLocator(6))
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
    summary = (
        ("起点上限" if zh else "Ceiling")
        + f"  {points(limit.estimate)}    "
        + ("95% 区间" if zh else "95% interval")
        + f"  {span(limit.low, limit.high)}"
    )
    fig.text((left + right) / 2 / _WIDTH, header, summary, ha="center", va="center", fontsize=8)
    if zh:
        label = "0 分 = 每个克隆都猜" + ("总体比例" if q.classes else "平均值")
    else:
        label = (
            "0 = predicting the overall "
            + ("proportions" if q.classes else "mean")
            + " for every clone"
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


def outcome_figure(q: PlotData, zh: bool) -> Figure:
    """按网页的降序逐行画出所有克隆。类别题各分支并列，数值题把同一克隆的点相连。"""
    n = len(q.clones)
    branches = branch_labels(q.clones, None, n, zh)[0]
    legend = _legend_rows(q.classes or branches)
    heights = [16 + 11 * max(s.count("\n") for s in row) for row in legend]
    # 每行至少留一个输出像素，超过常用版高时仍保留每个克隆。
    body = max(65.0, min(350.0, n * (7 if q.classes else 10)), n * 72 / 300)
    # 给相邻的 100% 和 0% 刻度留出一个字宽。分支太多时只标首列刻度。
    gap = 30 if len(branches) <= 6 else 4
    column = (_WIDTH - 48 + gap) / len(branches) - gap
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
                    (24 + j * (column + gap)) / _WIDTH,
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
                color = _COLORS[i % len(_COLORS)]
                cycle, index = divmod(i, len(_HATCHES))
                hatch = _HATCHES[index] + "/" * cycle
                if not j:
                    handles.append(Patch(facecolor=color, hatch=hatch, edgecolor="white", lw=0))
                ax.barh(
                    rows,
                    widths,
                    left=start,
                    height=0.94 if n < 140 else 1.0,
                    color=color,
                    hatch=hatch,
                    edgecolor="white",
                    lw=0,
                )
                start += widths
    else:
        ax = fig.add_axes((24 / _WIDTH, bottom / height, (_WIDTH - 48) / _WIDTH, body / height))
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
            color = _COLORS[i % len(_COLORS)]
            xs = [v[i] if i < len(v) else np.nan for v in values]
            ax.plot(xs, rows, marker, ms=min(4.0, body / n * 0.85), color=color)
            handles.append(Line2D([], [], marker=marker, ls="", color=color, ms=4))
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
    family = _font(zh)
    _check_text(family, questions, zh)
    out.mkdir(parents=True, exist_ok=True)
    missing = []
    with mpl.rc_context(
        {
            "font.family": family,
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
            "hatch.linewidth": 0.35,
        }
    ):
        for q in questions:
            for stem, draw in (("scores", score_figure), ("outcomes", outcome_figure)):
                if stem == "outcomes" and not q.clones:
                    missing.append(path.with_name(f"clones{q.suffix}.csv"))
                    continue
                fig = draw(q, zh)
                target = out / f"{stem}{q.suffix}"
                fig.savefig(
                    target.with_suffix(".pdf"), metadata={"Title": q.title, "CreationDate": None}
                )
                fig.savefig(target.with_suffix(".png"), dpi=300)
    return missing
