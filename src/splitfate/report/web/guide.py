"""为离线网页解释答卷来源、误差范围和阅读方法。"""

from html import escape

from ...types import (
    Result,
    ScoreRules,
    Source,
)
from .. import wording
from .layout import estimate

_SOURCES: dict[Source, tuple[str, str]] = {
    "builtin": ("内置模型", "Built-in model"),
    "model": ("提交的模型", "Submitted model"),
    "walk": ("随机游走", "Random walk"),
    "fates": ("逐细胞命运表", "Cell fate table"),
    "predictions": (
        "预测表 · 训练过程由提交者负责，本工具没有核验。",
        "Prediction table · The submitter is responsible for training. This tool did not verify it.",
    ),
}


def _definition(pair: tuple[str, str], term: str, zh: bool) -> str:
    """网页在名词首次出现时加粗，解释文字与终端保持一致。"""
    return wording.text(pair, zh).replace(term, f"<b>{term}</b>", 1)


def reading_guide(zh: bool, entries: bool) -> str:
    """在首图下解释缺口和重复结果本身的差异。没有答卷时不存在缺口。"""
    title = "怎样读分数" if zh else "How to read the scores"
    sample = (
        "样本很少时，按这批克隆的平均值或比例猜也可能偏离 0 分。"
        if zh
        else "For small samples, guessing the sample mean or proportions can score above or below zero."
    )
    missed = _definition(wording.MISSED, "还没预测到" if zh else "Missed", zh)
    uncertain = _definition(wording.UNCERTAIN, "起点决定不了" if zh else "Uncertain", zh)
    return (
        f'<details><summary>{title}</summary><p class="guide">'
        f"{missed + '<br>' if entries else ''}{uncertain}</p><p>{sample}</p></details>"
    )


def limitations(zh: bool) -> str:
    """解释观测缺失、实验条件和个体差异对结果解读的限制。"""
    if zh:
        return (
            "<h2>这些数字不能说明什么？</h2><ul>"
            "<li>起点上限只适用于这里的共同条件。分支是从同一克隆分开后各自得到的结果。"
            "如果分支互相影响，上限可能偏高，也可能偏低。如果条件不同，上限可能偏低。</li>"
            "<li>模型只能看见记录下来的信息。观测可能漏掉线索，也可能误用了分开之后的信息。</li>"
            "<li>起点决定不了的差异可能在分开时就已存在，也可能来自后来的环境、抽样或标注错误。</li>"
            "<li>这些分数描述整批克隆，不能断言某一个克隆会有什么结局。</li></ul>"
        )
    return (
        "<h2>What can’t these numbers tell us?</h2><ul>"
        "<li>The ceiling applies only under the shared conditions here. Each repeat from one clone "
        "is a branch. Interactions between branches can push the estimate either way, while "
        "differences in their conditions can lower it.</li>"
        "<li>A model can only use recorded observations. They may omit clues or accidentally "
        "include information from after the split.</li>"
        "<li>Uncertainty may reflect differences already present at the split, later changes in "
        "environment, sampling variation or labeling errors.</li>"
        "<li>These scores describe clones as a whole. They cannot settle the fate of any one clone.</li></ul>"
    )


def _common_conclusion(point: Result, zh: bool) -> str:
    """统一解释结论相同的答卷，不把最高分的结论套给其他答卷。"""
    codes = {e.conclusion for e in point.entries.values()}
    if len(codes) != 1:
        return ""
    label = f"<b>{wording.text(wording.ALL_ENTRIES, zh)}</b> · " if len(point.entries) > 1 else ""
    return label + wording.conclusion(codes.pop(), zh)


def score_notes(rules: ScoreRules, point: Result, zh: bool) -> str:
    """在主图和重复结局之后，按答卷原顺序列明来源、区间和判词。"""
    if not point.entries:
        label = "起点决定不了" if zh else "Uncertain"
        return f"<p>{label} · {estimate(point.undecided)}</p>"
    text = []
    if point.ceiling.estimate < -rules.zero_tolerance or any(
        e.score.estimate < -rules.zero_tolerance for e in point.entries.values()
    ):
        text.append(
            '<p class="note">'
            + (
                "细竖线表示零分，负分画在左侧。差距按上限减得分计算。"
                if zh
                else "The thin vertical line marks zero. Negative scores extend left. The gap is the ceiling minus the score."
            )
            + "</p>"
        )
    heading = "各份答卷的成绩" if zh else "Scores by entry"
    common = _common_conclusion(point, zh)
    if common:
        text.append(f"<p>{common}</p>")
    text.append(f"<details><summary>{heading}</summary>")
    for name, entry in point.entries.items():
        note = "" if common else f"<p>{wording.conclusion(entry.conclusion, zh)}</p>"
        label = "得分" if zh else "Score"
        gap = "差距" if zh else "Gap"
        text.append(
            f'<article><h3><span data-entry="{escape(name)}" tabindex="0">{escape(wording.entry_name(name, zh))}</span></h3>'
            f"<small>{wording.text(_SOURCES[entry.source], zh)}</small>"
            f"<p>{label} {estimate(entry.score)} · {gap} {estimate(entry.missed)}</p>{note}</article>"
        )
    text.append("</details>")
    if "walk_fit" in point.entries and point.entries["walk_fit"].source == "walk":
        text.append(f'<p class="note">{wording.text(wording.WALK, zh)}</p>')
    if any(e.source in ("walk", "fates") for e in point.entries.values()):
        text.append(f'<p class="note">{wording.text(wording.LATE_CELLS, zh)}</p>')
    if any(e.source == "fates" for e in point.entries.values()):
        text.append(f'<p class="note">{wording.text(wording.FATES, zh)}</p>')
    return "".join(text)
