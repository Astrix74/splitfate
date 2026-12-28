"""把一项研究或一道独立试题排成一份离线网页。阅读与演示共用相同的章节。"""

from base64 import b64encode
from hashlib import sha256
from html import escape
from importlib.resources import files

from ..scoring.rules import ZERO_TOLERANCE
from ..types import (
    BenchInfo,
    Language,
    QuestionResult,
    Result,
    Source,
    StudyResult,
    TimeResult,
    time_label,
)
from . import wording
from .figures import line_chart, outcomes, ruler
from .web import estimate, time_title
from .web.metadata import checks, settings
from .web.sections import analysis, conditions
from .wording import points, span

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


def _common_conclusion(point: TimeResult, zh: bool) -> str:
    """在同一时刻统一解释结论相同的答卷，不把最高分的结论套给其他答卷。"""
    codes = {e.conclusion for e in point.entries.values()}
    if len(codes) != 1:
        return ""
    label = f"<b>{wording.text(wording.ALL_ENTRIES, zh)}</b> · " if len(point.entries) > 1 else ""
    return label + wording.conclusion(codes.pop(), zh)


def _answer(point: TimeResult, zh: bool) -> str:
    """先用一句话解释最高分意味着什么，暂不引入读者还没见过的术语。"""
    if not point.entries:
        return (
            f"起点上限估计为 {points(point.ceiling.estimate)} 分。这次没有答卷，只看同一起点的重复结局有多一致。"
            if zh
            else f"The estimated ceiling is {points(point.ceiling.estimate)}. No predictions were submitted."
        )
    name, best = max(point.entries.items(), key=lambda item: item[1].score.estimate)
    lead = (
        f"起点上限估计为 {points(point.ceiling.estimate)} 分。「{escape(name)}」得分最高，拿到 {points(best.score.estimate)} 分。"
        if zh
        else f"The estimated ceiling is {points(point.ceiling.estimate)}. {escape(name)} scored highest at {points(best.score.estimate)}. "
    )
    return lead


def _ceiling(point: TimeResult, bench: BenchInfo, zh: bool) -> str:
    """把共用条件紧挨上限放置，区分主结果与包含缺观测组的补充估计。"""
    n = point.counts
    heading = "起点上限" if zh else "Ceiling"
    label = (
        f"每个起点算一组，共评估 {n.graded} 组"
        if zh
        else f"{n.graded} groups scored, one per starting point"
    )
    shared = "共同条件" if zh else "Shared conditions"
    best = ""
    if point.entries:
        score = max(point.entries.values(), key=lambda entry: entry.score.estimate).score
        top = "最高得分" if zh else "Best score"
        best = (
            f'<div class="best"><b>{top}'
            f"</b><strong>{points(score.estimate)}</strong><small>{span(score.low, score.high)}</small></div>"
        )
    # 两批组相同时，补充结果只放在页尾的明细里，避免读者把相同的数字当成两种上限。
    pairs = ""
    if n.graded != n.pairs:
        all_pairs = "全部成对组" if zh else "All groups with repeated outcomes"
        pairs = f" · {all_pairs} ({n.pairs}) · {heading} {estimate(point.all_pairs_ceiling)}"
    return (
        '<div class="limit">'
        f'<div class="metrics"><div><b>{heading}</b><strong>{points(point.ceiling.estimate)}</strong>'
        f"<small>{span(point.ceiling.low, point.ceiling.high)}</small></div>{best}</div>"
        f"<div><b>{shared}</b><p>{escape(bench.shared)}</p>"
        f"<small>{label}{pairs}</small></div></div>"
    )


def _definition(pair: tuple[str, str], term: str, zh: bool) -> str:
    """网页在名词首次出现时加粗，解释文字与终端保持一致。"""
    return wording.text(pair, zh).replace(term, f"<b>{term}</b>", 1)


def _guide(zh: bool, entries: bool) -> str:
    """在首图下解释缺口和重复结果本身的差异。没有答卷时不存在缺口。"""
    title = "怎样读分数" if zh else "How to read the scores"
    sample = (
        "样本很少时，按这批组的平均值或比例猜也可能偏离 0 分。"
        if zh
        else "For small samples, guessing the sample mean or proportions can score above or below zero."
    )
    missed = _definition(wording.MISSED, "还没预测到" if zh else "Missed", zh)
    uncertain = _definition(wording.UNCERTAIN, "起点决定不了" if zh else "Uncertain", zh)
    return (
        f'<details><summary>{title}</summary><p class="guide">'
        f"{missed + '<br>' if entries else ''}{uncertain}</p><p>{sample}</p></details>"
    )


def _timeline_row(point: TimeResult, result: Result, zh: bool) -> str:
    """折叠后仍显示本时刻的上限和最高分，避免多时刻报告变成长串重复的图表。"""
    ceiling = "上限" if zh else "Ceiling"
    top = ""
    if point.entries:
        name, entry = max(point.entries.items(), key=lambda item: item[1].score.estimate)
        top = ("最高分 " if zh else "Best ") + f"{points(entry.score.estimate)} · {escape(name)}"
    return (
        f'<details class="time"><summary><b>{time_title(point, zh)}</b>'
        f"<span>{ceiling} {points(point.ceiling.estimate)}</span><span>{top}</span></summary>"
        f"{_detail(point, result, zh)}</details>"
    )


def _limits(zh: bool) -> str:
    """解释观测缺失、实验条件和个体差异对结果解读的限制。"""
    if zh:
        return (
            "<h2>这些数字不能说明什么？</h2><ul>"
            "<li>起点上限只适用于这里的共同条件。分支是从同一起点分开后各自得到的结果。"
            "如果分支互相影响，上限可能偏高，也可能偏低。如果条件不同，上限可能偏低。</li>"
            "<li>模型只能看见记录下来的信息。观测可能漏掉线索，也可能误用了分开之后的信息。</li>"
            "<li>起点决定不了的差异可能在分开时就已存在，也可能来自后来的环境、抽样或标注错误。</li>"
            "<li>这些分数描述整批起点，不能断言某一个起点会有什么结局。</li></ul>"
        )
    return (
        "<h2>What can’t these numbers tell us?</h2><ul>"
        "<li>The ceiling applies only under the shared conditions here. Each repeat from one start "
        "is a branch. Interactions between branches can push the estimate either way, while "
        "differences in their conditions can lower it.</li>"
        "<li>A model can only use recorded observations. They may omit clues or accidentally "
        "include information from after the split.</li>"
        "<li>Uncertainty may reflect differences already present at the split, later changes in "
        "environment, sampling variation or labeling errors.</li>"
        "<li>These scores describe groups as a whole. They cannot settle the fate of any one start.</li></ul>"
    )


def _notices(messages: list[str]) -> str:
    """将每条提醒放在独立段落里，演示分页时保留整条原文。"""
    if not messages:
        return ""
    items = "".join(f'<p class="warn">{escape(message)}</p>' for message in messages)
    return f'<div class="notices">{items}</div>'


def _score_notes(point: TimeResult, zh: bool) -> str:
    """在主图和重复结局之后，按答卷原顺序列明来源、区间和判词。"""
    if not point.entries:
        label = "起点决定不了" if zh else "Uncertain"
        return f"<p>{label} · {estimate(point.undecided)}</p>"
    text = []
    if point.ceiling.estimate < -ZERO_TOLERANCE or any(
        e.score.estimate < -ZERO_TOLERANCE for e in point.entries.values()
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
            f'<article><h3><span data-entry="{escape(name)}" tabindex="0">{escape(name)}</span></h3>'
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


def _detail(
    point: TimeResult, result: Result, zh: bool, question: QuestionResult | None = None
) -> str:
    """阅读先比较得分，再看共同条件与重复结局。多时刻演示选首个时刻讲解上限。"""
    multiple = len(result.timepoints) > 1
    first = point is result.timepoints[0]
    notes = wording.warning_sections(
        point.warnings, point.ceiling.estimate, zh, has_entries=bool(point.entries)
    )
    body = ""
    if point.entries:
        title = "各方法离上限还有多远" if zh else "How close does each method get to the ceiling?"
        slide = "" if multiple else ' data-slide="scores"'
        body = (
            f"<section{slide}><h2>{title}</h2>{ruler(point, zh, question is not None)}"
            f"{_notices(notes['scores'])}</section>"
        )
        if not multiple:
            body += _guide(zh, True)
    time = f" · {time_title(point, zh)}" if multiple else ""
    slide = ' data-slide="ceiling"' if first else ""
    body += (
        f"<section{slide}><h2>{'起点上限' if zh else 'Ceiling'}{time}</h2>"
        f"{_ceiling(point, result.bench, zh)}{_notices(notes['ceiling'])}"
        f'<p class="note">{wording.text(wording.INTERVAL, zh)}</p></section>'
    )
    if not multiple and not point.entries:
        body += _guide(zh, False)
    body += outcomes(
        point, zh, slide=first, unit=result.bench.unit, branch=question.branch if question else None
    )
    body += _score_notes(point, zh)
    if errors := point.typical_errors:
        items = wording.errors(
            errors.mean_guess,
            ((name, e.typical_error) for name, e in point.entries.items()),
            errors.full_start,
            zh,
        )
        values = ("，" if zh else ", ").join(map(escape, items))
        body += (
            f"<h2>{escape(wording.error_label(result.bench.unit, zh))}</h2><p>{values}</p>"
            f'<p class="note">{wording.text(wording.ERROR_GUIDE, zh)}</p>'
        )
    return body + analysis(point, result, zh, question, slides=not multiple)


def _trend(result: Result, zh: bool) -> tuple[str, str]:
    """多个时刻先概括首尾，再对照所有答卷的曲线。不同时间点可能用不同的评估组。"""
    first, last = result.timepoints[0], result.timepoints[-1]
    start, end = first.ceiling.estimate, last.ceiling.estimate
    summary = (
        f"{time_title(first, zh)} 的起点上限估计为 {points(start)} 分，"
        f"{time_title(last, zh)} 为 {points(end)} 分。"
        if zh
        else f"The estimated ceiling is {points(start)} at {time_title(first, zh).lower()} "
        f"and {points(end)} at {time_title(last, zh).lower()}."
    )
    if {g.group for g in first.groups} != {g.group for g in last.groups}:
        summary += (
            "这两个时刻的评估组不完全相同。"
            if zh
            else " The two time points cover different sets of groups."
        )
    ceiling = "起点上限" if zh else "Ceiling"
    best = ""
    title = "起点上限随时间的变化" if zh else "Ceiling over time"
    if first.entries:
        title = "起点上限和得分随时间的变化" if zh else "Ceiling and scores over time"
        a, b = (max(e.score.estimate for e in p.entries.values()) for p in (first, last))
        label = "最高得分" if zh else "Best score"
        best = f'<p class="top">{label} {points(a)} → {points(b)}</p>'
    if min(start, end) < -ZERO_TOLERANCE:
        summary += (
            "算出的上限低于零，说明同一起点的结果比随机配对的差别还大。"
            if zh
            else " A negative estimate means repeats differed more than expected by chance."
        )
    series = [(ceiling, [p.ceiling.estimate for p in result.timepoints])]
    for name in first.entries:
        series.append((name, [p.entries[name].score.estimate for p in result.timepoints]))
    times = [p.time for p in result.timepoints if p.time is not None]
    notes = wording.timed_warnings(
        ((p.time, p.warnings, p.ceiling.estimate) for p in result.timepoints), zh
    )
    chart = (
        f'<section data-slide="trend"><h2>{title}</h2>'
        f"<p>{time_title(first, zh)} → {time_title(last, zh)} · {ceiling} {points(start)} → {points(end)}</p>"
        f"{best}{line_chart(title, times, series)}{_notices(notes)}</section>"
    )
    return summary, chart


def _question(
    result: Result, zh: bool, caption: str, question: QuestionResult | None = None
) -> str:
    """起首一句话点明最高分，紧接共同刻度或时间曲线。演示另排讲述顺序。"""
    first = result.timepoints[0]
    multiple = len(result.timepoints) > 1
    summary, chart = _trend(result, zh) if multiple else (_answer(first, zh), "")
    if first.time is not None and not multiple:
        summary += f" <small>({time_title(first, zh)})</small>"
    if multiple:
        heading = "各时刻的成绩" if zh else "Results by time"
        chart += _guide(zh, bool(first.entries))
        body = f"<h2>{heading}</h2>" + "".join(
            _timeline_row(p, result, zh) for p in result.timepoints
        )
    else:
        body = _detail(first, result, zh, question)
    return (
        f'<section data-slide="question"><div class="caption">{caption}</div>'
        f'<h1>{escape(result.bench.question)}</h1><p class="lead">{summary}</p>'
        f'<p class="note">{wording.scale(not first.classes, zh)}</p></section>' + chart + body
    )


def _study(result: StudyResult, zh: bool) -> str:
    """多题先用带页内链接的总览定位，单题直接进入问题。条件对照不虚构评估组总数或上限。"""
    study = result.study
    multiple = len(result.questions) > 1
    days = ("、" if zh else ", ").join(map(time_label, study.days))
    size = (
        f"{study.cells:,} 个细胞，{study.clones:,} 个克隆，第 {days} 天"
        if zh
        else f"{study.cells:,} cells, {study.clones:,} clones, days {days}"
    )
    title = escape(study.name)
    overview = [
        f'<section data-slide="overview"><h1>{title}</h1>' if multiple else "",
        f'<div class="study"><span class="size">{"" if multiple else title + " · "}{size}</span>{checks(result, zh)}</div>',
    ]
    sections = []
    if multiple:
        cols = (
            ("题目", "克隆数", "起点上限", "最高得分")
            if zh
            else ("Question", "Clones", "Ceiling", "Best score")
        )
        overview.append(
            "<nav>" + "<div>" + "".join(f"<span>{label}</span>" for label in cols) + "</div>"
        )
    for i, q in enumerate(result.questions, 1):
        name = escape(q.name)
        caption = f"{i:02} / {len(result.questions):02}　{name}" if multiple else name
        if multiple:
            values = ["—", "—", "—"]
            marker = tip = ""
            if q.result:
                moments = q.result.timepoints
                notes = wording.timed_warnings(
                    ((p.time, p.warnings, p.ceiling.estimate) for p in moments), zh
                )
                if notes:
                    reasons = escape("\n".join(notes))
                    tip = f' data-tip="{reasons}"'
                    marker = f'<em class="warn">! {"提醒" if zh else "Note"}</em> '
                point = moments[0]
                values[:2] = [f"{point.counts.graded:,}", estimate(point.ceiling)]
                if point.entries:
                    best = max(point.entries, key=lambda s: point.entries[s].score.estimate)
                    values[2] = (
                        f"{points(point.entries[best].score.estimate)} <small>{escape(best)}</small>"
                    )
            else:
                values[1] = "条件对照" if zh else "Conditions"
            overview.append(
                f'<a href="#q{i}"{tip}><b>{i:02}　{marker}{name}</b>'
                + "".join(
                    f'<span data-label="{label}">{value}</span>'
                    for label, value in zip(cols[1:], values, strict=True)
                )
                + "</a>"
            )
        part = (
            _question(q.result, zh, caption, q)
            if q.result
            else f'<section data-slide="question"><div class="caption">{title}</div><h1>{name}</h1></section>'
            + conditions(q, zh)
        )
        back = f'<a href="#top">{"回到总览" if zh else "Overview"}</a>' if multiple else ""
        sections.append(f'<div class="question" id="q{i}" data-name="{name}">{back}{part}</div>')
    if multiple:
        overview.append("</nav></section>")
    return "".join(overview + sections)


def _controls(zh: bool, multiple: bool) -> str:
    """只在脚本可用时显示操作入口，键盘提示随报告语言切换。"""
    theme, system, light, dark, play, prev, nxt, full, close = (
        ("配色", "跟随系统", "浅色", "深色", "演示", "上一页", "下一页", "全屏", "退出")
        if zh
        else ("Theme", "System", "Light", "Dark", "Present", "Back", "Next", "Full screen", "Exit")
    )
    position = '<output id="position" aria-live="polite"></output>'
    if multiple:
        label = "总览" if zh else "Overview"
        position = (
            '<button id="overview"><span id="position" aria-live="polite"></span>'
            f" <b>{label} <kbd>O</kbd></b></button>"
        )
    return (
        f'<div class="tools"><select aria-label="{theme}"><option value="auto">{system}</option>'
        f'<option value="light">{light}</option><option value="dark">{dark}</option></select>'
        f'<button id="present">{play} <kbd>P</kbd></button></div></header>'
        f'<dialog aria-label="{play}"><div class="topline"><b>splitfate</b><span id="context"></span>'
        f'<button id="full">{full} <kbd>F</kbd></button><button id="exit">{close} <kbd>Esc</kbd></button></div>'
        f'<div id="stage" tabindex="-1"></div><footer><button id="prev">{prev} <kbd>←</kbd></button>'
        f'{position}<button id="next">{nxt} <kbd>→</kbd></button></footer></dialog>'
    )


def render(result: Result | StudyResult, lang: Language) -> str:
    """只放行随包安装的脚本。用户输入只写入转义后的正文和属性，脚本和哈希与数据无关。"""
    zh = lang == "zh"
    title = "预测成绩单" if zh else "Prediction report"
    multiple = isinstance(result, StudyResult) and len(result.questions) > 1
    if isinstance(result, StudyResult):
        name = escape(result.study.name)
        body = _study(result, zh)
    else:
        name = escape(result.bench.name)
        body = f'<div class="question" data-name="{name}">{_question(result, zh, name)}</div>'
    web = files("splitfate.report.web")
    css = web.joinpath("report.css").read_text(encoding="utf-8")
    script = web.joinpath("report.js").read_text(encoding="utf-8")
    digest = b64encode(sha256(script.encode()).digest()).decode()
    policy = f"default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-{digest}'; base-uri 'none'; form-action 'none'"
    limits = (
        f'<section data-slide="limits">{_limits(zh)}</section>'
        if isinstance(result, Result) or any(q.result for q in result.questions)
        else ""
    )
    return (
        f'<!doctype html><html lang="{escape(lang)}"><head><meta charset="utf-8">'
        f'<meta http-equiv="Content-Security-Policy" content="{policy}">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>{name} · {title}</title><style>{css}</style></head><body id="top">'
        f"<header><div><b>splitfate</b>　{title}</div>{_controls(zh, multiple)}"
        f"<main>{body}{limits}{settings(result, zh)}</main><script>{script}</script></body></html>\n"
    )
