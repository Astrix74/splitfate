"""把一项研究或一道独立试题排成一份离线网页。阅读与演示共用相同的章节。"""

from base64 import b64encode
from hashlib import sha256
from html import escape
from importlib.resources import files

from ...types import (
    Language,
    QuestionResult,
    Result,
    ScoreRules,
    StudyResult,
    day_label,
)
from .. import wording
from ..wording import points, span
from .figures import outcomes, ruler
from .guide import limitations, reading_guide, score_notes
from .layout import estimate
from .metadata import checks, settings
from .sections import analysis, conditions


def _answer(point: Result, zh: bool) -> str:
    """先用一句话解释最高分意味着什么，暂不引入读者还没见过的术语。"""
    if not point.entries:
        return (
            f"起点上限估计为 {points(point.ceiling.estimate)} 分。这次没有答卷，只看同一克隆的重复结局有多一致。"
            if zh
            else f"The estimated ceiling is {points(point.ceiling.estimate)}. No predictions were submitted."
        )
    name, best = max(point.entries.items(), key=lambda item: item[1].score.estimate)
    name = wording.entry_name(name, zh)
    lead = (
        f"起点上限估计为 {points(point.ceiling.estimate)} 分。「{escape(name)}」得分最高，拿到 {points(best.score.estimate)} 分。"
        if zh
        else f"The estimated ceiling is {points(point.ceiling.estimate)}. {escape(name)} scored highest at {points(best.score.estimate)}. "
    )
    return lead


def _ceiling(point: Result, zh: bool) -> str:
    """把共用条件紧挨上限放置，区分主结果与包含缺观测克隆的补充估计。"""
    n = point.counts
    heading = "起点上限" if zh else "Ceiling"
    label = f"共评估 {n.graded} 个克隆" if zh else f"{n.graded} clones scored"
    shared = "共同条件" if zh else "Shared conditions"
    best = ""
    if point.entries:
        score = max(point.entries.values(), key=lambda entry: entry.score.estimate).score
        top = "最高得分" if zh else "Best score"
        best = (
            f'<div class="best"><b>{top}'
            f"</b><strong>{points(score.estimate)}</strong><small>{span(score.low, score.high)}</small></div>"
        )
    # 两批克隆相同时，补充结果只放在页尾的明细里，避免读者把相同的数字当成两种上限。
    pairs = ""
    if n.graded != n.pairs:
        all_pairs = "全部成对克隆" if zh else "All clones with repeated outcomes"
        pairs = f" · {all_pairs} ({n.pairs}) · {heading} {estimate(point.all_pairs_ceiling)}"
    return (
        '<div class="limit">'
        f'<div class="metrics"><div><b>{heading}</b><strong>{points(point.ceiling.estimate)}</strong>'
        f"<small>{span(point.ceiling.low, point.ceiling.high)}</small></div>{best}</div>"
        f"<div><b>{shared}</b><p>{escape(point.bench.shared)}</p>"
        f"<small>{label}{pairs}</small></div></div>"
    )


def _notices(messages: list[str]) -> str:
    """将每条提醒放在独立段落里，演示分页时保留整条原文。"""
    if not messages:
        return ""
    items = "".join(f'<p class="warn">{escape(message)}</p>' for message in messages)
    return f'<div class="notices">{items}</div>'


def _detail(
    rules: ScoreRules,
    point: Result,
    zh: bool,
    question: QuestionResult | None = None,
) -> str:
    """先比较得分，再看共同条件与重复结局。"""
    notes = wording.warning_sections(
        rules, point.warnings, point.ceiling.estimate, zh, has_entries=bool(point.entries)
    )
    body = ""
    if point.entries:
        title = "各方法离上限还有多远" if zh else "How close does each method get to the ceiling?"
        slide = ' data-slide="scores"'
        body = (
            f"<section{slide}><h2>{title}</h2>{ruler(point, zh, question is not None)}"
            f"{_notices(notes['scores'])}</section>"
        )
        body += reading_guide(zh, True)
    slide = ' data-slide="ceiling"'
    body += (
        f"<section{slide}><h2>{'起点上限' if zh else 'Ceiling'}</h2>"
        f"{_ceiling(point, zh)}{_notices(notes['ceiling'])}"
        f'<p class="note">{wording.text(wording.INTERVAL, zh)}</p></section>'
    )
    if not point.entries:
        body += reading_guide(zh, False)
    body += outcomes(point, zh, unit=point.bench.unit, branch=question.branch if question else None)
    body += score_notes(rules, point, zh)
    if errors := point.typical_errors:
        items = wording.errors(
            errors.mean_guess,
            ((wording.entry_name(name, zh), e.typical_error) for name, e in point.entries.items()),
            errors.full_start,
            zh,
        )
        values = ("，" if zh else ", ").join(map(escape, items))
        body += (
            f"<h2>{escape(wording.error_label(point.bench.unit, zh))}</h2><p>{values}</p>"
            f'<p class="note">{wording.text(wording.ERROR_GUIDE, zh)}</p>'
        )
    return body + analysis(rules, point, zh, question)


def _question(
    rules: ScoreRules,
    result: Result,
    zh: bool,
    caption: str,
    question: QuestionResult | None = None,
) -> str:
    """起首一句话点明最高分，演示另排讲述顺序。"""
    summary = _answer(result, zh)
    body = _detail(rules, result, zh, question)
    return (
        f'<section data-slide="question"><div class="caption">{caption}</div>'
        f'<h1>{escape(result.bench.question)}</h1><p class="lead">{summary}</p>'
        f'<p class="note">{wording.scale(not result.classes, zh)}</p></section>' + body
    )


def _navigation_link(
    rules: ScoreRules, q: QuestionResult, i: int, name: str, cols: tuple[str, ...], zh: bool
) -> str:
    """将本题的提醒、克隆数和最高分排成一行，点击后直达题目。"""
    values = ["—", "—", "—"]
    marker = tip = ""
    if q.result:
        point = q.result
        sections = wording.warning_sections(
            rules, point.warnings, point.ceiling.estimate, zh, has_entries=bool(point.entries)
        )
        notes = [message for messages in sections.values() for message in messages]
        if notes:
            reasons = escape("\n".join(notes))
            tip = f' data-tip="{reasons}"'
            marker = f'<em class="warn">! {"提醒" if zh else "Note"}</em> '
        values[:2] = [f"{point.counts.graded:,}", estimate(point.ceiling)]
        if point.entries:
            best = max(point.entries, key=lambda s: point.entries[s].score.estimate)
            values[2] = (
                f"{points(point.entries[best].score.estimate)} <small>{escape(wording.entry_name(best, zh))}</small>"
            )
    else:
        values[1] = "条件对照" if zh else "Conditions"
    return (
        f'<a href="#q{i}"{tip}><b>{i:02}　{marker}{name}</b>'
        + "".join(
            f'<span data-label="{label}">{value}</span>'
            for label, value in zip(cols[1:], values, strict=True)
        )
        + "</a>"
    )


def _study(rules: ScoreRules, result: StudyResult, zh: bool) -> str:
    """多题先用带页内链接的总览定位，单题直接进入问题。条件对照不虚构评估克隆总数或上限。"""
    study = result.study
    multiple = len(result.questions) > 1
    days = ("、" if zh else ", ").join(map(day_label, study.days))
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
            overview.append(_navigation_link(rules, q, i, name, cols, zh))
        part = (
            _question(rules, q.result, zh, caption, q)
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


def render(rules: ScoreRules, result: Result | StudyResult, lang: Language) -> str:
    """只放行随包安装的脚本。用户输入只写入转义后的正文和属性，脚本和哈希与数据无关。"""
    zh = lang == "zh"
    title = "预测成绩单" if zh else "Prediction report"
    multiple = isinstance(result, StudyResult) and len(result.questions) > 1
    if isinstance(result, StudyResult):
        name = escape(result.study.name)
        body = _study(rules, result, zh)
    else:
        name = escape(result.bench.name)
        body = (
            f'<div class="question" data-name="{name}">{_question(rules, result, zh, name)}</div>'
        )
    web = files("splitfate.report.web")
    css = web.joinpath("report.css").read_text(encoding="utf-8")
    script = web.joinpath("report.js").read_text(encoding="utf-8")
    digest = b64encode(sha256(script.encode()).digest()).decode()
    policy = f"default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-{digest}'; base-uri 'none'; form-action 'none'"
    limits = (
        f'<section data-slide="limits">{limitations(zh)}</section>'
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
