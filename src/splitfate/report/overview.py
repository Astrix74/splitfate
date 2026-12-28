"""在研究总表前解释体检，再把通用成绩单与谱系研究特有的分层、筛法和条件对照排在一起。"""

from collections.abc import Mapping, Sequence

from ..types import Check, Language, QuestionResult, ScoreRules, StudyResult, time_label
from . import checks as labels
from . import terminal, wording
from .details import controls
from .layout import Page, pad
from .wording import points, span, text


def _checks(
    page: Page, checks: Sequence[Check], accepted: Mapping[str, str], names: Mapping[str, str]
) -> None:
    """逐项保留体检原判，给停止项附上核对方法，把使用者的放行理由与原判分开。"""
    zh = page.zh
    page.add("数据体检" if zh else "Data checks", bold=True)
    if any(c.code == "similarity" for c in checks):
        page.add(text(labels.SIMILARITY, zh))
    for check in checks:
        label = text(labels.CHECK_NAMES[check.code], zh)
        state = text(labels.CHECK_STATES[check.status], zh)
        if check.status == "stop" and check.code in accepted:
            state = "已放行" if zh else "Accepted"
        scope = page.clean(names.get(check.question, check.question) if check.question else "")
        if check.day is not None:
            day = time_label(check.day)
            scope = f"第 {day} 天" if zh else f"Day {day}"
        detail = labels.check_detail(check.code, check.status, check.values, check.names, zh)
        prefix = pad(label, 14 if zh else 20) + "  " + pad(state, 6 if zh else 8)
        line = "  ".join(filter(None, [prefix, scope, page.clean(detail)]))
        style = {"pass": "32", "warn": "33", "stop": "31", "skip": "2"}[check.status]
        if check.question and not page.fits(line, indent=2):
            page.add(f"{prefix}  {scope}", indent=2, style=style)
            page.add(page.clean(detail), indent=4, style=style)
        else:
            page.add(line.rstrip(), indent=2, style=style)
        if check.status == "stop":
            page.add(labels.stop_advice(check.code, zh), indent=4)
    for code, reason in accepted.items():
        label = text(labels.CHECK_NAMES[code], zh)
        prefix = "放行理由" if zh else "Reason for acceptance"
        page.add(
            f"{prefix} · {label}  {page.clean(reason)}"
            if not page.ascii
            else f"{prefix} - {label}  {page.clean(reason)}",
            indent=2,
        )


def render_checks(
    checks: Sequence[Check], accepted: Mapping[str, str], lang: Language, width: int, color: bool
) -> str:
    """为只检查数据的命令生成体检段落，不推断有没有做过判卷。"""
    page = Page(lang, width, color)
    _checks(page, checks, accepted, {})
    return "\n".join(page.lines)


def _scale_notes(page: Page, numeric: set[bool], has_entries: bool) -> None:
    """按研究包含的题型说明共同刻度，条件题没有总分。"""
    zh = page.zh
    if not numeric:
        return
    page.add()
    page.add(wording.scale(numeric == {True}, zh))
    if len(numeric) == 2:
        page.add(
            "数值题每次都猜平均值得 0 分。"
            if zh
            else "For numeric outcomes, guessing the mean averages 0."
        )
    page.add(text(wording.INTERVAL, zh), style="2")
    if has_entries:
        page.add(
            "差距是上限减去得分。观测中缺失的线索，换模型也未必能补上。"
            if zh
            else "The gap is the ceiling minus the score. A better model may still lack key observations."
        )


def _overview(rules: ScoreRules, page: Page, study: StudyResult) -> None:
    """按出题顺序列全研究里的题。条件对之间的克隆可能重叠，不能相加当作总数。"""
    zh = page.zh
    rows = []
    numeric = set()
    has_entries = False
    for question in study.questions:
        title = page.clean(question.name if not page.ascii else question.key)
        if question.result is None:
            link = "见条件对照" if zh else "See condition comparison"
            rows.append([title, "", link, "-", "-"])
            continue
        if any(
            p.warnings or p.ceiling.estimate < -rules.zero_tolerance
            for p in question.result.timepoints
        ):
            title = ("[提醒] " if zh else "[Note] ") + title
        point = question.result.timepoints[0]
        numeric.add(not point.classes)
        best = max(point.entries, key=lambda name: point.entries[name].score.estimate, default=None)
        row = [
            title,
            f"{point.counts.graded:,}",
            f"{points(point.ceiling.estimate)}  {span(point.ceiling.low, point.ceiling.high)}",
        ]
        if best is None:
            row.extend(["-", "-"])
        else:
            has_entries = True
            names = page.names(point.entries, max(9, min(20, page.width // 5)))
            row.extend([points(point.entries[best].score.estimate), names[best]])
        rows.append(row)
    if not rows:
        return
    headers = (
        ["题目", "克隆数", "起点上限", "最高得分", "答卷"]
        if zh
        else ["Question", "Clones", "Ceiling", "Best score", "Entry"]
    )
    if not has_entries:
        headers = headers[:-2]
        rows = [row[:-2] for row in rows]
    page.add()
    page.table(headers, rows)
    _scale_notes(page, numeric, has_entries)


def _conditions(page: Page, question: QuestionResult) -> None:
    """镜像成对的条件，按原顺序排出方阵。无可用估计时只给克隆数。"""
    zh = page.zh
    pairs = question.conditions
    labels = list(dict.fromkeys(name for pair in pairs for name in (pair.first, pair.second)))
    dash = "-" if page.ascii else "—"
    values = {}
    for pair in pairs:
        count = f"{pair.groups} 个" if zh else str(pair.groups)
        value = points(pair.agreement.estimate) if pair.agreement else f"{dash} {count}"
        values[pair.first, pair.second] = values[pair.second, pair.first] = value
    page.add(
        "条件对照 · 一致程度越高，结局越相似。"
        if zh
        else "Agreement across conditions. Higher scores mean more similar outcomes."
    )
    page.add(
        f"对角线是同一条件的不同重复。{dash} 后只列克隆数。"
        if zh
        else f"The diagonal compares repeats within one condition. {dash} precedes a clone count."
    )
    names = page.names(labels)
    rows = [[names[a], *(values.get((a, b), dash) for b in labels)] for a in labels]
    page.table(["条件" if zh else "Condition", *names.values()], rows, matrix=True)


def _strata(page: Page, question: QuestionResult, names: dict[str, str], *, early: bool) -> None:
    """早期细胞数各层列出离本层上限的差距，其他分层列出本层得分，不跨层相减。"""
    zh = page.zh
    strata = [s for s in question.strata if (s.column == "start_cells") == early]
    if not strata:
        return
    page.add()
    if early:
        page.add(
            "按早期细胞数看各答卷离本层上限还差多少"
            if zh
            else "Gap to the ceiling by early cell count",
            bold=True,
        )
    else:
        section = (
            ("其他分层 · 各答卷的得分", "Scores by subgroup")
            if names
            else ("其他分层", "Subgroups")
        )
        page.add(text(section, zh), bold=True)
    if early or not any(s.column == "start_cells" for s in question.strata):
        page.add(text(wording.STRATA, zh))
    for column in dict.fromkeys(s.column for s in strata):
        title = ("早期细胞数" if zh else "Early cells") if early else page.clean(column)
        headers = [
            title,
            "克隆数" if zh else "Clones",
            "上限" if zh else "Ceiling",
            *names.values(),
        ]
        rows = []
        for layer in strata:
            if layer.column != column:
                continue
            row = [page.clean(layer.value), f"{layer.groups:,}"]
            if layer.ceiling is None:
                row.extend(["-"] * (len(names) + 1))
            else:
                ceiling = layer.ceiling.estimate
                row.append(points(ceiling))
                for name in names:
                    score = layer.scores[name].estimate
                    row.append(points(ceiling - score if early else score))
            rows.append(row)
        page.table(headers, rows)


def _details(rules: ScoreRules, page: Page, question: QuestionResult) -> None:
    """在答卷、类型与涨幅后接上克隆分层，提醒读者筛法和打乱对照不改变判分。"""
    result = question.result
    if result is None:
        _conditions(page, question)
        return
    zh = page.zh
    names = terminal.question(rules, page, result, study=True)
    _strata(page, question, names, early=True)
    if names and any(
        e.missed.estimate > rules.zero_tolerance
        for point in result.timepoints
        for e in point.entries.values()
    ):
        page.add(text(wording.UNEXPLAINED, zh))
    if question.variants:
        page.add()
        page.add(
            "换一种筛法 · 全部成对组的上限"
            if zh
            else "Alternative filters - ceiling for all paired groups",
            bold=True,
        )
        for variant in question.variants:
            rule = text(wording.VARIANTS[variant.rule], zh)
            count = f"{variant.groups} 组" if zh else f"{variant.groups} groups"
            if not zh and variant.groups == 1:
                count = "1 group"
            if variant.ceiling is not None:
                ceiling = ("上限 " if zh else "ceiling ") + points(variant.ceiling.estimate)
            else:
                ceiling = wording.missing_ceiling(variant.groups, zh)
            page.add(f"{rule}  {count}" + ("，" if zh else ", ") + ceiling)
    controls(page, result, study=True)
    _strata(page, question, names, early=False)


def render(rules: ScoreRules, result: StudyResult, lang: Language, width: int, color: bool) -> str:
    """生成一整份研究成绩单。体检停止时到核对建议为止，不显示空成绩或文件提示。"""
    page = Page(lang, width, color)
    zh = page.zh
    study = result.study
    page.add(
        "Lineage study" if page.ascii and not study.name.isascii() else page.clean(study.name),
        bold=True,
    )
    days = ("、" if zh else ", ").join(map(time_label, study.days))
    page.add(
        f"{study.cells:,} 个细胞，{study.clones:,} 个克隆，第 {days} 天"
        if zh
        else f"{study.cells:,} cells, {study.clones:,} clones, days {days}"
    )
    if not page.ascii or study.same_start.isascii():
        page.add(page.clean(study.same_start))
    if study.source or study.license:
        metadata = []
        if study.source:
            source = (
                "See study.json"
                if page.ascii and not study.source.isascii()
                else page.clean(study.source)
            )
            metadata.append(("来源  " if zh else "Source  ") + source)
        if study.license:
            metadata.append(("许可  " if zh else "License  ") + page.clean(study.license))
        page.add("    ".join(metadata))
    page.add()
    _checks(page, result.checks, result.accepted, {q.key: q.name for q in result.questions})
    if result.questions:
        _overview(rules, page, result)
        for i, question in enumerate(result.questions, 1):
            page.add()
            title = (
                page.clean(question.key)
                if page.ascii
                else page.clean(question.name) + f"  ({page.clean(question.key)})"
            )
            page.add(f"{i} / {len(result.questions)}  {title}", bold=True)
            _details(rules, page, question)
        terminal.footer(page, result)
    return "\n".join(page.lines)
