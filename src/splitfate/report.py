"""按读者从看结论到复核计算的顺序，把各时刻的已判成绩排成一份离线双语网页。"""

from collections.abc import Sequence
from html import escape

from . import wording
from .figures import line_chart, score_bar
from .types import (
    BenchInfo,
    Interval,
    Language,
    QuestionResult,
    Result,
    Source,
    StudyResult,
    TimeResult,
)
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
_PARAMETERS = {
    "seed": ("固定随机顺序的种子", "Random seed"),
    "folds": ("每轮分成几份", "Splits per round"),
    "repeats": ("重复训练的轮数", "Training rounds"),
    "draws": ("估算误差的抽样次数", "Resamples for intervals"),
    "shuffles": ("打乱组号的次数", "Group shuffles"),
    "permutations": ("交换分支标签的次数", "Branch label shuffles"),
    "learning_curve": ("是否比较训练量", "Compare training sizes"),
    "fractions": ("各档训练量", "Training shares"),
    "learning_repeats": ("每档重复次数", "Rounds per training size"),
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
    if common := _common_conclusion(point, zh):
        return lead + ("<br>" if len(point.entries) > 1 else "") + common
    match best.conclusion:
        case "above_ceiling":
            return lead + (
                "它的分数比看清整个起点预计能得的分数还高，得先检查数据和训练过程。"
                if zh
                else "It did better than we would expect even with full knowledge of the start. "
                "Check the data and training procedure before interpreting this result."
            )
        case "near_ceiling":
            return lead + (
                "它可能已经接近只看起点能拿到的最高分，也可能是样本太少，看不出差别。"
                if zh
                else "It may have captured nearly everything the start can tell us, "
                "or the sample may be too small to tell."
            )
        case _:
            return lead + wording.conclusion(best.conclusion, zh)


def _estimate(value: Interval) -> str:
    """把估计值及其误差范围放在一起，以便表格换行时也能找到对应的数字。"""
    return f"{points(value.estimate)} <small>{span(value.low, value.high)}</small>"


def _time(point: TimeResult, zh: bool) -> str:
    """时间点用原表的数值表示，不假设天、秒等时间单位。"""
    assert point.time is not None
    return ("时刻 " if zh else "Time ") + wording.time_label(point.time)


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
        best = f"<div><b>{top}</b><strong>{points(score.estimate)}</strong><small>{span(score.low, score.high)}</small></div>"
    # 两批组相同时，补充结果只放在页尾的明细里，避免读者把相同的数字当成两种上限。
    pairs = ""
    if n.graded != n.pairs:
        all_pairs = "全部成对组" if zh else "All groups with repeated outcomes"
        pairs = f" · {all_pairs} ({n.pairs}) · {heading} {_estimate(point.all_pairs_ceiling)}"
    return (
        '<div class="limit">'
        f'<div class="metrics">{best}<div><b>{heading}</b><strong>{points(point.ceiling.estimate)}</strong>'
        f"<small>{span(point.ceiling.low, point.ceiling.high)}</small></div></div>"
        f"<div><b>{shared}</b><p>{escape(bench.shared)}</p>"
        f"<small>{label}{pairs}</small></div></div>"
    )


def _definition(pair: tuple[str, str], term: str, zh: bool) -> str:
    """网页在名词首次出现时加粗，解释文字与终端保持一致。"""
    return wording.text(pair, zh).replace(term, f"<b>{term}</b>", 1)


def _guide(zh: bool, entries: bool) -> str:
    """看过上限后就地解释缺口和重复结果本身的差异。没有答卷时不存在缺口。"""
    missed = _definition(wording.MISSED, "还没预测到" if zh else "Missed", zh)
    uncertain = _definition(wording.UNCERTAIN, "起点决定不了" if zh else "Uncertain", zh)
    return f'<p class="guide">{missed + "<br>" if entries else ""}{uncertain}</p>'


def _intro(result: Result, zh: bool) -> str:
    """单时刻点明最高分，多时刻列出首尾的上限估计，并说明评估组是否有变化。"""
    first, last = result.timepoints[0], result.timepoints[-1]
    sample = (
        "样本很少时，按这一批的比例猜也可能偏离 0 分。"
        if zh
        else "With small samples, guessing this sample's proportions can score above or below zero."
    )
    if not first.classes:
        sample = (
            "样本很少时，猜这一批的平均值也可能偏离 0 分。"
            if zh
            else "With small samples, guessing the sample mean can give a score other than zero."
        )
    guide = f"{wording.scale(not first.classes, zh)} <small>{sample}</small>"
    if len(result.timepoints) == 1:
        summary = _answer(first, zh)
        if first.time is not None:
            summary += f" <small>({_time(first, zh)})</small>"
        return (
            f'<p class="lead">{summary}</p>'
            + _ceiling(first, result.bench, zh)
            + f"<details><summary>{'怎样读分数' if zh else 'How to read the scores'}</summary><p>{guide}</p>"
            + _guide(zh, bool(first.entries))
            + "</details>"
        )
    start, end = first.ceiling.estimate, last.ceiling.estimate
    summary = (
        f"{_time(first, zh)} 的起点上限估计为 {points(start)} 分，"
        f"{_time(last, zh)} 为 {points(end)} 分。"
        if zh
        else f"The estimated ceiling is {points(start)} at {_time(first, zh).lower()} "
        f"and {points(end)} at {_time(last, zh).lower()}."
    )
    if {g.group for g in first.groups} != {g.group for g in last.groups}:
        summary += (
            "这两个时刻的评估组不完全相同。"
            if zh
            else " The two time points cover different sets of groups."
        )
    ceiling = "起点上限" if zh else "Ceiling"
    shared = "共同条件" if zh else "Shared conditions"
    best = ""
    title = "起点上限随时间的变化" if zh else "Ceiling over time"
    if first.entries:
        title = "起点上限和得分随时间的变化" if zh else "Ceiling and scores over time"
        a, b = (max(e.score.estimate for e in p.entries.values()) for p in (first, last))
        label = "最高得分" if zh else "Best score"
        best = f'<p class="top">{label} {points(a)} → {points(b)}</p>'
    if min(start, end) < -wording.ZERO_TOLERANCE:
        summary += (
            "算出的上限低于零，说明同一起点的结果比随机配对的差别还大。"
            if zh
            else " A negative estimate means repeats differed more than expected by chance."
        )
    series = [(ceiling, [p.ceiling.estimate for p in result.timepoints])]
    for name in first.entries:
        series.append((name, [p.entries[name].score.estimate for p in result.timepoints]))
    times = [p.time for p in result.timepoints if p.time is not None]
    return (
        f'<p class="lead">{summary}</p><p>{guide}</p><div class="limit">'
        f"<div><b>{ceiling}</b> · {_time(first, zh)} → {_time(last, zh)}<br>"
        f"<strong>{points(start)} → {points(end)}</strong>{best}</div>"
        f"<div><b>{shared}</b><p>{escape(result.bench.shared)}</p></div></div>"
        f"<h2>{title}</h2>{line_chart(title, times, series)}{_guide(zh, bool(first.entries))}"
    )


def _table(headers: tuple[str, ...], rows: Sequence[tuple[str, ...]]) -> str:
    """给已转义的内容加上行列标题，让读屏软件能对应每个数字和它的含义。"""
    columns = "".join(f'<th scope="col">{label}</th>' for label in headers)
    body = "".join(
        f'<tr><th scope="row">{name}</th>'
        + "".join(
            f'<td data-label="{escape(header)}">{cell}</td>'
            for header, cell in zip(headers[1:], cells, strict=True)
        )
        + "</tr>"
        for name, *cells in rows
    )
    table = '<table class="wide">' if len(headers) > 3 else "<table>"
    return f"{table}<thead><tr>{columns}</tr></thead><tbody>{body}</tbody></table>"


def _scores(point: TimeResult, zh: bool, study: bool, multiple: bool) -> str:
    """按提交顺序逐份展示三段分数、来源和结论，连同本时刻的样本警告。"""
    heading = "各份答卷的成绩" if zh else "Scores by entry"
    labels = ("得分", "还没预测到", "起点决定不了") if zh else ("Score", "Missed", "Uncertain")
    zero_note = (
        "竖线表示零分，负数画在左侧，正数画在右侧。"
        if zh
        else "The vertical line marks zero. Negative values extend left, positive values right."
    )
    notes = wording.text(wording.INTERVAL, zh)
    text = []
    if not point.entries:
        text.append(f"<p>{labels[-1]} · {_estimate(point.undecided)}</p>")
    for warning in point.warnings:
        text.append(f'<p class="warn">{wording.warning(warning, zh)}</p>')
    if point.ceiling.estimate < -wording.ZERO_TOLERANCE:
        text.append(f'<p class="warn">{wording.text(wording.NEGATIVE, zh)}</p>')
    if not point.entries:
        return "".join(text) + f'<p class="note">{notes}</p>'
    text.append(f'<h2>{heading}</h2><p class="note">{notes}</p>')
    common = _common_conclusion(point, zh)
    # 单时刻的共同结论已经在页首。多时刻的摘要只概括趋势，结论放在各时刻的成绩条前。
    if multiple and common:
        text.append(f"<p>{common}</p>")
    tracks = wording.track_titles({k: e.source for k, e in point.entries.items()}, zh, study)
    for name, entry in point.entries.items():
        if name in tracks:
            text.append(f'<h3 class="track">{tracks[name]}</h3>')
        bar = score_bar(labels, (entry.score, entry.missed, point.undecided), name, zero_note)
        note = "" if common else f"<p>{wording.conclusion(entry.conclusion, zh)}</p>"
        text.append(
            f"<article><h3>{escape(name)}</h3> <small>{wording.text(_SOURCES[entry.source], zh)}</small>"
            f"{bar}{note}</article>"
        )
    if "walk_fit" in point.entries and point.entries["walk_fit"].source == "walk":
        text.append(f'<p class="note">{wording.text(wording.WALK, zh)}</p>')
    if any(e.source in ("walk", "fates") for e in point.entries.values()):
        text.append(f'<p class="note">{wording.text(wording.LATE_CELLS, zh)}</p>')
    if any(e.source == "fates" for e in point.entries.values()):
        text.append(f'<p class="note">{wording.text(wording.FATES, zh)}</p>')
    return "".join(text)


def _breakdown(point: TimeResult, zh: bool) -> str:
    """只在拆分有效时展示两种差异，明确这里重新选过组。"""
    parts = point.undecided_parts
    if parts is None:
        return ""
    if zh:
        title = "起点决定不了的部分从哪里来？"
        intro = (
            f"只看每个分支至少有两条记录的 {parts.groups} 个成对组。"
            "这批组可能与评估组不同，两项相加不一定等于成绩条上的数字。"
        )
        headers = ("差异的来源", "分数和误差范围")
        within = "分支内混合<small>同一个分支里就有不同结局。</small>"
        between = "分支间差异<small>各分支的结局比例不同。</small>"
    else:
        title = "Why do identical starts give different outcomes?"
        intro = (
            f"Only {parts.groups} groups had at least two records in every branch. "
            "These may differ from the groups scored above, so the totals may differ too."
        )
        headers = ("Source of uncertainty", "Points and interval")
        within = "Within branches<small>Results vary even within a single branch.</small>"
        between = "Between branches<small>Outcome proportions differ across branches.</small>"
    if not point.classes:
        between = (
            "分支间差异<small>各分支的平均值不同。</small>"
            if zh
            else "Between branches<small>Average outcomes differ across branches.</small>"
        )
    if parts.between.estimate < -wording.ZERO_TOLERANCE:
        label = "分支间差异" if zh else "Between branches"
        between = f"{label}<small>{wording.text(wording.NEGATIVE_BETWEEN, zh)}</small>"
    rows = [(within, _estimate(parts.within)), (between, _estimate(parts.between))]
    return f"<h2>{title}</h2><p>{intro}</p>{_table(headers, rows)}"


def _comparison(point: TimeResult, zh: bool) -> str:
    """用判卷时配对算出的得分差比较每份答卷，命中率仅供直观参考。"""
    baseline = next(iter(point.entries))
    reference = wording.text(wording.REFERENCE, zh)
    headers: tuple[str, ...]
    if zh:
        title = "与基准的比较"
        intro = f"以第一份答卷「{escape(baseline)}」为基准，在同一批组上比较。"
        headers = ("答卷", "得分", "与基准的得分差")
    else:
        title = "How do the entries compare?"
        intro = f"The first entry, {escape(baseline)}, is the baseline. We compare scores on the same groups."
        headers = ("Entry", "Score", "Difference vs baseline")
    compare_walk = any(e.versus_walk is not None for e in point.entries.values())
    if compare_walk:
        intro += (
            "同时与校准后的随机游走 walk_fit 比较，正数表示得分更高。"
            if zh
            else " We also compare against the calibrated random walk, walk_fit. Positive differences mean higher scores."
        )
        headers += ("与 walk_fit 的得分差" if zh else "Difference vs walk_fit",)
    if point.classes:
        intro += (
            "命中率只看每次猜得最有把握的那一类占了多少，供参考。"
            if zh
            else " The hit rate is the average share of outcomes in each prediction’s most likely category."
        )
        headers += ("命中率" if zh else "Hit rate",)
    rows = []
    for name, entry in point.entries.items():
        row: tuple[str, ...] = (
            escape(name),
            points(entry.score.estimate),
            reference if name == baseline else _estimate(entry.versus_baseline),
        )
        if compare_walk:
            walk = _estimate(entry.versus_walk) if entry.versus_walk else "—"
            row += (reference if name == "walk_fit" else walk,)
        if entry.accuracy is not None:
            row += (f"{points(entry.accuracy)}%",)
        rows.append(row)
    return f"<h2>{title}</h2><p>{intro}</p>{_table(headers, rows)}"


def _learning(point: TimeResult, result: Result, zh: bool) -> str:
    """将同一批组上的学习曲线叠在一起，按最后两档的配对误差范围解释涨幅。"""
    curves = [(k, e.learning_curve) for k, e in point.entries.items() if e.learning_curve]
    if not curves:
        return ""
    title = "增加训练数据有用吗？" if zh else "Does more training data help?"
    labels = (
        ("训练量", "平均训练组数", "得分和误差范围")
        if zh
        else ("Training share", "Mean groups used", "Score and interval")
    )
    fractions = [p.fraction for p in curves[0][1].points]
    series = [(name, [p.score.estimate for p in curve.points]) for name, curve in curves]
    text = [f"<h2>{title}</h2>", line_chart(title, fractions, series, percent=True)]
    main = result.settings.get("repeats")
    rounds = result.settings.get("learning_repeats")
    if isinstance(main, int) and isinstance(rounds, int):
        explanation = (
            f"100% 指每折可用的全部训练组，主表用 {main} 轮，曲线每档用 {rounds} 轮，"
            "两处各自平均预测后计分，结果可能不同。"
            if zh
            else f"100% uses all training groups in each fold. The table averages predictions over {main} "
            f"{'round' if main == 1 else 'rounds'} and the curve over {rounds} per point, so scores can differ."
        )
        text.append(f'<p class="note">{explanation}</p>')
    for name, curve in curves:
        note = wording.gain_note(curve.gain.low > 0, zh)
        gain = wording.text(wording.GAIN, zh)
        detail = "查看各档成绩" if zh else "Scores by training size"
        rows = [(f"{p.fraction:.0%}", f"{p.groups:,.1f}", _estimate(p.score)) for p in curve.points]
        text.append(
            f"<h3>{escape(name)}</h3><p>{gain} · {_estimate(curve.gain)}</p><p>{note}</p>"
            f"<details><summary>{detail}</summary>{_table(labels, rows)}</details>"
        )
    return "".join(text)


def _clues(point: TimeResult, zh: bool) -> str:
    """每份答卷独立挑选线索最强的十组，保留分支分布和模型预测以便查错。"""
    if not point.groups:
        return ""

    def outcome(values: tuple[float, ...]) -> str:
        """数值按原单位显示。类别仅列非零项，逐项注明类别名。"""
        if not point.classes:
            return str(values[0]).removesuffix(".0")
        return " · ".join(
            f"{escape(label)} {points(value)}%"
            for label, value in zip(point.classes, values, strict=True)
            if value
        )

    count = min(10, len(point.groups))
    if zh:
        title = f"最值得看的 {count} 组"
        intro = "先看各分支结果一致、模型却没猜准的组。线索分数越高，这种反差越大。"
        labels = ("组编号 / 一致率", "各分支的结果", "预测 / 线索分数")
    else:
        title = f"Groups worth a closer look ({count})"
        intro = (
            "Look for groups where branches agreed but the model missed the outcome. "
            "A higher clue score means a larger mismatch."
        )
        labels = ("Group / agreement", "Observed by branch", "Prediction / clue score")
    suffix = "%" if point.classes else ""
    if not point.classes:
        labels = (
            ("组编号 / 一致得分", "各分支平均值", "预测 / 线索分数")
            if zh
            else ("Group / agreement score", "Branch means", "Prediction / clue score")
        )
        intro = (
            "一致得分越高，分支越接近。线索分数越高，模型在这一组离上限越远。"
            if zh
            else "Higher agreement scores mean closer outcomes. Higher clue scores mean larger gaps to the ceiling."
        )
    text = [f"<h2>{title}</h2><p>{intro}</p>"]
    for name in point.entries:
        ranked = sorted(point.groups, key=lambda g: (-g.clues[name], g.group))
        rows = [
            (
                f"{escape(g.group)}<small>{points(g.agreement)}{suffix}</small>",
                "<br>".join(
                    f"<b>{escape(branch)}</b> · {outcome(values)}"
                    for branch, values in g.branches.items()
                ),
                f"{outcome(g.forecasts[name])}<small>{points(g.clues[name])}</small>",
            )
            for g in ranked[:count]
        ]
        text.append(f"<details><summary>{escape(name)}</summary>{_table(labels, rows)}</details>")
    return "".join(text)


def _checks(study: StudyResult, question: QuestionResult | None, zh: bool) -> str:
    """页首概括与本题有关的体检。逐项结果可展开，放行理由直接显示。"""
    checks = [
        c for c in study.checks if not c.question or not question or c.question == question.key
    ]
    if not checks:
        return ""
    rows = []
    states = []
    names = {q.key: q.name for q in study.questions}
    for check in checks:
        label = wording.text(wording.CHECK_NAMES[check.code], zh)
        if check.day is not None:
            day = wording.time_label(check.day)
            label += f" · 第 {day} 天" if zh else f" · Day {day}"
        if check.question:
            label += " · " + escape(names.get(check.question, check.question))
        state = wording.text(wording.CHECK_STATES[check.status], zh)
        if check.status == "stop" and check.code in study.accepted:
            state = "已放行" if zh else "Accepted"
        states.append(state)
        info = wording.check_detail(check.code, check.status, check.values, check.names, zh)
        if check.status == "stop":
            info += " " + wording.stop_advice(check.code, zh)
        rows.append((label, state, escape(info)))
    headers = ("检查项", "结果", "依据") if zh else ("Check", "Status", "Evidence")
    title = "数据体检" if zh else "Data checks"
    summary = " · ".join(
        [
            title,
            *(
                f"{label} {states.count(label)} 项" if zh else f"{label} {states.count(label)}"
                for label in dict.fromkeys(states)
            ),
        ]
    )
    guide = (
        wording.text(wording.SIMILARITY, zh) if any(c.code == "similarity" for c in checks) else ""
    )
    section = f'<details class="checks"><summary>{summary}</summary><p>{guide}</p>{_table(headers, rows)}</details>'
    for code, reason in study.accepted.items():
        name = wording.text(wording.CHECK_NAMES[code], zh)
        prefix = "放行理由" if zh else "Reason for acceptance"
        section += f'<p class="warn">{name} · {prefix} · {escape(reason)}</p>'
    return section


def _classes(point: TimeResult, zh: bool) -> str:
    """用变异份额给类型排序，只在有答卷时列出最高分及其提交者。"""
    if not point.by_class and not point.rare_classes:
        return ""
    title = "每种类型" if zh else "By class"
    headers: tuple[str, ...] = ("类型", "份额", "上限") if zh else ("Class", "Share", "Ceiling")
    if point.entries:
        headers += ("最高得分" if zh else "Best score",)
    rows = []
    for item in sorted(point.by_class, key=lambda c: -c.share):
        row: tuple[str, ...] = (escape(item.name), f"{item.share:.1%}", _estimate(item.ceiling))
        if point.entries:
            best = max(item.scores, key=lambda name: item.scores[name].estimate, default=None)
            row += (f"{escape(best)} · {_estimate(item.scores[best])}" if best else "—",)
        rows.append(row)
    body = f"<h2>{title}</h2>"
    if rows:
        guide = wording.class_share(bool(point.rare_classes), zh)
        body += f"<p>{guide}</p>{_table(headers, rows)}"
        warning = wording.class_warning(
            ((c.name, c.groups) for c in point.by_class), point.counts.graded, zh
        )
        if warning:
            body += f'<p class="note">{escape(warning)}</p>'
    if point.rare_classes:
        label = "不足 20 组的类型" if zh else "Classes in fewer than 20 groups"
        body += f'<p class="note">{label} · {escape(", ".join(point.rare_classes))}</p>'
    return body


def _strata(question: QuestionResult, zh: bool, *, early: bool) -> str:
    """各层单独列出上限和得分。早期细胞数另列差距，不用两个区间相减去估计差距的区间。"""
    layers = [s for s in question.strata if (s.column == "start_cells") == early]
    if not layers:
        return ""
    title = "其他分层" if zh else "Other subgroups"
    if early:
        title = "测到的早期细胞数与预测差距" if zh else "Gaps by early cell count"
    body = [f"<h2>{title}</h2><p>{wording.text(wording.STRATA, zh)}</p>"]
    headers: tuple[str, ...] = ("答卷", "得分") if zh else ("Entry", "Score")
    if early:
        headers += ("距本层上限" if zh else "Gap to subgroup ceiling",)
    for layer in layers:
        key = ("早期细胞数" if zh else "Early cells") if early else escape(layer.column)
        count = f"{layer.groups} 个克隆" if zh else f"{layer.groups} clones"
        heading = f"{key} · {escape(layer.value)} · {count}"
        if layer.ceiling is not None:
            limit = "上限" if zh else "Ceiling"
            heading += f" · {limit} {_estimate(layer.ceiling)}"
        if not layer.scores or layer.ceiling is None:
            body.append(f"<p>{heading}</p>")
            continue
        rows = []
        for name, score in layer.scores.items():
            row: tuple[str, ...] = (escape(name), _estimate(score))
            if early:
                row += (points(layer.ceiling.estimate - score.estimate),)
            rows.append(row)
        body.append(f"<details><summary>{heading}</summary>{_table(headers, rows)}</details>")
    return "".join(body)


def _variants(question: QuestionResult, zh: bool) -> str:
    """筛法换了样本，只在各自合格的成对组上报告上限。"""
    if not question.variants:
        return ""
    title = "换一种筛法" if zh else "Alternative filters"
    headers = ("筛法", "成对组数", "上限") if zh else ("Filter", "Paired groups", "Ceiling")
    rows = [
        (
            wording.text(wording.VARIANTS[v.rule], zh),
            str(v.groups),
            _estimate(v.ceiling) if v.ceiling else wording.missing_ceiling(v.groups, zh),
        )
        for v in question.variants
    ]
    return f"<h2>{title}</h2>{_table(headers, rows)}"


def _controls(point: TimeResult, result: Result, zh: bool, study: bool) -> str:
    """将环境调整与打乱对照放在一起，说明二者仅供核对主上限。"""
    if not point.adjusted and not point.shuffled:
        return ""
    title = "上限的对照" if zh else "Checks on the ceiling"
    body = [f"<h2>{title}</h2>"]
    if point.adjusted:
        label = "扣除环境差异后的上限" if zh else "Ceiling adjusted for environment"
        note = (
            "只供参考，得分和差距仍按原上限比较。"
            if zh
            else "Scores and gaps still use the original ceiling."
        )
        body.append(f"<p>{label} · {_estimate(point.adjusted)}</p><p class='note'>{note}</p>")
    if control := point.shuffled:
        label = "打乱克隆" if study else "打乱组号"
        if not zh:
            label = "Shuffle clones" if study else "Shuffle groups"
        if "shuffles" in result.settings:
            n = escape(str(result.settings["shuffles"]))
            label += f" {n} 次" if zh else f" {n} times"
        body.append(f"<p>{label} · {wording.control(control.mean, control.sd, control.p, zh)}</p>")
    return "".join(body)


def _detail(
    point: TimeResult, result: Result, zh: bool, question: QuestionResult | None = None
) -> str:
    """按设计稿的阅读顺序组织单个时刻。只有上限时跳过依赖答卷的所有小节。"""
    body = _scores(point, zh, question is not None, len(result.timepoints) > 1)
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
    body += _breakdown(point, zh)
    if point.entries:
        body += _comparison(point, zh)
    body += _classes(point, zh)
    if point.entries:
        body += _learning(point, result, zh)
    if question:
        body += _strata(question, zh, early=True)
        if any(e.missed.estimate > wording.ZERO_TOLERANCE for e in point.entries.values()):
            body += f"<p>{wording.text(wording.UNEXPLAINED, zh)}</p>"
        body += _variants(question, zh)
    body += _controls(point, result, zh, question is not None)
    if question:
        body += _strata(question, zh, early=False)
    if point.entries:
        body += _clues(point, zh)
    return body


def _timeline_row(point: TimeResult, result: Result, zh: bool) -> str:
    """折叠后仍显示本时刻的上限和最高分，避免多时刻报告变成长串重复的图表。"""
    ceiling = "上限" if zh else "Ceiling"
    top = ""
    if point.entries:
        name, entry = max(point.entries.items(), key=lambda item: item[1].score.estimate)
        top = ("最高分 " if zh else "Best ") + f"{points(entry.score.estimate)} · {escape(name)}"
    return (
        f'<details class="time"><summary><b>{_time(point, zh)}</b>'
        f"<span>{ceiling} {points(point.ceiling.estimate)}</span><span>{top}</span></summary>"
        f"{_ceiling(point, result.bench, zh)}{_detail(point, result, zh)}</details>"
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


def _facts(items: list[tuple[str, object]]) -> str:
    """统一转义元数据的键和值，包括设置名、文件名和各预测表的名称。"""
    return (
        '<dl class="facts">'
        + "".join(f"<dt>{escape(key)}</dt><dd>{escape(str(value))}</dd>" for key, value in items)
        + "</dl>"
    )


def _settings(result: Result, zh: bool) -> str:
    """在页尾折叠逐时刻样本数、计算参数、软件版本和校验输入文件所需的指纹。"""
    title = "计算设置与数据指纹" if zh else "Calculation settings and data fingerprints"
    text = [f'<details class="settings"><summary>{title}</summary>']
    for p in result.timepoints:
        n = p.counts
        heading = "各类组数" if zh else "Group counts"
        if p.time is not None:
            heading += f" · {_time(p, zh)}"
        counts: list[tuple[str, object]] = [
            ("评估组" if zh else "Scored", n.graded),
            ("训练组" if zh else "Training", n.training),
            ("全部成对组" if zh else "Two or more branches", n.pairs),
            (
                "全部成对组的起点上限" if zh else "Ceiling for all repeated groups",
                f"{points(p.all_pairs_ceiling.estimate)} {span(p.all_pairs_ceiling.low, p.all_pairs_ceiling.high)}",
            ),
            ("单分支组" if zh else "One branch", n.single),
            (
                "缺观测的成对组" if zh else "Repeated groups without observations",
                n.unobserved_pairs,
            ),
            ("有观测但没有结局" if zh else "Observed without outcomes", n.unmatched_observations),
        ]
        if p.classes:
            counts.append(("结局类别" if zh else "Outcomes", ", ".join(p.classes)))
        elif result.bench.unit:
            counts.append(("结局单位" if zh else "Outcome unit", result.bench.unit))
        for name, ignored in n.ignored_predictions.items():
            counts.append((("忽略的预测组 · " if zh else "Ignored predictions · ") + name, ignored))
        text.append(f"<h3>{heading}</h3>{_facts(counts)}")
    text.append("<h3>计算参数</h3>" if zh else "<h3>Parameters</h3>")
    parameters: list[tuple[str, object]] = []
    for key, value in result.settings.items():
        label = wording.text(_PARAMETERS.get(key, (key, key)), zh)
        if isinstance(value, bool):
            value = wording.text(("是", "Yes") if value else ("否", "No"), zh)
        elif isinstance(value, tuple):
            value = ", ".join(f"{fraction:.0%}" for fraction in value)
        parameters.append((label, value))
    text.append(_facts(parameters))
    text.append("<h3>软件版本</h3>" if zh else "<h3>Software versions</h3>")
    text.append(_facts(list(result.software.items())))
    if result.inputs:
        text.append(
            "<h3>文件指纹（SHA-256）</h3>" if zh else "<h3>File fingerprints (SHA-256)</h3>"
        )
        unit = "行" if zh else "rows"
        text.append(_facts([(f"{f.name} · {f.rows} {unit}", f.sha256) for f in result.inputs]))
    return "".join(text) + "</details>"


def render(
    result: Result,
    lang: Language,
    study: StudyResult | None = None,
    question: QuestionResult | None = None,
) -> str:
    """生成无脚本、无外部依赖的完整网页。只用结果中的数据，不写入生成时间。"""
    zh = lang == "zh"
    bench = result.bench
    title = "预测成绩单" if zh else "Prediction report"
    name = escape(bench.name)
    if len(result.timepoints) == 1:
        body = _detail(result.timepoints[0], result, zh, question)
    else:
        heading = "各时刻的成绩" if zh else "Results by time"
        body = f"<h2>{heading}</h2>" + "".join(
            _timeline_row(p, result, zh) for p in result.timepoints
        )
    checks = _checks(study, question, zh) if study else ""
    facts: list[tuple[str, object]] = [
        ("同一起点" if zh else "What counts as one start", bench.same_start)
    ]
    if bench.source:
        facts.append(("数据来源" if zh else "Source", bench.source))
    if bench.license:
        facts.append(("许可证" if zh else "License", bench.license))
    return (
        f'<!doctype html><html lang="{escape(lang)}"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">"
        f"<title>{name} · {title}</title><style>{_STYLE}</style></head><body>"
        f"<header><span><b>splitfate</b> / {title}</span><span>{name}</span></header>"
        f"<main>{checks}<h1>{escape(bench.question)}</h1>{_intro(result, zh)}{body}"
        f"{_limits(zh)}{_facts(facts)}{_settings(result, zh)}</main></body></html>\n"
    )


# 标签独立于图形宽度。大屏留白控制行长，小屏只改变排列，不缩小图中文字。
_STYLE = """
:root {
  color-scheme: light dark;
  --paper: #fcfcf9; --ink: #162b33; --muted: #495f67; --line: #c8d1d1;
  --sea: #006e65; --rust: #a74813; --iris: #6750a2; --quiet: #e0e6e6; --gold: #ce7634;
}
@media (prefers-color-scheme:dark) {
  :root {
    --paper: #101b20; --ink: #eff5f4; --muted: #b3c7c9; --line: #3b5058;
    --sea: #69d8c0; --rust: #ffb97d; --iris: #bbadff; --quiet: #334750; --gold: #f4ad6c;
  }
}
* { box-sizing: border-box }
body {
  background: var(--paper); color: var(--ink); margin: auto; max-width: 960px;
  padding: 0 clamp(18px, 4vw, 44px) 4rem; font: 16px/1.65 system-ui, sans-serif;
  font-variant-numeric: tabular-nums; overflow-wrap: anywhere;
}
header {
  display: flex; justify-content: space-between; align-items: baseline; gap: 1rem;
  border-bottom: 1px solid var(--ink); padding: 1.3rem 0 .8rem; color: var(--muted);
  font-size: .94rem;
}
header b { font-size: 1.2rem; color: var(--sea); letter-spacing: -.04em }
header span:first-child { flex-shrink: 0 }
header span:last-child { text-align: right }
h1, h2, h3, strong { line-height: 1.3; text-wrap: balance }
h1 { margin: 1em 0 .4em; font-size: clamp(1.65rem, 4vw, 2.45rem); letter-spacing: -.035em }
h2 { margin: 2rem 0 .6rem; border-top: 1px solid var(--ink); padding-top: 1rem; font-size: 1.35rem }
h3 { font-size: 1.13rem; margin: 1.2rem 0 .35rem }
p, ul { margin: .35rem 0 }
ul { padding-left: 1.25rem }
li { margin: .3rem 0 }
b { font-weight: 650 }
small, .note { font-size: .9rem; color: var(--muted) }
.lead { font-size: 1.13rem }
.guide { margin: 1rem auto; color: var(--muted) }
.guide b { color: var(--ink) }
.limit {
  display: grid; grid-template-columns: 2fr 3fr; align-items: center; gap: 1.5rem;
  padding: 1.1rem 0; border-block: 1px solid var(--line); margin: 1rem 0 .75rem;
}
.metrics { display: grid; grid-auto-flow: column; grid-auto-columns: minmax(0, 1fr); gap: 1rem }
.metrics strong { display: block }
.limit strong { font-size: clamp(2rem, 4vw, 2.75rem); letter-spacing: -.04em }
.metrics div:first-child:not(:last-child) strong, .top { color: var(--sea) }
.top { font-weight: 650 }
.limit p { margin: 0 }
.warn { color: var(--rust); border-left: 3px solid; padding-left: .8rem; margin-top: .85rem }
article { break-inside: avoid; padding: 1rem 0 }
.track { color: var(--sea); padding-top: 1rem; border-top: 1px solid var(--line) }
.checks { color: var(--muted); border-top: none }
.checks summary { font-size: .94rem; padding-bottom: .25rem }
article + article, details { border-top: 1px solid var(--line) }
.limit + details { border-top: none }
article h3 { display: inline; margin-right: .55rem }
figure, dl, dd { margin: 0 }
.bar { display: block; width: 100%; height: 38px; margin: .7rem 0 }
.score { fill: var(--sea) }
.missed { fill: var(--gold) }
.undecided { fill: var(--quiet); stroke: var(--muted); stroke-width: 1.5 }
.labels { display: grid; grid-template-columns: repeat(3,minmax(0,1fr)); gap: .6rem }
.labels dt { font-weight: 550 }
.labels dt svg { width: 1.35rem; height: .74rem; margin-right: .38rem }
.labels strong { display: block; font-size: 1.85rem; letter-spacing: -.03em }
.labels div:first-child strong { color: var(--sea) }
.labels div:nth-child(2) strong { color: var(--rust) }
article p { margin-top: .75rem }
table { width: 100%; border-collapse: collapse; table-layout: fixed; margin: .85rem 0 }
th, td { font-weight: 400; text-align: left; vertical-align: top; padding: .6rem .45rem .6rem 0;
  border-bottom: 1px solid var(--line) }
thead th { color: var(--muted); font-size: .9rem }
tbody th { font-weight: 600 }
table small { display: block; font-weight: 400 }
summary { cursor: pointer; padding: .75rem 0; font-weight: 600 }
summary::marker, summary:hover, summary:focus-visible { color: var(--sea) }
.time { margin: 0 }
.time > summary span { font-weight: 400; margin-left: 1.5rem }
.time[open] { padding-bottom: 1.5rem }
.time[open] > summary { color: var(--sea); font-size: 1.12rem }
.chart { margin: 1rem 0 2.6rem; font-size: .9rem; break-inside: avoid }
.chart ul { display: flex; flex-wrap: wrap; list-style: none; gap: 0 1.5rem; padding: 0 }
.chart li svg { width: 2.25rem; height: .85rem; margin-right: .4rem }
.plot { position: relative; margin: 1.35rem 1rem 0 3.4rem; height: clamp(185px, 23vw, 250px) }
.plot > svg { position: absolute; width: 100%; height: 100%; overflow: visible }
.marker { position: absolute; transform: translate(-50%, -50%); border: 1px solid;
  border-radius: 50%; padding: 0 .22em; min-width: 1.45em; text-align: center;
  font: bold .78rem/1.35 system-ui; background: var(--paper) }
.grid span { position: absolute; right: 0; width: 100%; border-top: 1px solid var(--line);
  line-height: 0; text-indent: -3.3rem; color: var(--muted) }
.axis { position: absolute; width: 100%; top: 100%; margin-top: .65rem; color: var(--muted) }
.axis span { position: absolute; transform: translateX(-50%) }
.axis span:last-child { right: 0; transform: none }
.axis span:first-child { left: 0; transform: none }
.facts { display: grid; grid-template-columns: 1fr 2fr; gap: .35rem 1rem; margin: 1rem 0 }
.facts dt { color: var(--muted) }
.settings { border-block: 1px solid var(--ink); margin-top: 1.75rem }
@media (max-width: 620px) {
  header { padding-top: .7rem; flex-wrap: wrap; gap: 0 .6rem }
  header span:last-child { text-align: left }
  h1 { margin-top: .7em; font-size: 1.5rem }
  .lead { font-size: 1.03rem }
  .limit { grid-template-columns: 1fr; gap: .55rem; padding: .75rem 0 }
  h2 { margin-top: 1.15rem; padding-top: .7rem; font-size: 1.22rem }
  .labels, table, .facts { font-size: .9rem }
  .wide, .wide tbody { display: block }
  .wide thead { position: absolute; clip-path: inset(50%); width: 1px; height: 1px; overflow: hidden }
  .wide tbody tr { display: grid; grid-template-columns: repeat(2,minmax(0,1fr));
    gap: .3rem 1rem; padding: .65rem 0; border-bottom: 1px solid var(--line) }
  .wide tbody th { grid-column: 1/-1; color: var(--sea); font-size: 1rem }
  .wide tbody th, .wide td { padding: 0; border: 0 }
  .wide td::before { display: block; content: attr(data-label); color: var(--muted); font-size: .82rem }
  .wide td small { display: inline-block; margin-left: .25em; font-size: .82rem }
  .labels { gap: .3rem }
  .labels dt svg { width: 1rem; margin-right: .2rem }
  .labels strong { font-size: 1.55rem }
  .time > summary span { margin-left: .75rem }
  .time > summary span:last-child { display: block; margin-left: 1.1rem; font-size: .94rem }
  .plot { margin-right: .45rem }
  .chart ul { gap: 0 1rem }
}
"""
