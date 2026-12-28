"""按题展示学习曲线、分层、逐类成绩、答卷比较和核对线索。"""

from html import escape

from ...types import QuestionResult, Result, ScoreRules, TimeResult
from .. import wording
from ..figures import line_chart
from ..wording import points
from .layout import estimate, table


def _breakdown(rules: ScoreRules, point: TimeResult, zh: bool) -> str:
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
    if parts.between.estimate < -rules.zero_tolerance:
        label = "分支间差异" if zh else "Between branches"
        between = f"{label}<small>{wording.text(wording.NEGATIVE_BETWEEN, zh)}</small>"
    rows = [(within, estimate(parts.within)), (between, estimate(parts.between))]
    return f"<h2>{title}</h2><p>{intro}</p>{table(headers, rows)}"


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
            f'<span data-entry="{escape(name)}" tabindex="0">{escape(name)}</span>',
            points(entry.score.estimate),
            reference if name == baseline else estimate(entry.versus_baseline),
        )
        if compare_walk:
            walk = estimate(entry.versus_walk) if entry.versus_walk else "—"
            row += (reference if name == "walk_fit" else walk,)
        if entry.accuracy is not None:
            row += (f"{points(entry.accuracy)}%",)
        rows.append(row)
    return f"<h2>{title}</h2><p>{intro}</p>{table(headers, rows)}"


def _learning(point: TimeResult, result: Result, zh: bool, slides: bool) -> str:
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
    slide = ' data-slide="learning"' if slides else ""
    text = [
        f"<section{slide}><h2>{title}</h2>",
        line_chart(title, fractions, series, percent=True),
        "</section>",
    ]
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
        rows = [(f"{p.fraction:.0%}", f"{p.groups:,.1f}", estimate(p.score)) for p in curve.points]
        text.append(
            f'<h3 data-entry="{escape(name)}" tabindex="0">{escape(name)}</h3>'
            f"<p>{gain} · {estimate(curve.gain)}</p><p>{note}</p>"
            f"<details><summary>{detail}</summary>{table(labels, rows)}</details>"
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
        text.append(
            f'<details><summary data-entry="{escape(name)}">{escape(name)}</summary>'
            f"{table(labels, rows)}</details>"
        )
    return "".join(text)


def _classes(rules: ScoreRules, point: TimeResult, zh: bool) -> str:
    """用变异份额给类型排序，只在有答卷时列出最高分及其提交者。"""
    if not point.by_class and not point.rare_classes:
        return ""
    title = "每种类型" if zh else "By class"
    headers: tuple[str, ...] = ("类型", "份额", "上限") if zh else ("Class", "Share", "Ceiling")
    if point.entries:
        headers += ("最高得分" if zh else "Best score",)
    rows = []
    for item in sorted(point.by_class, key=lambda c: -c.share):
        row: tuple[str, ...] = (escape(item.name), f"{item.share:.1%}", estimate(item.ceiling))
        if point.entries:
            best = max(item.scores, key=lambda name: item.scores[name].estimate, default=None)
            row += (
                f'<span tabindex="0" data-entry="{escape(best)}">{escape(best)} · {estimate(item.scores[best])}</span>'
                if best
                else "—",
            )
        rows.append(row)
    body = f"<h2>{title}</h2>"
    if rows:
        guide = wording.class_share(bool(point.rare_classes), zh)
        body += f"<p>{guide}</p>{table(headers, rows)}"
        warning = wording.class_warning(
            rules, ((c.name, c.groups) for c in point.by_class), point.counts.graded, zh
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
            heading += f" · {limit} {estimate(layer.ceiling)}"
        if not layer.scores or layer.ceiling is None:
            body.append(f"<p>{heading}</p>")
            continue
        rows = []
        for name, score in layer.scores.items():
            row: tuple[str, ...] = (
                f'<span tabindex="0" data-entry="{escape(name)}">{escape(name)}</span>',
                estimate(score),
            )
            if early:
                row += (points(layer.ceiling.estimate - score.estimate),)
            rows.append(row)
        body.append(f"<details><summary>{heading}</summary>{table(headers, rows)}</details>")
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
            estimate(v.ceiling) if v.ceiling else wording.missing_ceiling(v.groups, zh),
        )
        for v in question.variants
    ]
    return f"<h2>{title}</h2>{table(headers, rows)}"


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
        body.append(f"<p>{label} · {estimate(point.adjusted)}</p><p class='note'>{note}</p>")
    if control := point.shuffled:
        label = "打乱克隆" if study else "打乱组号"
        if not zh:
            label = "Shuffle clones" if study else "Shuffle groups"
        if "shuffles" in result.settings:
            n = escape(str(result.settings["shuffles"]))
            label += f" {n} 次" if zh else f" {n} times"
        body.append(f"<p>{label} · {wording.control(control.mean, control.sd, control.p, zh)}</p>")
    return "".join(body)


def analysis(
    rules: ScoreRules,
    point: TimeResult,
    result: Result,
    zh: bool,
    question: QuestionResult | None,
    *,
    slides: bool,
) -> str:
    """先解释差距和类型，再给出各项比较与明细。多时刻只把总曲线带入演示。"""

    def section(kind: str, content: str) -> str:
        """没有内容时连标题和演示页一起省略。"""
        if not content:
            return ""
        return f'<section data-slide="{kind}">{content}</section>' if slides else content

    body = _learning(point, result, zh, slides)
    if question:
        early = _strata(question, zh, early=True)
        if any(e.missed.estimate > rules.zero_tolerance for e in point.entries.values()):
            if not early:
                early = "<h2>差距从哪里来？</h2>" if zh else "<h2>What explains the gap?</h2>"
            early += f"<p>{wording.text(wording.UNEXPLAINED, zh)}</p>"
        body += section("early", early)
    body += section("classes", _classes(rules, point, zh))
    if point.entries:
        body += _comparison(point, zh)
    if question:
        body += _variants(question, zh)
    body += _controls(point, result, zh, question is not None) + _breakdown(rules, point, zh)
    if question:
        body += _strata(question, zh, early=False)
    if point.entries:
        body += _clues(point, zh)
    return body


def conditions(question: QuestionResult, zh: bool) -> str:
    """同一对条件在方阵两侧镜像显示。对照不足时只保留克隆数，不能拿零代替。"""
    labels = list(
        dict.fromkeys(name for pair in question.conditions for name in (pair.first, pair.second))
    )
    values = {}
    for pair in question.conditions:
        count = f"{pair.groups} 个克隆" if zh else f"{pair.groups} clones"
        cell = (
            f"{estimate(pair.agreement)}<small>{count}</small>" if pair.agreement else f"— {count}"
        )
        values[pair.first, pair.second] = values[pair.second, pair.first] = cell
    heading = "条件对照" if zh else "Agreement across conditions"
    note = (
        "数值越高，结局越相似。对角线比较同一条件的不同重复。破折号后只列克隆数。"
        if zh
        else "Higher scores mean closer agreement. The diagonal compares repeats under the same condition. A dash precedes a clone count when no score is available."
    )

    # 窄屏演示有四列以上时，用同一套短编号标行列，完整条件名在方阵下对照。
    def header(index: int, scope: str) -> str:
        """行列标题都保留全名，便于读屏、打印和宽屏阅读。"""
        label = escape(labels[index])
        return f'<th scope="{scope}" data-id="{index + 1}"><span>{label}</span></th>'

    head = "".join(header(i, "col") for i in range(len(labels)))
    key = ""
    if len(labels) >= 4:
        names = "".join(
            f"<span><b>{i}</b> {escape(name)}</span>" for i, name in enumerate(labels, 1)
        )
        key = f'<div class="condition-key">{names}</div>'
    rows = "".join(
        f"<tr>{header(i, 'row')}"
        + "".join(
            f'<td class="{"diagonal" if a == b else "pair"}">{values.get((a, b), "—")}</td>'
            for b in labels
        )
        + "</tr>"
        for i, a in enumerate(labels)
    )
    return (
        f'<section data-slide="matrix"><h2>{heading}</h2><p>{note}</p>'
        f'<div class="matrix" tabindex="0"><table><thead><tr><th></th>{head}</tr></thead>'
        f"<tbody>{rows}</tbody></table></div>{key}</section>"
    )
