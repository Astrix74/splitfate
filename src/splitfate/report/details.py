"""在终端展开判词、逐类结果、差距和各项对照。"""

from collections import defaultdict

from ..types import Conclusion, Result, ScoreRules, TimeResult, time_label
from . import wording
from .layout import Page, display_width, pad
from .wording import span


def point_label(point: TimeResult) -> str:
    """时间沿用输入中的单位和精度，只去掉整数后多余的小数点。"""
    return "" if point.time is None else time_label(point.time)


def _when(page: Page, times: tuple[TimeResult, ...], indices: list[int]) -> str:
    """给各项结论和对照加上与提醒一致的时间范围。"""
    return wording.time_scope([point_label(point) for point in times], indices, page.zh)


def show_conclusions(page: Page, times: tuple[TimeResult, ...], names: dict[str, str]) -> None:
    """先按结论聚合，再列出每种结论适用的时刻和答卷，避免重复打印相同句子。"""
    grouped: dict[Conclusion, dict[tuple[str, ...], list[int]]] = {}
    for i, point in enumerate(times):
        by_code: dict[Conclusion, list[str]] = defaultdict(list)
        for name, entry in point.entries.items():
            by_code[entry.conclusion].append(names[name])
        for code, labels in by_code.items():
            grouped.setdefault(code, {}).setdefault(tuple(labels), []).append(i)
    for code, sources in grouped.items():
        page.add()
        for entries, indices in sources.items():
            scope = _when(page, times, indices)
            if len(entries) == len(names) and len(names) > 1:
                label = wording.text(wording.ALL_ENTRIES, page.zh)
            else:
                label = ("、" if page.zh else ", ").join(entries)
            page.add("  ".join(filter(None, [scope, label])), bold=True)
        page.add(wording.conclusion(code, page.zh), indent=2)


def show_breakdown(rules: ScoreRules, page: Page, times: tuple[TimeResult, ...]) -> None:
    """列出可用的拆分和参与拆分的样本数，解释它们与整批评估组的差别。"""
    zh = page.zh
    time_width = max(len(point_label(p)) for p in times)

    def prefix(point: TimeResult) -> str:
        """给多时刻明细保留等宽的时间列，避免整数和小数时间下的数字错开。"""
        if len(times) == 1:
            return ""
        label = "时刻" if zh else "Time"
        return f"{label} {point_label(point):>{time_width}}  "

    parts = [(p, p.undecided_parts) for p in times if p.undecided_parts is not None]
    if parts:
        page.add()
        page.add("起点决定不了的部分" if zh else "Sources of uncertainty", bold=True)
        page.add(
            "从同一起点重复一次，就是一个分支。拆分按每个分支都有重复记录的组另算，两项之和不必与上面的总数相等。"
            if zh
            else "Each repeat from one start is a separate branch. This breakdown uses only groups with repeated records in every branch, so the sum may differ from the total above.",
            indent=2,
        )
        for point, split in parts:
            a, b = wording.points(split.within.estimate), wording.points(split.between.estimate)
            page.add(
                prefix(point)
                + (
                    f"{split.groups} 个起点  分支内混合 {a}  分支间差异 {b}"
                    if zh
                    else f"{split.groups} starts  Within branches {a}  Between {b}"
                ),
                indent=2,
            )
        if any(split.between.estimate < -rules.zero_tolerance for _, split in parts):
            page.add(wording.text(wording.NEGATIVE_BETWEEN, zh), indent=2)


def show_gains(page: Page, times: tuple[TimeResult, ...], names: dict[str, str]) -> None:
    """按是否测出涨幅归并说明，区间来自同批配对抽样。"""
    zh = page.zh
    gains = [
        (i, names[name], e.learning_curve.gain)
        for i, p in enumerate(times)
        for name, e in p.entries.items()
        if e.learning_curve is not None
    ]
    if not gains:
        return
    page.add()
    page.add(wording.text(wording.GAIN, zh), bold=True)
    width = max(display_width(label) for _, label, _ in gains)
    for improved in (True, False):
        selected = [(i, label, g) for i, label, g in gains if (g.low > 0) == improved]
        if not selected:
            continue
        if not improved and any(g.low > 0 for _, _, g in gains):
            page.add()
        for i, label, gain in selected:
            prefix = _when(page, times, [i]) + "  " if len(times) > 1 else ""
            page.add(
                f"{prefix}{pad(label, width)}  {wording.points(gain.estimate):>5}  {span(gain.low, gain.high)}",
                indent=2,
            )
        page.add(wording.gain_note(improved, zh), indent=2)


def show_comparison(page: Page, point: TimeResult, names: dict[str, str]) -> None:
    """同一批组上与两个参照分别作差，区间沿用判卷时的配对抽样结果。"""
    if not any(e.versus_walk is not None for e in point.entries.values()):
        return
    page.add()
    page.add(
        "与两份参照答卷的得分差 · 正数表示更高"
        if page.zh
        else "Score differences - positive means higher",
        bold=True,
    )
    rows = []
    baseline = next(iter(names))
    for name, entry in point.entries.items():
        row = [names[name]]
        for reference, value in (
            (baseline, entry.versus_baseline),
            ("walk_fit", entry.versus_walk),
        ):
            if name == reference:
                row.append(wording.text(wording.REFERENCE, page.zh))
            else:
                row.append(
                    f"{wording.points(value.estimate)}  {span(value.low, value.high)}"
                    if value
                    else "-"
                )
        rows.append(row)
    page.table(["答卷" if page.zh else "Entry", names[baseline], "walk_fit"], rows)


def show_classes(
    rules: ScoreRules, page: Page, times: tuple[TimeResult, ...], names: dict[str, str]
) -> None:
    """逐类按份额降序列出主结果。多时刻共用列标题，罕见类型只报名称。"""
    if not any(p.by_class or p.rare_classes for p in times):
        return
    zh = page.zh
    page.add()
    page.add("每种类型" if zh else "By class", bold=True)
    headers = ["类型", "份额", "上限"] if zh else ["Class", "Share", "Ceiling"]
    if names:
        headers += ["最高得分", "答卷"] if zh else ["Best score", "Entry"]
    if len(times) > 1:
        headers.insert(0, "时刻" if zh else "Time")
    rows = []
    for point in times:
        labels = page.names((c.name for c in point.by_class), min(24, page.width // 3))
        for item in sorted(point.by_class, key=lambda c: -c.share):
            row = [point_label(point)] if len(times) > 1 else []
            row.extend(
                [labels[item.name], f"{item.share:.1%}", wording.points(item.ceiling.estimate)]
            )
            if names:
                best = max(item.scores, key=lambda k: item.scores[k].estimate, default=None)
                if best is not None:
                    row.extend(
                        [
                            wording.points(item.scores[best].estimate),
                            names.get(best, page.clean(best)),
                        ]
                    )
                else:
                    row.extend(["-", "-"])
            rows.append(row)
    if rows:
        page.add(wording.class_share(any(p.rare_classes for p in times), zh))
        page.table(headers, rows)
    for i, point in enumerate(times):
        warning = wording.class_warning(
            rules, ((page.clean(c.name), c.groups) for c in point.by_class), point.counts.graded, zh
        )
        if warning:
            scope = _when(page, times, [i])
            page.add((scope + "  " if scope else "") + warning)
        if point.rare_classes:
            label = "不足 20 组的类型" if zh else "Classes in fewer than 20 groups"
            scope = _when(page, times, [i])
            page.items(
                (scope + "  " if scope else "") + label + "  ",
                map(page.clean, point.rare_classes),
                ", ",
            )


def controls(page: Page, result: Result, *, study: bool) -> None:
    """只在做了对照时列出参照数字，明确打乱的是对应关系，得分仍用原始上限。"""
    zh = page.zh
    times = result.timepoints
    if not any(p.shuffled or p.adjusted or p.counts.unobserved_pairs for p in times):
        return
    page.add()
    for i, point in enumerate(times):
        prefix = _when(page, times, [i]) + "  " if len(times) > 1 else ""
        if point.counts.unobserved_pairs:
            pairs = point.counts.pairs
            label = (
                f"全部 {pairs} 个成对组的上限" if zh else f"Ceiling for all {pairs} paired groups"
            )
            page.add(
                f"{prefix}{label}  {wording.points(point.all_pairs_ceiling.estimate)}  {span(point.all_pairs_ceiling.low, point.all_pairs_ceiling.high)}"
            )
        if adjusted := point.adjusted:
            label = "扣除环境差异后的上限" if zh else "Ceiling adjusted for environment"
            ref = "仅供参考" if zh else "for reference"
            page.add(
                f"{prefix}{label}  {wording.points(adjusted.estimate)}  {span(adjusted.low, adjusted.high)}  {ref}"
            )
        if shuffled := point.shuffled:
            label = "打乱克隆" if study else "打乱组号"
            if not zh:
                label = "Shuffle clones" if study else "Shuffle groups"
            count = page.clean(result.settings["shuffles"]) if "shuffles" in result.settings else ""
            if count:
                label += f" {count} 次" if zh else f" {count} times"
            page.add(
                f"{prefix}{label}  " + wording.control(shuffled.mean, shuffled.sd, shuffled.p, zh)
            )
