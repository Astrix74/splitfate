"""在终端展开判词、逐类结果、差距和各项对照。"""

from collections import defaultdict

from ..types import Conclusion, Result, ScoreRules
from . import wording
from .layout import Page, display_width, pad
from .wording import span


def show_conclusions(page: Page, point: Result, names: dict[str, str]) -> None:
    """按结论合并答卷名，相同的解释只写一次。"""
    by_code: dict[Conclusion, list[str]] = defaultdict(list)
    for name, entry in point.entries.items():
        by_code[entry.conclusion].append(names[name])
    for code, entries in by_code.items():
        page.add()
        label = ("、" if page.zh else ", ").join(entries)
        if len(entries) == len(names) and len(names) > 1:
            label = wording.text(wording.ALL_ENTRIES, page.zh)
        page.add(label, bold=True)
        page.add(wording.conclusion(code, page.zh), indent=2)


def show_breakdown(rules: ScoreRules, page: Page, point: Result) -> None:
    """列出可用的拆分和参与拆分的样本数，解释它们与整批评估组的差别。"""
    zh = page.zh
    if split := point.undecided_parts:
        page.add()
        page.add("起点决定不了的部分" if zh else "Sources of uncertainty", bold=True)
        page.add(
            "从同一起点重复一次，就是一个分支。拆分按每个分支都有重复记录的组另算，两项之和不必与上面的总数相等。"
            if zh
            else "Each repeat from one start is a separate branch. This breakdown uses only groups with repeated records in every branch, so the sum may differ from the total above.",
            indent=2,
        )
        a, b = wording.points(split.within.estimate), wording.points(split.between.estimate)
        page.add(
            (
                f"{split.groups} 个起点  分支内混合 {a}  分支间差异 {b}"
                if zh
                else f"{split.groups} starts  Within branches {a}  Between {b}"
            ),
            indent=2,
        )
        if split.between.estimate < -rules.zero_tolerance:
            page.add(wording.text(wording.NEGATIVE_BETWEEN, zh), indent=2)


def show_gains(page: Page, point: Result, names: dict[str, str]) -> None:
    """按是否测出涨幅归并说明，区间来自同批配对抽样。"""
    zh = page.zh
    gains = [
        (names[name], e.learning_curve.gain)
        for name, e in point.entries.items()
        if e.learning_curve is not None
    ]
    if not gains:
        return
    page.add()
    page.add(wording.text(wording.GAIN, zh), bold=True)
    width = max(display_width(label) for label, _ in gains)
    for improved in (True, False):
        selected = [(label, g) for label, g in gains if (g.low > 0) == improved]
        if not selected:
            continue
        if not improved and any(g.low > 0 for _, g in gains):
            page.add()
        for label, gain in selected:
            page.add(
                f"{pad(label, width)}  {wording.points(gain.estimate):>5}  {span(gain.low, gain.high)}",
                indent=2,
            )
        page.add(wording.gain_note(improved, zh), indent=2)


def show_comparison(page: Page, point: Result, names: dict[str, str]) -> None:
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


def show_classes(rules: ScoreRules, page: Page, point: Result, names: dict[str, str]) -> None:
    """逐类按份额降序列出主结果。罕见类型只报名称。"""
    if not (point.by_class or point.rare_classes):
        return
    zh = page.zh
    page.add()
    page.add("每种类型" if zh else "By class", bold=True)
    headers = ["类型", "份额", "上限"] if zh else ["Class", "Share", "Ceiling"]
    if names:
        headers += ["最高得分", "答卷"] if zh else ["Best score", "Entry"]
    rows = []
    labels = page.names((c.name for c in point.by_class), min(24, page.width // 3))
    for item in sorted(point.by_class, key=lambda c: -c.share):
        row = [labels[item.name], f"{item.share:.1%}", wording.points(item.ceiling.estimate)]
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
        page.add(wording.class_share(bool(point.rare_classes), zh))
        page.table(headers, rows)
    warning = wording.class_warning(
        rules, ((page.clean(c.name), c.groups) for c in point.by_class), point.counts.graded, zh
    )
    if warning:
        page.add(warning)
    if point.rare_classes:
        label = "不足 20 组的类型" if zh else "Classes in fewer than 20 groups"
        page.items(
            label + "  ",
            map(page.clean, point.rare_classes),
            ", ",
        )


def controls(page: Page, point: Result, *, study: bool) -> None:
    """只在做了对照时列出参照数字，明确打乱的是对应关系，得分仍用原始上限。"""
    zh = page.zh
    if not (point.shuffled or point.adjusted or point.counts.unobserved_pairs):
        return
    page.add()
    if point.counts.unobserved_pairs:
        pairs = point.counts.pairs
        label = f"全部 {pairs} 个成对组的上限" if zh else f"Ceiling for all {pairs} paired groups"
        page.add(
            f"{label}  {wording.points(point.all_pairs_ceiling.estimate)}  {span(point.all_pairs_ceiling.low, point.all_pairs_ceiling.high)}"
        )
    if adjusted := point.adjusted:
        label = "扣除环境差异后的上限" if zh else "Ceiling adjusted for environment"
        ref = "仅供参考" if zh else "for reference"
        page.add(
            f"{label}  {wording.points(adjusted.estimate)}  {span(adjusted.low, adjusted.high)}  {ref}"
        )
    if shuffled := point.shuffled:
        label = "打乱克隆" if study else "打乱组号"
        if not zh:
            label = "Shuffle clones" if study else "Shuffle groups"
        count = page.clean(point.settings["shuffles"]) if "shuffles" in point.settings else ""
        if count:
            label += f" {count} 次" if zh else f" {count} times"
        page.add(f"{label}  " + wording.control(shuffled.mean, shuffled.sd, shuffled.p, zh))
