"""把已判好的成绩排成终端可直接打印的文本，分数、结论和提醒与网页共用。"""

from ...types import Language, Result, ScoreRules, StudyResult
from .. import wording
from ..wording import span
from .details import (
    controls,
    show_breakdown,
    show_classes,
    show_comparison,
    show_conclusions,
    show_gains,
)
from .layout import Page, display_width, pad


def _notes(page: Page, messages: list[str]) -> None:
    """紧跟上限或得分表显示本节的提醒，没有提醒时不留空行。"""
    if messages:
        page.add()
        page.add("提醒" if page.zh else "Notes", bold=True)
        for message in messages:
            page.add(message, indent=2)
        page.add()


def _axis(size: int) -> str:
    """把零和满分贴在图的左右端点，宽度随终端而变。"""
    return "0" + " " * (size - 4) + "100"


def _score_rows(page: Page, point: Result, names: dict[str, str], study: bool, ci: str) -> None:
    """按可用列宽把得分和横条排在同一行，放不下时把数值另起一行。"""
    zh = page.zh
    ceiling = point.ceiling
    tracks = wording.track_titles({names[k]: e.source for k, e in point.entries.items()}, zh, study)
    page.add()
    headers = ("答卷", "得分", ci, "差距") if zh else ("Entry", "Score", ci, "Gap")
    rows = [
        (
            names[k],
            wording.points(e.score.estimate),
            span(e.score.low, e.score.high),
            wording.points(e.missed.estimate),
        )
        for k, e in point.entries.items()
    ]
    sizes = [max(map(display_width, col)) for col in zip(headers, *rows, strict=True)]
    estimates = [e.score for e in point.entries.values()]
    gap = 2 if page.width - sum(sizes) >= 18 else 1
    size = page.width - sum(sizes) - 4 * gap
    for i, (name, score, interval, missed) in enumerate([headers, *rows]):
        if i and name in tracks:
            if i > 1:
                page.add()
            page.add(tracks[name], bold=True)
        if size < 5:
            # 极长的小数或极窄的终端中，数字另占一行，不能为给图腾地方而删掉精度。
            if i:
                page.add(name, bold=True)
                page.add(f"{headers[1]} {score}  {interval}  {headers[3]} {missed}")
                page.lines.append("  " + page.bar(page.width, estimates[i - 1], ceiling.estimate))
            continue
        bar = page.bar(size, estimates[i - 1], ceiling.estimate) if i else _axis(size)
        score = pad(score, sizes[1], right=True)
        fields = (
            pad(name, sizes[0]),
            page.paint(score, "32") if i else score,
            pad(interval, sizes[2], right=True),
            bar,
            page.paint(pad(missed, sizes[3], right=True), "33")
            if i
            else pad(missed, sizes[3], right=True),
        )
        page.lines.append("  " + (" " * gap).join(fields))


def _single(
    rules: ScoreRules, page: Page, point: Result, names: dict[str, str], study: bool
) -> None:
    """在同一行对照得分、得分区间和距上限的差，末段对全部答卷相同，只标一次。"""
    zh = page.zh
    ceiling = point.ceiling
    label = "起点上限" if zh else "Ceiling"
    ci = "95% 误差范围" if zh else "95% interval"
    page.add(
        f"{label}  {wording.points(ceiling.estimate)}    {ci}  {span(ceiling.low, ceiling.high)}",
        bold=True,
    )
    notes = wording.warning_sections(
        rules, point.warnings, ceiling.estimate, zh, has_entries=bool(names)
    )
    _notes(page, notes["ceiling"])
    if not names:
        page.add("没有提交答卷，无法比较得分。" if zh else "No predictions were submitted.")
        label = "起点决定不了" if zh else "Uncertain"
        page.add(
            f"{label}  {wording.points(point.undecided.estimate)}  {span(point.undecided.low, point.undecided.high)}"
        )
        return
    _score_rows(page, point, names, study, ci)
    solid, shade, dot = page.ink
    rest = wording.points(point.undecided.estimate)
    page.add()
    legend = (
        (f"{solid} 预测到了", f"{shade} 还没预测到", f"{dot} 起点决定不了 {rest} 分")
        if zh
        else (f"{solid} Predicted", f"{shade} Missed (gap)", f"{dot} Uncertain {rest} points")
    )
    if page.fits("  ".join(legend)):
        page.lines.append(
            "  "
            + "  ".join(
                page.paint(label, style)
                for label, style in zip(legend, ("32", "33", "2"), strict=True)
            )
        )
    else:
        page.add("  ".join(legend))
    _notes(page, notes["scores"])


def _reading_notes(
    rules: ScoreRules, page: Page, result: Result, names: dict[str, str], study: bool
) -> None:
    """说明图例、答卷来源和显示范围，整项研究只解释一次的内容留给总表。"""
    if not page.ascii and names:
        page.add(
            "├ ┤ 标出 95% 误差范围，重合时画成 │。"
            if page.zh
            else "├ and ┤ mark the 95% interval. Overlapping ends appear as │.",
            style="2",
        )
    if not study:
        page.add(wording.scale(not result.classes, page.zh))
        page.add(wording.text(wording.INTERVAL, page.zh), style="2")
    if "walk_fit" in result.entries and result.entries["walk_fit"].source == "walk":
        page.add(wording.text(wording.WALK, page.zh))
    if any(e.source in ("walk", "fates") for e in result.entries.values()):
        page.add(wording.text(wording.LATE_CELLS, page.zh))
    fates = [names[k] for k, e in result.entries.items() if e.source == "fates"]
    if fates:
        page.add(", ".join(fates) + "  " + wording.text(wording.FATES, page.zh))
    external = [names[k] for k, entry in result.entries.items() if entry.source == "predictions"]
    if external:
        label = "预测表（训练过程未核验）  " if page.zh else "From tables (training unverified)  "
        listed = ("、" if page.zh else ", ").join(external)
        # 预测表排在模型之后。名字列不下时，区分全部交表和只有末尾几份交表。
        if display_width(label + listed) > min(page.width, 88):
            if len(external) == len(names):
                listed = f"全部 {len(external)} 份" if page.zh else f"all {len(external)} entries"
            elif external == list(names.values())[-len(external) :]:
                listed = f"最后 {len(external)} 份" if page.zh else f"last {len(external)} entries"
        page.add(label + listed)
    tol = rules.zero_tolerance
    if not -tol <= result.ceiling.estimate <= 1 + tol or any(
        not -tol <= e.score.estimate <= result.ceiling.estimate + tol
        for e in result.entries.values()
    ):
        page.add(
            "图形只画 0 到 100 分，完整数值见结果文件。"
            if page.zh
            else "Bars are clipped to 0-100. See the result files for full precision."
        )
    if names and not study:
        page.add(wording.text(wording.MISSED, page.zh))
    if not study:
        page.add(wording.text(wording.UNCERTAIN, page.zh))


def _header(page: Page, result: Result, study: bool, branch: str | None) -> None:
    """先交代问题和重复次数。按实际评估克隆数分支，不把同一分支的多条记录当作重复。"""
    zh = page.zh
    title = page.clean(result.bench.question)
    if page.ascii and not result.bench.question.isascii():
        title = "How much can we predict from the start?"
    page.add(title, bold=True)
    branches = [len(g.branches) for g in result.clones]
    count = result.counts.graded
    summary = f"{count} 个克隆" if zh else f"{count} clones"
    if branches:
        total = sum(branches)
        low, high = min(branches), max(branches)
        per = str(low) if low == high else f"{low}-{high}"
        if zh:
            unit = {"well": "个孔", "culture": "份培养", "mouse": "只小鼠"}.get(
                branch or "", "个分支"
            )
            summary += f"，每个克隆 {per} {unit}，共 {total} 份结局"
        else:
            unit = {"well": "wells", "culture": "cultures", "mouse": "mice"}.get(
                branch or "", "branches"
            )
            summary += f", {per} {unit} per clone, {total} outcomes in total"
    page.add(summary)
    # 类别名称与份额放在同一张表中，避免在成绩条前再列一遍长名单。
    if result.bench.unit:
        unit = page.clean(result.bench.unit)
        if page.ascii and not result.bench.unit.isascii():
            unit = "See study.json" if study else "See result.json"
        page.add(("结局单位  " if zh else "Outcome unit  ") + unit)
    shared = page.clean(result.bench.shared)
    if page.ascii and not result.bench.shared.isascii():
        shared = "See study.json" if study else "See result.json"
    page.add(("共同条件  " if zh else "Shared conditions  ") + shared)
    page.add()


def question(
    rules: ScoreRules, page: Page, result: Result, *, study: bool, branch: str | None = None
) -> dict[str, str]:
    """先画上限和成绩条，再解释差距与训练量。后续分层与对照沿用同一份答卷简称。"""
    names = page.names(result.entries, max(9, min(20, page.width // 5)))
    _header(page, result, study, branch)
    _single(rules, page, result, names, study)
    if errors := result.typical_errors:
        unit = result.bench.unit
        items = wording.errors(
            errors.mean_guess,
            ((names[k], e.typical_error) for k, e in result.entries.items()),
            errors.full_start,
            page.zh,
        )
        shown = page.clean(unit) if unit and (not page.ascii or unit.isascii()) else None
        label = wording.error_label(shown, page.zh)
        page.add()
        page.items(label + "  ", items, "，" if page.zh else ", ")
        page.add(wording.text(wording.ERROR_GUIDE, page.zh), indent=2)
    _reading_notes(rules, page, result, names, study)
    if names:
        show_conclusions(page, result, names)
        show_comparison(page, result, names)
    show_breakdown(rules, page, result)
    show_classes(rules, page, result, names)
    if study and any(
        e.missed.estimate > rules.zero_tolerance or e.learning_curve
        for e in result.entries.values()
    ):
        page.add()
        page.add("差距从哪里来" if page.zh else "What explains the gap?", bold=True)
    show_gains(page, result, names)
    return names


def footer(page: Page, result: Result | StudyResult) -> None:
    """整份成绩只打印一次复现参数和文件名，条件对照没有逐克隆数据。"""
    zh = page.zh
    page.add()
    if isinstance(result, StudyResult) and not any(q.result for q in result.questions):
        page.add(
            "各条件的克隆数和误差范围见结果文件。"
            if zh
            else "See the result file for clone counts and intervals."
        )
    else:
        page.add(
            "完整分数、误差范围和逐克隆明细见结果文件。"
            if zh
            else "See the result files for all scores, intervals and individual clones."
        )
    version = page.clean(result.software["splitfate"])
    seed, draws = page.clean(result.settings["seed"]), page.clean(result.settings["draws"])
    settings = f"种子 {seed}  抽样 {draws} 次" if zh else f"seed {seed}  {draws} resamples"
    files = "result.json  clones.csv"
    if isinstance(result, StudyResult):
        clones = [f"clones-{page.clean(q.key)}.csv" for q in result.questions if q.result]
        files = "  ".join(["study.json", *clones])
    footer = f"splitfate {version}  {settings}  {files}"
    if display_width(footer) > page.width:
        short = f"种子{seed} 抽样{draws}次" if zh else f"seed {seed} {draws} draws"
        footer = f"splitfate {version} {short} " + " ".join(files.split())
    page.add(footer)


def render(rules: ScoreRules, result: Result, lang: Language, width: int, color: bool) -> str:
    """生成独立试题的成绩单，按输出设备选择颜色和字符集。"""
    page = Page(lang, width, color)
    question(rules, page, result, study=False)
    controls(page, result)
    footer(page, result)
    return "\n".join(page.lines)
