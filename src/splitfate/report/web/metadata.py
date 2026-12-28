"""把体检放在研究开头，把所有题共享的复现参数和数据指纹放在页尾。"""

from html import escape

from ...types import Result, StudyResult, time_label
from .. import checks as labels
from .. import wording
from ..wording import points, span
from .layout import table, time_title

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


def checks(study: StudyResult, zh: bool) -> str:
    """页首概括整项研究的体检。逐项结果可展开，放行理由直接显示。"""
    keys = {q.key for q in study.questions}
    checks = [c for c in study.checks if not c.question or c.question in keys]
    if not checks:
        return ""
    rows = []
    states = []
    names = {q.key: q.name for q in study.questions}
    for check in checks:
        label = wording.text(labels.CHECK_NAMES[check.code], zh)
        if check.day is not None:
            day = time_label(check.day)
            label += f" · 第 {day} 天" if zh else f" · Day {day}"
        if check.question:
            label += " · " + escape(names.get(check.question, check.question))
        state = wording.text(labels.CHECK_STATES[check.status], zh)
        if check.status == "stop" and check.code in study.accepted:
            state = "已放行" if zh else "Accepted"
        states.append(state)
        info = labels.check_detail(check.code, check.status, check.values, check.names, zh)
        if check.status == "stop":
            info += " " + labels.stop_advice(check.code, zh)
        rows.append((label, f'<b class="{escape(check.status)}">{state}</b>', escape(info)))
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
        wording.text(labels.SIMILARITY, zh) if any(c.code == "similarity" for c in checks) else ""
    )
    section = f'<details class="checks"><summary>{summary}</summary><p>{guide}</p>{table(headers, rows)}</details>'
    for code, reason in study.accepted.items():
        name = wording.text(labels.CHECK_NAMES[code], zh)
        prefix = "放行理由" if zh else "Reason for acceptance"
        section += f'<p class="warn">{name} · {prefix} · {escape(reason)}</p>'
    return section


def _facts(items: list[tuple[str, object]]) -> str:
    """统一转义元数据的键和值，包括设置名、文件名和各预测表的名称。"""
    return (
        '<dl class="facts">'
        + "".join(f"<dt>{escape(key)}</dt><dd>{escape(str(value))}</dd>" for key, value in items)
        + "</dl>"
    )


def _counts(result: Result | StudyResult, zh: bool) -> list[str]:
    """按题目和时间点分别列出各类组数与未参与判卷的预测行。"""
    text = []
    tasks = (
        [(q.name, q.result) for q in result.questions if q.result]
        if isinstance(result, StudyResult)
        else [("", result)]
    )
    for name, task in tasks:
        for p in task.timepoints:
            n = p.counts
            heading = "各类组数" if zh else "Group counts"
            if name:
                heading += " · " + escape(name)
            if p.time is not None:
                heading += f" · {time_title(p, zh)}"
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
                (
                    "有观测但没有结局" if zh else "Observed without outcomes",
                    n.unmatched_observations,
                ),
            ]
            if p.classes:
                counts.append(("结局类别" if zh else "Outcomes", ", ".join(p.classes)))
            elif task.bench.unit:
                counts.append(("结局单位" if zh else "Outcome unit", task.bench.unit))
            for entry, ignored in n.ignored_predictions.items():
                counts.append(
                    (("忽略的预测组 · " if zh else "Ignored predictions · ") + entry, ignored)
                )
            text.append(f"<h3>{heading}</h3>{_facts(counts)}")
    return text


def settings(result: Result | StudyResult, zh: bool) -> str:
    """在页尾折叠逐时刻样本数、计算参数、软件版本和校验输入文件所需的指纹。"""
    title = "计算设置与数据指纹" if zh else "Calculation settings and data fingerprints"
    text = [f'<details class="settings"><summary>{title}</summary>']
    meta = result.study if isinstance(result, StudyResult) else result.bench
    facts: list[tuple[str, object]] = [
        ("同一起点" if zh else "What counts as one start", meta.same_start)
    ]
    if meta.source:
        facts.append(("数据来源" if zh else "Source", meta.source))
    if meta.license:
        facts.append(("许可证" if zh else "License", meta.license))
    text.append(_facts(facts))
    text.extend(_counts(result, zh))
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
