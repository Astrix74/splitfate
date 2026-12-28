"""在判卷前显示数据体检、分组统计，按需导出训练折号。"""

import csv
import os
import shutil
import sys
from dataclasses import replace
from pathlib import Path

from ..data.bench import make_bench
from ..data.tables import read_exams
from ..grading.checks import inspect
from ..grading.forecasts import training_folds
from ..grading.inputs import count_groups, input_warnings
from ..grading.study import warn_coordinates
from ..models.baselines import fold_numbers
from ..report.layout import Page
from ..report.overview import render_checks
from ..report.wording import warning
from ..types import Bench, Check, Exam, Language, Study, StudyResult, time_label
from .paths import printable


def _example_ids(groups: tuple[str, ...], page: Page) -> str:
    """在非零计数后附上读表时保留的组号，方便核对两张表。"""
    if not groups:
        return ""
    text = ("、" if page.zh else ", ").join(map(page.clean, groups))
    return f"（{text}）" if page.zh else f" ({text})"


def _counts(page: Page, exams: tuple[Exam, ...]) -> None:
    """先列评估与训练规模，再分行说明哪些组没有参与评估，保留可供回查的组号。"""
    zh = page.zh
    for exam in exams:
        if exam.time is not None:
            page.add(("时刻 " if zh else "Time ") + time_label(exam.time), bold=True)
        n = count_groups(exam)
        missing = _example_ids(exam.unobserved_pair_examples, page)
        extra = _example_ids(exam.unmatched_observation_examples, page)
        # 训练和评估可以用到同一组。未评估的三类组互不重叠，其中单分支组有观测时仍可训练。
        excluded = n.single + n.unobserved_pairs + n.unmatched_observations
        if zh:
            page.add(
                f"评估组 {n.graded}，可用于训练的组 {n.training}，全部成对组 {n.pairs}。", bold=True
            )
            page.add(f"未参与评估 {excluded} 组")
            page.add(f"只有一个分支的组 {n.single}", indent=2)
            page.add(f"缺少观测的成对组 {n.unobserved_pairs}{missing}", indent=2)
            page.add(f"只有观测没有结局的组 {n.unmatched_observations}{extra}", indent=2)
        else:
            page.add(
                f"Groups to score {n.graded}, available for training {n.training}, "
                f"paired groups {n.pairs}.",
                bold=True,
            )
            page.add(f"Not scored {excluded}")
            page.add(f"Single branch {n.single}", indent=2)
            page.add(f"Pairs missing observations {n.unobserved_pairs}{missing}", indent=2)
            page.add(f"Observations without outcomes {n.unmatched_observations}{extra}", indent=2)
        for code in input_warnings(exam):
            page.add(warning(code, zh))


def named_checks(task: Study | StudyResult, checks: tuple[Check, ...]) -> tuple[Check, ...]:
    """显示时用题名替换短名，保留原始体检中的短名。"""
    names = {q.key: q.name for q in task.questions}
    return tuple(replace(c, question=names[c.question]) if c.question else c for c in checks)


def show_alerts(result: StudyResult, lang: Language) -> None:
    """只看网页时，终端仍保留体检的停止、提醒和对应的放行理由。"""
    issues = tuple(c for c in result.checks if c.status in ("stop", "warn"))
    if not issues:
        return
    accepted = {
        key: why for key, why in result.accepted.items() if any(c.code == key for c in issues)
    }
    width = shutil.get_terminal_size().columns
    color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    # 体检停止时没有逐题成绩，判卷入口已从配置取出题名。
    checks = named_checks(result, issues) if result.questions else issues
    print(render_checks(checks, accepted, lang, width, color))


def checked_exams(bench: Bench) -> tuple[Exam, ...]:
    """核对默认运行使用的全部轮次，含学习曲线额外使用的训练折。"""
    exams, _ = read_exams(bench, {})
    if bench.observations is not None:
        for exam in exams:
            training_folds(bench, exam, learning_curve=True)
    return exams


def check_task(task: Bench | Study, lang: Language, zh: bool, *, initializing: bool = False) -> int:
    """检查默认判卷要用的所有分组，不训练模型。条件题只数有可用记录的克隆和条件。"""
    width = shutil.get_terminal_size().columns
    color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    page = Page(lang, width, color)
    if isinstance(task, Study):
        checks = inspect(task)
        print(render_checks(named_checks(task, checks), task.accepted, lang, width, color))
        if any(c.status == "stop" and c.code not in task.accepted for c in checks):
            return 3
        for i, q in enumerate(task.questions, 1):
            bench = make_bench(task, q)
            page.add()
            page.add(f"{i} / {len(task.questions)}  {page.clean(q.name)}  ({q.key})", bold=True)
            if q.repeat:
                assert isinstance(bench.outcomes, dict)
                groups = len(set(bench.outcomes["group"]))
                conditions = len(set(bench.outcomes["branch"]))
                page.add(
                    f"比较条件，{groups} 个克隆，{conditions} 个条件。"
                    if zh
                    else f"Condition comparison with {groups} clones and {conditions} conditions."
                )
            else:
                _counts(page, checked_exams(bench))
                if warn_coordinates(task, q):
                    page.add(warning("coordinate_leakage", zh))
    else:
        exams = checked_exams(task)
        page.add(
            "检查通过，可以判卷。" if zh else "Checks passed. The bench is ready for scoring.",
            style="32",
        )
        page.add()
        _counts(page, exams)
    if not initializing:
        page.add()
        page.add(
            "把刚才命令里的 check 换成 run，加上 --out out/ 查看成绩。"
            if zh
            else "Replace check with run in your last command and add --out out/ to see scores."
        )
    print("\n".join(page.lines))
    return 0


def write_splits(bench: Bench, exams: tuple[Exam, ...], path: Path, zh: bool) -> None:
    """按判卷使用的组序和种子导出每轮折号，保留仅供训练的组。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    multiple = len(exams) > 1
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["group", "graded", "repeat", "fold"] + (["time"] if multiple else []))
        for exam in exams:
            extra = [exam.time] if multiple else []
            folds = fold_numbers(exam.groups, bench.folds, bench.repeats, bench.seed)
            for repeat, assignment in enumerate(folds):
                for i, group in enumerate(exam.groups):
                    writer.writerow([group, int(exam.graded[i]), repeat, assignment[i], *extra])
    if zh:
        print("分组已导出。每轮依次留出一折，用其余折训练。")
        print("预测留出折中 graded 为 1 的组，再对各轮预测取平均。")
        print(f"打开分组表 {printable(path, sys.stdout)}")
    else:
        print(
            "Hold out each fold in turn. Train on the other folds and predict the held-out groups marked graded=1. "
            "Average the predictions across rounds."
        )
        print(f"Open the split table at {printable(path, sys.stdout)}")
