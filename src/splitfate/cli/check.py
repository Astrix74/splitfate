"""在判卷前显示数据体检、分组统计，按需导出训练折号。"""

import csv
import os
import shutil
import sys
from dataclasses import replace
from pathlib import Path

from ..data.bench import assemble_bench, study_masks
from ..data.tables import read_exam
from ..grading.checks import inspect
from ..grading.forecasts import training_folds
from ..grading.inputs import count_clones, input_warnings
from ..grading.study import warn_coordinates
from ..models.folds import fold_numbers
from ..report.text.layout import Page
from ..report.text.overview import render_checks
from ..report.wording import warning
from ..types import Bench, Check, Exam, Language, Study, StudyResult
from .paths import printable


def _example_ids(clones: tuple[str, ...], page: Page) -> str:
    """在非零计数后附上读表时保留的克隆编号，方便核对两张表。"""
    if not clones:
        return ""
    text = ("、" if page.zh else ", ").join(map(page.clean, clones))
    return f"（{text}）" if page.zh else f" ({text})"


def _counts(page: Page, exam: Exam) -> None:
    """先列评估与训练规模，再分行说明哪些克隆没有参与评估，保留可供回查的克隆编号。"""
    zh = page.zh
    n = count_clones(exam)
    missing = _example_ids(exam.unobserved_pair_examples, page)
    extra = _example_ids(exam.unmatched_observation_examples, page)
    # 训练和评估可以用到同一克隆。未评估的三类克隆互不重叠，其中单分支克隆有观测时仍可训练。
    excluded = n.single + n.unobserved_pairs + n.unmatched_observations
    if zh:
        page.add(
            f"评估克隆 {n.graded}，可用于训练的克隆 {n.training}，全部成对克隆 {n.pairs}。",
            bold=True,
        )
        page.add(f"未参与评估 {excluded} 个克隆")
        page.add(f"只有一个分支的克隆 {n.single}", indent=2)
        page.add(f"缺少观测的成对克隆 {n.unobserved_pairs}{missing}", indent=2)
        page.add(f"只有观测没有结局的克隆 {n.unmatched_observations}{extra}", indent=2)
    else:
        page.add(
            f"Clones to score {n.graded}, available for training {n.training}, "
            f"paired clones {n.pairs}.",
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


def checked_exam(bench: Bench) -> Exam:
    """核对默认运行使用的全部轮次，含学习曲线额外使用的训练折。"""
    exam, _ = read_exam(bench, {})
    if bench.observations is not None:
        training_folds(bench, exam, learning_curve=True)
    return exam


def check_task(task: Bench | Study, lang: Language, zh: bool, *, initializing: bool = False) -> int:
    """检查默认判卷要用的所有分组，不训练模型。条件题只数有可用记录的克隆和条件。"""
    width = shutil.get_terminal_size().columns
    color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    page = Page(lang, width, color)
    if isinstance(task, Study):
        masks = study_masks(task)
        checks = inspect(task)
        print(render_checks(named_checks(task, checks), task.accepted, lang, width, color))
        if any(c.status == "stop" and c.code not in task.accepted for c in checks):
            return 3
        for i, q in enumerate(task.questions, 1):
            bench = assemble_bench(task, q, masks[q.key])
            page.add()
            page.add(f"{i} / {len(task.questions)}  {page.clean(q.name)}  ({q.key})", bold=True)
            if q.repeat:
                assert isinstance(bench.outcomes, dict)
                clones = len(set(bench.outcomes["clone"]))
                conditions = len(set(bench.outcomes["branch"]))
                page.add(
                    f"比较条件，{clones} 个克隆，{conditions} 个条件。"
                    if zh
                    else f"Condition comparison with {clones} clones and {conditions} conditions."
                )
            else:
                _counts(page, checked_exam(bench))
                if warn_coordinates(task, q):
                    page.add(warning("coordinate_leakage", zh))
    else:
        exam = checked_exam(task)
        page.add(
            "检查通过，可以判卷。" if zh else "Checks passed. The bench is ready for scoring.",
            style="32",
        )
        page.add()
        _counts(page, exam)
    if not initializing:
        page.add()
        page.add(
            "把刚才命令里的 check 换成 run，加上 --out out/ 查看成绩。"
            if zh
            else "Replace check with run in your last command and add --out out/ to see scores."
        )
    print("\n".join(page.lines))
    return 0


def write_splits(bench: Bench, exam: Exam, path: Path, zh: bool) -> None:
    """按判卷使用的克隆顺序和种子导出每轮折号，保留仅供训练的克隆。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["clone", "graded", "repeat", "fold"])
        folds = fold_numbers(exam.clones, bench.folds, bench.repeats, bench.seed)
        for repeat, assignment in enumerate(folds):
            for i, clone in enumerate(exam.clones):
                writer.writerow([clone, int(exam.graded[i]), repeat, assignment[i]])
    if zh:
        print("分组已导出。每轮依次留出一折，用其余折训练。")
        print("预测留出折中 graded 为 1 的克隆，再对各轮预测取平均。")
        print(f"打开分组表 {printable(path, sys.stdout)}")
    else:
        print(
            "Hold out each fold in turn. Train on the other folds and predict the held-out clones marked graded=1. "
            "Average the predictions across rounds."
        )
        print(f"Open the split table at {printable(path, sys.stdout)}")
