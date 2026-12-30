"""解析命令，按读者选择的语言分发读表、体检、判卷和展示。"""

import argparse
import codecs
import shutil
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from ..data.bench import make_bench
from ..data.cells import load_study
from ..data.config import load_bench, read_config
from ..data.export import export_study
from ..errors import InputError
from ..grading.analysis import run
from ..grading.study import run_study
from ..report.output import save, show
from ..report.text.layout import Page, Progress
from ..scoring.rules import RULES
from ..types import Bench, ModelFactory, Result, Study, StudyResult, Table
from .check import check_task, checked_exam, named_checks, show_alerts, write_splits
from .demo import clone_comparison, prepare_demo
from .folds import export_folds
from .initialize import initialize
from .models import load_models
from .parser import build_parser, output_language
from .paths import display_folder, list_files, open_report, printable


def _submissions(option: str, values: Sequence[str]) -> dict[str, Table]:
    """逐份解析预测表或命运表参数，在转换成映射前拦住空名称和重名。"""
    predictions: dict[str, Table] = {}
    for value in values:
        name, _, path = value.partition("=")
        name = name.strip()
        if not name or not path.strip():
            raise InputError(
                f"{option} 需要答卷名称和文件路径，例如 我的模型=pred.csv。",
                f"Use {option} NAME=FILE.csv, for example trial=pred.csv.",
            )
        if name in predictions:
            raise InputError(
                f"{option} 的答卷「{name}」重名，请给每份答卷取不同的名字。",
                f"Replace the duplicate {option} name {name} with a unique name.",
            )
        predictions[name] = Path(path)
    return predictions


def _load(args: argparse.Namespace) -> Bench | Study:
    """按配置字段辨认输入，先选题再体检，避免其他题的撞车结果阻止判卷。"""
    _, _, config = read_config(args.config, "bench")
    if "cells" not in config and "questions" not in config:
        if args.question or (args.command == "run" and args.fates):
            raise InputError(
                "--question 和 --fates 只用于谱系研究，请提供含 cells 的配置文件。",
                "Use --question and --fates only with a study configuration containing cells.",
            )
        return load_bench(args.config)
    study = load_study(args.config)
    choices = ", ".join(q.key for q in study.questions)
    requested = set(args.question or ())
    selected = tuple(q for q in study.questions if not requested or q.key in requested)
    if missing := requested - {q.key for q in selected}:
        raise InputError(
            f"找不到题目 {', '.join(sorted(missing))}，请用 --question 选择 {choices}。",
            f"Unknown question {', '.join(sorted(missing))}. Use --question to choose from {choices}.",
        )
    if args.command == "split" or (args.command == "run" and (args.predictions or args.fates)):
        if len(selected) != 1:
            raise InputError(
                f"导出分组或提交答卷时，请用 --question 指定一道题。可选题目有 {choices}。",
                f"Choose one question with --question for splits or submissions. Available keys are {choices}.",
            )
        if selected[0].repeat:
            raise InputError(
                "比较条件的题不分组也不收答卷，请用 --question 选择其他题。",
                "Condition comparisons have no splits or submissions. Choose a different question with --question.",
            )
    return replace(study, questions=selected)


def _grade(
    args: argparse.Namespace, zh: bool, status: Progress, models: dict[str, ModelFactory]
) -> tuple[Result | StudyResult, dict[str, Table]]:
    """按命令准备题目和答卷，研究先体检，单题直接判卷，保留原始答卷供演示对照。"""
    demo = args.command == "demo"

    def question(index: int, total: int, name: str) -> None:
        """按所选题目重新编号，避免把题名里的换行和控制字符写入终端。"""
        title = Page(args.lang, shutil.get_terminal_size().columns, False).clean(name)
        status.update(
            2,
            f"正在判卷，第 {index}/{total} 题  {title}"
            if zh
            else f"Scoring question {index}/{total}  {title}",
        )

    result: Result | StudyResult
    task: Bench | Study
    if demo:
        status.update(
            1,
            "正在生成演示数据和参考答卷" if zh else "Preparing the demo and reference predictions",
        )
        task, answers = prepare_demo(args.out, args.lang)
    else:
        status.update(1, "正在读取试题和答卷" if zh else "Reading the task and submissions")
        task = _load(args)
        answers = _submissions("--predictions", args.predictions)
    curve = not demo and not args.no_learning_curve
    shared_scale = not demo and args.shared_scale
    if isinstance(task, Study):
        status.update(1, "正在进行数据体检" if zh else "Checking the study data")
        result = run_study(
            task,
            models=models,
            predictions=answers,
            fates=None if demo else _submissions("--fates", args.fates),
            walk=not args.no_walk,
            learning_curve=curve,
            shared_scale=shared_scale,
            progress=question,
        )
        if not result.questions:
            result = replace(result, checks=named_checks(task, result.checks))
    else:
        status.update(2, "正在判卷" if zh else "Scoring")
        result = run(
            task,
            models=models,
            predictions=answers,
            learning_curve=curve,
            shared_scale=shared_scale,
        )
    return result, answers


def _score(args: argparse.Namespace, zh: bool) -> int:
    """判卷和演示共用一行进度。停止项未放行时只显示体检，不写成绩。"""
    demo = args.command == "demo"
    web = args.view != "terminal"
    terminal = args.view != "web"
    compare = demo and terminal
    status = Progress(4 if compare else 3, zh)
    comparison = []

    try:
        with load_models([] if demo else args.model) as models:
            result, answers = _grade(args, zh, status, models)
        stopped = isinstance(result, StudyResult) and not result.questions
        if compare and not stopped:
            status.update(3, "正在计算对照结果" if zh else "Computing reference scores")
            assert isinstance(result, StudyResult)
            comparison = clone_comparison(result, zh, answers)
        if not stopped:
            status.update(status.total, "正在保存成绩" if zh else "Saving results")
            save(RULES, result, args.out, html=web, lang=args.lang)
    finally:
        status.close()

    if terminal:
        show(RULES, result, args.lang)
    elif isinstance(result, StudyResult):
        show_alerts(result, args.lang)
    if stopped:
        return 3
    if comparison:
        print()
        for line in comparison:
            print("  " + line)
    if terminal:
        list_files(result, args.out, web, demo, zh)
    else:
        print(printable(display_folder(args.out) / "report.html", sys.stdout))
    if web:
        open_report(args.out)
    return 0


def _figure(args: argparse.Namespace, zh: bool) -> int:
    """只在导出论文插图时加载绘图库，逐题指出缺少的原始明细。"""
    try:
        from ..report.print.figures import export_figures
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        install = 'uv add "splitfate[figures] @ git+https://github.com/Astrix74/splitfate.git"'
        raise InputError(
            f"绘图需要 matplotlib。请在源码目录运行 uv sync --extra figures，或运行 {install}",
            f"Figures require matplotlib. Run uv sync --extra figures in the source tree or run {install}",
        ) from exc
    for path in export_figures(args.result, args.out, args.question, args.lang):
        missing = printable(display_folder(path), sys.stderr)
        print(
            f"缺少 {missing}，该题只导出成绩图。"
            if zh
            else f"Missing {missing}. Only the score figure was exported for this question.",
            file=sys.stderr,
        )
    folder = printable(display_folder(args.out), sys.stdout)
    print(f"插图已保存到 {folder}" if zh else f"Figures saved to {folder}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """分发命令，统一把输入和文件错误转成简短说明与退出码 2。"""
    arguments = sys.argv[1:] if argv is None else argv
    lang = output_language(arguments)
    zh = lang == "zh" and codecs.lookup(sys.stdout.encoding or "utf-8").name == "utf-8"
    try:
        args = build_parser(zh).parse_args(arguments, namespace=argparse.Namespace(lang=lang))
        if args.command == "figure":
            return _figure(args, zh)
        if args.command == "init":
            return initialize(args, zh)
        if args.command == "export":
            config = export_study(args.config, args.out)
            target = printable(config, sys.stdout)
            print(
                f"已导出研究。外部方法请使用 {target}。"
                if zh
                else f"Study exported. Use {target} with external methods."
            )
            return 0
        if args.command in ("run", "demo"):
            return _score(args, zh)
        task = _load(args)
        if args.command == "check":
            return check_task(task, args.lang, zh)
        bench = make_bench(task, task.questions[0]) if isinstance(task, Study) else task
        exam = checked_exam(bench)
        if args.folds is not None:
            export_folds(bench, exam, args.folds, args.out, zh)
        write_splits(bench, exam, args.out, zh)
        return 0
    except KeyboardInterrupt:
        notice = (
            "已中断，本次未生成完整成绩单，可能留有中间文件。"
            if zh
            else "Interrupted. The report is incomplete and some files may remain."
        )
        print(printable(notice, sys.stderr), file=sys.stderr)
        return 130
    except InputError as exc:
        print(printable(exc.zh if zh else exc.en, sys.stderr), file=sys.stderr)
        return 2
    except OSError as exc:
        message = (
            f"无法读写文件，请检查路径和权限。{exc}"
            if zh
            else f"Cannot access a file. Check the path and permissions. {exc}"
        )
        print(printable(message, sys.stderr), file=sys.stderr)
        return 2
