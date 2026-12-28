"""由 main 解析命令，按读者选择的语言分发读表、体检、判卷和展示。"""

import argparse
import codecs
import csv
import os
import shutil
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import NoReturn

from ..data.cells import load_study, make_bench
from ..data.export import export_study
from ..data.starter import day_numbers
from ..data.tables import load_bench, read_config, read_exams
from ..demos import chaos, clones, world
from ..errors import InputError
from ..grading.analysis import count_groups, input_warnings, run, training_folds
from ..grading.checks import inspect
from ..grading.study import run_study, warn_coordinates
from ..models.baselines import fold_numbers
from ..report.output import save, show
from ..report.overview import render_checks
from ..report.terminal import Page, Progress, diagnostic, pad
from ..report.wording import points, warning
from ..scoring.shares import grade
from ..types import Bench, Check, Exam, Language, Result, Study, StudyResult, Table, time_label
from .initialize import initialize

# 演示的试题和独立对照使用同一种子，便于重新生成整套结果。
_DEMO_SEED = 0


class _Parser(argparse.ArgumentParser):
    """将参数错误交给统一入口处理，保留错填或缺失的选项名和查阅帮助的方法。"""

    def error(self, message: str) -> NoReturn:
        """保留标准英文诊断，并为常见的参数错误给出中文改法。"""
        detail = message.partition(": ")[2]
        if message.startswith("the following arguments are required"):
            zh = (
                f"请补上必填参数 {detail}。"
                if detail != "command"
                else "请选择 demo、init、export、check、split 或 run 命令。"
            )
        elif message.startswith("unrecognized arguments"):
            zh = f"无法识别参数 {detail}，请检查拼写。"
        elif message.startswith("argument --lang"):
            zh = "请在 --lang 后填写 zh 或 en。"
        elif message.startswith(
            ("argument {demo,init,export,check,split,run}", "argument command")
        ):
            zh = "命令无效，请使用 demo、init、export、check、split 或 run。"
        elif message.startswith(("argument {clones,world,chaos}", "argument example")):
            zh = "演示名称无效，请使用 clones、world 或 chaos。"
        else:
            option = message.partition(":")[0].removeprefix("argument ")
            zh = f"请检查参数 {option} 的值。"
        raise InputError(
            zh.removesuffix("。") + f"，可运行 {self.prog} --help 查看用法。",
            f"{message} (see {self.prog} --help for usage).",
        )


class _ChineseHelp(argparse.HelpFormatter):
    """将 argparse 生成的通用标题与自定义参数说明统一为中文。"""

    def format_help(self) -> str:
        """只替换帮助页的固定标题，保留程序名和参数名。"""
        return (
            super()
            .format_help()
            .replace("usage: ", "用法  ")
            .replace("positional arguments:", "位置参数")
            .replace("options:", "选项")
        )


def _language(argv: Sequence[str]) -> Language:
    """在 argparse 提前处理 --help 或报错之前，先读出最后一次指定的语言。"""
    lang: Language = "zh"
    for i, value in enumerate(argv):
        if value == "--":
            break
        if value == "--lang" and i + 1 < len(argv):
            value = "--lang=" + argv[i + 1]
        if value in ("--lang=en", "--lang=zh"):
            lang = "en" if value.endswith("=en") else "zh"
    return lang


def _parser(zh: bool) -> _Parser:
    """声明各命令及其选项，顶层和子命令都能选择帮助与报错的语言。"""
    formatter = _ChineseHelp if zh else argparse.HelpFormatter
    parser = _Parser(
        prog="splitfate",
        description="只看起点，最多能预测多少？"
        if zh
        else "How much can you predict from the start?",
        add_help=False,
        formatter_class=formatter,
        allow_abbrev=False,
    )

    def common(target: argparse.ArgumentParser) -> None:
        """顶层与子命令的帮助开关、语言选项含义相同。"""
        target.add_argument(
            "-h",
            "--help",
            action="help",
            help="显示这份帮助并退出" if zh else "Show this help and exit",
        )
        target.add_argument(
            "--lang",
            choices=("zh", "en"),
            default=argparse.SUPPRESS,
            help="输出语言，默认中文" if zh else "Output language (default: zh)",
        )

    common(parser)
    commands = parser.add_subparsers(
        dest="command", required=True, metavar="{demo,init,export,check,split,run}"
    )
    for name, purpose in (
        (
            "demo",
            "运行模拟克隆、小世界或混沌系统示例"
            if zh
            else "Run the simulated clones, small world or chaos demo",
        ),
        (
            "init",
            "从 CSV 或 h5ad 生成研究配置"
            if zh
            else "Create a study configuration from CSV or h5ad",
        ),
        (
            "export",
            "导出标准谱系表和特征，供外部方法使用"
            if zh
            else "Export a standard lineage table and features for external methods",
        ),
        (
            "check",
            "检查配置和数据，查看各类组数"
            if zh
            else "Check a study or bench and count eligible groups",
        ),
        ("split", "导出每次训练要留出的组" if zh else "Export the groups held out in each fold"),
        (
            "run",
            "计算起点上限和每份答卷的得分" if zh else "Estimate the ceiling and score each entry",
        ),
    ):
        sub = commands.add_parser(
            name,
            help=purpose,
            description=purpose,
            add_help=False,
            formatter_class=formatter,
            allow_abbrev=False,
        )
        common(sub)
        if name == "init":
            sub.add_argument(
                "data", type=Path, help="谱系表 CSV 或 h5ad" if zh else "Lineage CSV or h5ad file"
            )
            for flag, chinese, english in (
                ("clone", "克隆编号列", "Clone ID column"),
                ("day", "采样日列", "Sampling day column"),
                ("type", "细胞类型列", "Cell type column"),
                ("branch", "区分各分支的列，例如孔或小鼠", "Branch column, such as well or mouse"),
                (
                    "features",
                    "obsm 中的坐标名或 CSV 配套的 .npz 文件名",
                    "An obsm key or an .npz filename for CSV",
                ),
            ):
                sub.add_argument("--" + flag, help=chinese if zh else english)
            sub.add_argument(
                "--start-days",
                nargs="+",
                default=[],
                help="早期观测日，需要特征" if zh else "Observation days (requires features)",
            )
            sub.add_argument(
                "--fate-days",
                nargs="+",
                default=[],
                help="结局日" if zh else "Outcome days",
            )
            sub.add_argument(
                "--drop",
                nargs="+",
                default=[],
                help="从结局中去掉的类型" if zh else "Types to exclude from outcomes",
            )
            sub.add_argument(
                "--out",
                type=Path,
                help="数据旁的配置文件名，默认 study.toml"
                if zh
                else "Configuration filename next to the data (default: study.toml)",
            )
            continue
        if name == "export":
            sub.add_argument(
                "config",
                type=Path,
                metavar="study.toml",
                help="谱系研究配置文件" if zh else "Study configuration file",
            )
        elif name == "demo":
            sub.add_argument(
                "example",
                choices=("clones", "world", "chaos"),
                nargs="?",
                default="clones",
                help="演示试题，默认模拟克隆" if zh else "Demo to run (default: clones)",
            )
        else:
            sub.add_argument(
                "config",
                type=Path,
                metavar="study.toml|bench.toml",
                help="研究或单题的配置文件" if zh else "Study or bench configuration file",
            )
            sub.add_argument(
                "--question",
                action="append",
                metavar="KEY",
                help="按短名选题，可重复。交表或导出分组时只能选一道"
                if zh
                else "Select questions by key (repeatable). Select just one for submissions or splits",
            )
        if name != "check":
            if name == "export":
                target = (
                    "标准研究文件夹，同名文件不覆盖" if zh else "Output directory (no overwriting)"
                )
            elif name == "split":
                target = "分组表 CSV 文件" if zh else "Output CSV for the splits"
            else:
                target = "结果文件夹" if zh else "Output directory"
            sub.add_argument("--out", type=Path, required=True, help=target)
        if name in ("run", "demo"):
            sub.add_argument(
                "--html",
                action="store_true",
                help="另存整份离线成绩单 report.html"
                if zh
                else "Also save the offline report as report.html",
            )
            sub.add_argument(
                "--no-walk",
                action="store_true",
                help="跳过研究中的随机游走" if zh else "Skip the random walk in a study",
            )
        if name == "run":
            for option, purpose in (
                ("--predictions", "提交逐组预测表" if zh else "Submit predictions by group"),
                (
                    "--fates",
                    "提交研究中每个早期细胞的命运概率"
                    if zh
                    else "Submit fate probabilities by early cell in a study",
                ),
            ):
                sub.add_argument(
                    option,
                    action="append",
                    default=[],
                    metavar="NAME=FILE.csv",
                    help=purpose + ("，可多次使用" if zh else " (repeatable)"),
                )
            sub.add_argument(
                "--no-learning-curve",
                action="store_true",
                help="不计算学习曲线" if zh else "Skip the learning curve",
            )
    return parser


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


def _printable(value: object, stream: object) -> str:
    """输出编码不支持用户路径或错误原文时，转义无法显示的字符，保留可复核的文件名。"""
    encoding = getattr(stream, "encoding", None) or "utf-8"
    text = str(value).encode(encoding, "backslashreplace").decode(encoding)
    return diagnostic(text) if stream is sys.stderr else text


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


def _named_checks(task: Study, checks: tuple[Check, ...]) -> tuple[Check, ...]:
    """只做体检或因体检停止时没有逐题成绩，从配置取题名供显示，保留原始体检中的短名。"""
    names = {q.key: q.name for q in task.questions}
    return tuple(replace(c, question=names[c.question]) if c.question else c for c in checks)


def _check(task: Bench | Study, lang: Language, zh: bool, *, initializing: bool = False) -> int:
    """检查默认判卷要用的所有分组，不训练模型。条件题只数有可用记录的克隆和条件。"""
    width = shutil.get_terminal_size().columns
    color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    page = Page(lang, width, color)
    if isinstance(task, Study):
        checks = inspect(task)
        print(render_checks(_named_checks(task, checks), task.accepted, lang, width, color))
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
                _counts(page, _checked_exams(bench))
                if warn_coordinates(task, q):
                    page.add(warning("coordinate_leakage", zh))
    else:
        exams = _checked_exams(task)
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


def _checked_exams(bench: Bench) -> tuple[Exam, ...]:
    """核对默认运行使用的全部轮次，含学习曲线额外使用的训练折。"""
    exams, _ = read_exams(bench, {})
    if bench.observations is not None:
        for exam in exams:
            training_folds(bench, exam, learning_curve=True)
    return exams


def _split(bench: Bench, exams: tuple[Exam, ...], path: Path, zh: bool) -> None:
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
        print(f"打开分组表 {_printable(path, sys.stdout)}")
    else:
        print(
            "Hold out each fold in turn. Train on the other folds and predict the held-out groups marked graded=1. "
            "Average the predictions across rounds."
        )
        print(f"Open the split table at {_printable(path, sys.stdout)}")


def _demo(folder: Path, example: str, lang: Language) -> tuple[Bench | Study, dict[str, Table]]:
    """生成演示试题，返回配置和参考答卷，随后走与普通试题相同的判卷流程。"""
    zh = lang == "zh"
    answers: dict[str, Table]
    folder.mkdir(parents=True, exist_ok=True)
    if example == "clones":
        config = clones.write_study(folder, _DEMO_SEED, lang)
        answers = {
            "看清起点" if zh else "Full start": folder / "full_start.csv",
            "只看表达" if zh else "Expression only": folder / "seen_only.csv",
        }
        return load_study(config), answers
    if example == "world":
        config = world.write_bench(folder, _DEMO_SEED, lang)
        answers = {
            "看清起点" if zh else "Full start": folder / "full_start.csv",
            "只知道行号" if zh else "Row only": folder / "row_only.csv",
        }
    else:
        config = chaos.write_bench(folder, _DEMO_SEED, lang)
        answers = {"参考模型" if zh else "Reference": folder / "reference.csv"}
    return load_bench(config), answers


def _clone_comparison(result: StudyResult, zh: bool, answers: dict[str, Table]) -> list[str]:
    """把同一批模拟克隆的上限、两份最优答卷和孔内外差异与总体真值并排显示。"""
    scored = result.questions[0].result
    assert scored is not None
    point = scored.timepoints[0]
    parts = point.undecided_parts
    exact = clones.exact_scores()
    full, seen = answers
    rows = [
        ("起点上限" if zh else "Ceiling", point.ceiling, "ceiling"),
        ("看清起点" if zh else "Full start", point.entries[full].score, "ceiling"),
        (
            "只看表达的最高分" if zh else "Best from expression",
            point.entries[seen].score,
            "seen_only",
        ),
        ("同一孔内的混合" if zh else "Within wells", parts.within if parts else None, "within"),
        (
            "两个孔之间的差异" if zh else "Between wells",
            parts.between if parts else None,
            "between",
        ),
    ]
    header = ("模拟克隆", "估计值", "标准答案") if zh else ("Simulated clones", "Estimate", "Exact")
    lines = [pad(header[0], 22) + pad(header[1], 10, right=True) + pad(header[2], 12, right=True)]
    for name, estimate, key in rows:
        value = points(estimate.estimate) if estimate else "-"
        lines.append(
            pad(name, 22) + pad(value, 10, right=True) + pad(points(exact[key]), 12, right=True)
        )
    return lines


def _world_comparison(result: Result, zh: bool, answers: dict[str, Table]) -> list[str]:
    """逐步对照小世界的已知规则，比较完整和部分观测下的得分。"""
    exact = world.exact_scores(_DEMO_SEED)
    # 用交卷时的原名取分。非 UTF-8 终端显示英文，写出的答卷仍按指定语言命名。
    known, row = answers
    rows = [
        "步数     上限     看清起点  标准答案  只知道行号  标准答案"
        if zh
        else "Step  Ceiling   Full start     Exact    Row only     Exact"
    ]
    for point in result.timepoints:
        assert point.time is not None
        ceiling, half = exact[point.time]
        full = point.entries[known].score
        score = point.entries[row].score
        rows.append(
            f"{time_label(point.time):>4}  {100 * point.ceiling.estimate:z7.1f}  {100 * full.estimate:z11.1f}"
            f"  {100 * ceiling:z8.1f}  {100 * score.estimate:z10.1f}  {100 * half:z8.1f}"
        )
    rows.append(
        "两个标准答案的差距，只换模型补不上。"
        if zh
        else "No model can close the exact gap with these inputs."
    )
    return rows


def _chaos_comparison(result: Result, zh: bool) -> list[str]:
    """并排显示同一时刻两份和独立生成的 24 份结局估计出的上限。"""
    copies = chaos.many_copies(_DEMO_SEED)
    rows = [
        "时刻    起点上限（两份）    起点上限（24 份）"
        if zh
        else "Time    Ceiling (2 copies)    Ceiling (24 copies)"
    ]
    for point in result.timepoints:
        assert point.time is not None
        other = grade(copies[point.time], {}, 2000, _DEMO_SEED).ceiling
        rows.append(
            f"{time_label(point.time):>4}    {100 * point.ceiling.estimate:z8.1f}              {100 * other.estimate:z8.1f}"
        )
    rows.extend(
        (
            "参考模型用另外 40 万个起点训练。"
            if zh
            else "The reference model trained on 400,000 other starts.",
            "另取 1,500 个起点各跑 24 次，核对两次的估计。"
            if zh
            else "24 runs at 1,500 new starts check the two-run estimate.",
        )
    )
    return rows


def _display_folder(folder: Path) -> Path:
    """优先从当前目录写起，其他位置只缩写主目录，避免在清单里逐层回退。"""
    path = Path(os.path.abspath(folder))
    if path.is_relative_to(Path.cwd()):
        return path.relative_to(Path.cwd())
    home = Path.home()
    return Path("~") / path.relative_to(home) if path.is_relative_to(home) else path


def _files(result: Result | StudyResult, folder: Path, html: bool, demo: bool, zh: bool) -> None:
    """只列出本次写出的文件，旧网页保留在原处并单独提示。"""
    display = _display_folder(folder)
    page = Page("zh" if zh else "en", shutil.get_terminal_size().columns, sys.stdout.isatty())

    def listing(title: str, files: list[str]) -> None:
        """标题和路径分开缩进，长目录在交互终端只列一次。"""
        print()
        print("  " + page.paint(title, "1"))
        paths = [_printable(display / name, sys.stdout) for name in files]
        if sys.stdout.isatty() and not all(page.fits(path, indent=2) for path in paths):
            page.add(_printable(display, sys.stdout) + os.sep, indent=2)
            for name in files:
                page.add(_printable(name, sys.stdout), indent=4)
            print("\n".join(page.lines))
            page.lines.clear()
        else:
            for path in paths:
                print("    " + path)

    if demo:
        config = "study.toml" if isinstance(result, StudyResult) else "bench.toml"
        listing(
            "演示数据和参考答卷" if zh else "Demo data and reference predictions",
            [config, *(item.name for item in result.inputs)],
        )
    if isinstance(result, StudyResult):
        files = ["study.json", *(f"groups-{q.key}.csv" for q in result.questions if q.result)]
    else:
        files = ["result.json", "groups.csv"]
    if html:
        files.append("report.html")
    listing("结果文件" if zh else "Results", files)
    if not html and (folder / "report.html").is_file():
        print(
            "  已有的 report.html 未更新，加 --html 可重新生成。"
            if zh
            else "  report.html was not updated. Add --html to refresh it."
        )


def _score(args: argparse.Namespace, zh: bool) -> int:
    """判卷和演示共用一行进度。停止项未放行时只显示体检，不写成绩。"""
    demo = args.command == "demo"
    status = Progress(4 if demo else 3, zh)

    def progress(index: int, total: int) -> None:
        """把计算层传来的时间点序号翻译成读者选择的语言。"""
        status.update(
            2, f"正在判卷，时间点 {index}/{total}" if zh else f"Scoring time point {index}/{total}"
        )

    def question(index: int, total: int, name: str) -> None:
        """按所选题目重新编号，避免把题名里的换行和控制字符写入终端。"""
        title = Page(args.lang, shutil.get_terminal_size().columns, False).clean(name)
        status.update(
            2,
            f"正在判卷，第 {index}/{total} 题  {title}"
            if zh
            else f"Scoring question {index}/{total}  {title}",
        )

    comparison = []
    result: Result | StudyResult
    try:
        if demo:
            status.update(
                1,
                "正在生成演示数据和参考答卷"
                if zh
                else "Preparing the demo and reference predictions",
            )
            task, answers = _demo(args.out, args.example, args.lang)
        else:
            status.update(1, "正在读取试题和答卷" if zh else "Reading the task and submissions")
            task = _load(args)
            answers = _submissions("--predictions", args.predictions)
        curve = not demo and not args.no_learning_curve
        if isinstance(task, Study):
            status.update(1, "正在进行数据体检" if zh else "Checking the study data")
            result = run_study(
                task,
                predictions=answers,
                fates=None if demo else _submissions("--fates", args.fates),
                walk=not args.no_walk,
                learning_curve=curve,
                progress=question,
            )
            if not result.questions:
                result = replace(result, checks=_named_checks(task, result.checks))
            elif demo:
                status.update(3, "正在计算对照结果" if zh else "Computing reference scores")
                comparison = _clone_comparison(result, zh, answers)
        else:
            result = run(task, predictions=answers, learning_curve=curve, progress=progress)
            if demo:
                status.update(3, "正在计算对照结果" if zh else "Computing reference scores")
                comparison = (
                    _world_comparison(result, zh, answers)
                    if args.example == "world"
                    else _chaos_comparison(result, zh)
                )
        stopped = isinstance(result, StudyResult) and not result.questions
        if not stopped:
            status.update(status.total, "正在保存成绩" if zh else "Saving results")
            save(result, args.out, html=args.html, lang=args.lang)
    finally:
        status.close()

    show(result, args.lang)
    if stopped:
        return 3
    if comparison:
        print()
        for line in comparison:
            print("  " + line)
    _files(result, args.out, args.html, demo, zh)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """分发命令，统一把输入和文件错误转成简短说明与退出码 2。"""
    arguments = sys.argv[1:] if argv is None else argv
    lang = _language(arguments)
    zh = lang == "zh" and codecs.lookup(sys.stdout.encoding or "utf-8").name == "utf-8"
    try:
        args = _parser(zh).parse_args(arguments, namespace=argparse.Namespace(lang=lang))
        if args.command == "init":
            return initialize(
                args.data,
                columns={key: getattr(args, key) for key in ("clone", "day", "type", "branch")},
                features=args.features,
                start_days=day_numbers("--start-days", args.start_days),
                fate_days=day_numbers("--fate-days", args.fate_days),
                drop=args.drop,
                out=args.out,
                zh=zh,
                emit=lambda text: print(_printable(text, sys.stdout)),
                check=lambda study: _check(study, lang, zh, initializing=True),
            )
        if args.command == "export":
            config = export_study(args.config, args.out)
            target = _printable(config, sys.stdout)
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
            return _check(task, args.lang, zh)
        bench = make_bench(task, task.questions[0]) if isinstance(task, Study) else task
        _split(bench, _checked_exams(bench), args.out, zh)
        return 0
    except KeyboardInterrupt:
        notice = (
            "已中断，本次未生成完整成绩单，可能留有中间文件。"
            if zh
            else "Interrupted. The report is incomplete and some files may remain."
        )
        print(_printable(notice, sys.stderr), file=sys.stderr)
        return 130
    except InputError as exc:
        print(_printable(exc.zh if zh else exc.en, sys.stderr), file=sys.stderr)
        return 2
    except OSError as exc:
        message = (
            f"无法读写文件，请检查路径和权限。{exc}"
            if zh
            else f"Cannot access a file. Check the path and permissions. {exc}"
        )
        print(_printable(message, sys.stderr), file=sys.stderr)
        return 2
