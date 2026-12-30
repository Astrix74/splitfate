"""声明双语命令和参数，把解析错误转成输入提示。"""

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from ..errors import InputError
from ..types import Language


class _Parser(argparse.ArgumentParser):
    """将参数错误交给统一入口处理，保留错填或缺失的选项名和查阅帮助的方法。"""

    def error(self, message: str) -> NoReturn:
        """保留标准英文诊断，并为常见的参数错误给出中文改法。"""
        detail = message.partition(": ")[2]
        if message.startswith("the following arguments are required"):
            zh = (
                f"请补上必填参数 {detail}。"
                if detail != "command"
                else "请选择 demo、init、export、check、split、run 或 figure 命令。"
            )
        elif message.startswith("unrecognized arguments"):
            zh = f"无法识别参数 {detail}，请检查拼写。"
        elif message.startswith("argument --view"):
            zh = "请在 --view 后填写 terminal、web 或 both。"
        elif message.startswith("argument --lang"):
            zh = "请在 --lang 后填写 zh 或 en。"
        elif message.startswith(
            ("argument {demo,init,export,check,split,run,figure}", "argument command")
        ):
            zh = "命令无效，请使用 demo、init、export、check、split、run 或 figure。"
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


def output_language(argv: Sequence[str]) -> Language:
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


def _commands(zh: bool) -> tuple[tuple[str, str], ...]:
    """按帮助页的显示顺序列出各命令的用途。"""
    return (
        (
            "demo",
            "运行模拟克隆示例" if zh else "Run the simulated clone demo",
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
            "检查配置和数据，查看各类克隆数"
            if zh
            else "Check a study or bench and count eligible clones",
        ),
        ("split", "导出每次训练要留出的克隆" if zh else "Export the clones held out in each fold"),
        (
            "run",
            "计算起点上限和每份答卷的得分" if zh else "Estimate the ceiling and score each entry",
        ),
        (
            "figure",
            "从已保存的成绩导出 PDF 和 PNG 插图"
            if zh
            else "Export PDF and PNG figures from saved results",
        ),
    )


def _init_options(sub: argparse.ArgumentParser, zh: bool) -> None:
    """指定谱系列、日期和配置文件名。"""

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


def _task_options(sub: argparse.ArgumentParser, name: str, zh: bool) -> None:
    """按输入来源和写出目标声明试题、选题与路径参数。"""
    if name == "figure":
        sub.add_argument(
            "result",
            type=Path,
            metavar="RESULT.json",
            help="研究或单题的成绩文件" if zh else "Study or single-question results",
        )
        sub.add_argument(
            "--question",
            metavar="KEY",
            help="只画研究中指定的预测题" if zh else "Plot one prediction question in a study",
        )
    elif name == "export":
        sub.add_argument(
            "config",
            type=Path,
            metavar="study.toml",
            help="谱系研究配置文件" if zh else "Study configuration file",
        )
    elif name != "demo":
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
            else "Select questions by key (repeatable). Select just one for tables or splits",
        )
    if name != "check":
        if name == "export":
            target = "标准研究文件夹，同名文件不覆盖" if zh else "Output directory (no overwriting)"
        elif name == "split":
            sub.add_argument(
                "--folds",
                type=Path,
                metavar="DIR",
                help="把各折训练和测试数组写到空目录或新目录"
                if zh
                else "Write training and test arrays per fold to an empty or new directory",
            )
            target = "分组表 CSV 文件" if zh else "Output CSV for the splits"
        else:
            target = "结果文件夹" if zh else "Output directory"
        sub.add_argument("--out", type=Path, required=True, help=target)


def _score_options(sub: argparse.ArgumentParser, name: str, zh: bool) -> None:
    """演示与判卷共用展示选项，只有判卷接收外部答卷和学习曲线选项。"""

    sub.add_argument(
        "--view",
        choices=("terminal", "web", "both"),
        default="terminal",
        help="terminal 在终端显示（默认），web 只看网页，both 两者都看。"
        "网页保存在 --out 目录的 report.html，标准输出是交互终端时自动用浏览器打开"
        if zh
        else "Choose terminal (default), web, or both. "
        "Web reports are saved as report.html under --out and open in your browser "
        "when standard output is a terminal",
    )
    sub.add_argument(
        "--no-walk",
        action="store_true",
        help="跳过研究中的随机游走" if zh else "Skip the random walk in a study",
    )
    if name == "run":
        sub.add_argument(
            "--model",
            action="append",
            default=[],
            metavar="NAME=FILE.py:OBJECT",
            help="从可信文件加载无参模型工厂，可多次使用"
            if zh
            else "Load a zero-argument model factory from a trusted file (repeatable)",
        )
        for option, purpose in (
            (
                "--predictions",
                "提交逐克隆或逐轮逐细胞预测表"
                if zh
                else "Submit predictions by clone or by cell and round",
            ),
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
            "--shared-scale",
            action="store_true",
            help="另加一份各列共用尺度的线性模型，适合主成分等同单位特征"
            if zh
            else "Add a linear model with one shared scale for features in the same units",
        )
        sub.add_argument(
            "--no-learning-curve",
            action="store_true",
            help="不计算学习曲线" if zh else "Skip the learning curve",
        )


def build_parser(zh: bool) -> _Parser:
    """声明各命令及其选项，顶层和子命令都能选择帮助与报错的语言。"""
    formatter = _ChineseHelp if zh else argparse.HelpFormatter
    parser = _Parser(
        prog="splitfate",
        description="用姐妹细胞估计命运预测的起点上限，给各方法打分。"
        if zh
        else "Estimate a cell fate prediction ceiling from sister cells and score each method.",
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
        dest="command", required=True, metavar="{demo,init,export,check,split,run,figure}"
    )
    for name, purpose in _commands(zh):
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
            _init_options(sub, zh)
        else:
            _task_options(sub, name, zh)
        if name in ("run", "demo"):
            _score_options(sub, name, zh)
    return parser
