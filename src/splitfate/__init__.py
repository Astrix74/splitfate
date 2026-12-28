"""公开读入谱系研究、创建试题、提交答卷、读取成绩和单独计算分数的 Python 接口。"""

from pathlib import Path

from .data.bench import make_bench
from .data.cells import cells_from_anndata, load_study
from .data.config import load_bench
from .demos.clones import write_study as write_clone_study
from .errors import InputError
from .grading.analysis import run
from .grading.study import run_study
from .report import output
from .scoring.rules import RULES
from .scoring.shares import split_shares
from .types import (
    Array,
    Bench,
    Cells,
    Entry,
    Interval,
    Language,
    Model,
    ModelFactory,
    Question,
    QuestionResult,
    Result,
    Study,
    StudyResult,
    Table,
    TimeResult,
)

__all__ = [
    "Array",
    "Bench",
    "Cells",
    "Entry",
    "InputError",
    "Interval",
    "Model",
    "ModelFactory",
    "Question",
    "QuestionResult",
    "Result",
    "Study",
    "StudyResult",
    "Table",
    "TimeResult",
    "cells_from_anndata",
    "load_bench",
    "load_study",
    "make_bench",
    "run",
    "run_study",
    "save",
    "show",
    "split_shares",
    "write_clone_study",
]


def show(result: Result | StudyResult, lang: Language = "zh") -> None:
    """按判卷时的规则在当前终端展示成绩。"""
    output.show(RULES, result, lang)


def save(
    result: Result | StudyResult, folder: str | Path, html: bool = False, lang: Language = "zh"
) -> None:
    """保存成绩和逐组明细，用同一套规则生成可选的网页。"""
    output.save(RULES, result, folder, html, lang)
