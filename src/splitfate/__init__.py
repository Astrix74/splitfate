"""公开读入谱系研究、创建试题、提交答卷、读取成绩和单独计算分数的 Python 接口。"""

from .data.cells import cells_from_anndata, load_study, make_bench
from .data.tables import load_bench
from .demos.clones import write_study as write_clone_study
from .errors import InputError
from .grading.analysis import run
from .grading.study import run_study
from .report.output import save, show
from .scoring.shares import split_shares
from .types import (
    Array,
    Bench,
    Cells,
    Entry,
    Interval,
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
