"""公开读入谱系研究、创建试题、提交答卷、读取成绩和单独计算分数的 Python 接口。"""

from .analysis import run
from .cells import cells_from_anndata, load_study, make_bench
from .demos.clones import write_study as write_clone_study
from .output import save, show
from .shares import split_shares
from .study import run_study
from .tables import InputError, load_bench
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
