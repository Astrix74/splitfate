"""统计评估克隆，识别训练前就能发现的数据问题。"""

from math import fsum, isfinite

import numpy as np

from ..scoring.rules import sparse_outcomes
from ..scoring.shares import largest_share
from ..types import (
    Array,
    Counts,
    Exam,
    WarningCode,
)


def count_clones(exam: Exam) -> Counts:
    """按读表时确定的评估范围统计克隆数，供检查命令和成绩单使用。"""
    pairs = sum(len(p) >= 2 for p in exam.branches)
    graded = int(exam.graded.sum())
    return Counts(
        graded=graded,
        training=len(np.unique(exam.rows)),
        pairs=pairs,
        single=len(exam.clones) - pairs,
        unobserved_pairs=pairs - graded,
        unmatched_observations=exam.unmatched_observations,
        ignored_predictions=exam.ignored_predictions,
    )


def selected_branches(
    exam: Exam, indices: Array
) -> tuple[tuple[Array, ...], tuple[Array, ...] | None]:
    """按相同的克隆顺序截取分支和对应的方差，供主成绩、学习曲线和全部成对克隆上限共用。"""
    branches = tuple(exam.branches[i] for i in indices)
    spreads = None if exam.spreads is None else tuple(exam.spreads[i] for i in indices)
    return branches, spreads


def _is_number(label: str) -> bool:
    """识别可读作有限数值的类别名，只提示出题人，不自动改变题型。"""
    try:
        return isfinite(float(label))
    except ValueError:
        return False


def input_warnings(exam: Exam) -> list[WarningCode]:
    """在训练前就能发现的样本量、量纲和列名问题，检查命令与成绩单用同一套判断。"""
    notices: list[WarningCode] = []
    graded = np.flatnonzero(exam.graded)
    if len(graded) < 50:
        notices.append("few_clones")
    branches, spreads = selected_branches(exam, graded)
    if spreads is None:
        # 每个并列第一的类别都要检查。只有纯属该类的克隆没有其他结局。
        proportions = np.array([p.mean(axis=0) for p in branches])
        totals = np.array([fsum(col) for col in proportions.T])
        pure = np.count_nonzero(proportions, axis=1) == 1
        common = np.flatnonzero(totals == totals.max())
        rare = min(int(np.count_nonzero(~pure | (proportions[:, k] == 0))) for k in common)
        if rare < 20 or sparse_outcomes(rare, len(graded)):
            notices.append("rare_outcomes")
    elif largest_share(branches, spreads) > 0.25:
        notices.append("dominant_clone")
    if len(exam.classes) > 10 and all(map(_is_number, exam.classes)):
        notices.append("numeric_classes")
    return notices
