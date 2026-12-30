"""在克隆层面分折。导出脚本和所有模型从这里领取相同的行、权重和训练目标。"""

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from ..types import Array, Exam


def assign(order: Array, folds: int, rng: np.random.Generator) -> Array:
    """把排好序的克隆打乱后轮流发给各折，按原克隆下标返回折号。"""
    assignment = np.empty(len(order), dtype=int)
    assignment[rng.permutation(order)] = np.arange(len(order)) % folds
    return assignment


def fold_numbers(clones: Sequence[str], folds: int, repeats: int, seed: int) -> Array:
    """生成导出分组表和交叉拟合共用的折号。每行是一次重复，每列对应一个克隆。"""
    if folds < 2 or repeats < 1:
        raise ValueError("交叉拟合至少需要两折、一次重复。")
    order = np.argsort(clones)
    rng = np.random.default_rng(seed)
    return np.stack([assign(order, folds, rng) for _ in range(repeats)])


@dataclass(frozen=True)
class Fold:
    """一次模型调用的行下标和权重，训练和外部导出共用同一个顺序。"""

    repeat: int
    number: int
    train: Array
    test: Array
    weight: Array
    held: Array  # 本折参与计分的克隆掩码
    sizes: Array  # 按留出克隆顺序排列的观测数


def training_targets(exam: Exam) -> Array:
    """按克隆取各分支的等权均值，分折后只交出训练行的标签。"""
    # 数值用精确求和，交换分支名后送进回归树的标签也要逐位相同。
    return np.array(
        [p.mean(axis=0) if exam.classes else math.fsum(p) / len(p) for p in exam.branches]
    )


def iter_folds(exam: Exam, fold_numbers: Array, seed: int, fraction: float = 1.0) -> Iterator[Fold]:
    """按轮次和折号留出评估克隆，只从其余折抽取整个克隆训练。"""
    if not 0 < fraction <= 1:
        raise ValueError("训练克隆比例必须大于 0 且不超过 1。")
    n = len(exam.clones)
    if fold_numbers.ndim != 2 or fold_numbers.shape[1] != n or len(fold_numbers) == 0:
        raise ValueError(f"折号应为二维数组，每次重复一行，包含全部 {n} 个克隆。")

    # lexsort 以最后一个键为主键。克隆编号本身已按名称排序，同一克隆内再按特征从左到右排。
    order = np.lexsort((*exam.features.T[::-1], exam.rows))
    rows = exam.rows[order]
    counts = np.bincount(rows, minlength=n)
    observed = counts > 0
    graded = exam.graded & observed
    rng = np.random.default_rng(seed)
    for repeat, assignment in enumerate(fold_numbers):
        for fold in np.unique(assignment[graded]):
            held = graded & (assignment == fold)
            available = np.flatnonzero(observed & (assignment != fold))
            if len(available) == 0:
                raise ValueError(f"留出第 {fold} 折后没有带观测的训练克隆，请调整折数或种子。")
            if fraction < 1:
                size = max(1, int(fraction * len(available)))
                available = rng.permutation(available)[:size]
            train = np.isin(rows, available)
            yield Fold(
                repeat,
                int(fold),
                order[train],
                order[held[rows]],
                1 / counts[rows[train]],
                held,
                counts[held],
            )
