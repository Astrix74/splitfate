"""核对逐轮交回的测试细胞，按模型的观测顺序还原每个克隆的预测。"""

from collections import defaultdict

import numpy as np

from ..errors import InputError
from ..types import Array, clone_means
from .outcomes import check_magnitude
from .sheets import Row, Sheet


def _problem(table: Sheet, repeat: str, cells: list[str], zh: str, en: str) -> InputError:
    """同一轮的同类错误一起报告，列出前五个细胞编号。"""
    sample = ", ".join(cells[:5])
    return InputError(
        f"{table.name.zh}，repeat={repeat} 有 {len(cells)} 行{zh}（cell: {sample}）。请核对该轮测试集。",
        f"{table.name.en}, repeat={repeat}: {len(cells)} {en} (cell: {sample}). Check this round's test set.",
    )


def _round(
    table: Sheet,
    repeat: str,
    rows: list[Row],
    index: dict[str, int],
    classes: tuple[str, ...],
    limit: float,
) -> Array:
    """先检查每行，再按原始预测顺序排列，避免错误值被平均掩盖。"""
    shape = (len(index), len(classes)) if classes else (len(index),)
    values = np.empty(shape)
    seen = set()
    duplicates, extra, invalid = [], [], []
    first = None
    for row in rows:
        cell = row.label("cell")
        if cell not in index:
            extra.append(cell)
        elif cell in seen:
            duplicates.append(cell)
        else:
            seen.add(cell)
            try:
                if classes:
                    values[index[cell]] = row.probabilities(classes, cell=True)
                else:
                    value = row.value()
                    check_magnitude(value, limit, row.where)
                    values[index[cell]] = value
            except InputError as exc:
                invalid.append(cell)
                first = first or exc
    if duplicates:
        raise _problem(table, repeat, duplicates, "重复", "duplicate rows")
    if extra:
        raise _problem(table, repeat, extra, "多余", "unexpected rows")
    if first:
        error = _problem(table, repeat, invalid, "预测无效", "invalid predictions")
        raise InputError(f"{error.zh}{first.zh}", f"{error.en} {first.en}") from first
    if len(seen) != len(index):
        missing = sorted(index.keys() - seen)
        raise _problem(table, repeat, missing, "缺失", "missing rows")
    return values


def cell_predictions(
    table: Sheet,
    classes: tuple[str, ...],
    cells: list[str],
    sizes: Array,
    repeats: int,
    limit: float,
) -> Array:
    """逐轮校验覆盖范围，先算各克隆的细胞均值，再按轮号累加求平均。"""
    if not cells:
        raise InputError(
            f"{table.name.zh} 是逐细胞表，请提供观测或改用逐克隆预测表。",
            f"Supply observations for {table.name.en} or submit predictions by clone.",
        )
    columns = classes or ("value",)
    if set(table.columns) != {"cell", "repeat", *columns} or {"cell", "repeat"}.intersection(
        classes
    ):
        expected = ", ".join(columns)
        raise InputError(
            f"{table.header.zh}，请提供 cell、repeat 和 {expected} 列。类别不能与编号或轮次重名。",
            f"Use only cell, repeat and {expected} in {table.header.en}. Rename classes that conflict with cell or repeat.",
        )
    groups: dict[str, list[Row]] = defaultdict(list)
    for row in table.rows:
        groups[row.label("repeat")].append(row)
    rounds = [str(i) for i in range(repeats)]
    for repeat in sorted(groups.keys() - set(rounds)):
        extra = [row.label("cell") for row in groups[repeat]]
        raise _problem(
            table,
            repeat,
            extra,
            f"轮次无效，请使用 0 到 {repeats - 1}",
            f"rows outside rounds 0 to {repeats - 1}",
        )
    index = {cell: i for i, cell in enumerate(cells)}
    total = np.zeros((len(sizes), len(classes)) if classes else len(sizes))
    for repeat in rounds:
        values = _round(table, repeat, groups[repeat], index, classes, limit)
        total += clone_means(values, sizes)
    return np.asarray(total / repeats)
