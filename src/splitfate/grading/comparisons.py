"""用同批预测比较不同分层和筛选规则，另算条件题。"""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import combinations, combinations_with_replacement
from typing import cast

import numpy as np

from ..data.tables import read_exams
from ..scoring.controls import agreement
from ..scoring.shares import grade
from ..types import (
    Array,
    Bench,
    ConditionPair,
    Exam,
    Grade,
    Question,
    Stratum,
    Study,
    TimeResult,
    Variant,
    VariantRule,
)
from .analysis import DRAWS


def _votes(study: Study, question: Question, column: str) -> dict[str, str]:
    """按早期细胞数分档，或用克隆全部细胞的非空取值投票。没有有效票的克隆不进入这一列的分层。"""
    cells = study.cells
    if column == "start_cells":
        counts = Counter(cells.clone[np.isin(cells.day, question.start_days)].tolist())
        return {g: str(n) if n < 3 else "3+" for g, n in counts.items()}
    votes: dict[str, Counter[str]] = defaultdict(Counter)
    for clone, label in zip(cells.clone.tolist(), cells.columns[column].tolist(), strict=True):
        if clone and label:
            votes[clone][label] += 1
    return {g: min(v, key=lambda label: (-v[label], label)) for g, v in votes.items()}


def _subset(
    branches: Sequence[Array],
    spreads: Sequence[Array] | None,
    seed: int,
    forecasts: Mapping[str, Array],
) -> Grade | None:
    """只在这一批组上重算总变异和误差范围。组数不够或结局完全相同的子集只报组数。"""
    if len(branches) < 20:
        return None
    values = np.concatenate(branches)
    if spreads is None:
        if np.count_nonzero(values.sum(axis=0)) < 2:
            return None
    elif np.ptp(values) == 0 and not np.any(np.concatenate(spreads)):
        return None
    return grade(branches, forecasts, DRAWS, seed, spreads)


def score_strata(
    study: Study, question: Question, exam: Exam, point: TimeResult
) -> tuple[Stratum, ...]:
    """从主成绩取回各份答卷的留出预测，按每层自己的上限和总变异计分。"""
    result = []
    graded = np.flatnonzero(exam.graded)
    for column in question.strata:
        labels = _votes(study, question, column)
        levels: dict[str, list[int]] = defaultdict(list)
        for i, row in enumerate(point.groups):
            if row.group in labels:
                levels[labels[row.group]].append(i)
        for value, rows in sorted(levels.items()):
            forecasts = {}
            for name in point.entries:
                f = np.array([point.groups[i].forecasts[name] for i in rows])
                forecasts[name] = f if exam.classes else f[:, 0]
            indices = graded[rows]
            branches = [exam.branches[i] for i in indices]
            spreads = None if exam.spreads is None else [exam.spreads[i] for i in indices]
            scores = _subset(branches, spreads, study.seed, forecasts)
            result.append(
                Stratum(
                    column,
                    value,
                    len(rows),
                    scores.ceiling if scores else None,
                    {name: entry.score for name, entry in scores.entries.items()} if scores else {},
                )
            )
    return tuple(result)


def _by_batch(bench: Bench, outcomes: dict[str, Array]) -> Variant:
    """用克隆与批次的二元组重新编号。按二元组排序，保持抽样次序与原始行序无关。"""
    pairs = list(zip(outcomes["group"], outcomes["batch"], strict=True))
    wells: dict[tuple[str, str], set[str]] = defaultdict(set)
    for pair, branch in zip(pairs, outcomes["branch"], strict=True):
        wells[pair].add(branch)
    paired = sorted(pair for pair, names in wells.items() if len(names) >= 2)
    n = len(paired)
    if n < 20:
        return Variant("split_batch", n, None)
    # 补零使字符串组号和整数下标的排序一致，避免分隔符恰好也出现在某个克隆名里。
    ids = {pair: str(i).zfill(len(str(n))) for i, pair in enumerate(paired)}
    used = np.array([pair in ids for pair in pairs])
    key = "outcome" if "outcome" in outcomes else "value"
    values = outcomes[key][used]
    if np.all(values == values[0]):
        return Variant("split_batch", n, None)
    data = {
        "group": [ids[pair] for pair in pairs if pair in ids],
        "branch": outcomes["branch"][used],
        key: values,
    }
    (exam,), _ = read_exams(replace(bench, observations=None, outcomes=data), {})
    scores = grade(exam.branches, {}, DRAWS, bench.seed, exam.spreads)
    return Variant("split_batch", n, scores.ceiling)


def score_variants(bench: Bench, exam: Exam) -> tuple[Variant, ...]:
    """在全部成对组上先筛分支再筛克隆。拆分批次时也从原始结局逐条重新汇总。"""
    result = []
    assert exam.records is not None
    sizes = [r.reshape(len(r), -1).sum(axis=1) for r in exam.records]
    limits: tuple[tuple[VariantRule, int], ...] = (("min2", 2), ("min5", 5))
    for rule, minimum in limits:
        masks = [n >= minimum for n in sizes]
        selected = [i for i, mask in enumerate(masks) if mask.sum() >= 2]
        branches = tuple(exam.branches[i][masks[i]] for i in selected)
        spreads = None
        if exam.spreads is not None:
            spreads = tuple(exam.spreads[i][masks[i]] for i in selected)
        scores = _subset(branches, spreads, bench.seed, {})
        result.append(Variant(rule, len(selected), scores.ceiling if scores else None))

    outcomes = cast(dict[str, Array], bench.outcomes)
    if "batch" in outcomes:
        result.append(_by_batch(bench, outcomes))
    return tuple(result)


def compare_conditions(bench: Bench) -> tuple[ConditionPair, ...]:
    """同条件内逐对比较重复。跨条件时把记录相加，使每个细胞在自己的条件内等权。"""
    data = cast(dict[str, Array], bench.outcomes)
    clones, rows = np.unique(data["group"], return_inverse=True)
    conditions, columns = np.unique(data["branch"], return_inverse=True)
    classes, labels = np.unique(data["outcome"], return_inverse=True)
    totals = np.zeros((len(clones), len(conditions), len(classes)), dtype=int)
    np.add.at(totals, (rows, columns, labels), 1)
    present = totals.sum(axis=2) > 0
    result = []
    for a, b in combinations_with_replacement(range(len(conditions)), 2):
        if a == b:
            selected = columns == a
            # 一个重复连五条记录都没有，必然找不到五个共同克隆。
            names, sizes = np.unique(data["repeat"][selected], return_counts=True)
            selected &= np.isin(data["repeat"], names[sizes >= 5])
            repeats, index = np.unique(data["repeat"][selected], return_inverse=True)
            counts = np.zeros((len(clones), len(repeats), len(classes)), dtype=int)
            np.add.at(counts, (rows[selected], index, labels[selected]), 1)
            pairs = list(combinations(range(len(repeats)), 2))
            groups, score = agreement(counts, pairs, DRAWS, bench.seed, least=5)
        else:
            # 只有一个共同克隆时无法计算碰巧一致的概率，表里仍要列出这个克隆数。
            groups = int(np.count_nonzero(present[:, a] & present[:, b]))
            score = None
            if groups >= 20:
                _, score = agreement(totals, [(a, b)], DRAWS, bench.seed, least=20)
        result.append(ConditionPair(str(conditions[a]), str(conditions[b]), groups, score))
    return tuple(result)
