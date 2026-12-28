"""对照独立的记录配对计算，核对分支拆分和逐类计分。"""

from dataclasses import replace
from itertools import combinations, product

import numpy as np
import pytest

from splitfate.scoring.breakdown import by_class, split_undecided
from splitfate.scoring.shares import grade
from splitfate.types import Array, Interval, UndecidedParts
from tests.data.samples import example_exam
from tests.scoring.intervals import compare_interval


def _split_counts(
    records: tuple[np.ndarray, ...] | None, draws: int, seed: int
) -> UndecidedParts | None:
    """从两类计数还原分支平均，供独立生成的拆分样本使用。"""
    exam = example_exam()
    if records is not None:
        branches = tuple(r / r.sum(axis=1, keepdims=True) for r in records)
        exam = replace(exam, branches=branches)
    return split_undecided(replace(exam, records=records), draws, seed)


def test_within_and_between_simulations() -> None:
    """各分支独立抽六次时扣除抽样误差，同一分支只重复一种结局时混合量为零。"""
    estimates = []
    for seed in range(30):
        rng = np.random.default_rng(seed)
        counts = rng.binomial(6, rng.uniform(size=(300, 1)), size=(300, 2))
        mixed = _split_counts(tuple(np.stack((counts, 6 - counts), axis=2)), 100, seed)
        assert mixed is not None
        estimates.append(mixed.between.estimate)
        pure = 6 * np.eye(2, dtype=int)[rng.integers(2, size=(300, 2))]
        parts = _split_counts(tuple(pure), 100, seed)
        assert parts is not None and parts.within == Interval(0, 0, 0, 0)
    assert abs(np.mean(estimates)) < 0.02


def test_split_uses_only_eligible_clones() -> None:
    """正好 50 个克隆合格时才拆分。另加不合格克隆不能改变分母，负的分支间差异要保留。"""
    counts = (np.array([[1, 1], [2, 2], [3, 3]]),) * 50
    sparse = (np.array([[1, 0], [3, 0]]),) * 12
    assert _split_counts(None, 200, 0) is None
    assert _split_counts(counts[:-1] + sparse, 200, 0) is None
    assert _split_counts((np.array([[2, 0], [3, 0]]),) * 50 + sparse, 200, 0) is None
    parts = _split_counts(counts + sparse, 200, 0)
    assert parts is not None and parts.clones == 50
    within = (1 + 2 / 3 + 3 / 5) / 3 / 0.5
    assert parts.within.estimate == pytest.approx(within, abs=1e-12)
    assert parts.between.estimate == pytest.approx(1 - within, abs=1e-12)


def test_numeric_repeated_records() -> None:
    """起点、分支、记录三层独立噪声方差分别为 2、1、1。每个分支的六条记录共用分支噪声。"""
    estimates = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        start = rng.normal(scale=np.sqrt(2), size=(300, 1, 1))
        branch = rng.normal(size=(300, 2, 1))
        y = start + branch + rng.normal(size=(300, 2, 6))
        exam = replace(
            example_exam(),
            classes=(),
            branches=tuple(y.mean(axis=2)),
            spreads=tuple(y.var(axis=2)),
            records=tuple(np.full((len(y), 2), 6)),
        )
        parts = split_undecided(exam, 100, seed)
        assert parts is not None
        estimates.append((parts.within.estimate, parts.between.estimate))
    np.testing.assert_allclose(np.mean(estimates, axis=0), [0.25, 0.25], atol=0.02, rtol=0)


def test_class_scores_against_record_pairs() -> None:
    """分支数和记录数都不等。枚举跨克隆、同一克隆的记录对，分别求每一类的总变异和未决定部分。"""
    rng = np.random.default_rng(75)
    n = 24
    records = [[np.eye(3)[rng.integers(3, size=3 + j)] for j in range(2 + i % 3)] for i in range(n)]
    branches = tuple(np.array([b.mean(0) for b in row]) for row in records)
    f = rng.dirichlet([1, 2, 3], n)
    forecasts = {"甲": f, "乙": f[:, ::-1]}

    def distance(a: Array, b: Array) -> Array:
        """两条记录属于不同类别时，两类各分到一半差异，其余为零。"""
        return ((a[:, None] - b[None, :]) ** 2).mean(axis=(0, 1)) / 2

    total = np.mean(
        [
            np.mean([distance(a, b) for a, b in product(x, z)], axis=0)
            for x, z in combinations(records, 2)
        ],
        axis=0,
    )
    within = np.mean(
        [np.mean([distance(a, b) for a, b in combinations(row, 2)], axis=0) for row in records],
        axis=0,
    )
    parts = by_class(branches, ("a", "b", "c"), forecasts, 100, 8)
    overall = grade(branches, forecasts, 100, 8)
    assert len(parts) == 3
    share = np.array([c.share for c in parts])
    limits = np.array([c.ceiling.estimate for c in parts])
    np.testing.assert_allclose(share, total / total.sum(), atol=1e-12, rtol=0)
    np.testing.assert_allclose(limits, 1 - within / total, atol=1e-12, rtol=0)
    assert abs(share @ limits - overall.ceiling.estimate) < 1e-12
    for key, prediction in forecasts.items():
        loss = np.mean(
            [
                np.mean([((b - p) ** 2).mean(0) for b in row], axis=0)
                for p, row in zip(prediction, records, strict=True)
            ],
            axis=0,
        )
        scores = np.array([c.scores[key].estimate for c in parts])
        np.testing.assert_allclose(total * (1 - scores), loss, atol=1e-12, rtol=0)
        assert abs(share @ scores - overall.entries[key].score.estimate) < 1e-12
        assert abs(total.sum() * (1 - overall.entries[key].score.estimate) - loss.sum()) < 1e-12


def test_binary_class_intervals_and_rare_clones() -> None:
    """二元题两类使用相同的一批抽样，连误差范围也应与总成绩相同。第 20 个不同克隆才达到报告门槛。"""
    exam = example_exam()
    parts = by_class(exam.branches, exam.classes, exam.predictions, 2000, 7)
    overall = grade(exam.branches, exam.predictions, 2000, 7)
    assert len(parts) == 2
    for c in parts:
        assert c.share == pytest.approx(0.5)
        compare_interval(c.ceiling, overall.ceiling)
        for key, entry in overall.entries.items():
            compare_interval(c.scores[key], entry.score)
    for n in (19, 20):
        data = np.eye(3)[[[0, 1]] * n + [[0, 0]] * 21]
        result = by_class(data, ("a", "b", "c"), {}, 50, 4)
        assert [c.clones for c in result] == ([n + 21] if n == 19 else [n + 21, 20])
        if n == 19:
            assert result[0].share == pytest.approx(0.5)
