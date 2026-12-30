"""独立逐项枚举固定日边际与孔样本量的所有分配，核验分解和超几何抽样。"""

from dataclasses import replace
from itertools import combinations, product

import numpy as np
import pytest

from benches.cohort import cohort
from benches.exchange import conditional, day_counts, decompose, randomize
from splitfate import Cells, Question, Study


def _options(day: np.ndarray) -> list[np.ndarray]:
    """把同类后代也当不同记录，显式列出一次分孔的全部等概率方式。"""
    labels = np.repeat(np.arange(day.shape[1]), day.sum(0))
    result = []
    for picked in combinations(range(len(labels)), day[0].sum()):
        first = np.bincount(labels[list(picked)], minlength=day.shape[1])
        result.append(np.array([first, day.sum(0) - first]))
    return result


def test_day_conditioning() -> None:
    """跨日期、同日期、某日某孔为空及日期单例均由逐对枚举核对。"""
    counts = np.array(
        [
            [[[1, 0], [1, 1]], [[1, 1], [0, 1]]],
            [[[0, 0], [0, 1]], [[2, 0], [1, 0]]],
            [[[0, 0], [0, 0]], [[1, 0], [0, 1]]],
            [[[1, 0], [0, 0]], [[0, 0], [0, 1]]],
        ]
    )
    for i, row in enumerate(counts):
        copies = np.array([a + b for a, b in product(*[_options(d) for d in row])])
        p = copies / copies.sum(2, keepdims=True)
        expected = 1 - (p[:, 0] * p[:, 1]).sum(1).mean()
        assert conditional(counts)[i] == pytest.approx(expected)
    report = decompose(counts, draws=100)
    assert report["leftover"]["estimate"] + report["day"]["estimate"] == pytest.approx(
        report["pool"]["estimate"]
    )
    assert report["max_error"] < 1e-10
    with pytest.raises(ValueError):
        conditional(counts.astype(float) + 0.5)


def test_balanced_sampling() -> None:
    """逐一不放回地选两条，核对小孔和每孔两个后代的期望。"""
    c = np.tile([[[[4, 1], [0, 2]]], [[[0, 2], [1, 3]]]], (12, 1, 1, 1))
    d = decompose(c, draws=100)
    assert d["balanced_two"]["n"] == 24
    values = []
    for row in c[:, 0]:
        arms = [np.repeat(np.arange(2), x) for x in row]
        scores = []
        for a, b in product(*(combinations(s, 2) for s in arms)):
            mixed = np.mean([i != j for i, j in combinations(a + b, 2)])
            scores.append(np.mean([i != j for i in a for j in b]) - mixed)
        values.append(np.mean(scores))
    effect = np.mean(values) / d["T"]
    assert d["small_arm"]["estimate"] == pytest.approx(effect)
    assert d["balanced_two"]["estimate"] == pytest.approx(effect)
    assert d["day"]["estimate"] == pytest.approx(0)


def test_conditional_test() -> None:
    """每孔仅一条总为并列，三十个完全分离的克隆能触发预设的双侧拒绝。"""
    single = np.tile([[[[1, 0], [0, 1]]]], (30, 1, 1, 1))
    assert randomize(single, 100)["p"] == 1
    strong = single * 8
    trial = randomize(strong, 999)
    assert trial["draws"] == 999 and trial["p"] == 0.001 and trial["adjusted"] == 0.003
    assert 0 <= trial["mcse"] < 0.01 and trial == randomize(strong, 999)


def test_count_extraction() -> None:
    """只取有早期且双孔可评的克隆，未成熟类型和无条码记录不能改变计数。"""
    cells = Cells(
        cell=np.array(list("abcdefghi")),
        clone=np.array(["a", "b", "a", "a", "b", "b", "a", "", "c"]),
        day=np.array([2, 2, 4, 6, 4, 4, 6, 4, 6], float),
        type=np.array(["", "", "X", "Y", "X", "Y", "Z", "X", "X"]),
        columns={"well": np.array(list("--1212211")), "batch": np.full(9, "a")},
        features=np.arange(18, dtype=float).reshape(-1, 2),
    )
    q = Question("fate", "两日", "结局", "共同", (4.0, 6.0), "well", (2.0,), drop=("Z",))
    s = Study("试验", cells, (q,), batch="batch", coordinates="unbarcoded")
    c = cohort(s, ("X", "Y"))
    counts = day_counts(s, c)
    assert counts.shape == (2, 2, 2, 2)
    assert counts[0].tolist() == [[[1, 0], [0, 0]], [[0, 0], [0, 1]]]
    with pytest.raises(ValueError):
        day_counts(s, replace(c, counts=c.counts * 2))
