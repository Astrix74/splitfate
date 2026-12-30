"""检查配对观测的身份、分折、同批次替换与删组后的隔离。"""

from dataclasses import replace

import numpy as np
import pytest

from benches.cohort import Cohort
from benches.observations import design, evaluation, partition


def example(n: int = 80, *, single: bool = False) -> Cohort:
    """制造批次不齐的克隆，每个早期细胞都有唯一可辨的坐标。"""
    ids = np.array([f"c{i}" for i in range(n)])
    xs = tuple(np.arange(3 * (2 + i % 3)).reshape(-1, 3) + 12.0 * i for i in range(n))
    batches = tuple(np.array((["a", "b"] * 2)[:len(x)]) for x in xs)
    counts = np.random.default_rng(21).multinomial(3, [.4, .6], (n, 2))
    if not single:
        counts[::3, 1] = 0
    return Cohort(ids, xs, batches, counts[:, :1] if single else counts, ("x", "y"),
                  ("a",) if single else ("a", "b"))


@pytest.mark.parametrize("single", [False, True])
def test_observation_draw(single: bool) -> None:
    """重抽仍用同一克隆的两个不同细胞，替换严格同折同批次。"""
    c = example(single=single)
    plans = design(c, rounds=2, draws=3)
    other = design(c, rounds=2, draws=3)
    assert len(plans) == 6
    assert not np.array_equal(plans[0].fold, plans[3].fold)
    assert not np.array_equal(plans[0].picks, plans[1].picks)
    for j, plan in enumerate(plans):
        assert np.array_equal(plan.fold, plans[j//3*3].fold)
        assert np.array_equal(plan.picks, other[j].picks)
        assert np.array_equal(plan.fold >= 0, evaluation(c))
        assert np.array_equal(evaluation(c), np.ones(len(c.ids), bool) if single else c.paired)
        assert set(plan.fold[plan.fold >= 0]) == set(range(5))
        assert np.ptp(np.bincount(plan.deletion)) <= 1
        x = plan.inputs(c)
        for i, (a,b,d,h,*_) in enumerate(plan.picks):
            assert a != b and d != i and plan.fold[i] == plan.fold[d]
            assert c.batches[i][b] == c.batches[d][h]
            assert np.array_equal(x["A"][i], c.xs[i][a])
            assert np.array_equal(x["C"][i], c.xs[i][a])
            assert np.array_equal(x["B"][i], (c.xs[i][a] + c.xs[i][b]) / 2)
            assert np.array_equal(x["D"][i], (c.xs[i][a] + c.xs[d][h]) / 2)
            assert np.array_equal(x["pair"][i], c.xs[i][[a,b]])


def test_observation_guard() -> None:
    """单细胞、不够配对和缺少删除组都必须停止，不自动取消对照。"""
    c = example()
    rare = (np.array(["rare", "a"]), *c.batches[1:])
    with pytest.raises(ValueError, match="批次"):
        design(replace(c, batches=rare))
    with pytest.raises(ValueError, match="两个"):
        design(replace(c, batches=(c.batches[0][:1],*c.batches[1:]),
                       xs=(c.xs[0][:1],*c.xs[1:])))
    with pytest.raises(ValueError):
        design(c, groups=90)
    with pytest.raises(ValueError):
        partition(c, 1, 0)
    with pytest.raises(ValueError):
        design(c, rounds=0)


def test_observation_deletion() -> None:
    """删除供者时重配，其他克隆的选择和所有分折保持不变。"""
    c = example()
    plan = design(c, rounds=1, draws=1)[0]
    before = plan.inputs(c)
    changed = 0
    for group in range(24):
        keep = plan.deletion != group
        after = plan.inputs(c, group)
        for key in ("pair", "A", "B", "C"):
            assert np.array_equal(after[key], before[key][keep])
        for row, i in enumerate(np.flatnonzero(keep)):
            a,b,d,h,other,j = plan.picks[i]
            if keep[d]:
                assert np.array_equal(after["D"][row], before["D"][i])
            else:
                changed += 1
                assert keep[other] and i != other and plan.fold[other] == plan.fold[i]
                assert c.batches[other][j] == c.batches[i][b]
                assert np.array_equal(after["D"][row], (c.xs[i][a] + c.xs[other][j]) / 2)
    assert changed > 0
