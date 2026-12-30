"""首个试验通过不能代表其余试验，要求公开公式检查覆盖每个可估的点估计。"""

from benches.repeated_trials import Scenario, experiment


def test_trial_agreement() -> None:
    """数出逐轮直接比较次数，缺一个可估批次也不接受。"""
    result = experiment(Scenario("audit", n=100), index=1, repeats=5, draws=100)
    assert result["checks"] == result["metrics"]["R"]["valid"] == 5


def test_exact_equal_risk() -> None:
    """等风险离散对照的零差不能因浮点加法变成有方向，独立整数计数给出全部真值。"""
    import numpy as np

    from benches.repeated_trials import _measure

    n, m, draws = 300, 12, 300
    b = np.random.default_rng(101).integers(0, m + 1, (n, 2)) / m
    gen = np.random.default_rng(111)
    rng = np.random.default_rng(111)
    seed = int(rng.integers(2**32))
    signs = rng.choice([-1.0, 1.0], n)
    exact = signs.astype(int) * (np.rint(b.sum(1) * m).astype(int) - m)
    ids = np.random.default_rng(seed).integers(n, size=(draws, n))
    totals = exact[ids].sum(1)
    result = _measure(b, {"F": np.full(n, 0.5)}, gen, m, draws)[0]["null"][1:]
    assert (totals == 0).any()
    np.testing.assert_array_equal(np.sign(result), np.sign(totals))
