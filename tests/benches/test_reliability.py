"""用显式配对、精确零假设和三分类反例核对分孔残差分析。"""

from itertools import permutations, product

import numpy as np
import pytest

from benches.reliability import audit, directional, e_value, lower_limit, residuals
from splitfate import split_shares


def _toy() -> tuple[np.ndarray, np.ndarray]:
    """给四个克隆提供比例不同的两孔和不相同的留出预测。"""
    x = np.array([[0, 0.2], [0.4, 0.8], [1, 0.95], [0.8, 0.7]])
    y = np.array([0.1, 0.55, 0.75, 0.9])
    return np.stack([x, 1 - x], axis=2), np.stack([y, 1 - y], axis=1)


def test_observed_identity() -> None:
    """从各异克隆及单个后代的 Brier 定义独立求所有点估计。"""
    p, f = _toy()
    z = p.mean(1)
    t = np.mean([1 - z[i] @ z[j] for i, j in permutations(range(len(z)), 2)])
    loss = (
        np.mean(
            [
                q[k] * ((np.eye(2)[k] - a) ** 2).sum()
                for b, a in zip(p, f, strict=True)
                for q in b
                for k in range(2)
            ]
        )
        * 2
    )
    d = np.mean([1 - a @ b for a, b in p])
    result = audit(p, {"logistic": f}, seed=0)
    model = result["models"]["logistic"]
    assert result["T"]["estimate"] == pytest.approx(t)
    assert result["R"]["estimate"] == pytest.approx(1 - d / t)
    assert result["U"]["estimate"] == pytest.approx(1 - (1 - (z * z).sum(1)).mean() / t)
    assert model["loss"]["estimate"] == pytest.approx(loss)
    assert model["threshold"]["estimate"] == pytest.approx(1 - d / loss)
    score, gap, _ = split_shares(list(p), f)
    assert model["score"]["estimate"] == pytest.approx(score)
    assert model["gap"]["estimate"] == pytest.approx(gap)
    assert model["sensitivity"]["0.00"]["estimate"] == pytest.approx(gap)
    assert model["sensitivity"]["0.40"]["estimate"] == pytest.approx(
        max(0, (1 - d / t - 0.4) / 0.6 - score)
    )


def test_bad_pairs() -> None:
    """拒收无变异、非概率、错位、缺答和单孔表格。"""
    p, f = _toy()
    for x, y in [
        (p[:, :1], f),
        (p[1:], f),
        (p, -f),
        (p, f * np.nan),
        (p * 0.5, f),
        (np.tile([1.0, 0.0], (4, 2, 1)), f),
        (p, f[:, 0]),
    ]:
        with pytest.raises(ValueError):
            audit(x, {"logistic": y}, seed=1)
    with pytest.raises(ValueError):
        audit(p, {}, seed=1)


def test_perfect_prediction() -> None:
    """全对时阈值无定义，丢弃单一类型重抽并记录次数。"""
    p = np.repeat(np.eye(2)[:, None, :], 2, axis=1)
    result = audit(p, {"logistic": np.eye(2)}, seed=0)
    assert result["models"]["logistic"]["threshold"] is None
    assert 0 < result["R"]["valid"] < 2000
    assert result["models"]["logistic"]["gap"]["estimate"] == 0


def test_betting_null() -> None:
    """枚举最优预测的全部小样本，两类平衡时零阈值 e 值的期望恰为一。"""
    values = []
    for signs in product([0.0, 1.0], repeat=6):
        y = np.array(signs).reshape(3, 2)
        p = np.stack((y, 1 - y), axis=2)
        n, l = residuals(p, np.full((3, 2), 0.5))
        values.append(e_value(n, l, 0.0))
        assert e_value(n, l, 0.0) >= e_value(n, l, 0.2) >= e_value(n, l, 0.9)
    assert np.mean(values) == pytest.approx(1.0)
    assert lower_limit(np.zeros(10), np.ones(10), 0.05) is None
    bound = lower_limit(np.full(300, 0.25), np.full(300, 0.5), 0.05)
    assert 0.3 < bound < 0.5
    assert e_value(np.full(300, 0.25), np.full(300, 0.5), bound) == pytest.approx(20)
    with pytest.raises(ValueError):
        e_value(np.ones(2), np.ones(2), 1.1)


def test_directional_refutation() -> None:
    """分支边际相同、总重复性为正，负对比仍能拒绝共同均值加条件独立。"""
    p = np.eye(3)[np.array([[0, 1], [1, 0]] + [[2, 2]] * 6) * 1]
    p = np.tile(p, (80, 1, 1))
    f = np.tile([0.125, 0.125, 0.75], (len(p), 1))
    assert residuals(p, f)[0].mean() > 0
    result = directional(p, f, 314)
    assert result["e"] > 20
    assert max(result["test_means"]) < 0
    assert directional(p[:, ::-1], f, 314)["e"] == pytest.approx(result["e"])


def test_paired_bootstrap() -> None:
    """按同一抽样顺序显式重算分母和差值，禁止用两个区间端点相减。"""
    p, f = _toy()
    other = np.full_like(f, 0.5)
    r = audit(p, {"logistic": f, "other": other}, seed=43)
    delta = r["models"]["other"]["versus_logistic"]
    draws = np.random.default_rng(43).integers(len(p), size=(2000, len(p)))
    z = p.mean(1)
    gaps = []
    for ids in draws:
        t = np.mean([1 - z[i] @ z[j] for i, j in permutations(ids, 2)])
        gaps.append(
            np.mean(np.sum((z[ids] - f[ids]) ** 2 - (z[ids] - other[ids]) ** 2, axis=1)) / t
        )
    assert [delta["low"], delta["high"]] == pytest.approx(np.quantile(gaps, [0.025, 0.975]))
    assert delta["valid"] == 2000
