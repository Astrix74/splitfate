"""用显式配对和极端类别比例核对总变异、配对重抽和区间。"""

from itertools import permutations

import numpy as np
import pytest

from benches.reliability import disagreement, draw_weights, interval, total_variation_scale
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
    assert total_variation_scale(z, draw_weights(len(z), 0, 0))[0] == pytest.approx(t)
    assert disagreement(p[:, 0], p[:, 1]).mean() == pytest.approx(d)
    score, gap, _ = split_shares(list(p), f)
    assert 1 - loss / t == pytest.approx(score)
    assert (loss - d) / t == pytest.approx(gap)


@pytest.mark.parametrize("exponent", [15, 40, 53, 60])
@pytest.mark.parametrize("n", [2, 300])
def test_rare_probabilities(exponent: int, n: int) -> None:
    """极小的非零异类概率不会因先计算同类概率再相减而消失。"""
    d = 2.0 ** (-exponent)
    p = np.tile([[1 - d, d], [1, 0]], (n, 1, 1))
    for x in (p, p[:, ::-1], p[:, :, ::-1]):
        np.testing.assert_array_equal(disagreement(x[:, 0], x[:, 1]), d)
        t = total_variation_scale(x.mean(1), draw_weights(n, 0, 0))
        assert t[0] == pytest.approx(d * (1 - d / 2), rel=1e-10, abs=0)


def test_single_class_draw():
    """原样本无变异则停止，只有部分重抽无变异时从区间中剔除并报告有效数。"""
    w = draw_weights(2, 0)
    with pytest.raises(ValueError, match="总变异"):
        total_variation_scale(np.array([[1, 0], [1, 0]]), w)
    t = total_variation_scale(np.eye(2), w)
    assert interval(t, t > 0)["valid"] == (w[1:, 0] == 0.5).sum()


def test_paired_bootstrap() -> None:
    """按同一抽样顺序显式重算分母和差值，禁止用两个区间端点相减。"""
    p, f = _toy()
    other = np.full_like(f, 0.5)
    z = p.mean(1)
    w = draw_weights(len(z), 43)
    scale = total_variation_scale(z, w)
    diff = ((z - f) ** 2 - (z - other) ** 2).sum(1)
    delta = interval((w @ diff) / scale, scale > 0)
    draws = np.random.default_rng(43).integers(len(p), size=(2000, len(p)))
    gaps = []
    for ids in draws:
        t = np.mean([1 - z[i] @ z[j] for i, j in permutations(ids, 2)])
        gaps.append(
            np.mean(np.sum((z[ids] - f[ids]) ** 2 - (z[ids] - other[ids]) ** 2, axis=1)) / t
        )
    assert [delta["low"], delta["high"]] == pytest.approx(np.quantile(gaps, [0.025, 0.975]))
    assert delta["valid"] == 2000
