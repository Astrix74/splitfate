"""按单个后代显式求平方误差，核对把一孔比例当参照时损失增加多少。"""

from itertools import permutations

import numpy as np
import pytest

from benches.reference import empirical
from benches.reliability import audit


def test_empirical_reference() -> None:
    """任意多类比例，两孔轮流当参考的平均风险和交叉乘积有已知差值。"""
    rng = np.random.default_rng(761)
    p = rng.dirichlet(np.ones(4), size=(21, 2))
    f = rng.dirichlet(np.ones(4), size=21)
    z = p.mean(1)
    t = np.mean([1 - a @ b for a, b in permutations(z, 2)])
    explicit = np.mean(
        [
            sum(y[j] * np.sum((np.eye(4)[j] - x) ** 2) for j in range(4))
            for row in p
            for x, y in permutations(row)
        ]
    )
    stats = empirical(p, f)
    assert stats["Q"]["estimate"] == pytest.approx(1 - explicit / t)
    a = audit(p, {"logistic": f}, 0)
    assert stats["R_minus_Q"]["estimate"] == pytest.approx(2 * a["U_minus_R"]["estimate"])
    assert stats["R_minus_F"]["estimate"] == pytest.approx(
        a["models"]["logistic"]["gap"]["estimate"]
    )
    assert stats["F_minus_Q"]["alpha"] == pytest.approx(0.05 / 6)
    assert stats["max_discrepancy"] < 1e-10
    changed = empirical(p[:, ::-1], f)
    for name in ("Q", "R_minus_F", "F_minus_Q", "R_minus_Q"):
        for k in ("estimate", "family_low", "family_high"):
            assert changed[name][k] == pytest.approx(stats[name][k])
    with pytest.raises(ValueError):
        empirical(p, f[1:])


def test_reference_order() -> None:
    """相同孔无额外损失，单标签交叉参照的损失等于两倍异孔不一致率。"""
    same = np.repeat(np.eye(2)[:, None, :], 2, axis=1)
    assert empirical(same, np.eye(2))["R_minus_Q"]["estimate"] == 0
    i = np.tile([[0, 0], [0, 0], [0, 1], [1, 0], [1, 1], [1, 1]], (60, 1))
    p = np.eye(2)[i]
    out = empirical(p, np.full((len(i), 2), 0.5))
    assert out["F_minus_Q"]["estimate"] > 0
    assert out["R_minus_F"]["estimate"] > 0
    assert out["loss"]["estimate"] == pytest.approx(2 / 3)
