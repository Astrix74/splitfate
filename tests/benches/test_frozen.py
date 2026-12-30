"""以独立拟合核对姐妹细胞预测使用的克隆等权逻辑回归。"""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from benches.cohort import Cohort
from benches.contrasts import clone_fit


def _example() -> Cohort:
    """前 60 个克隆只有一支可训，后 60 个均有两支，含不同的孔内样本量。"""
    n = 120
    rng = np.random.default_rng(30)
    xs = tuple(rng.normal(size=(2 + i % 3, 5)) for i in range(n))
    counts = rng.integers(1, 5, (n, 2, 3))
    counts[:60, 1] = 0
    counts[60::2, :, :] = np.array([[2, 0, 0], [0, 2, 0]])
    return Cohort(
        np.array([f"c{i:03d}" for i in range(n)]),
        xs,
        tuple(np.full(len(x), "b1") for x in xs),
        counts,
        ("X", "Y", "Z"),
        ("a", "b"),
    )


def test_clone_fit() -> None:
    """显式展开每个克隆的类别并加权，标准化仅使用训练克隆。"""
    c = _example()
    x = np.array([v.mean(0) for v in c.xs])
    train, test = x[:60], x[60:]
    y = c.targets[:60]
    col = y.nonzero()
    z = (train - train.mean(0)) / train.std(0)
    ref = LogisticRegression(alpha=100, max_iter=1000).fit(z[col[0]], col[1], sample_weight=y[col])
    pred = clone_fit(train, y, test)
    np.testing.assert_allclose(
        pred, ref.predict_proba((test - train.mean(0)) / train.std(0)), atol=1e-10
    )
    other = test.copy()
    other[0] = 1e5
    np.testing.assert_allclose(clone_fit(train, y, other)[1:], pred[1:], atol=1e-12)
    y = np.tile([0.0, 1.0, 0.0], (len(train), 1))
    np.testing.assert_array_equal(clone_fit(train, y, test), y)
    y[0] = [1, 0, 0]
    np.testing.assert_array_equal(clone_fit(train, y, test)[:, 2], 0)
    with pytest.raises(ValueError):
        clone_fit(train, y * 2, test)
