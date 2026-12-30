"""通过手算、明确的独立训练集和原始明细错位来挑战分孔分析。"""

import csv
import json
from dataclasses import replace
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from benches.cohort import Cohort
from benches.contrasts import clone_fit, fixed_holdout, pooling
from benches.frozen import historical
from benches.metrics import prediction_metrics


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


def test_fixed_holdout() -> None:
    """整张评估答案表被改写，单支训练的概率与训练常数都必须完全不变。"""
    c = _example()
    q = c.counts.copy()
    q[60:] = q[60:, :, ::-1]
    f = fixed_holdout(c)
    g = fixed_holdout(replace(c, counts=q))
    assert f.keys() == g.keys() == {"logistic", "constant"}
    for k in f:
        np.testing.assert_array_equal(f[k], g[k])
    np.testing.assert_allclose(f["constant"][0], c.targets[:60].mean(0))
    train = c.take(~c.paired)
    test = c.take(c.paired)
    expect = clone_fit(
        np.array([x.mean(0) for x in train.xs]),
        train.targets,
        np.array([x.mean(0) for x in test.xs]),
    )
    np.testing.assert_allclose(f["logistic"], expect)
    with pytest.raises(ValueError):
        fixed_holdout(c.take(np.arange(120) >= 20))


def test_count_pooling() -> None:
    """逐个展开所有不同后代配对，并与异孔、加权和完整换分母的分解核对。"""
    c = _example()
    z = c.take(c.paired)
    f = fixed_holdout(c)["logistic"]
    values = pooling(z, f, seed=0, comparisons=3)
    p = z.proportions()
    y = p.mean(1)
    v = z.counts.sum(1)
    w = v / v.sum(1, keepdims=True)
    t = np.mean([1 - x @ r for i, x in enumerate(y) for j, r in enumerate(y) if i != j])
    pooled = []
    for row in v:
        items = np.repeat(np.arange(3), row)
        pooled.append(np.mean([a != b for a, b in permutations(items, 2)]))
    d = 1 - (p[:, 0] * p[:, 1]).sum(1)
    effect = np.mean(d - pooled) / t
    weight = -2 * np.mean(((w - y) * f).sum(1)) / t
    assert values["pairing"]["estimate"] == pytest.approx(effect)
    assert values["weight"]["estimate"] == pytest.approx(weight)
    assert values["same_scale"]["estimate"] == pytest.approx(effect + weight)
    assert values["pairing"]["alpha"] == pytest.approx(0.05 / 3)
    assert values["balanced"]["n"] >= 30
    one = replace(z, counts=(np.eye(3, dtype=int)[p.argmax(2)]))
    trial = pooling(one, f, seed=0, comparisons=3)
    assert trial["one_each"] == 60
    assert trial["balanced"] == {"n": 0}
    assert trial["pairing"]["estimate"] == trial["weight"]["estimate"] == 0
    assert trial["net"]["estimate"] == 0
    with pytest.raises(ValueError):
        pooling(c, f, seed=0, comparisons=3)


def test_historical_answers(tmp_path: Path) -> None:
    """表序可变，漏行、重复、改动分支或漏掉一份方法都要报错。"""
    c = _example()
    z = c.take(c.paired)
    f = fixed_holdout(c)
    path = tmp_path / "answers.csv"
    rows = [
        [
            k,
            json.dumps(dict(zip(z.branches, r.tolist(), strict=True))),
            json.dumps({name: x[i].tolist() for name, x in f.items()}),
        ]
        for i, (k, r) in enumerate(zip(z.ids, z.proportions(), strict=True))
    ]

    def save(items: list) -> None:
        """原样写入最小协议的三列以检验行键。"""
        with path.open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["clone", "branches", "forecasts"])
            writer.writerows(items)

    save(rows[::-1])
    got = historical(z, path)
    for k in f:
        np.testing.assert_array_equal(got[k], f[k])
    for invalid in (
        rows[1:],
        rows + [rows[0]],
        [[rows[0][0], rows[1][1], rows[0][2]], *rows[1:]],
        [[*rows[0][:2], "{}"], *rows[1:]],
    ):
        save(invalid)
        with pytest.raises(ValueError):
            historical(z, path)
    report = prediction_metrics(z.classes, z.targets, f, 0, 100)
    assert report["clones"] == 60 and report["ties"] >= 30
    for key in f:
        direct = np.mean(1 + ((f[key] - 2 * z.targets) * f[key]).sum(1))
        assert report["entries"][key]["brier"] == pytest.approx(direct)
    with pytest.raises(ValueError):
        prediction_metrics(z.classes, z.targets, {"bad": f["logistic"][:-1]}, 0)
