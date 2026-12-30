"""用合成克隆核对加权缩放、内外层训练隔离和历史损失的配对。"""

import json
from dataclasses import replace

import numpy as np
import pytest

from benches import scaling
from benches.cohort import Cohort
from benches.contrasts import clone_fit, shared
from benches.reliability import disagreement
from splitfate.models.baselines import CLASSIFIERS


def example():
    """设置不等的早期细胞数、不同量纲、软标签和缺孔。"""
    rng = np.random.default_rng(75)
    xs = tuple(rng.normal(size=(1 + i % 3, 2)) * [1, 30] for i in range(20))
    counts = rng.integers(1, 8, (len(xs), 2, 2))
    counts[::2, 1] = 0
    return Cohort(
        np.array([f"private-{i}" for i in range(len(xs))]),
        xs,
        tuple(np.full(len(x), "batch") for x in xs),
        counts,
        ("A", "B"),
        ("left", "right"),
    )


def test_weighted_scale():
    """首克隆两行、次克隆一行，常数列仍计入维数。未传权重时保留原运算顺序。"""
    x = np.array([[0.0, 0.0, 1.0], [2.0, 4.0, 1.0], [3.0, 8.0, 1.0]])
    train, test = shared(x, x[:1], np.array([0.5, 0.5, 1.0]))
    expected = (x - [2, 5, 1]) / np.sqrt((1.5 + 11) / 3)
    np.testing.assert_allclose(train, expected)
    np.testing.assert_allclose(test, expected[:1])
    np.testing.assert_array_equal(shared(x[:, 2:], x[:, 2:], np.ones(3))[0], 0)
    c = example()
    cells = np.concatenate(c.xs)
    train, test = shared(cells, cells[:5])
    centered = cells - cells.mean(0)
    original = centered / np.sqrt(np.mean(centered**2))
    np.testing.assert_array_equal(train, original)
    np.testing.assert_array_equal(test, original[:5])


def test_builtin():
    """逐折用自带模型独立预测不等大小的软标签克隆，第三类只出现在一个克隆中。"""
    c = example()
    counts = np.pad(c.counts, ((0, 0), (0, 0), (0, 1)))
    counts[0, 0, 2] = 2
    c = replace(c, counts=counts, classes=("A", "B", "C"))
    folds = np.random.default_rng(3).permutation(len(c.ids)) % 5
    actual = scaling.split(c, 3, standardize=True)
    expected = np.empty_like(c.targets)
    for g in range(5):
        train = c.take(folds != g)
        model = CLASSIFIERS["logistic"]()
        model.fit(
            np.concatenate(train.xs),
            np.repeat(train.targets, train.sizes, axis=0),
            np.repeat(1 / train.sizes, train.sizes),
        )
        for i in np.flatnonzero(folds == g):
            expected[i] = model.predict(c.xs[i]).mean(0)
    np.testing.assert_array_equal(actual[folds == folds[0], 2], 0)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("standardize", [True, False])
def test_holdout(standardize):
    """改变整折结局及其中一个克隆的全部细胞，同折其他克隆的预测不受影响。"""
    c = example()
    held = np.random.default_rng(2).permutation(len(c.ids)) % 5 == 1
    counts, xs = c.counts.copy(), list(c.xs)
    counts[held] = counts[held, :, ::-1]
    i = np.flatnonzero(held)[0]
    xs[i] = xs[i] + 1e6
    held[i] = False
    changed = replace(c, counts=counts, xs=tuple(xs))
    np.testing.assert_array_equal(
        scaling.split(c, 2, standardize)[held], scaling.split(changed, 2, standardize)[held]
    )


def test_post_hoc(tmp_path):
    """核对两套得分、四项配对分差与双孔子集；错序的历史损失必须拒绝。"""
    c = example()
    old = tmp_path / "old.npz"
    losses = {"A_loss": np.full(20, 0.7), "B_loss": np.full(20, 0.6), "E_loss": np.full(20, 0.5)}
    np.savez(old, ids=c.ids[::-1], Z=c.targets, **losses)
    with pytest.raises(ValueError, match="对齐"):
        scaling.run([c], old, tmp_path)
    np.savez(old, ids=c.ids, Z=c.targets, **losses)
    result = scaling.run([c], old, tmp_path)
    assert result["post_hoc"] is True and "private-" not in json.dumps(result)
    with np.load(tmp_path / "private/predictions.npz") as d:
        np.testing.assert_array_equal(d["ids"], c.ids)
        for k in ("builtin", "shared"):
            assert d[k].shape == (5, len(c.ids), 2)
            loss = np.square(d[k] - c.targets).sum(2).mean(0) + disagreement(c.targets, c.targets)
            np.testing.assert_array_equal(d[k + "_loss"], loss)
        for report, keep in ((result, np.ones(20, bool)), (result["paired"], c.paired)):
            z = c.targets[keep]
            t = (1 - z @ z.T)[~np.eye(len(z), dtype=bool)].mean()
            assert report["n"] == len(z)
            assert set(report["scores"]) == {"builtin", "shared"}
            assert set(report["differences"]) == {"shared-builtin", "B-A", "E-builtin", "B-builtin"}
            values = dict(losses, builtin_loss=d["builtin_loss"], shared_loss=d["shared_loss"])
            for key, band in report["differences"].items():
                a, b = key.split("-")
                delta = values[b + "_loss"] - values[a + "_loss"]
                assert band["estimate"] == pytest.approx(100 * delta[keep].mean() / t)
                assert band["valid"] == 10000 and band["high"] >= band["low"]


def test_inner_scale():
    """手工按克隆拆三折并按细胞权重求方差，验证这批数据的两种缩放会选出不同强度。"""
    c = example()
    n = len(c.ids)
    x = np.concatenate(c.xs)
    owner = np.repeat(np.arange(n), c.sizes)
    y, weight = c.targets[owner], 1 / c.sizes[owner]
    folds = np.empty(n, int)
    folds[np.random.default_rng(0).permutation(n)] = np.arange(n) % 3
    errors = dict.fromkeys((1000, 100, 10, 1), 0.0)
    for g in range(3):
        train = folds[owner] != g
        w = weight[train]
        center = np.average(x[train], axis=0, weights=w)
        variance = np.average((x[train] - center) ** 2, axis=0, weights=w)
        values = (x - center) / np.sqrt(variance.mean())
        for alpha in errors:
            pred = clone_fit(
                values[train], y[train], values[~train], w, alpha=alpha, standardize=False
            )
            for i in np.flatnonzero(folds == g):
                f = pred[owner[~train] == i].mean(0)
                errors[alpha] += np.square(f - c.targets[i]).sum()
    expected = min(errors, key=errors.get)
    assert scaling.choose_alpha(x, c.targets, c.sizes, standardize=False) == expected
    assert scaling.choose_alpha(x, c.targets, c.sizes, standardize=True) != expected
