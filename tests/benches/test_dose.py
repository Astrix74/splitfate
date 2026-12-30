"""用已知信号与独立噪声核对姐妹抽样、留出预测、深度和汇总边界。"""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_array

from benches.cohort import Cohort
from benches.contrasts import clone_fit
from benches.dose import compare, donors, predict, thin, variance
from benches.reliability import draw_weights
from benches.research import write_report


def example(noise: float = 0) -> Cohort:
    """令每个克隆有三个同源观测，第一维的符号决定答案，部分克隆缺一孔。"""
    rng = np.random.default_rng(81)
    y = np.arange(150) % 2
    counts = np.repeat(np.eye(2, dtype=int)[y, None], 2, axis=1)
    counts[::3, 1] = 0
    xs = (2 * y[:, None, None] - 1) + rng.normal(0, noise, (len(y), 3, 1))
    return Cohort(
        np.array([f"private-{i}" for i in range(len(y))]),
        tuple(xs),
        tuple(np.array(["cell-A", "cell-B", "cell-B"]) for _ in y),
        counts,
        ("X", "Y"),
        ("a", "b"),
    )


def test_holdout_and_alpha() -> None:
    """翻转整折答案不改变本折预测，旧调用仍等价于显式指定原强度。"""
    c = example(1)
    x, y = np.stack(c.xs)[:, 0], c.targets
    folds = np.arange(len(y)) % 5
    test = folds == 0
    old = clone_fit(x[~test], y[~test], x[test])
    for alpha in (10, 100, 1000):
        f = predict(x, y, folds, alpha=alpha)
        assert np.array_equal(old, f[test]) == (alpha == 100)
        changed = y.copy()
        changed[test] = changed[test, ::-1]
        np.testing.assert_array_equal(f[test], predict(x, changed, folds, alpha=alpha)[test])


def test_donors() -> None:
    """同一克隆可跨批，匹配时以第二个细胞的批次为准，找不到时停止。"""
    c = example()
    owner = np.repeat(np.arange(len(c.ids)), c.sizes)
    batches = np.concatenate(c.batches)
    folds = np.arange(len(c.ids)) % 5
    b = np.arange(len(c.ids)) * 3 + np.arange(len(c.ids)) % 3
    rng = np.random.default_rng(6)
    d = donors(b, owner, batches, folds, rng)
    assert (owner[d] != owner[b]).all()
    np.testing.assert_array_equal(folds[owner[d]], folds[owner[b]])
    np.testing.assert_array_equal(batches[d], batches[b])
    batches[0] = "unique"
    with pytest.raises(ValueError, match="批次"):
        donors(b, owner, batches, folds, rng)


@pytest.mark.parametrize("noise", [0, 1.5])
def test_gain_and_privacy(noise: float, tmp_path: Path) -> None:
    """重复同一观测完全等价，独立噪声可被平均削弱。只有私有文件能保留编号。"""
    c = example(noise)
    report = compare(c, tmp_path, repeats=1)
    write_report(report, tmp_path / "summary.json")
    public = (tmp_path / "summary.json").read_text()
    assert "private-" not in public and "cell-" not in public
    with np.load(tmp_path / "private/main.npz") as rows:
        np.testing.assert_array_equal(rows["ids"], c.ids)
        np.testing.assert_array_equal(rows["Z"], c.targets)
        if not noise:
            np.testing.assert_array_equal(rows["one"], rows["two"])
        gain = json.loads(public)["primary"]
        assert gain["valid"] == 10_000
        assert len(report["by_seed"]) == 5
        assert gain["estimate"] > 0 if noise else gain["estimate"] == 0
        # 直接枚举异克隆对，独立核对损失的计分方向和尺度。
        different = ~np.eye(len(c.ids), dtype=bool)
        t = (1 - c.targets @ c.targets.T)[different].mean()
        assert gain["estimate"] == pytest.approx(100 * (rows["one"] - rows["two"]).mean() / t)
        # 每次重抽中去掉对角线，分母也随克隆组成而改变。
        w = draw_weights(len(c.ids), 0, 10_000)[1:]
        rates = w @ c.targets
        scale = (1 - (rates**2).sum(1)) * len(c.ids) / (len(c.ids) - 1)
        values = 100 * (w @ (rows["one"] - rows["two"])) / scale
        np.testing.assert_allclose(
            [gain[k] for k in ("low", "high", "family_low", "family_high")],
            np.quantile(values, [0.025, 0.975, 1 / 120, 119 / 120]),
            atol=1e-12,
        )


def test_depth_and_curve(tmp_path: Path) -> None:
    """以已知投影独立重算首折训练和预测，确认两份半深度答卷共用同一个 a。"""
    c = example(1)
    draws = []

    def depth(rows, rng):
        """记录抽样位置，构造与全深度明显不同的合成坐标。"""
        assert (rows[0] != rows[1]).all()
        x = np.concatenate(c.xs)[rows]
        half = x + rng.normal(size=x.shape)
        draws.append((x[0], half[0], half.mean(0)))
        return half

    compare(c, tmp_path, depth=depth, repeats=1)
    compare(c, tmp_path, curve=3, repeats=1)
    z = c.targets
    with np.load(tmp_path / "private/depth.npz") as d, np.load(tmp_path / "private/curve.npz") as m:
        np.testing.assert_array_equal(m["one"], d["one"])
        for key, matrices in zip(
            ("one", "half", "two_half"), zip(*draws, strict=True), strict=True
        ):
            losses = []
            for seed, x in enumerate(matrices):
                folds = np.random.default_rng(seed).permutation(len(z)) % 5
                f = np.empty_like(z)
                for k in range(5):
                    keep = folds != k
                    f[~keep] = clone_fit(x[keep], z[keep], x[~keep])
                losses.append(((f - z) ** 2).sum(1))
            np.testing.assert_allclose(d[key], np.mean(losses, axis=0))


def test_mean_prediction_identity() -> None:
    """穷举不同姐妹的有序对，验证三份预测平均后的平方损失恒等式。"""
    f = np.random.default_rng(4).dirichlet(np.ones(4), (3, 10))
    z = np.full((10, 4), 0.25)
    saved = ((f - z) ** 2).sum(2).mean(0) - ((f.mean(0) - z) ** 2).sum(1)
    v = np.mean([variance(a, b) for i, a in enumerate(f) for j, b in enumerate(f) if i != j], 0)
    np.testing.assert_allclose(saved, (1 - 1 / len(f)) * v)


def test_thinning() -> None:
    """重复独立二项抽稀，两姐妹合计的均值等于随机单细胞的全深度均值。"""
    x = csr_array(np.tile([[0, 6, 8], [2, 0, 4]], (20_000, 1)))
    half = thin(x, np.random.default_rng(21))
    totals = half.sum(axis=1).reshape(-1, 2).sum(1)
    assert totals.mean() == pytest.approx(10, abs=0.06)
    assert totals.var() == pytest.approx(5, abs=0.2)
    assert x.sum() == 400_000
