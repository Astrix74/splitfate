"""用已知信号与独立噪声核对姐妹抽样、留出预测、深度和汇总边界。"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_array

from benches.cohort import Cohort
from benches.contrasts import clone_fit
from benches.dose import compare, donors, main, predict, thin, variance
from benches.reliability import draw_weights
from benches.research import write_report
from benches.watermelon.prepare import Record, _write
from splitfate import Check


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


def test_primary_only(tmp_path: Path) -> None:
    """同一批合成数据只做主验证时，配对损失和分折结果必须与原流程相同。"""
    c = example(1.5)
    original = compare(c, tmp_path, repeats=2)
    with np.load(tmp_path / "private/main.npz") as data:
        expected = {k: data[k] for k in ("one", "two", "ids", "Z")}
    target = tmp_path / "validation"
    target.mkdir()
    report = compare(c, target, primary_only=True, repeats=2)
    assert set(report) == {"n", "primary", "by_seed", "scores"}
    assert set(report["scores"]) == {"one", "two"}
    assert report["by_seed"] == pytest.approx(original["by_seed"])
    assert set(report["primary"]) == {"estimate", "low", "high", "se", "valid"}
    for key, value in report["primary"].items():
        assert value == pytest.approx(original["primary"][key])
    for key, score in report["scores"].items():
        assert score == pytest.approx(original["scores"][key])
    with np.load(target / "private/main.npz") as data:
        assert set(data.files) == set(expected)
        for k, values in expected.items():
            np.testing.assert_array_equal(data[k], values)


def test_watermelon_entry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """走正式格式和体检，保留单孔双早克隆，剔除单早；停止项必须阻断拟合。"""
    folder = tmp_path / "component"
    rows = []
    for i in range(31):
        libs = [1, 6 + i % 3]
        if i:
            libs.append(1)
        if i % 2:
            libs.append(9 + i % 3)
        for lib in libs:
            rows.append(Record(f"cell-{len(rows)}", lib, (f"private-{i}",), 1, 1))
    _write(
        folder,
        rows,
        np.random.default_rng(9).normal(size=(len(rows), 50)),
        {"eligible_two_early": 30},
    )
    out = tmp_path / "outputs"
    out.mkdir()
    monkeypatch.setattr(sys, "argv", ["dose", "watermelon", str(folder), str(out)])
    with monkeypatch.context() as guard:
        guard.setattr("benches.cohort.inspect_study", lambda _: (Check("similarity", "stop"),))
        with pytest.raises(ValueError, match="体检"):
            main()
        assert not list(out.iterdir())
    monkeypatch.setattr("benches.dose.donors", lambda *_: pytest.fail("不应抽无关细胞"))
    main()
    public = (out / "summary.json").read_text()
    assert "private-" not in public and "cell-" not in public
    report = json.loads(public)
    assert report["n"] == 30 and len(report["by_seed"]) == 5
    assert report["primary"]["valid"] == 10_000
    with np.load(out / "private/main.npz") as data:
        assert set(data["ids"]) == {f"private-{i}" for i in range(1, 31)}


def test_shared_and_original(tmp_path):
    """在量纲不同的两维上直接重建旧版留出预测和共用尺度的两种正则，核对每个克隆。"""
    from dataclasses import replace

    from benches.dose import draws

    c = example(1.5)
    rng = np.random.default_rng(23)
    c = replace(c, xs=tuple(np.column_stack((x, rng.normal(0, 30, len(x)))) for x in c.xs))
    x, y = np.concatenate(c.xs), c.targets
    original = compare(c, tmp_path, repeats=1, primary_only=True)
    report = compare(c, tmp_path, repeats=1, shared=True)
    assert "post_hoc" not in original and report["post_hoc"] is True
    assert set(report["gains"]) == {"30", "100"}
    assert set(report["scores"]) == {"one_30", "one_100", "two_30", "two_100"}
    assert "private-" not in json.dumps(report)
    with (
        np.load(tmp_path / "private/main.npz") as old,
        np.load(tmp_path / "private/shared.npz") as new,
    ):
        for alpha in (None, 30, 100):
            for key in ("one", "two"):
                losses = []
                for seed in range(5):
                    folds, rows = next(draws(c.sizes, seed, 1))
                    a, b = x[rows]
                    values = a if key == "one" else (a + b) / 2
                    f = np.empty_like(y)
                    for k in range(5):
                        test = folds == k
                        train = values[~test]
                        if alpha is None:
                            f[test] = clone_fit(train, y[~test], values[test])
                        else:
                            mean = train.mean(0)
                            sd = np.sqrt(train.var(0).mean())
                            f[test] = clone_fit(
                                (train - mean) / sd,
                                y[~test],
                                (values[test] - mean) / sd,
                                alpha=alpha,
                                standardize=False,
                            )
                    losses.append(np.square(f - y).sum(1))
                if alpha is None:
                    np.testing.assert_array_equal(old[key], np.mean(losses, 0))
                else:
                    np.testing.assert_allclose(
                        new[f"{key}_{alpha}"], np.mean(losses, 0), atol=1e-12
                    )
            if alpha:
                gain = report["gains"][str(alpha)]
                assert gain["valid"] == 10000 and gain["low"] <= gain["high"]
                assert gain["estimate"] == pytest.approx(
                    report["scores"][f"two_{alpha}"]["estimate"]
                    - report["scores"][f"one_{alpha}"]["estimate"]
                )
    changed = y.copy()
    changed[test] = changed[test, ::-1]
    np.testing.assert_array_equal(
        predict(a, y, folds, shared=True)[test], predict(a, changed, folds, shared=True)[test]
    )
