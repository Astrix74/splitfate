"""以合成姐妹和手算重抽检验嵌套留出、复合计分与独立重复的隔离。"""

import json
from dataclasses import replace

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from benches import sister
from benches.cohort import Cohort
from benches.contrasts import clone_fit
from benches.iep import keys, prepare
from benches.reliability import draw_weights


def example(n=36):
    """构造有单早、双早、缺孔和并列最大类的克隆。"""
    rng = np.random.default_rng(47)
    xs = tuple(rng.normal(size=3) + rng.normal(size=(1 + i % 3, 3)) for i in range(n))
    counts = rng.integers(1, 5, (n, 2, 3))
    counts[::3, 1] = 0
    counts[0, 0] = 1
    return Cohort(
        np.array([f"private-{i}" for i in range(n)]),
        xs,
        tuple(np.full(len(x), "b") for x in xs),
        counts,
        ("x", "y", "z"),
        ("a", "b"),
    )


def test_iep_sisters(tmp_path):
    """无链接单早不入选，跨文库的姐妹仍同组；换序后读取结果一致。"""
    cells = [
        keys.Cell(f"cell-{i}", f"r1_{k}", "D3", f"lane{i // 2}", "r1")
        for i, k in enumerate([2, 1, 2, 3, 4, 4, 1])
    ]
    late = [("l1", "r1_1", "dead-end"), ("l2", "r1_4", "transition")]
    x = np.arange(len(cells) * 50, dtype=float).reshape(len(cells), 50)
    report = {"sisters": {"pairs": 120, "p": 0.001}}
    for folder, rows, values in [
        (tmp_path / "a", cells, x),
        (tmp_path / "b", cells[::-1], x[::-1]),
    ]:
        prepare._write(folder, rows, values, late, report)
        with np.load(folder / "sisters.npz") as saved:
            assert set(saved.files) == {"cell", "clone", "library", "values"}
            assert saved["clone"].tolist() == ["r1_2", "r1_2"]
            assert sorted(saved["values"][:, 0]) == [0, 100]
        with np.load(folder / "early.npz") as saved:
            assert set(saved["clone"]) == {"r1_1", "r1_4"}
    c, extra = sister.iep(tmp_path / "a")
    other, extra2 = sister.iep(tmp_path / "b")
    np.testing.assert_array_equal(c.xs, other.xs)
    np.testing.assert_array_equal(extra, extra2)
    assert c.ids.tolist() == ["r1_1", "r1_4"] and not c.paired.any()
    assert len(extra) == 1
    report["sisters"]["p"] = 0.5
    (tmp_path / "a/checks.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="体检"):
        sister.iep(tmp_path / "a")


def test_direction():
    """第一维姐妹近乎一致，第二维只有独立噪声，第三维为常数。"""
    rng = np.random.default_rng(7)
    x = rng.normal(size=(600, 4, 3))
    x[:, :, 0] = rng.normal(size=(600, 1)) + 0.05 * x[:, :, 0]
    x[:, :, 2] = 5
    v = sister.direction(x)
    assert abs(v[0, -1]) > 10 * abs(v[1, -1])
    assert np.isfinite(v).all()
    np.testing.assert_allclose(v, sister.direction(list(x) + [np.full((1, 3), 1e9)]))


def test_fold_isolation(monkeypatch):
    """改留出折的一行，固定其余探针，检查内外层方向、选参和所有模型的探针预测。"""
    c = example()
    rng = np.random.default_rng(89)
    extra = (rng.normal(size=(2, 3)), rng.normal(size=(2, 3)))
    mask = np.random.default_rng(0).permutation(len(c.ids)) % 5 == 0
    i = np.flatnonzero(mask & (c.sizes >= 2))[0]
    xs = list(c.xs)
    xs[i] = xs[i] + 1000
    counts = c.counts.copy()
    counts[i] = [[0, 0, 1], [0, 0, 1]]
    fitted = []
    direction = sister.direction
    training = []
    predict = sister.predict

    def record(train, y, test, *args):
        """保存拟合所用的特征和软标签，逐次核对所有内层候选和最终训练。"""
        training.append((train.copy(), y.copy(), args))
        return predict(train, y, test, *args)

    def track(rows):
        """保存每个训练子集学到的投影及其训练细胞。"""
        fitted.append((direction(rows), np.concatenate([x for x in rows if len(x) >= 2])))
        return fitted[-1][0]

    monkeypatch.setattr(sister, "direction", track)
    monkeypatch.setattr(sister, "predict", record)
    monkeypatch.setattr(sister, "LOGISTIC", (30, 10))
    monkeypatch.setattr(sister, "NETWORK", ((10, 2), (3, 3)))
    base, params = sister.fold(c, extra, 0, 0)
    initial = fitted.copy()
    initial_training = training.copy()
    assert len(initial) == 8
    assert max(len(v) for _, v in initial) == sum(n for n in c.sizes[~mask] if n > 1) + 4
    for changed in (replace(c, counts=counts), replace(c, xs=tuple(xs))):
        fitted.clear()
        training.clear()
        pred, selected = sister.fold(changed, extra, 0, 0)
        assert selected == params
        for (a, x), (b, y) in zip(initial, fitted, strict=True):
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(x, y)
        for (a, y, args), (b, z, other) in zip(initial_training, training, strict=True):
            np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(y, z)
            assert args == other
        unchanged = np.flatnonzero(mask) != i
        for key in base:
            np.testing.assert_array_equal(base[key][unchanged], pred[key][unchanged])


def test_model_and_scaling():
    """共用尺度按全矩阵均方根求。单类恒猜、缺类补零，逻辑回归不重复标准化。"""
    rng = np.random.default_rng(4)
    x = rng.normal(size=(24, 3)) * [1, 3, 9]
    train, test = sister.shared(x, x[:5])
    expected = (x - x.mean(0)) / np.sqrt(((x - x.mean(0)) ** 2).mean())
    np.testing.assert_allclose(train, expected)
    np.testing.assert_array_equal(train[:5], test)
    labels = np.arange(len(x)) % 2 * 2
    y = np.eye(3)[labels]
    ref = LogisticRegression(alpha=10, max_iter=1000).fit(train, labels)
    f = clone_fit(train, y, test, alpha=10, standardize=False)
    np.testing.assert_allclose(f[:, [0, 2]], ref.predict_proba(test))
    for param in (10, (10, 3)):
        f = sister.predict(train, y, test, param, 3)
        np.testing.assert_array_equal(f[:, 1], 0)
        np.testing.assert_allclose(f.sum(1), 1)
        y1 = np.tile([0.0, 1.0, 0.0], (len(x), 1))
        np.testing.assert_array_equal(sister.predict(train, y1, test, param, 3), y1[:5])


def test_gate():
    """第一项不过时，后两项即使下界为正也不能通过。"""
    assert sister.gate([0, 2, 3]) == [False, None, None]
    assert sister.gate([2, -1, 3]) == [True, False, None]
    assert sister.gate([2, 1, 3]) == [True, True, True]


def test_iep_resampling():
    """按重复分别枚举异克隆对，按克隆数合并；每次重抽也独立手算。"""
    z = [np.array([[1.0, 0], [0.5, 0.5]]), np.array([[0.0, 1], [1.0, 0], [0.25, 0.75]])]
    w, t = sister.resample(z, 12)
    expected = np.zeros_like(w)
    total = np.zeros(len(w))
    for seed, part in enumerate(z):
        n = len(part)
        ix = np.random.default_rng(seed).integers(n, size=(12, n))
        for k, idx in enumerate([np.arange(n), *ix]):
            expected[k, 2 * seed : 2 * seed + n] = np.bincount(idx, minlength=n) / 5
            rows = part[idx]
            pairs = [1 - a @ b for i, a in enumerate(rows) for j, b in enumerate(rows) if i != j]
            total[k] += n * np.mean(pairs) / 5
    np.testing.assert_allclose(w, expected)
    np.testing.assert_allclose(t, total)
    np.testing.assert_allclose(w[:, :2], draw_weights(2, 0, 12) * 2 / 5)


def test_report(tmp_path, monkeypatch):
    """主流程保留五份预测，损失与最大类命中逐折平均，公开汇总不写编号。"""
    c = example()
    monkeypatch.setattr(sister, "LOGISTIC", (30,))
    monkeypatch.setattr(sister, "NETWORK", ((10, 2),))
    report = sister.run([(c, ())], tmp_path, 1)
    assert "private-" not in json.dumps(report)
    z = c.targets
    mask = np.diff(np.sort(z)[:, -2:], axis=1).ravel() > 1e-12
    assert report["ties"] == sum(~mask)
    assert set(report["secondary"]) == {"C-A", "C-B", "D-B", "E-E_only"}
    with np.load(tmp_path / "private/predictions.npz") as d:
        for name in ("A", "B", "C", "D", "E", "E_only"):
            f = d[name]
            assert f.shape == (5, len(z), 3)
            expected = (((f - z) ** 2).sum(2) + 1 - (z * z).sum(1)).mean(0)
            np.testing.assert_allclose(d[name + "_loss"], expected)
            hit = (f[:, mask].argmax(2) == z[mask].argmax(1)).mean()
            assert report["methods"][name]["hit"] == pytest.approx(hit)
        np.testing.assert_array_equal(d["E"], d["E_only"])


def test_iep_two_runs(tmp_path, monkeypatch):
    """两个虚构重复独立训练，逐克隆损失按人数合并，打乱输入行不能改变选参和预测。"""
    monkeypatch.setattr(sister, "LOGISTIC", (100, 10))
    monkeypatch.setattr(sister, "NETWORK", ((10, 2), (3, 2)))
    rng = np.random.default_rng(247)
    data = []
    for rep, n in (("r1", 18), ("r2", 24)):
        cells, values, late = [], [], []
        for i in range(n + 3):
            clone = f"{rep}_{i}"
            state = rng.normal(size=3)
            for j in range(1 if i == 0 else 3):
                cells.append(keys.Cell(f"cell-{i}-{j}", clone, "D3", "b", rep))
                values.append(state + rng.normal(size=3) * 0.3)
            if i < n:
                late.append((str(i), clone, ("transition", "dead-end", "reprogramming")[i % 3]))
        report = {"sisters": {"pairs": 130, "p": 0.001}}
        prepare._write(tmp_path / rep, cells, np.array(values), late, report)
        order = rng.permutation(len(cells))
        folder = tmp_path / (rep + "-shuffled")
        prepare._write(
            folder, [cells[i] for i in order], np.array(values)[order], late[::-1], report
        )
        data.append(sister.iep(tmp_path / rep))
        a, choices = sister.fold(*data[-1], 0, 0)
        b, selected = sister.fold(*sister.iep(folder), 0, 0)
        assert choices == selected
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])
    result = sister.run(data, tmp_path, 1)
    assert "paired" not in result and result["unlinked"] == [3, 3]
    with np.load(tmp_path / "private/predictions.npz") as rows:
        for k, method in result["methods"].items():
            assert sum(method["parameters"].values()) == 50
            expected = 100 * (1 - rows[k + "_loss"].mean() / result["T"])
            assert method["score"]["estimate"] == pytest.approx(expected)
            assert method["uses_unlinked"] == (k in ("C", "E"))


def test_tied_parameters():
    """所有候选都只能预测同一类时，按事先顺序选择每组的第一项。"""
    c = example()
    counts = c.counts.copy()
    counts[:, :, 1:] = 0
    _, params = sister.fold(replace(c, counts=counts), (), 0, 0)
    assert all(params[k] == 300 for k in "ABC")
    assert all(params[k] == (30, 40) for k in ("D", "E", "E_only"))
