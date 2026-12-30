"""用手算、独立稠密方程和留克隆试验核对随机游走的边、吸收概率和数据边界。"""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from splitfate import split_shares
from splitfate.models.baselines import CLASSIFIERS
from splitfate.models.fitting import cross_fit
from splitfate.models.folds import fold_numbers
from splitfate.models.walk import fate_probabilities
from splitfate.types import Array, Exam
from tests.data.samples import example_exam


def test_three_cells() -> None:
    """三个点在 0、1、3 上，后两个是终点。两条出边权为 exp(−1/6) 和 exp(−1)。"""
    points = np.array([[0.0], [1.0], [3.0]])
    answer = fate_probabilities(
        points, np.array([0]), np.array([1, 2]), np.array([1, 0]), ("A", "B")
    )
    first = (1 - 1e-6) / (1 + np.exp(5 / 6)) + 1e-6 / 2
    np.testing.assert_allclose(answer, [[first, 1 - first]], rtol=0, atol=1e-9)


def test_rename_tied_terminals() -> None:
    """30 个克隆只剩一个近邻名额。把 A 改名为 Z，不能让同位置的另一类独占这个名额。"""
    points = np.repeat([0.0, 1.0, 1.5], [30, 30, 1])[:, None]
    labels = np.r_[np.zeros(15, int), np.ones(15, int), 0]
    branches = [np.eye(2)[[i, i]] for i in [0] * 25 + [1] * 5]
    start, late = np.arange(30), np.arange(30, 61)
    before = fate_probabilities(points, start, late, labels, ("A", "B"))
    after = fate_probabilities(points, start, late, 1 - labels, ("B", "Z"))[:, ::-1]
    scores = [100 * split_shares(branches, p)[0] for p in (before, after)]
    assert scores[0] == pytest.approx(scores[1], abs=1e-10), scores
    np.testing.assert_allclose(before, after, atol=1e-12, rtol=0)


def test_tied_edges_against_random_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    """每边两个重合细胞，先选同伴再从对面抽一个。对两端独立抽签后的无向边取平均，再解方程。"""
    monkeypatch.setattr("splitfate.models.walk._NEIGHBORS", 2)
    points = np.array([[0.0], [0.0], [1.0], [1.0]])
    start, late = np.array([0, 2]), np.array([1, 3])
    actual = fate_probabilities(points, start, late, np.array([0, 1]), ("A", "B"))
    rng = np.random.default_rng(8)
    draws = rng.integers(2, size=(200_000, 4))
    weights = np.zeros((4, 4))
    weights[0, 1] = weights[1, 0] = weights[2, 3] = weights[3, 2] = 1
    for i in (0, 1):
        for j in (2, 3):
            linked = (draws[:, i] == j - 2) | (draws[:, j] == i)
            weights[i, j] = weights[j, i] = linked.mean() * np.exp(-1)
    step = (1 - 1e-6) * weights[start] / weights[start].sum(axis=1, keepdims=True)
    expected = np.linalg.solve(np.eye(2) - step[:, start], step[:, late] + 1e-6 / 2)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.001)


def test_against_direct_solution() -> None:
    """用完整距离表和一步转移概率直接求解，检查单向选边、未分化中间点和不等的终点比例。"""
    rng = np.random.default_rng(8)
    points = rng.normal(size=(104, 4))
    start, late = np.split(rng.permutation(len(points)), [72])
    labels = np.repeat([-1, 0, 1, 2], [16, 8, 6, 2])
    classes = ("A", "B", "C", "D")
    answer = fate_probabilities(points, start, late, labels, classes)

    distance = cdist(points, points)
    np.fill_diagonal(distance, np.inf)
    scale = np.sort(distance, axis=1)[:, 29]
    close = distance <= scale[:, None]
    assert (close != close.T).any()
    weight = np.exp(-(distance**2) / np.outer(scale, scale)) * (close | close.T)
    step = (1 - 1e-6) * weight / weight.sum(axis=1, keepdims=True)
    free = np.r_[start, late[labels == -1]]
    fixed = late[labels >= 0]
    targets = np.eye(len(classes))[labels[labels >= 0]]
    system = np.eye(len(free)) - step[np.ix_(free, free)]
    rhs = step[np.ix_(free, fixed)] @ targets + 1e-6 * targets.mean(axis=0)
    expected = np.linalg.solve(system, rhs)[: len(start)]
    np.testing.assert_allclose(answer, expected, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(answer[:, -1], 0)
    np.testing.assert_allclose(answer.sum(axis=1), 1, rtol=0, atol=1e-14)
    assert (answer >= 0).all()


def test_duplicate_and_disconnected_cells() -> None:
    """重复点之间的边权为 1。走不到终点的重复点群和只有零权边的孤点都应返回总体比例。"""
    answer = fate_probabilities(
        np.array([[0.0], [0.0], [1.0]]),
        np.array([0]),
        np.array([1, 2]),
        np.array([0, 1]),
        ("A", "B"),
    )
    first = (1 - 1e-6) / (1 + np.exp(-1)) + 1e-6 / 2
    np.testing.assert_allclose(answer, [[first, 1 - first]], rtol=0, atol=1e-9)

    points = np.repeat([0, 1, 10], [31, 1, 33])[:, None]
    start = np.arange(32)
    late = np.arange(32, 65)
    answer = fate_probabilities(points, start, late, np.repeat([0, 1], [11, 22]), ("A", "B"))
    np.testing.assert_allclose(answer, np.tile([1 / 3, 2 / 3], (len(start), 1)), rtol=0, atol=1e-12)


def test_order_and_ties() -> None:
    """小网格同时有重复坐标和并列第 30 名，打乱细胞、起点和终点顺序后按原编号逐位比对。"""
    rng = np.random.default_rng(7)
    points = rng.integers(0, 8, size=(500, 2))
    start = np.arange(300)
    late = np.arange(300, len(points))
    labels = rng.integers(-1, 3, size=len(late))
    classes = ("A", "B", "C")
    before = fate_probabilities(points, start, late, labels, classes)
    order = rng.permutation(len(points))
    position = order.argsort()
    early_order = rng.permutation(len(start))
    late_order = rng.permutation(len(late))
    after = fate_probabilities(
        points[order],
        position[start[early_order]],
        position[late[late_order]],
        labels[late_order],
        classes,
    )
    np.testing.assert_array_equal(after, before[early_order])


def test_graph_ignores_origin_and_unit() -> None:
    """共同平移和换单位都不改变相对边长，即使坐标的平方远大于点间距离的平方。"""
    points = np.random.default_rng(5).integers(0, 1000, (250, 5)).astype(float)
    start = np.arange(100)
    late = np.arange(100, len(points))
    args = start, late, late % 3, ("A", "B", "C")
    expected = fate_probabilities(points, *args)
    np.testing.assert_array_equal(fate_probabilities(points + 1e9, *args), expected)
    np.testing.assert_array_equal(fate_probabilities(np.ldexp(points, -600), *args), expected)


def test_no_terminal_types() -> None:
    """没有一个晚期细胞命中结局名单，就无法定义跳转比例，须明确说明原因。"""
    with pytest.raises(ValueError, match="终点"):
        fate_probabilities(
            np.zeros((2, 3)), np.array([0]), np.array([1]), np.array([-1]), ("A", "B")
        )


def test_held_out_clone() -> None:
    """改掉一个克隆的所有晚期信息，检查它在原始游走和留克隆校准中的预测都逐位不变。"""
    exam = example_exam()
    folds = fold_numbers(exam.clones, 3, 1, seed=0)
    n = len(exam.clones)
    rng = np.random.default_rng(12)
    early = rng.normal(size=(n, 2))
    untagged = rng.normal(size=(n, 2))
    tagged = rng.normal(size=(2 * n, 2))

    def predict(data: Exam) -> tuple[Array, Array]:
        """在调用处剔除带条码晚期行，再把逐细胞概率的对数按同一张折号表交叉拟合。"""
        features = np.vstack([early, untagged, tagged])
        labels = np.r_[(untagged[:, 0] > 0).astype(int), np.vstack(data.branches).argmax(axis=1)]
        allowed = np.arange(len(features)) < 2 * n
        raw = fate_probabilities(
            features[allowed], np.arange(n), np.arange(n, 2 * n), labels[allowed[n:]], data.classes
        )
        calibrated = replace(data, features=np.log(raw + 1e-6))
        fitted = cross_fit(calibrated, CLASSIFIERS["logistic"], folds, seed=0)
        return raw, fitted

    raw, fitted = predict(exam)
    tagged[:2] = [-1e5, 1e5]
    changed = replace(exam, branches=(1 - exam.branches[0], *exam.branches[1:]))
    changed_raw, changed_fitted = predict(changed)
    np.testing.assert_array_equal(raw, changed_raw)
    np.testing.assert_array_equal(fitted[0], changed_fitted[0])
    assert np.any(fitted[folds[0] != folds[0, 0]] != changed_fitted[folds[0] != folds[0, 0]])


def test_close_neighbors() -> None:
    """30 个近邻的边界差小于内积的舍入误差时，按坐标差和固定次序选取。"""
    from splitfate.models.walk import _neighbors

    x = np.r_[0.0, 1 + 2.0**-30 * np.arange(40)][:, None]
    found, _ = _neighbors(x)
    distances = cdist(x, x, "sqeuclidean")
    np.fill_diagonal(distances, np.inf)
    expected = distances.argsort(kind="stable")[:, :30]
    np.testing.assert_array_equal(np.sort(found, axis=1), np.sort(expected, axis=1))
