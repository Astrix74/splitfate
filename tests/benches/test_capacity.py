"""用合成克隆检验候选模型的梯度、训练隔离、变换不变性及计算预算。"""

import json
from itertools import product

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from methods.capacity import METHODS, Capacity, _loss_gradient, predict

_NAMES = ("boost", "residual", "deepsets", "mean_mlp")


def _data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """生成软标签、缺失类别和恒定特征，刻意让测试集偏离训练中心。"""
    rng = np.random.default_rng(341)
    x = rng.normal(size=(56, 2, 7))
    x[:, :, -1] = 2
    y = np.column_stack([rng.dirichlet([1, 2, 3], size=56), np.zeros(56)])
    return x[:44], y, x[44:] + 0.6


def _same(left: np.ndarray, right: np.ndarray) -> None:
    """固定环境下只允许浮点运算顺序带来的微小绝对误差。"""
    assert_allclose(left, right, rtol=0, atol=1e-10)


@pytest.mark.parametrize("name,seed", list(product(_NAMES, (17, 43))))
def test_capacity_contract(name: str, seed: int) -> None:
    """两种接口返回相同的全部类别概率，记录每折开销，重拟合不继承旧参数。"""
    assert METHODS == _NAMES
    x, y, test = _data()
    saved = [a.copy() for a in (x, y, test)]
    model = Capacity(name, seed)
    with pytest.raises(RuntimeError):
        model.predict_proba(test)
    assert model.fit(x, y[:44]) is model
    result = model.predict_proba(test)
    assert result.shape == (12, 4)
    assert np.isfinite(result).all() and (result >= 0).all() and (result <= 1).all()
    _same(result.sum(axis=1), np.ones(12))
    assert_array_equal(result, predict(name, x, y[:44], test, seed))
    assert_array_equal(result, model.fit(x, y[:44]).predict_proba(test))
    for original, before in zip((x, y, test), saved, strict=True):
        assert_array_equal(original, before)
    cost = model.cost_
    assert json.loads(json.dumps(cost)) == cost
    assert [cost[k] for k in ("n_train", "n_features", "n_classes")] == [44, 7, 4]
    if name == "boost":
        assert cost["trees"] == cost["iterations"] == 40
        assert 40 <= cost["leaves"] <= 40 * 4
        assert cost["nodes"] == 2 * cost["leaves"] - cost["trees"]
    else:
        assert cost["iterations"] == 80
        assert cost["parameters"] == 8 * 16 + 17 * 16 + 17 * 4


@pytest.mark.parametrize("name", _NAMES)
def test_capacity_permutations(name: str) -> None:
    """重排克隆、细胞、特征和结局列，只能相应改变输出的行列次序。"""
    x, y, test = _data()
    rng = np.random.default_rng(913)
    rows, held = rng.permutation(44), rng.permutation(12)
    features, labels = rng.permutation(7), rng.permutation(4)
    expected = predict(name, x, y[:44], test, 17)
    x[::3] = x[::3, ::-1]
    test[1::2] = test[1::2, ::-1]
    shuffled = predict(
        name, x[rows][:, :, features], y[rows][:, labels], test[held][:, :, features], 17
    )
    _same(shuffled, expected[held][:, labels])
    # 重复行及同特征异标签也不能让输入行序充当隐藏随机源。
    x[1] = x[0]
    _same(predict(name, x, y[:44], test, 17), predict(name, x[rows], y[rows], test, 17))


@pytest.mark.parametrize("name", _NAMES)
def test_capacity_holdout_isolation(name: str) -> None:
    """替换留出答案和其余测试特征，不许改变当前克隆预测或训练变换。"""
    x, y, test = _data()
    before = predict(name, x, y[:44], test, 43)
    y[44:] = [0, 0, 0, 1]
    test[1:] = 1e4
    after = predict(name, x, y[:44], test, 43)
    _same(before[:1], after[:1])
    _same(before[:1], predict(name, x, y[:44], test[:1], 43))
    # 单独变换各维单位并平移，不能改变非恒定维度的标准化结果。
    scale = np.array([2, 4, 0.5, 1, 1, 1, 1])
    _same(before[:1], predict(name, x * scale + 1, y[:44], test[:1] * scale + 1, 43))


@pytest.mark.parametrize("name", _NAMES)
def test_capacity_learns_soft_targets(name: str) -> None:
    """固定简单信号应改变预测方向，极端缺类时仍输出完整概率矩阵。"""
    x = np.repeat([-1.0, 1.0], 32).reshape(-1, 1, 1).repeat(2, axis=1)
    y = np.repeat([[0.9, 0.1], [0.1, 0.9]], 32, axis=0)
    test = x[[0, -1]]
    result = predict(name, x, y, test, 17)
    assert result[0, 0] > 0.6 and result[1, 0] < 0.4
    partial = predict(name, x[:1], np.array([[0, 1, 0]]), test, 17)
    assert partial.shape == (2, 3) and (partial >= 0).all()
    _same(partial.sum(axis=1), np.ones(2))
    _same(partial[:, 0], partial[:, 2])


def test_capacity_pooling_and_duplicates() -> None:
    """均值模型看不到细胞间距，重复输入时集合网络退化为同容量均值网络。"""
    x, y, test = _data()
    repeated = x.mean(axis=1, keepdims=True).repeat(2, axis=1)
    same_test = test.mean(axis=1, keepdims=True).repeat(2, axis=1)
    for name in ("boost", "mean_mlp", "residual"):
        _same(predict(name, x, y[:44], test, 17), predict(name, repeated, y[:44], same_test, 17))
    plain = predict("mean_mlp", repeated, y[:44], same_test, 43)
    pooled = predict("deepsets", repeated, y[:44], same_test, 43)
    _same(plain, pooled)
    # 相同的均值下，非线性编码可让不同细胞对得到不同概率。
    pairs = np.repeat([[[-1.0], [1.0]], [[-3.0], [3.0]]], 32, axis=0)
    targets = np.repeat([[0.9, 0.1], [0.1, 0.9]], 32, axis=0)
    predictions = predict("deepsets", pairs, targets, pairs[[0, -1]], 17)
    assert abs(predictions[0, 0] - predictions[1, 0]) > 1e-8


def test_capacity_tree_constant_leaf() -> None:
    """样本数不足以分裂时，独立递推核对初始截距、残差、缩减和迭代。"""
    x, y, test = _data()
    model = Capacity("boost", 43).fit(x[:13], y[:13])
    assert model.cost_["leaves"] == 40
    logits = np.log((y[:13].sum(axis=0) + 0.25) / 14)
    for _ in range(40):
        probabilities = np.exp(logits) / np.exp(logits).sum()
        logits += 0.3 * (y[:13].mean(axis=0) - probabilities)
    expected = np.exp(logits) / np.exp(logits).sum()
    _same(model.predict_proba(test)[0], expected)


def _reference_loss(
    name: str, x: np.ndarray, y: np.ndarray, parameters: tuple[np.ndarray, ...]
) -> float:
    """逐克隆用标量目标算交叉熵与权重惩罚，不调用模型的前向或梯度代码。"""
    a, b, c, d, e, f = parameters
    losses = []
    for clone, target in zip(x, y, strict=True):
        hidden = sum(np.tanh(cell @ a + b) for cell in clone) / len(clone)
        second = np.tanh(hidden @ c + d)
        if name == "residual":
            second = second + hidden
        unscaled = np.exp(second @ e + f)
        losses.append(-target @ np.log(unscaled / sum(unscaled)))
    return float(np.mean(losses) + 0.005 * sum(np.sum(w**2) for w in (a, c, e)))


@pytest.mark.parametrize("name", ("residual", "mean_mlp", "deepsets"))
def test_capacity_gradients(name: str) -> None:
    """在每层非零参数处对每个权重和偏置独立作中心差分，覆盖共享编码和跳接。"""
    rng = np.random.default_rng(818)
    x = rng.normal(size=(5, 2 if name == "deepsets" else 1, 3))
    y = rng.dirichlet([1, 1, 2], size=5)
    params = tuple(
        rng.normal(scale=0.2, size=s) for s in [(3, 4), (4,), (4, 4), (4,), (4, 3), (3,)]
    )
    value, gradients = _loss_gradient(name, x, y, params)
    assert value == pytest.approx(_reference_loss(name, x, y, params), abs=1e-12, rel=0)
    step = 1e-6
    for block, gradient in zip(params, gradients, strict=True):
        numerical = np.empty_like(block)
        for pos in np.ndindex(block.shape):
            initial = block[pos]
            block[pos] = initial + step
            plus = _reference_loss(name, x, y, params)
            block[pos] = initial - step
            minus = _reference_loss(name, x, y, params)
            block[pos] = initial
            numerical[pos] = (plus - minus) / (2 * step)
        assert_allclose(gradient, numerical, atol=1e-7, rtol=1e-5)


def test_capacity_invalid_inputs() -> None:
    """拒绝错位、非有限、概率越界和未拟合等输入，不沿用上次拟合结果。"""
    x, y, test = _data()
    with pytest.raises(ValueError):
        Capacity("other", 17)
    for seed in (True, -1, 1.2):
        with pytest.raises(ValueError):
            Capacity("boost", seed)
    model = Capacity("mean_mlp", 17).fit(x, y[:44])
    for broken in (test[:, 0], test[:, :1], test[:, :, :6], test[:0], test * np.inf):
        with pytest.raises(ValueError):
            model.predict_proba(broken)
    for broken in (x[:0], x[:, :, :0], x[:, 0], x[:, :1], x * np.nan, x.astype(complex)):
        with pytest.raises(ValueError):
            model.fit(broken, y[:44])
    for broken_y in (y, y[:44, 0], y[:44, :1], y[:44] * np.nan, y[:44] * 2, -y[:44]):
        with pytest.raises(ValueError):
            model.fit(x, broken_y)
    with pytest.raises(RuntimeError):
        model.predict_proba(test)
