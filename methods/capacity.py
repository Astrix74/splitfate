"""对每折允许的早期细胞训练固定容量的克隆级预测器，输出全部类别的概率。"""

import numpy as np
from scipy.special import log_softmax, softmax
from sklearn.tree import DecisionTreeRegressor

METHODS = ("boost", "residual", "deepsets", "mean_mlp")
# 四个候选均无搜索和早停。具体设定和方法来源见 docs/research/capacity.md。
_TREES, _SHRINKAGE = 40, 0.3
_WIDTH, _STEPS, _RATE, _RIDGE = 16, 80, 0.01, 0.01
# 每一层都依次给出权重和偏置，便于训练更新和逐参数独立差分。
type _Parameters = tuple[np.ndarray, ...]


def _features(values: np.ndarray) -> np.ndarray:
    """在训练或预测入口确认每个克隆只给出两条有限实数观测。"""
    x = np.asarray(values)
    if x.ndim != 3 or x.shape[1] != 2 or 0 in x.shape or x.dtype.kind not in "fiu":
        raise ValueError("请为每个克隆提供两条实数观测，形状为克隆数 × 2 × 特征数。")
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("特征必须全部为有限数。")
    return x


def _targets(values: np.ndarray, n: int) -> np.ndarray:
    """校验训练概率并消除行和的浮点偏差，使每个克隆的损失权重相同。"""
    y = np.asarray(values)
    if y.ndim != 2 or y.shape[0] != n or y.shape[1] < 2 or y.dtype.kind not in "fiu":
        raise ValueError("每个训练克隆应有一行至少含两个类别的结局概率。")
    y = np.asarray(y, dtype=np.float64)
    if not np.isfinite(y).all() or np.any((y < 0) | (y > 1)):
        raise ValueError("训练概率须为 0 到 1 之间的有限数。")
    # 先排序求和，置换类别列时也按同一顺序累加。
    totals = np.sort(y, axis=1).sum(axis=1, keepdims=True)
    if np.any(np.abs(totals - 1) > 1e-10):
        raise ValueError("每个训练克隆的结局概率之和应为 1。")
    return y / totals


def _training_scale(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """仅由训练克隆的均值求共同尺度和特征顺序，均值模型不得借此读取细胞差异。"""
    ordered = np.sort(x.mean(axis=1), axis=0)
    center, scale = ordered.mean(axis=0), ordered.std(axis=0)
    # 同一个小数重复相加也有舍入误差，先按首尾判断是否确实没有变化。
    fixed = ordered[0] == ordered[-1]
    center[fixed], scale[fixed] = ordered[0, fixed], 1.0
    columns = np.lexsort((ordered - center) / scale)
    return center, scale, columns


def _canonical_order(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """在训练折固定细胞、克隆和类别顺序，防止行序扰动树分裂或梯度累加。"""
    if x.shape[1] == 2:
        # 找每对细胞首个不同的特征，字典序较小的细胞放在前面。
        first = np.argmax(x[:, 0] != x[:, 1], axis=1)
        index = np.arange(len(x))
        flip = x[index, 0, first] > x[index, 1, first]
        x[flip] = x[flip, ::-1]
    rows = np.lexsort(np.column_stack((x.reshape(len(x), -1), y)).T[::-1])
    ordered = y[rows]
    classes = np.lexsort(ordered[::-1])
    return x[rows], ordered[:, classes], np.argsort(classes)


def _boost(
    x: np.ndarray, y: np.ndarray, bias: np.ndarray, rng: np.random.Generator
) -> list[DecisionTreeRegressor]:
    """逐步拟合交叉熵的负梯度，每步让所有类别共享一棵浅树。"""
    trees = []
    logits = np.tile(bias, (len(x), 1))
    for _ in range(_TREES):
        tree = DecisionTreeRegressor(
            max_depth=2, min_samples_leaf=8, random_state=int(rng.integers(2**31))
        )
        tree.fit(x, y - softmax(logits, axis=1))
        logits += _SHRINKAGE * tree.predict(x)
        trees.append(tree)
    return trees


def _forward(name: str, x: np.ndarray, params: _Parameters) -> _Parameters:
    """第一层逐观测共享编码，再平均。均值模型在进入本步前已合并成单条观测。"""
    w1, b1, w2, b2, w3, b3 = params
    # 把克隆和观测合成矩阵的一维，一次完成所有细胞的乘法。
    encoded = np.tanh(x.reshape(-1, x.shape[2]) @ w1 + b1).reshape(*x.shape[:2], -1)
    pooled = encoded.mean(axis=1)
    second = np.tanh(pooled @ w2 + b2)
    head = pooled + second if name == "residual" else second
    return encoded, pooled, second, head, head @ w3 + b3


def _loss_gradient(
    name: str, x: np.ndarray, y: np.ndarray, params: _Parameters
) -> tuple[float, _Parameters]:
    """对全批平均软标签交叉熵和权重惩罚求导，按参数原顺序返回。"""
    w1, _, w2, _, w3, _ = params
    encoded, pooled, second, head, logits = _forward(name, x, params)
    logp = log_softmax(logits, axis=1)
    penalty = 0.5 * _RIDGE * sum(np.sum(w * w) for w in (w1, w2, w3))
    loss = -np.sum(y * logp) / len(x) + penalty
    delta = (np.exp(logp) - y) / len(x)
    d_head = delta @ w3.T
    d_second = d_head * (1 - second**2)
    d_pool = d_second @ w2.T
    if name == "residual":
        d_pool += d_head
    # 池化把每个克隆的梯度等分给它的观测，更新共享权重时再求和。
    d_first = (d_pool[:, None, :] * (1 - encoded**2) / x.shape[1]).reshape(-1, w1.shape[1])
    return float(loss), (
        x.reshape(-1, x.shape[2]).T @ d_first + _RIDGE * w1,
        d_first.sum(axis=0),
        pooled.T @ d_second + _RIDGE * w2,
        d_second.sum(axis=0),
        head.T @ delta + _RIDGE * w3,
        delta.sum(axis=0),
    )


def _glorot(rng: np.random.Generator, inputs: int) -> np.ndarray:
    """按相邻层宽度初始化隐藏权重，三个网络使用完全相同的随机序列。"""
    limit = np.sqrt(6 / (inputs + _WIDTH))
    return rng.uniform(-limit, limit, size=(inputs, _WIDTH))


def _network(
    name: str, x: np.ndarray, y: np.ndarray, bias: np.ndarray, rng: np.random.Generator
) -> _Parameters:
    """从共同截距出发，用固定步数的全批 Adam 拟合等参数量网络。"""
    params = (
        _glorot(rng, x.shape[2]),
        # 非零偏置防止相反的两个细胞经 tanh 后恒等抵消。
        np.full(_WIDTH, 0.1),
        _glorot(rng, _WIDTH),
        np.zeros(_WIDTH),
        np.zeros((_WIDTH, y.shape[1])),
        bias.copy(),
    )
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    for step in range(1, _STEPS + 1):
        loss, gradients = _loss_gradient(name, x, y, params)
        if not np.isfinite(loss):
            raise FloatingPointError("网络损失非有限，停止当前候选。")
        for p, g, m, v in zip(params, gradients, first, second, strict=True):
            m[:] = 0.9 * m + 0.1 * g
            v[:] = 0.999 * v + 0.001 * g**2
            p -= _RATE * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
    return params


class Capacity:
    """单折候选模型，只保留训练折得到的变换、模型参数和成本清单。"""

    def __init__(self, name: str, seed: int) -> None:
        """检查方法和随机种子，每次重新拟合都从同一初值开始。"""
        if name not in METHODS:
            raise ValueError(f"候选方法应为 {METHODS} 之一。")
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
            raise ValueError("训练种子应为非负整数。")
        self.name, self.seed = name, int(seed)
        self.cost_: dict[str, int] = {}
        self._fitted = False

    def _transform(self, x: np.ndarray) -> np.ndarray:
        """沿用训练变换，只有集合模型保留同克隆两条观测的差异。"""
        if x.shape[2] != len(self._center):
            raise ValueError("训练和预测特征数不相同。")
        observed = x if self.name == "deepsets" else x.mean(axis=1, keepdims=True)
        return ((observed - self._center) / self._scale)[:, :, self._columns]

    def fit(self, train_x: np.ndarray, train_y: np.ndarray) -> "Capacity":
        """每个克隆一票。重新训练出错时旧模型不得继续提交预测。"""
        self._fitted = False
        self.cost_ = {}
        x = _features(train_x)
        y = _targets(train_y, len(x))
        rng = np.random.default_rng(self.seed)
        n, k = y.shape
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            self._center, self._scale, self._columns = _training_scale(x)
            inputs, y, self._restore = _canonical_order(self._transform(x), y)
            self._bias = np.log((y.sum(axis=0) + 1 / k) / (n + 1))
            cost = {"n_train": n, "n_features": x.shape[2], "n_classes": k}
            if self.name == "boost":
                self._trees = _boost(inputs[:, 0], y, self._bias, rng)
                cost.update(
                    iterations=_TREES,
                    trees=len(self._trees),
                    nodes=sum(int(t.tree_.node_count) for t in self._trees),
                    leaves=sum(int(t.get_n_leaves()) for t in self._trees),
                )
            else:
                self._params = _network(self.name, inputs, y, self._bias, rng)
                cost.update(iterations=_STEPS, parameters=sum(p.size for p in self._params))
        self.cost_ = cost
        self._fitted = True
        return self

    def predict_proba(self, test_x: np.ndarray) -> np.ndarray:
        """按测试克隆独立预测，输出列还原为调用者给定的类别次序。"""
        if not self._fitted:
            raise RuntimeError("请先成功拟合模型。")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            inputs = self._transform(_features(test_x))
            if self.name == "boost":
                logits = np.tile(self._bias, (len(inputs), 1))
                for tree in self._trees:
                    logits += _SHRINKAGE * tree.predict(inputs[:, 0])
            else:
                logits = _forward(self.name, inputs, self._params)[-1]
            probabilities = softmax(logits, axis=1)
        if not np.isfinite(probabilities).all():
            raise FloatingPointError("留出预测非有限，停止当前候选。")
        return probabilities[:, self._restore]


def predict(
    name: str, train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, seed: int
) -> np.ndarray:
    """给研究分折循环的入口，只接触训练答案，并按留出克隆的输入顺序返回概率。"""
    return Capacity(name, seed).fit(train_x, train_y).predict_proba(test_x)
