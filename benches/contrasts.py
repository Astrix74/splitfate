"""姐妹细胞研究共用的训练折缩放、逻辑回归和多重比较区间。"""

import warnings
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from benches.reliability import interval


def shared(train, test, weights=None):
    """各列减训练均值，除以各列方差均值的平方根。逐细胞训练时按克隆等权。"""
    if weights is None:
        mean = train.mean(0)
        scale = np.sqrt(np.mean((train - mean) ** 2)) or 1.0
    else:
        mean = np.average(train, axis=0, weights=weights)
        variance = np.average((train - mean) ** 2, axis=0, weights=weights)
        scale = np.sqrt(variance.mean()) or 1.0
    return (train - mean) / scale, (test - mean) / scale


def clone_fit(
    train: np.ndarray,
    y: np.ndarray,
    test: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    alpha: float = 100,
    standardize: bool = True,
) -> np.ndarray:
    """按软标签展开非零质量。默认逐维标准化；已在训练折内共用尺度的输入保持原样。"""
    if (
        train.ndim != 2
        or test.ndim != 2
        or y.ndim != 2
        or len(y) != len(train)
        or train.shape[1] != test.shape[1]
        or not len(test)
        or not len(train)
        or not np.isfinite(y).all()
        or (y < 0).any()
        or (y > 1).any()
        or np.any(abs(y.sum(1) - 1) > 1e-10)
        or y.shape[1] < 2
        or not np.isfinite(train).all()
        or not np.isfinite(test).all()
    ):
        raise ValueError("克隆观测、训练比例和测试特征必须完整且对齐。")
    if weights is None:
        weights = np.ones(len(train))
    if (
        weights.shape != (len(train),)
        or not np.isfinite(weights).all()
        or (weights < 0).any()
        or not np.any(weights > 0)
    ):
        raise ValueError("每个训练克隆需要合法的重抽权重。")
    use = weights > 0
    train, weights, y = train[use], weights[use], y[use]
    if standardize:
        scaler = StandardScaler().fit(train, sample_weight=weights)
        train, test = scaler.transform(train), scaler.transform(test)
    i, j = y.nonzero()
    classes = np.unique(j)
    out = np.zeros((len(test), y.shape[1]))
    if len(classes) == 1:
        out[:, classes] = 1
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        fit = LogisticRegression(alpha=alpha, max_iter=1000).fit(
            train[i], j, sample_weight=y[i, j] * weights[i]
        )
    out[:, fit.classes_] = fit.predict_proba(test)
    return out


def band(v: np.ndarray, valid: np.ndarray, comparisons: int) -> dict[str, Any]:
    """以预设比较数等分双侧错误预算，另保留原 95% 区间。"""
    raw = interval(v, valid)
    if raw is None:
        raise ValueError("没有可报告的效应。")
    alpha = 0.05 / comparisons
    keep = v[1:][valid[1:]]
    lo, hi = np.quantile(keep, [alpha / 2, 1 - alpha / 2]) if len(keep) else (None, None)
    return {**raw, "alpha": alpha, "family_low": lo, "family_high": hi}
