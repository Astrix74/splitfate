"""按克隆配对重抽，为每次抽样计算异类概率、总变异和区间。"""

from typing import Any

import numpy as np


def disagreement(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """累加所有异类对的两个方向，避免对主类概率作差吞掉稀有类。"""
    left = np.cumsum(x[:, :-1], axis=1)
    right = np.cumsum(y[:, :-1], axis=1)
    return (x[:, 1:] * right + y[:, 1:] * left).sum(1)


def draw_weights(n: int, seed: int, draws: int = 2000) -> np.ndarray:
    """第零行保存原样本，此后每行对应一次有放回的克隆等权重抽。"""
    rng = np.random.default_rng(seed)
    w = np.ones((draws + 1, n))
    for start in range(0, draws, 128):
        batch = w[start + 1 : min(start + 128, draws) + 1]
        ids = rng.integers(n, size=batch.shape)
        ids += n * np.arange(len(ids))[:, None]
        batch[:] = np.bincount(ids.ravel(), minlength=batch.size).reshape(batch.shape)
    return w / n


def total_variation_scale(z: np.ndarray, w: np.ndarray) -> np.ndarray:
    """以有序异克隆配对为参照，从每次抽样恢复单后代总变异 T。"""
    n = len(z)
    marginal = w @ z
    diversity = disagreement(marginal, marginal)
    within = w @ disagreement(z, z)
    t = diversity + (diversity - within) / (n - 1)
    # 某次重抽可能只剩同一个纯类别，不能让矩阵乘法的正舍入尾差充当变异。
    t[(marginal > 0).sum(1) < 2] = 0
    if t[0] <= 0 or not np.isfinite(t[0]):
        raise ValueError("没有可估计的总变异。")
    return t


def interval(values: np.ndarray, valid: np.ndarray) -> dict[str, Any] | None:
    """以原样本作点估计，按有效重抽数明确报告百分位范围和标准误。"""
    if not valid[0] or not np.isfinite(values[0]):
        return None
    x = values[1:][valid[1:]]
    if not np.isfinite(x).all():
        raise ValueError("重抽结果超出可估计范围。")
    lo, hi = np.quantile(x, [0.025, 0.975]) if len(x) else (None, None)
    return {
        "estimate": float(values[0]),
        "low": lo,
        "high": hi,
        "valid": len(x),
        "se": float(np.std(x, ddof=1)) if len(x) > 1 else None,
    }
