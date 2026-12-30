"""以单支训练、双支留出检验分差，并直接分解同孔配对和按记录加权的影响。"""

import warnings
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from benches.cohort import Cohort
from benches.reliability import (
    audit,
    directional,
    disagreement,
    draw_weights,
    e_value,
    interval,
    lower_limit,
    residuals,
    total_variation_scale,
)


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


def fixed_holdout(c: Cohort) -> dict[str, np.ndarray]:
    """双支全部留出，只用单支训练逻辑回归和常数预测。"""
    if min(c.paired.sum(), (~c.paired).sum()) < 50:
        raise ValueError("至少需要 50 个有早期观测的单支及 50 个双支克隆。")
    x = np.array([v.mean(0) for v in c.xs])
    y = c.targets[~c.paired]
    return {
        "logistic": clone_fit(x[~c.paired], y, x[c.paired]),
        "constant": np.tile(y.mean(0), (int(c.paired.sum()), 1)),
    }


def heldout(c: Cohort, forecasts: dict[str, np.ndarray], comparisons: int = 3) -> dict[str, Any]:
    """固定预测在独立评估克隆上的敏感阈值和方向反证，两个检验族分别校正。"""
    p = c.proportions()
    stats = audit(p, forecasts, 0)
    f = forecasts["logistic"]
    n, loss = residuals(p, f)
    alpha = 0.05 / comparisons
    stats["evidence"] = {
        "alpha": alpha,
        "lower": lower_limit(n, loss, alpha),
        "at_zero": e_value(n, loss, 0.0),
        "directional": directional(p, f, 7335),
    }
    return stats


def band(v: np.ndarray, valid: np.ndarray, comparisons: int) -> dict[str, Any]:
    """以预设比较数等分双侧错误预算，另保留原 95% 区间。"""
    raw = interval(v, valid)
    if raw is None:
        raise ValueError("没有可报告的效应。")
    alpha = 0.05 / comparisons
    keep = v[1:][valid[1:]]
    lo, hi = np.quantile(keep, [alpha / 2, 1 - alpha / 2]) if len(keep) else (None, None)
    return {**raw, "alpha": alpha, "family_low": lo, "family_high": hi}


def _rates(c: Cohort) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """同时求真实异孔与混合取样的不一致率，用孔内配对分解逐克隆核查。"""
    p = c.proportions()
    y = c.counts.sum(1)
    sizes = c.counts.sum(2).astype(float)
    m = sizes.sum(1)
    pooled = y / m[:, None]
    cross = disagreement(p[:, 0], p[:, 1])
    mixed = disagreement(pooled, pooled) * m / (m - 1)
    same = disagreement(p.reshape(-1, len(c.classes)), p.reshape(-1, len(c.classes))).reshape(-1, 2)
    terms = (sizes * (sizes - 1) * cross[:, None] - sizes**2 * same).sum(1) / (m * (m - 1))
    if np.max(abs(cross - mixed - terms)) > 1e-10:
        raise ValueError("分孔抽样与孔内枚举不符。")
    return p.mean(1), pooled, cross, mixed


def pairing(c: Cohort, seed: int, comparisons: int) -> dict[str, Any]:
    """主效应只看分孔和计数，同分母比较不同配对规则，另列两个数量对照。"""
    z, _, d, mixed = _rates(c)
    w = draw_weights(len(z), seed)
    t = total_variation_scale(z, w)
    keep = t > 0
    effect = w @ (d - mixed) / np.where(keep, t, 1)
    sizes = c.counts.sum(2)
    one = (sizes == 1).all(1)
    if np.any(d[one] != mixed[one]):
        raise ValueError("两孔各一条记录时混合与分孔应完全相同。")
    mask = (sizes[:, 0] == sizes[:, 1]) & (sizes[:, 0] >= 2)
    balanced = {"n": int(mask.sum())}
    if mask.sum() >= 20 and (z[mask].sum(0) > 0).sum() >= 2:
        wb = draw_weights(int(mask.sum()), seed)
        tb = total_variation_scale(z[mask], wb)
        balanced["pairing"] = band(
            wb @ (d - mixed)[mask] / np.where(tb > 0, tb, 1), tb > 0, comparisons
        )
    return {
        "n": len(z),
        "one_each": int(one.sum()),
        "balanced": balanced,
        "pairing": band(effect, keep, comparisons),
        "D": interval(w @ d, keep),
        "mixed_D": interval(w @ mixed, keep),
    }


def pooling(c: Cohort, f: np.ndarray, seed: int, comparisons: int) -> dict[str, Any]:
    """用同一张预测表拆分换目标权重和换分母的附加影响。"""
    result = pairing(c, seed, comparisons)
    z, pooled, d, mixed = _rates(c)
    n, _ = residuals(c.proportions(), f)
    w = draw_weights(len(z), seed)
    t = total_variation_scale(z, w)
    tw = total_variation_scale(pooled, w)
    keep = (t > 0) & (tw > 0)
    if not np.array_equal(t > 0, tw > 0):
        raise ValueError("换权重不应改变有效重抽的集合。")
    t, tw = np.where(keep, t, 1), np.where(keep, tw, 1)
    change = -2 * (f * (pooled - z)).sum(1)
    delta = d - mixed + change
    # 分别相减以保持完全不变的样本上净差恰为零。
    alt = w @ (n + delta) / tw
    actual = w @ n / t
    result.update(
        {
            "weight": interval(w @ change / t, keep),
            "same_scale": interval(w @ delta / t, keep),
            "net": interval(alt - actual, keep),
            "mixed_gap": interval(alt, keep),
            "gap": interval(actual, keep),
            "mixed_T": interval(tw, keep),
            "T": interval(t, keep),
        }
    )
    return result
