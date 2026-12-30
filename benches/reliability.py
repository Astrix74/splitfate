"""把两孔比例和留出概率变成可配对的误差、相关性敏感阈值和独立评估检验。"""

from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.special import logsumexp

# 预先固定的十二档赌注，最大只用合法范围的一半，避免任一对数因子为零。
_BETS = 2.0 ** (-np.arange(1, 13))
_SENSITIVITY = (0.0, 0.05, 0.1, 0.2, 0.4)


def _validate(p: np.ndarray, forecasts: Mapping[str, np.ndarray]) -> None:
    """在分孔和模型共用的统计入口拒绝缺答、无效概率和错位。"""
    if p.ndim != 3 or p.shape[1] != 2 or len(p) < 2 or p.shape[2] < 2 or not forecasts:
        raise ValueError("需要至少两个克隆、两孔、两类和完整的答卷。")
    if any(x.shape != p[:, 0].shape for x in forecasts.values()):
        raise ValueError("答卷的克隆与类别必须逐行对齐。")
    for a in (p, *forecasts.values()):
        if (
            not np.isfinite(a).all()
            or (a < 0).any()
            or (a > 1).any()
            or np.any(abs(a.sum(-1) - 1) > 1e-10)
        ):
            raise ValueError("分支和预测必须是完整的概率向量。")
        if np.any((a > 0) & (a < np.finfo(float).tiny)):
            raise ValueError("概率小到汇总时可能下溢。")


def disagreement(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """累加所有异类对的两个方向，避免对主类概率作差吞掉稀有类。"""
    left = np.cumsum(x[:, :-1], axis=1)
    right = np.cumsum(y[:, :-1], axis=1)
    return (x[:, 1:] * right + y[:, 1:] * left).sum(1)


def residuals(p: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回每个克隆的跨孔残差内积 N 和单后代概率损失 L，恒有 N = L − D。"""
    _validate(p, {"f": f})
    first, second = p[:, 0] - f, p[:, 1] - f
    n = (first * second).sum(1)
    z = p.mean(1)
    loss = ((f - z) ** 2).sum(1) + disagreement(z, z)
    return n, loss


def _mix(increments: np.ndarray) -> float:
    """对数域计算十二项证据的均值，极大值保守截在 exp(700) 防止溢出。"""
    increments = np.asarray(increments)
    if increments.ndim != 1 or increments.size == 0 or not np.isfinite(increments).all():
        raise ValueError("检验需要有限的逐克隆证据。")
    if increments.min() < -1 - 1e-9:
        raise ValueError("检验量越过非负因子的理论边界。")
    logs = np.log1p(_BETS[:, None] * increments).sum(1)
    return float(np.exp(min(logsumexp(logs) - np.log(len(logs)), 700.0)))


def e_value(n: np.ndarray, loss: np.ndarray, bound: float) -> float:
    """已固定模型和独立评估克隆下检验 E[N] ≤ bound E[L]。"""
    if not 0 <= bound <= 1 or n.shape != loss.shape or (loss < 0).any():
        raise ValueError("阈值须在 0 到 1 之间，损失非负且与分差配对。")
    return _mix(2 * (n - bound * loss) / (1 + bound))


def lower_limit(n: np.ndarray, loss: np.ndarray, alpha: float) -> float | None:
    """反演单侧检验，零处证据不足或平均模型损失为零时不报正下界。"""
    if not 0 < alpha < 1:
        raise ValueError("显著性水平必须在 0 和 1 之间。")
    if e_value(n, loss, 0) < 1 / alpha or loss.mean() == 0:
        return None
    low, high = 0.0, 1.0
    for _ in range(50):
        mid = (low + high) / 2
        if e_value(n, loss, mid) >= 1 / alpha:
            low = mid
        else:
            high = mid
    return low


def directional(p: np.ndarray, f: np.ndarray, seed: int) -> dict[str, Any]:
    """各用一半数据选最弱方向，只在另一半检验，再平均两个方向的 e 值。"""
    _validate(p, {"f": f})
    if len(p) < 4:
        raise ValueError("两个半样本各需至少两个克隆。")
    x, y = p[:, 0] - f, p[:, 1] - f
    a, b = np.array_split(np.random.default_rng(seed).permutation(len(p)), 2)
    evidence, means, axes = [], [], []
    for choose, test in ((a, b), (b, a)):
        m = x[choose].T @ y[choose]
        v = np.linalg.eigh(m + m.T)[1][:, 0]
        # 平凡方向在单纯形上恒为零。退化时改用预设的第一个类别。
        if np.ptp(v) < 1e-8:
            v = np.eye(p.shape[2])[0]
        v = (v - v.min()) / np.ptp(v)
        values = (x[test] @ v) * (y[test] @ v)
        evidence.append(_mix(-values))
        means.append(float(values.mean()))
        axes.append(v.tolist())
    return {"e": float(np.mean(evidence)), "halves": evidence, "test_means": means, "axes": axes}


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


def audit(p: np.ndarray, forecasts: Mapping[str, np.ndarray], seed: int) -> dict[str, Any]:
    """同一批克隆和重抽，给出分孔、所有方法、配对分差和假设敏感性。"""
    _validate(p, forecasts)
    if "logistic" not in forecasts:
        raise ValueError("需有固定的 logistic 参照。")
    z = p.mean(1)
    w = draw_weights(len(p), seed)
    total = total_variation_scale(z, w)
    keep = total > 0
    t = np.where(keep, total, 1.0)
    d = w @ disagreement(p[:, 0], p[:, 1])
    r = 1 - d / t
    u = 1 - w @ disagreement(z, z) / t
    result: dict[str, Any] = {
        "n": len(p),
        "T": interval(t, keep),
        "R": interval(r, keep),
        "U": interval(u, keep),
        "D": interval(d, keep),
        "U_minus_R": interval(u - r, keep),
        "models": {},
    }
    base = w @ residuals(p, forecasts["logistic"])[1]
    for name, f in forecasts.items():
        n, loss = residuals(p, f)
        n, loss = w @ n, w @ loss
        score = 1 - loss / t
        valid = keep & (loss > 0)
        threshold = n / np.where(valid, loss, 1)
        model = {
            "score": interval(score, keep),
            "loss": interval(loss, keep),
            "gap": interval(n / t, keep),
            "threshold": interval(threshold, valid),
            "versus_logistic": interval((base - loss) / t, keep),
            "sensitivity": {},
            "exceeds_upper": bool(score[0] > u[0] + 1e-10),
        }
        for b in _SENSITIVITY:
            raw = (r - b) / (1 - b) - score
            model["sensitivity"][f"{b:.2f}"] = interval(np.maximum(0.0, raw), keep)
        result["models"][name] = model
    return result
