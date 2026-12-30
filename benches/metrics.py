"""对同一批留出预测补算概率损失、比例距离和主导类别排序，不参与模型选择。"""

from collections.abc import Mapping
from typing import Any

import numpy as np

from splitfate import Array, Result


def _interval(values: Array) -> dict[str, float]:
    """第一个数是实测结果，其后才是按主类分层的配对重抽。"""
    low, high = np.quantile(values[1:], [0.025, 0.975])
    return {"estimate": float(values[0]), "low": float(low), "high": float(high)}


def _macro_auc(labels: Array, prediction: Array, weights: Array, classes: Array) -> Array:
    """同分作为半次胜出。按分数排序后累积负例权重，一次处理全部重抽样本。"""
    total = np.zeros(len(weights))
    for j in classes:
        scores = prediction[:, j]
        order = np.argsort(scores, kind="stable")
        starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
        positive = labels[order] == j
        w = weights[:, order]
        pos = np.add.reduceat(w * positive, starts, axis=1)
        neg = np.add.reduceat(w * ~positive, starts, axis=1)
        wins = (pos * (neg.cumsum(axis=1) - neg / 2)).sum(axis=1)
        total += wins / (pos.sum(axis=1) * neg.sum(axis=1))
    return total / len(classes)


def peer_metrics(result: Result, seed: int, draws: int = 2000) -> dict[str, Any]:
    """仅从类别题的克隆明细取数。排序排除主类并列，所有方法共用相同标签和抽样次数。"""
    if not result.classes or not result.clones:
        raise ValueError("同行指标需要有逐克隆明细的类别题。")
    rows = sorted(result.clones, key=lambda row: row.clone)
    observed = np.array([np.mean(list(row.branches.values()), axis=0) for row in rows])
    forecasts = {
        name: np.array([row.forecasts[name] for row in rows]) for name in rows[0].forecasts
    }
    return prediction_metrics(result.classes, observed, forecasts, seed, draws)


def prediction_metrics(
    names: tuple[str, ...],
    observed: Array,
    forecasts: Mapping[str, Array],
    seed: int,
    draws: int = 2000,
) -> dict[str, Any]:
    """内存成绩与留存预测共用相同的配对排序，行按克隆编号排列，列按登记类别顺序。"""
    if (
        observed.ndim != 2
        or len(names) < 2
        or observed.shape[1] != len(names)
        or not len(observed)
        or not forecasts
        or draws < 1
    ):
        raise ValueError("同行指标需要完整类别、克隆、预测和重抽。")
    for y in (observed, *forecasts.values()):
        if (
            y.shape != observed.shape
            or not np.isfinite(y).all()
            or (y < 0).any()
            or (y > 1).any()
            or np.any(abs(y.sum(1) - 1) > 1e-10)
        ):
            raise ValueError("类别概率无效或与结局错位。")
    top = np.sort(observed, axis=1)
    unique = top[:, -1] - top[:, -2] > 1e-12
    labels = observed[unique].argmax(axis=1)
    counts = np.bincount(labels, minlength=len(names))
    classes = np.flatnonzero((counts > 0) & (counts < len(labels)))
    rng = np.random.default_rng(seed)
    weights = np.ones((draws + 1, len(labels)), dtype=int)
    for j in classes:
        group = np.flatnonzero(labels == j)
        choices = rng.choice(group, (draws, len(group)))
        weights[1:, group] = 0
        np.add.at(weights[1:], (np.arange(draws)[:, None], choices), 1)
    entries: dict[str, dict[str, Any]] = {}
    auc = {}
    for name, p in forecasts.items():
        # 对每一种可能的后代逐项计算损失，不用主得分倒推 Brier。
        errors = ((p[:, None, :] - np.eye(p.shape[1])) ** 2).sum(axis=2)
        entries[name] = {
            "brier": float(np.mean((errors * observed).sum(axis=1))),
            "tv": float(np.mean(np.abs(p - observed).sum(axis=1) / 2)),
            "macro_auc": None,
            "versus_walk": None,
        }
        if len(classes):
            auc[name] = _macro_auc(labels, p[unique], weights, classes)
            entries[name]["macro_auc"] = _interval(auc[name])
    if "walk" in auc:
        for name, values in auc.items():
            entries[name]["versus_walk"] = _interval(values - auc["walk"])
    return {
        "clones": len(observed),
        "ties": int((~unique).sum()),
        "ranked": len(labels),
        "positives": dict(zip(names, counts.tolist(), strict=True)),
        "auc_classes": [names[j] for j in classes],
        "draws": draws,
        "seed": seed,
        "entries": entries,
    }
