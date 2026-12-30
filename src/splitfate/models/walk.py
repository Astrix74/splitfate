"""在早期和无条码晚期细胞之间建图，用随机游走给出逐细胞的命运概率。"""

import numpy as np
from scipy.sparse import csr_array, eye_array  # type: ignore[import-untyped]
from sklearn.neighbors import NearestNeighbors  # type: ignore[import-untyped]

from ..types import Array

_NEIGHBORS = 30
# 每步以这个概率按全图终点比例直接选定结局，让走不到终点的连通分量也有解。
_JUMP = 1e-6


def _neighbors(points: Array) -> tuple[Array, Array]:
    """分块搜索精确近邻，排除自己。第 30 名并列时按已经排好的细胞次序取舍。"""
    # 所有维度统一换单位，避免平方溢出或下溢。原点移到数据中心，减少内积相减时的精度损失。
    points = np.ldexp(points, -np.frexp(np.abs(points).max())[1])
    points -= (points.min(axis=0) + points.max(axis=0)) / 2
    k = min(_NEIGHBORS, len(points) - 1)
    search = NearestNeighbors(n_neighbors=min(k + 1, len(points) - 1), algorithm="brute")
    distances, indices = search.fit(points).kneighbors()
    # 并行搜索可能按不同次序遇到等距点。多查一个邻居，复核可能并列的行。
    if distances.shape[1] > k:
        # 暴力查找用两端平方范数减内积。界内无法可靠区分第 k 与 k+1 名，
        # 用最大平方范数和维度给两次内积估计保守舍入界，再按坐标差复查。
        bound = (
            16
            * np.finfo(float).eps
            * (points.shape[1] + 2)
            * np.einsum("ij,ij->i", points, points).max()
        )
        for i in np.flatnonzero(distances[:, k] ** 2 - distances[:, k - 1] ** 2 <= bound):
            delta = points - points[i]
            squared = np.einsum("ij,ij->i", delta, delta)
            squared[i] = np.inf
            indices[i, :k] = squared.argsort(kind="stable")[:k]
    indices = indices[:, :k]
    # 用坐标差重算边长，避免两点的内积相消，把完全重复的细胞算成一小段非零距离。
    for first in range(0, len(points), 1024):
        rows = slice(first, first + 1024)
        delta = points[indices[rows]] - points[rows, None]
        distances[rows, :k] = np.sqrt(np.einsum("ijk,ijk->ij", delta, delta))
    return indices, distances[:, :k]


def _graph(points: Array, counts: Array) -> csr_array:
    """每个位置只查一次近邻。返回两位置间任意两个不同细胞的平均边权，对角线表示同位置的同伴。"""
    n = len(points)
    if n == 1:
        p = min(1.0, _NEIGHBORS / (counts[0] - 1))
        return csr_array([[2 * p - p * p]])
    indices, distances = _neighbors(points)
    repeated = counts.max() > 1
    if repeated:
        # 先给同位置的其他细胞留名额。不同位置等距时按坐标次序，同一位置的细胞平分。
        order = np.lexsort((indices, distances))
        indices = np.take_along_axis(indices, order, axis=1)
        distances = np.take_along_axis(distances, order, axis=1)
        sizes = counts[indices]
        left = _NEIGHBORS + 1 - counts[:, None] - sizes.cumsum(axis=1) + sizes
        fraction = np.clip(left / sizes, 0, 1)
        scale = np.where(fraction > 0, distances, 0).max(axis=1)
    else:
        scale = distances.max(axis=1)
    widths = scale[:, None] * scale[indices]
    # 有 30 个重复邻居时尺度为零，重合的点之间权重仍为 1，其他边的权重趋于 0。
    exponent = np.where(distances == 0, 0.0, -np.inf)
    np.divide(-(distances**2), widths, out=exponent, where=widths > 0)
    offsets = np.arange(n + 1) * indices.shape[1]
    # 稀疏运算可能就地重排下标。保留近邻顺序，让选中概率仍然对齐原来的邻居。
    edges = csr_array((np.exp(exponent).ravel(), indices.flatten(), offsets), shape=(n, n))
    weights = edges.maximum(edges.T)
    if repeated:
        # 两端分别独立抽签。两边都选中也只连一条边。
        chosen = csr_array((fraction.ravel(), indices.ravel(), offsets), shape=(n, n))
        weights = weights.multiply(chosen + chosen.T - chosen.multiply(chosen.T))
        p = np.minimum(1, _NEIGHBORS / np.maximum(counts - 1, 1))
        weights.setdiag(2 * p - p * p)
    weights.sort_indices()
    return weights


def _solve(system: csr_array, rhs: Array) -> Array:
    """用共轭梯度法同时解各类方程。每列从零开始，残差的二范数降到初值的 1e-12 时停止。"""
    # 一次稀疏乘法处理所有类别。逐列内积固定累加顺序，不受多线程向量库的影响。
    result = np.zeros_like(rhs)
    residual = rhs.copy()
    direction = rhs.copy()
    norm2 = np.einsum("ij,ij->j", residual, residual)
    threshold = norm2 * 1e-24
    # 归一化后特征值在 [跳转概率, 2] 内。上限留足最差条件数下的迭代次数。
    for _ in range(30_000):
        active = norm2 > threshold
        if not active.any():
            return result
        product = system @ direction
        step = np.zeros_like(norm2)
        step[active] = norm2[active] / np.einsum("ij,ij->j", direction, product)[active]
        result += step * direction
        residual -= step * product
        updated = np.einsum("ij,ij->j", residual, residual)
        ratio = np.zeros_like(norm2)
        ratio[active] = updated[active] / norm2[active]
        direction = residual + ratio * direction
        norm2 = updated
    raise RuntimeError("随机游走方程没有收敛。The random walk solver did not converge.")


def fate_probabilities(
    features: Array, start: Array, terminal: Array, outcome: Array, classes: tuple[str, ...]
) -> Array:
    """调用方只传全部早期和无条码晚期细胞，带条码的晚期细胞不得传入，连特征也要排除。
    晚期类别为 −1 的细胞只供经过。按 start 原序返回各类概率，克隆平均和校准由判卷方完成。
    """
    if not len(start):
        return np.empty((0, len(classes)))
    labels = np.full(len(features), -1)
    labels[terminal] = outcome
    if not (labels >= 0).any():
        raise ValueError(
            "随机游走没有可用终点，请检查无条码晚期细胞的类型。"
            "No terminal cells for the walk. Check the types of unbarcoded late cells."
        )

    # 同位置的非终点共享一个未知量。终点也只保留一个节点，命中时按该位置的类型比例分配。
    order = np.lexsort((labels >= 0, *features.T[::-1]))
    points = np.asarray(features[order], dtype=float)
    labels = labels[order]
    moved = np.any(points[1:] != points[:-1], axis=1)
    sites = np.r_[0, np.flatnonzero(moved) + 1]
    counts = np.diff(np.r_[sites, len(points)])
    fixed = labels >= 0
    first = np.r_[0, np.flatnonzero(moved | (fixed[1:] != fixed[:-1])) + 1]
    sizes = np.diff(np.r_[first, len(points)])
    absorbing = fixed[first]
    transient = ~absorbing
    targets = np.eye(len(classes))[labels[fixed]]
    prior = targets.mean(axis=0)
    weights = _graph(points[sites], counts)
    if len(sites) < len(points):
        ends = sizes[absorbing]
        targets = np.add.reduceat(targets, np.r_[0, ends.cumsum()[:-1]], axis=0) / ends[:, None]
        # 节点间的总边权按两边的细胞数相乘。同一节点有 m(m−1) 对有序细胞，不能连自己。
        location = np.searchsorted(sites, first, side="right") - 1
        weights = weights[location][:, location]
        diagonal = weights.diagonal() * sizes * (sizes - 1)
        weights.data *= sizes[weights.indices] * np.repeat(sizes, np.diff(weights.indptr))
        weights.setdiag(diagonal)
    rows = weights[transient]
    degree = np.asarray(rows.sum(axis=1)).ravel()
    # 求相对总体比例的偏差。没有通向终点的边时右端为零，解自然回到总体比例。
    # 将偏差乘以根号度数作未知量，原方程就变成对称正定方程，可用共轭梯度法。
    scale = 1 / np.sqrt(np.where(degree > 0, degree, 1))
    edges = rows[:, transient]
    edges.data *= (scale[edges.indices] * np.repeat(scale, np.diff(edges.indptr))) * (1 - _JUMP)
    system = eye_array(len(scale), format="csr") - edges
    rhs = (1 - _JUMP) * scale[:, None] * (rows[:, absorbing] @ (targets - prior))
    probabilities = np.empty((len(first), len(classes)))
    probabilities[absorbing] = targets
    probabilities[transient] = prior + scale[:, None] * _solve(system, rhs)
    # 只消除求解时的舍入误差，避免极小负数进入后续取对数的校准步骤。
    np.maximum(probabilities, 0, out=probabilities)
    probabilities /= probabilities.sum(axis=1, keepdims=True)

    predictions: Array = probabilities[
        np.repeat(np.arange(len(first)), sizes)[order.argsort()[start]]
    ]
    return predictions
