"""为两套培养实验从表达量建立同尺度的主成分坐标，拟合只使用指定的无条码细胞。"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csc_array  # type: ignore[import-untyped]
from sklearn.decomposition import PCA  # type: ignore[import-untyped]
from sklearn.utils.sparsefuncs import mean_variance_axis  # type: ignore[import-untyped]
from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

# 行掩码和坐标的行序与各自的谱系表一致。
type Array = NDArray[Any]

GENE_COUNT = 2_000
COMPONENTS = 50


def normalize(matrix: csc_array) -> csc_array:
    """每个细胞的表达总量缩放到一万后取对数。零表达的细胞保留原位。"""
    matrix = matrix.astype(np.float64, copy=False)
    totals = matrix.sum(axis=1)
    scale = np.divide(10_000, totals, out=np.zeros_like(totals), where=totals > 0)
    # 逐块取各细胞的缩放倍数，避免为 1.77 亿个非零项同时分配一份临时数组。
    block = 1_000_000
    for start in range(0, matrix.nnz, block):
        section = slice(start, start + block)
        values = matrix.data[section]
        values *= scale[matrix.indices[section]]
        np.log1p(values, out=values)
    return matrix


def variable_genes(means: Array, variances: Array) -> Array:
    """只在平均表达相近的基因中比较方差。按平均表达的分位数分 20 箱，稳健标准分并列时取较早的列。"""
    candidates = np.flatnonzero((means >= 0.02) & (means <= 4) & (variances > 0))
    if len(candidates) < GENE_COUNT:
        raise ValueError(f"无克隆标签的细胞中，满足表达范围且有变异的基因不足 {GENE_COUNT} 个。")
    levels = means[candidates]
    edges = np.quantile(levels, np.arange(1, 20) / 20)
    bins = np.searchsorted(edges, levels)
    scores = np.empty(len(candidates))
    for bucket in np.unique(bins):
        mask = bins == bucket
        values = variances[candidates[mask]]
        deviations = values - np.median(values)
        # 各箱共用的比例因子不影响排序。用机器精度兜底，处理小箱里绝对偏差的中位数为零的情况。
        mad = np.median(np.abs(deviations))
        scores[mask] = deviations / max(mad, np.finfo(float).eps)
    return candidates[np.argsort(-scores, kind="stable")[:GENE_COUNT]]


@dataclass(frozen=True)
class SelectedGenes:
    """一套坐标选中的基因。保留所有细胞的表达量，均值和标准差只来自用于建坐标的无条码细胞。"""

    expression: csc_array
    reference: Array
    mean: Array
    std: Array

    def standardized(self, rows: Array) -> Array:
        """选完基因才展开稠密矩阵，所有细胞都用参考批的尺度，并在标准化后截断极端值。"""
        values: Array = self.expression[rows].toarray()
        values -= self.mean
        values /= self.std
        np.clip(values, -8, 8, out=values)
        return values


def select_genes(matrix: csc_array, reference: Array) -> SelectedGenes:
    """给参考细胞以外的行零权重，省去为每套坐标复制一次大矩阵。只保留高变基因对应的列。"""
    means, variances = mean_variance_axis(matrix, axis=0, weights=reference.astype(float))
    genes = variable_genes(means, variances)
    return SelectedGenes(matrix[:, genes], reference, means[genes], np.sqrt(variances[genes]))


def project(genes: SelectedGenes, observed: Array) -> Array:
    """只用选基因时的那批无条码细胞拟合主成分，再投影全部细胞。"""
    pca = PCA(n_components=COMPONENTS, svd_solver="covariance_eigh")
    features = np.empty((genes.expression.shape[0], COMPONENTS))
    with threadpool_limits(limits=1):
        pca.fit(genes.standardized(genes.reference))
        # 保留原观测表那一批的矩阵形状和运算次序，避免乘法的末位舍入改变历史得分。
        if observed.any():
            features[observed] = pca.transform(genes.standardized(observed))
        # 其余细胞分块投影，避免一次展开全部细胞的 2,000 列表达量。
        other = np.flatnonzero(~observed)
        for start in range(0, len(other), 8192):
            indices = other[start : start + 8192]
            features[indices] = pca.transform(genes.standardized(indices))
    return features
