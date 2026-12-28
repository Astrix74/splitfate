"""按指定参考细胞定义表达坐标、状态和名称，给其余细胞分配最近的状态。"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csc_array
from sklearn.cluster import KMeans
from sklearn.utils.sparsefuncs import mean_variance_axis
from threadpoolctl import threadpool_limits

from benches import expression
from benches.expression import Array

MARKERS = ("NGFR", "ACTA2", "AXL", "VCAM1", "MLANA")
# 维持原有的六类列名。每个类数用同一套投影比较减与不减培养均值。
OTHER_COUNTS = (3, 4, 8, 12, 15)
SENSITIVITY = (
    {f"k{k}": k for k in OTHER_COUNTS}
    | {"uncentered": 6}
    | {f"uncentered_k{k}": k for k in OTHER_COUNTS}
)
SEEDS = range(5)
INITIALIZATIONS = 10


@dataclass(frozen=True)
class States:
    """供体检使用的主成分、正式分类及各项对照的分类，行序与输入细胞一致。"""

    features: Array
    uncentered: Array
    labels: dict[str, Array]


def center(values: Array, samples: Array, reference: Array) -> Array:
    """每个样本只从无条码细胞估计均值，再对同一样本所有细胞作相同平移。"""
    result = values.copy()
    for sample in np.unique(samples):
        rows = samples == sample
        if not np.any(rows & reference):
            raise ValueError(f"样本 {sample} 没有可供估计均值的无条码细胞。")
        result[rows] -= values[rows & reference].mean(axis=0)
    return result


def assign(features: Array, reference: Array, k: int, seed: int) -> tuple[Array, Array]:
    """所有种子共用同一拟合过程。只用参考细胞训练，再把全部细胞分到最近的中心。"""
    model = KMeans(n_clusters=k, n_init=INITIALIZATIONS, random_state=seed).fit(features[reference])
    if len(np.unique(model.labels_)) != k:
        raise ValueError(f"无条码细胞不能分出 {k} 个不同的状态。")
    return model.labels_, model.predict(features)


def cluster(features: Array, reference: Array, values: Array, genes: Array, k: int) -> Array:
    """只用参考细胞拟合中心。按该类参考细胞平均标准化表达最高的基因命名，序号区分同名。"""
    fitted, predicted = assign(features, reference, k, seed=0)
    names = []
    for i in range(k):
        cluster = values[fitted == i]
        names.append(f"{i + 1} · {genes[cluster.mean(axis=0).argmax()]}")
    labels: Array = np.asarray(names)[predicted]
    return labels


def classify(matrix: csc_array, genes: Array, samples: Array, reference: Array) -> States:
    """用无条码参考细胞选基因、截断并拟合主成分。投影是线性的，减各基因均值可在投影后等价完成。"""
    if reference.sum() < expression.COMPONENTS:
        raise ValueError("无条码细胞不足以拟合主成分。")
    mean, variance = mean_variance_axis(matrix[reference], axis=0)
    chosen = expression.variable_genes(mean, variance)
    selected = expression.SelectedGenes(
        matrix[:, chosen], reference, mean[chosen], np.sqrt(variance[chosen])
    )
    features = expression.project(selected, np.zeros_like(reference))
    corrected = center(features, samples, reference)
    # 状态名也只能由无条码细胞决定。保留未平移表达，用于不减均值的对照。
    values = selected.standardized(reference)
    aligned = center(values, samples[reference], np.ones(len(values), dtype=bool))
    labels = {}
    with threadpool_limits(limits=1):
        for name, k in {"type": 6, **SENSITIVITY}.items():
            if name.startswith("uncentered"):
                labels[name] = cluster(features, reference, values, genes[chosen], k)
            else:
                labels[name] = cluster(corrected, reference, aligned, genes[chosen], k)
    return States(corrected, features, labels)
