"""把 LARRY 的三个实验分别写成谱系表和按细胞编号对齐的特征。完整制表需先运行 fetch.py --full。"""

import csv
import gzip
import io
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if __name__ == "__main__":
    # macOS 的 Accelerate 不受 threadpoolctl 控制。加载 NumPy 前固定线程数，避免并行求和改变末位。
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
from numpy.typing import NDArray
from scipy.io import mmread  # type: ignore[import-untyped]
from scipy.sparse import csc_array  # type: ignore[import-untyped]
from sklearn.decomposition import PCA  # type: ignore[import-untyped]
from sklearn.utils.sparsefuncs import mean_variance_axis  # type: ignore[import-untyped]
from threadpoolctl import threadpool_limits  # type: ignore[import-untyped]

if TYPE_CHECKING or __package__:
    from . import fetch
else:
    # 直接运行脚本时，解释器从脚本目录查找同级的下载模块。
    import fetch

# 细胞编号、筛选掩码和浮点坐标共用数组类型，各自的行序与谱系表一致。
type Array = NDArray[Any]
# 每行保留原表的英文列名，直到写谱系表时才换成配置里引用的名字。
type Row = dict[str, str]

GENE_COUNT = 2_000
COMPONENTS = 50


def read_metadata(path: Path) -> list[Row]:
    """按原始顺序读取细胞说明表，培养实验的成熟进度和表达矩阵都用这个行号。"""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def clone_ids(path: Path, *, cells_in_columns: bool) -> list[str]:
    """培养实验的细胞占行，另两个实验的细胞占列。克隆沿用原矩阵从 1 开始的编号，无条码留空。"""
    with threadpool_limits(limits=2):
        matrix = mmread(path, spmatrix=False)
    if cells_in_columns:
        matrix = matrix.T
    cells, clones = matrix.nonzero()
    if np.unique(cells).size != len(cells):
        raise ValueError(f"{path.name} 有细胞对应多个克隆，请重新校验原始文件。")
    groups = [""] * matrix.shape[0]
    for cell, clone in zip(cells, clones, strict=True):
        groups[cell] = str(clone + 1)
    return groups


def write_cells(data: Path, rows: list[Row], clones: list[str], **columns: list[str]) -> Array:
    """逐行写出谱系表，包括未测到条码的细胞。返回同一顺序的细胞编号，供特征文件使用。"""
    if len(rows) != len(clones):
        raise ValueError(
            f"{data.parent.name} 的细胞说明表有 {len(rows)} 行，克隆矩阵有 {len(clones)} 个细胞，"
            "请核对两个文件是否来自同一实验。"
        )
    data.mkdir(parents=True, exist_ok=True)
    ids = []
    seen: Counter[str] = Counter()
    # 固定压缩头的时间戳，每次制表都会得到相同的文件指纹。
    with (
        gzip.GzipFile(data / "cells.csv.gz", "wb", mtime=0) as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream,
    ):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["cell", "clone", "day", "type", "library", *columns])
        for row, clone, *extra in zip(rows, clones, *columns.values(), strict=True):
            library = row["Library"]
            cell = f"{library}:{row['Cell barcode']}"
            # 移植实验里同一文库的同一细胞条码可出现两到三次。按出现顺序区分，保留每行的克隆和坐标。
            seen[cell] += 1
            if seen[cell] > 1:
                cell += f"#{seen[cell]}"
            ids.append(cell)
            writer.writerow(
                [cell, clone, row["Time point"], row["Cell type annotation"], library, *extra]
            )
    return np.asarray(ids)


def write_coordinates(data: Path, ids: Array, rows: list[Row]) -> None:
    """保存与谱系表同步排列的公开二维坐标。移植和细胞因子实验只用它们做体检。"""
    values = np.array([(r["SPRING-x"], r["SPRING-y"]) for r in rows], dtype=float)
    np.savez_compressed(data / "features.npz", cell=ids, values=values)


def prepare_transplant(raw: Path, data: Path) -> None:
    """公开的移植文件行序不同。只对已核验的这对文件重排说明表，克隆矩阵的列序保持不变。"""
    for name in (fetch.VIVO_METADATA, fetch.VIVO_CLONES):
        if fetch.fingerprint(raw / name) != fetch.SHA256[name]:
            raise ValueError(f"{name} 的 SHA-256 不符，不能修正移植数据的行序，请重新下载。")

    # 第 2 天这五个文库的 222 行在说明表中从 18823 开始（从 0 数），在克隆矩阵中排在最后。
    iv_libraries = {f"d2_{i}_IV5" for i in range(1, 6)}
    rows = read_metadata(raw / fetch.VIVO_METADATA)
    # 稳定排序保留这两段各自的行序，坐标和类型也随整行移动。
    rows.sort(key=lambda row: row["Library"] in iv_libraries)

    # 移植前还没有受体小鼠，按 d2A、d2B 和上述 IV 文库分批。移植后小鼠编号末位是批内序号。
    mice = ["" if r["Recipient mouse"] == "NA" else r["Recipient mouse"] for r in rows]
    batches = [
        mouse[:-1] if mouse else ("IV" if r["Library"] in iv_libraries else r["Library"][2])
        for mouse, r in zip(mice, rows, strict=True)
    ]
    clones = clone_ids(raw / fetch.VIVO_CLONES, cells_in_columns=True)
    ids = write_cells(data, rows, clones, mouse=mice, batch=batches)
    write_coordinates(data, ids, rows)


def prepare_cytokines(raw: Path, data: Path) -> None:
    """保留每个细胞的培养条件和测序文库，供同条件内与跨条件两种比较使用。"""
    rows = read_metadata(raw / fetch.CYTOKINE_METADATA)
    clones = clone_ids(raw / fetch.CYTOKINE_CLONES, cells_in_columns=True)
    ids = write_cells(data, rows, clones, condition=[r["Cytokine condition"] for r in rows])
    write_coordinates(data, ids, rows)


def read_expression(raw: Path, n_cells: int) -> csc_array:
    """核对表达矩阵的行列与元数据、基因表一致，再按细胞总量归一化。全程只处理非零项。"""
    with gzip.open(raw / fetch.GENES, "rt", encoding="utf-8") as stream:
        n_genes = sum(1 for _ in stream)
    with threadpool_limits(limits=2):
        counts = mmread(raw / fetch.EXPRESSION, spmatrix=False)
    if counts.shape != (n_cells, n_genes):
        raise ValueError(f"{fetch.EXPRESSION} 的行列数与细胞和基因数量不符，请重新校验原始文件。")
    # 原文件中同一基因的非零项已连续排列。只找出各列的起点，复用行号和双精度数值，省去整表复制。
    if np.all(counts.col[:-1] <= counts.col[1:]):
        starts = np.searchsorted(counts.col, np.arange(n_genes + 1, dtype=counts.col.dtype))
        matrix = csc_array((counts.data, counts.row, starts.astype(counts.col.dtype)), counts.shape)
    else:
        matrix = counts.tocsc()
    del counts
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


def prepare_culture(raw: Path, data: Path) -> None:
    """按原始细胞行号补入成熟进度。有表达矩阵时，分别以全部无条码细胞和仅第 2 天的无条码细胞建立坐标。"""
    rows = read_metadata(raw / fetch.METADATA)
    clones = clone_ids(raw / fetch.CLONES, cells_in_columns=False)
    # 公开的进度表只覆盖中性粒细胞路线上的一部分细胞。行号从 0 开始，进度 0 也是有效值。
    maturity = [""] * len(rows)
    for row in read_metadata(raw / fetch.PSEUDOTIME):
        index = int(row["Cell index"])
        if not 0 <= index < len(rows) or maturity[index]:
            raise ValueError(f"{fetch.PSEUDOTIME} 的细胞行号 {index} 越界或重复，请核对原文件。")
        maturity[index] = row["pseudotime"]
    ids = write_cells(
        data,
        rows,
        clones,
        population=[r["Starting population"] for r in rows],
        well=[r["Well"] for r in rows],
        maturity=maturity,
    )
    if not (raw / fetch.EXPRESSION).is_file():
        print("生成培养实验的两份特征还需运行 fetch.py --full，再重新运行本脚本。")
        return

    early = np.array([float(r["Time point"]) == 2 for r in rows])
    untagged = np.array([not clone for clone in clones])
    del rows, clones, maturity
    matrix = read_expression(raw, len(ids))
    # 先为两套坐标各取出选中的列，在展开稠密矩阵前释放完整表达矩阵。
    selected = {
        "features": select_genes(matrix, untagged),
        "features_day2": select_genes(matrix, early & untagged),
    }
    del matrix
    for name, genes in selected.items():
        values = project(genes, early & ~untagged)
        np.savez_compressed(data / f"{name}.npz", cell=ids, values=values)


def prepare(folder: Path) -> None:
    """先核验并整理移植实验，再整理细胞因子和培养实验。每项研究都写到各自配置旁的 data 目录。"""
    raw = folder / "raw"
    prepare_transplant(raw, folder / "transplant/data")
    prepare_cytokines(raw, folder / "cytokines/data")
    prepare_culture(raw, folder / "culture/data")


if __name__ == "__main__":
    try:
        prepare(Path(__file__).parent)
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"制表失败，请用 fetch.py 校验原始文件。{exc}") from exc
