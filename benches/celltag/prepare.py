"""核对 CellTag-multi 文库，按 RNA 细胞编号拼接谱系和类型，用无克隆标签的细胞拟合表达坐标。"""

import argparse
import csv
import gzip
import io
import os
import shutil
import sys
import tomllib
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    # 在载入 NumPy 前限制 Accelerate 的线程，保持矩阵运算的顺序。
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import h5py
import numpy as np
from scipy.sparse import csc_array, csr_array, vstack
from sklearn.utils.sparsefuncs import incr_mean_variance_axis

from benches import expression
from benches.celltag import fetch
from benches.downloads import fingerprint
from benches.expression import Array

STUDY = Path(__file__).parent / "culture/study.toml"

# GEO 文库 -> 克隆表中的样本、尾号、与该库重合的 RNA 条码数。两份培养的尾号都从 1 重新开始。
LIBRARIES = {
    "d2_5": ("d2_5", "1", 2409),
    "d5_1": ("d5r1", "1", 4953),
    "d5_2": ("d5r1", "2", 4108),
    "d5_3": ("d5r1", "3", 3794),
    "d5_4": ("d5r1", "4", 4331),
    "d5_5": ("d5r2", "1", 4008),
    "d5_6": ("d5r2", "2", 4258),
    "d5_7": ("d5r2", "3", 4693),
    "d5_8": ("d5r2", "4", 4826),
}


@dataclass(frozen=True)
class Cell:
    """进入谱系表的一行，与所在 GEO 表达矩阵的一列对应。缺少克隆编号和缺少类型分别留空。"""

    name: str
    library: str
    culture: str
    clone: str
    kind: str


# 每个文库各有一份条码索引。值只保留克隆编号和该细胞自身的类型。
type Clones = dict[tuple[str, str], dict[str, tuple[str, str]]]


def read_clones(path: Path) -> Clones:
    """解析 RNA 细胞编号，检查采样日和文库。整克隆的命运、大小和各天计数都不读入索引。"""
    clones: Clones = {(sample, number): {} for sample, number, _ in LIBRARIES.values()}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["assay"] != "rna":
                continue
            sample, assay, barcode, number = row["cell.bc"].split("-")
            key = sample, number
            if key not in clones or assay != "rna" or row["day"] != sample[:2]:
                raise ValueError(f"{row['cell.bc']} 的文库或采样日与克隆表不符。")
            if not barcode or not row["clone.id"] or barcode in clones[key]:
                raise ValueError(f"{row['cell.bc']} 的细胞条码重复或缺少编号。")
            clones[key][barcode] = row["clone.id"], row["cell_type2"]
    return clones


def read_annotations(path: Path) -> dict[str, str]:
    """只取作者 h5ad 的细胞编号和 cell_type2。按克隆表的粒度合并两类，不使用作者的联合坐标。"""
    with h5py.File(path) as data:
        obs = data["obs"]
        names = obs["_index"].asstr()[:]
        labels = obs["__categories/cell_type2"].asstr()[:]
        codes = obs["cell_type2"][:]
    if len(set(names)) != len(names) or np.any((codes < -1) | (codes >= len(labels))):
        raise ValueError(f"{path.name} 的细胞编号重复或类型索引越界。")
    kinds = ["Baso/Eos/Mast" if label in ("Baso/Eos", "Mast") else label for label in labels]
    return {
        name: kinds[code]
        for name, code in zip(names, codes, strict=True)
        if "-rna-" in name and code >= 0
    }


def align(library: str, ids: list[str], clones: Clones, annotations: dict[str, str]) -> list[Cell]:
    """以重合数核实指定文库的对应关系。用 GEO 的行序拼接，不能按最高得分或最大重合数改配。"""
    sample, number, expected = LIBRARIES[library]
    barcodes = [name.removesuffix("-1") for name in ids]
    if len(set(barcodes)) != len(ids) or any(not name.endswith("-1") for name in ids):
        raise ValueError(f"{library} 的 GEO 细胞条码重复或尾号有误。")
    keys = set(barcodes)
    hits = {key: len(keys.intersection(rows)) for key, rows in clones.items()}
    actual = hits.pop((sample, number))
    other = max(hits.values(), default=0)
    if actual != expected or actual <= other:
        raise ValueError(
            f"{library} 与 {sample} 尾号 {number} 的重合数应为 {expected}，"
            f"实际为 {actual}，其他文库最多 {other}。请核对文库对应关系。"
        )
    tagged = clones[sample, number]
    print(
        f"{library} 对应 {sample} 尾号 {number}，重合 {actual}/{len(tagged)}，其他文库最多 {other}"
    )
    cells = []
    for barcode in barcodes:
        name = f"{sample}-rna-{barcode}-{number}"
        clone, kind = tagged.get(barcode, ("", ""))
        public = annotations.get(name, "")
        # 克隆表中的 uns 也算带条码。不能拿另一份注释填它，更不能让它进入拟合或游走。
        if clone and kind != "uns" and public != kind:
            raise ValueError(f"{name} 的克隆表类型与作者注释不符。")
        culture = "" if library == "d2_5" else sample
        cells.append(Cell(name, library, culture, clone, kind if clone else public))
    return cells


def read_cells(raw: Path) -> tuple[list[Cell], int]:
    """先核对全部指纹、基因顺序和细胞编号，完成跨表检查后才开始处理大矩阵。"""
    for name, expected in fetch.SHA256.items():
        if fingerprint(raw / name) != expected:
            raise ValueError(f"{name} 的 SHA-256 不符，请重新下载。")
    clones = read_clones(raw / fetch.CLONES)
    annotations = read_annotations(raw / fetch.ANNOTATIONS)
    cells = []
    genes = None
    for library, filename in fetch.MATRICES.items():
        with h5py.File(raw / filename) as data:
            matrix = data["matrix"]
            ids = matrix["barcodes"].asstr()[:].tolist()
            features = matrix["features/id"].asstr()[:]
            if tuple(matrix["shape"][:]) != (len(features), len(ids)):
                raise ValueError(f"{filename} 的矩阵大小与基因数或细胞数不符。")
            # 文库末尾还列有不同的外源转录本。去掉它们再核对小鼠基因，归一化也不计入这些列。
            current = [
                name for name in features if name not in ("CellTag.UTR", "GFP.CDS", "FoxA1.HNF4a")
            ]
            if not np.array_equal(features[: len(current)], current):
                raise ValueError(f"{filename} 的外源转录本位置与预期不符。")
            if genes is not None and not np.array_equal(genes, current):
                raise ValueError(f"{filename} 的基因或列序与其他文库不符。")
            genes = current
        cells.extend(align(library, ids, clones, annotations))
    assert genes is not None
    return cells, len(genes)


def read_expression(raw: Path, n_genes: int) -> Iterator[csc_array]:
    """按文库和细胞块读取 10x 压缩列。转置后每个细胞占一行，只用小鼠基因计算表达总量。"""
    for filename in fetch.MATRICES.values():
        with h5py.File(raw / filename) as data:
            matrix = data["matrix"]
            width, rows = matrix["shape"][:]
            pointers = matrix["indptr"][:]
            # 每块最多展开 2,048 个细胞的非零项，避免同时保留多份完整文库。
            for start in range(0, rows, 2048):
                offsets = pointers[start : start + 2049]
                section = slice(offsets[0], offsets[-1])
                counts = csr_array(
                    (matrix["data"][section], matrix["indices"][section], offsets - offsets[0]),
                    shape=(len(offsets) - 1, width),
                )
                yield expression.normalize(counts[:, :n_genes].tocsc())


def coordinates(raw: Path, cells: list[Cell], n_genes: int, *, early_only: bool = False) -> Array:
    """用同一批无编号细胞选基因、定尺度和拟合主成分。对照只用早期，晚期仍投影供体检。"""
    reference = np.array([not cell.clone for cell in cells])
    early = np.array([not cell.culture for cell in cells])
    observed = early & ~reference
    if early_only:
        reference &= early
    mean = np.zeros(n_genes)
    variance = np.zeros_like(mean)
    samples = np.zeros_like(mean)
    start = 0
    for matrix in read_expression(raw, n_genes):
        end = start + matrix.shape[0]
        mask = reference[start:end]
        if mask.any():
            mean, variance, samples = incr_mean_variance_axis(
                matrix[mask], axis=0, last_mean=mean, last_var=variance, last_n=samples
            )
        start = end
        del matrix
        # 只建早期坐标时，第一遍读完早期文库就能完成筛选。
        if not reference[end:].any():
            break
    chosen = expression.variable_genes(mean, variance)
    blocks = [matrix[:, chosen] for matrix in read_expression(raw, n_genes)]
    selected = expression.SelectedGenes(
        vstack(blocks, format="csc"), reference, mean[chosen], np.sqrt(variance[chosen])
    )
    del blocks
    return expression.project(selected, observed)


def min2(cells: list[Cell], keep: list[str]) -> set[str]:
    """按本题的结局名单，找出两份各至少两个细胞的克隆。此标记只在判卷后分层查看。"""
    counts = Counter(
        (c.clone, c.culture) for c in cells if c.clone and c.culture and c.kind in keep
    )
    return {clone for clone, _ in counts if min(counts[clone, "d5r1"], counts[clone, "d5r2"]) >= 2}


def prepare(folder: Path) -> None:
    """在指定工作目录生成可独立读入的研究，谱系表和特征文件使用同一批细胞编号。"""
    raw = folder / "raw"
    cells, n_genes = read_cells(raw)
    questions = {q["key"]: q for q in tomllib.loads(STUDY.read_text(encoding="utf-8"))["questions"]}
    mature = min2(cells, questions["fate"]["keep"])
    known = min2(cells, questions["including_immature"]["keep"])
    data = folder / "culture/data"
    data.mkdir(parents=True, exist_ok=True)
    with (
        gzip.GzipFile(data / "cells.csv.gz", "wb", mtime=0) as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream,
    ):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "cell",
                "clone",
                "day",
                "type",
                "library",
                "culture",
                "batch",
                "mature_min2",
                "known_min2",
            ]
        )
        for cell in cells:
            # 分层列只写在晚期行，所有文库共享同一次加条码。
            writer.writerow(
                [
                    cell.name,
                    cell.clone,
                    5 if cell.culture else 2.5,
                    cell.kind,
                    cell.library,
                    cell.culture,
                    "LSK",
                    "2+" if cell.culture and cell.clone in mature else "",
                    "2+" if cell.culture and cell.clone in known else "",
                ]
            )
    ids = np.asarray([c.name for c in cells])
    # 两次分开读入和投影，避免同时保留两套所选基因的表达矩阵。
    for filename, early_only in (("features.npz", False), ("features_early.npz", True)):
        print(f"正在生成 {filename}", flush=True)
        values = coordinates(raw, cells, n_genes, early_only=early_only)
        np.savez_compressed(data / filename, cell=ids, values=values)
        del values
    study = data.parent / "study.toml"
    if study.resolve() != STUDY.resolve():
        shutil.copyfile(STUDY, study)


def main() -> None:
    """从下载目录整理 RNA 研究。缺文件或核验不通过时说明原因。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="下载时指定的工作目录")
    args = parser.parse_args()
    try:
        prepare(args.data)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
