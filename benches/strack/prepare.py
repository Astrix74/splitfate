"""按细胞编号连接 STRACK 注释和表达量，输出 WT 谱系表、正式坐标和早期对照。"""

import argparse
import csv
import gzip
import io
import os
import shutil
import sys
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    for variable in (
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        os.environ[variable] = "1"

import numpy as np
from scipy.io import mmread
from scipy.sparse import csc_array, vstack
from sklearn.utils.sparsefuncs import mean_variance_axis

from benches import expression
from benches.downloads import fingerprint
from benches.strack import annotations, fetch

STUDY = Path(__file__).parent / "culture/study.toml"
LIBRARIES = {
    "D7-rep1": (7, "noSplit"),
    "D7-rep2": (7, "noSplit"),
    "D14-W1": (14, "well1"),
    "D14-W2": (14, "well2"),
}
# 登记的早期一轮、无条码，晚期一轮、仅二轮、无条码细胞数，以及主问题训练、评估克隆数。
# 末两项为早期和晚期仅有候选条码的排除数。
COUNTS = (21753, 4969, 8732, 1612, 898, 1136, 188, 1648, 206)


@dataclass(frozen=True)
class Cell:
    """谱系表的一行。细胞编号包含文库前缀，克隆编号保留供体后缀。"""

    cell: str
    clone: str
    day: int
    kind: str
    library: str
    well: str
    batch: str


def select(table: annotations.Table) -> list[Cell]:
    """核对每个 WT 细胞的文库、日期、孔和供体，按事先指定的第一轮条码辨认克隆。"""
    cells = []
    excluded = 0
    candidates: Counter[int] = Counter()
    for i, name in enumerate(table["cell"]):
        if table["demultiplexing"][i] not in ("D7-WT", "D14-WT"):
            continue
        library = table["orig.ident"][i]
        day, well = LIBRARIES[library]
        batch = table["replicate"][i]
        clone = table["larry_sapphire_merged"][i]
        if (
            not name.startswith(library + "_")
            or table["timepoint"][i] != f"D{day}"
            or table["demultiplexing"][i] != f"D{day}-WT"
            or table["well"][i] != well
            or batch not in ("rep1", "rep2")
            or (clone and not clone.endswith("_" + batch))
        ):
            raise ValueError(f"{name} 的文库、采样日、孔或供体与 STRACK 注释不符。")
        if not clone and any(
            table[key][i] for key in ("larry_gfp", "larry_scarlet", "larry_Cre", "larry_Flp")
        ):
            if day == 7:
                raise ValueError("STRACK 分孔前不应出现只有第二轮条码的细胞。")
            excluded += 1
            continue
        if not clone and any(
            table[key][i] for key in ("larry", "larry_sapphire1", "larry_sapphire2")
        ):
            candidates[day] += 1
            continue
        cells.append(
            Cell(
                name,
                clone,
                day,
                table["cluster_integrated2"][i],
                library,
                well if day == 14 else "",
                batch,
            )
        )
    check_counts(cells, excluded, candidates)
    return cells


def check_counts(cells: list[Cell], excluded: int, candidates: Counter[int]) -> None:
    """逐项核对登记阶段的细胞数和主问题克隆数，只统计覆盖范围。"""
    counts = Counter((c.day, bool(c.clone)) for c in cells)
    questions = tomllib.loads(STUDY.read_text(encoding="utf-8"))["questions"]
    keep = next(q["keep"] for q in questions if q["key"] == "fate")
    early = {c.clone for c in cells if c.clone and c.day == 7}
    a, b = (
        {c.clone for c in cells if c.well == well and c.clone and c.kind in keep}
        for well in ("well1", "well2")
    )
    actual = (
        counts[7, True],
        counts[7, False],
        counts[14, True],
        excluded,
        counts[14, False],
        len(early & (a | b)),
        len(early & a & b),
        candidates[7],
        candidates[14],
    )
    if actual != COUNTS:
        raise ValueError(f"STRACK 细胞和克隆计数与登记不符，预期 {COUNTS}，实际 {actual}。")


@dataclass(frozen=True)
class Library:
    """单个表达文库的行、列索引。矩阵里未注释或不在研究范围的细胞没有入选列号。"""

    path: Path
    shape: tuple[int, int]
    genes: list[str]
    rows: list[int]
    columns: list[int]

    def normalized(self) -> csc_array:
        """先按编号选细胞和基因，再按单细胞总表达量标准化。条码和抗体行不计入总量。"""
        matrix = mmread(self.path, spmatrix=False)
        if matrix.shape != self.shape:
            raise ValueError(f"{self.path.name} 与特征表或细胞条码数不符。")
        selected = matrix.tocsc()[:, self.columns]
        del matrix
        return expression.normalize(selected[self.rows, :].T.tocsc())


def library_index(raw: Path, name: str, table: annotations.Table, cells: list[Cell]) -> Library:
    """先核对该库所有注释行都在矩阵中，再按入选细胞顺序查列号。"""
    prefix = "GSE266232_" + name + "_"
    with gzip.open(raw / (prefix + "barcodes.tsv.gz"), "rt", encoding="utf-8") as f:
        ids = [name + "_" + line.strip() for line in f]
    index = {cell: i for i, cell in enumerate(ids)}
    if len(index) != len(ids) or name + "_" in index:
        raise ValueError(f"{name} 的矩阵细胞编号重复或缺失。")
    for cell, library in zip(table["cell"], table["orig.ident"], strict=True):
        if library == name and cell not in index:
            raise ValueError(f"{cell} 在 {name} 矩阵中缺失。")
    columns = [index[c.cell] for c in cells if c.library == name]
    with gzip.open(raw / (prefix + "features.tsv.gz"), "rt", encoding="utf-8") as f:
        features = list(csv.reader(f, delimiter="\t"))
    rows = [i for i, row in enumerate(features) if row[2] == "Gene Expression"]
    genes = [features[i][0] for i in rows]
    if not genes or len(set(genes)) != len(genes):
        raise ValueError(f"{name} 的基因编号重复或缺失。")
    return Library(
        raw / (prefix + "matrix.mtx.gz"), (len(features), len(ids)), genes, rows, columns
    )


def coordinates(blocks: list[csc_array], cells: list[Cell], *, early_only: bool) -> np.ndarray:
    """仅用无条码细胞拟合坐标。所有细胞共用同一变换，晚期带条码的投影只供体检。"""
    early = np.array([c.day == 7 for c in cells])
    untagged = np.array([not c.clone for c in cells])
    reference = early & untagged if early_only else untagged
    # 先拼小的参考矩阵。选好基因以后再拼全体细胞，避免同时持有两份完整表达量。
    starts = np.cumsum([0, *(block.shape[0] for block in blocks)])
    refs = [
        block[reference[start:end]]
        for block, start, end in zip(blocks, starts[:-1], starts[1:], strict=True)
    ]
    mean, variance = mean_variance_axis(vstack(refs, format="csc"), axis=0)
    del refs
    genes = expression.variable_genes(mean, variance)
    selected = expression.SelectedGenes(
        vstack([block[:, genes] for block in blocks], format="csc"),
        reference,
        mean[genes],
        np.sqrt(variance[genes]),
    )
    return expression.project(selected, early & ~untagged)


def prepare(folder: Path) -> None:
    """先查指纹和注释，再逐库处理表达矩阵。两次建坐标使用完全相同的细胞顺序。"""
    raw = folder / "raw"
    for name, expected in fetch.SHA256.items():
        if fingerprint(raw / name) != expected:
            raise ValueError(f"{name} 的 SHA-256 不符，请检查原始文件。")
    table = annotations.read(raw / fetch.ANNOTATIONS)
    order = {lib: i for i, lib in enumerate(LIBRARIES)}
    cells = sorted(select(table), key=lambda cell: (order[cell.library], cell.cell))
    libraries = [library_index(raw, name, table, cells) for name in LIBRARIES]
    if any(lib.genes != libraries[0].genes for lib in libraries):
        raise ValueError("表达文库之间的基因或顺序不符。")
    blocks = []
    for lib in libraries:
        print(f"正在读取 {lib.path.name}", flush=True)
        blocks.append(lib.normalized())
    data = folder / "culture/data"
    data.mkdir(parents=True, exist_ok=True)
    with (
        gzip.GzipFile(data / "cells.csv.gz", "wb", mtime=0) as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8", newline="") as f,
    ):
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["cell", "clone", "day", "type", "library", "well", "batch"])
        writer.writerows(
            (c.cell, c.clone, c.day, c.kind, c.library, c.well, c.batch) for c in cells
        )
    ids = np.asarray([c.cell for c in cells])
    for filename, early_only in (("features.npz", False), ("features_early.npz", True)):
        print(f"正在生成 {filename}", flush=True)
        values = coordinates(blocks, cells, early_only=early_only)
        np.savez_compressed(data / filename, cell=ids, values=values)
    study = data.parent / "study.toml"
    if study.resolve() != STUDY.resolve():
        shutil.copyfile(STUDY, study)


def main() -> None:
    """读取工作目录的 raw 文件，生成两道题共用的 culture 目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="下载时指定的工作目录")
    args = parser.parse_args()
    try:
        prepare(args.data)
    except (OSError, ValueError, KeyError, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
