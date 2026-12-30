"""把同一份 Watermelon 计数表按两种盲筛规则制成研究，只从第 0 天无标签细胞拟合坐标。"""

import argparse
import csv
import gzip
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
from scipy.sparse import csc_array
from sklearn.utils.sparsefuncs import mean_variance_axis

from benches import expression
from benches.downloads import fingerprint
from benches.watermelon import fetch, quality
from benches.watermelon.lineages import select
from benches.watermelon.quality import Record

STUDY = Path(__file__).with_name("study.toml")
COHORTS = ("strict", "component")
# 按 GEO 计数表列名的后缀排列，前五个文库不提供结局。
LAYERS = ("high", "med", "low", "high", "med", "low")


def validate_layers(path: Path, cells: dict[str, Record]) -> None:
    """仅在正式制表时对照分层注释。文库与 GEO 对照表冲突必须停止。"""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        rows = csv.reader(f, delimiter="\t")
        keys = ["cell", *next(rows)]
        name = keys.index("sample_name")
        for row in rows:
            cell = cells[row[0]]
            if (
                cell.day == 14
                and row[name].lower() != f"14_{cell.branch}_{LAYERS[cell.library - 6]}"
            ):
                raise ValueError("第 14 天的分选层与 GEO 文库编号不符，请核查来源。")


def observations(cells: list[Record], chosen: set[str]) -> list[Record]:
    """选择早期未检出细胞和所选克隆在早晚的单标签行。中间日及未入选者不充当无标签细胞。"""
    selected = [
        c
        for c in cells
        if (not c.tags and c.day == 0)
        or (c.day in (0, 14) and len(c.tags) == 1 and c.tags[0] in chosen)
    ]
    return sorted(selected, key=lambda c: (c.day, c.cell))


def _matrix(raw: Path, ordered: list[Record]) -> csc_array:
    """复核全表的同时收集所需列。只有完整技术记录吻合才能使用这些表达。"""
    indices = []
    values = []
    pointers = [0]
    columns = None

    def collect(order: list[Record], counts: np.ndarray) -> None:
        """按隐含行名选择计数表列，逐基因压缩非零项，省去重复解压。"""
        nonlocal columns
        if columns is None:
            index = {c.cell: i for i, c in enumerate(order)}
            columns = np.array([index[c.cell] for c in ordered])
        row = counts[columns]
        present = np.flatnonzero(row)
        indices.append(present.astype(np.int32))
        values.append(row[present])
        pointers.append(pointers[-1] + len(present))

    if quality.assess(raw, collect) != fetch.REVIEW:
        raise ValueError("技术核验结果与已审查的计数表不符，停止制表。")
    return csc_array(
        (np.concatenate(values), np.concatenate(indices), np.array(pointers, dtype=np.int32)),
        shape=(len(ordered), len(values)),
    )


def coordinates(matrix: csc_array, ordered: list[Record]) -> np.ndarray:
    """对早期未检出标签的细胞选基因、定尺度和拟合主成分。晚期投影只供体检。"""
    matrix = expression.normalize(matrix)
    reference = np.array([c.day == 0 and not c.tags for c in ordered])
    observed = np.array([c.day == 0 and bool(c.tags) for c in ordered])
    if np.count_nonzero(reference) < expression.COMPONENTS:
        raise ValueError("第 0 天无编号细胞不足以拟合主成分。")
    mean, variance = mean_variance_axis(matrix[reference], axis=0)
    genes = expression.variable_genes(mean, variance)
    selected = expression.SelectedGenes(
        matrix[:, genes], reference, mean[genes], np.sqrt(variance[genes])
    )
    return expression.project(selected, observed)


def _write(
    target: Path, selected: list[Record], values: np.ndarray, summary: dict[str, int]
) -> None:
    """保存一套谱系研究。按细胞写分选层，由标准出题流程汇总每孔频率。"""
    data = target / "data"
    data.mkdir(parents=True)
    with (
        gzip.GzipFile(data / "cells.csv.gz", "wb", mtime=0) as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream,
    ):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["cell", "clone", "day", "type", "library", "well", "batch"])
        for c in selected:
            layer = LAYERS[c.library - 6] if c.day == 14 else ""
            writer.writerow(
                [c.cell, c.tags[0] if c.tags else "", c.day, layer, c.library, c.branch, "PC9"]
            )
    np.savez_compressed(
        data / "features.npz", cell=np.array([c.cell for c in selected]), values=values
    )
    (target / "screening.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (target / "quality.json").write_text(
        json.dumps(fetch.REVIEW, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copyfile(STUDY, target / "study.toml")


def prepare(folder: Path) -> None:
    """先查输入和两个输出目录，再一次拟合并为不同群体取对应行，准备完成前不写入正式位置。"""
    raw = folder / "raw"
    for name, digest in fetch.SHA256.items():
        if fingerprint(raw / name) != digest:
            raise ValueError(f"{name} 的 SHA-256 不符，请核查原始文件。")
    if any((folder / cohort).exists() for cohort in COHORTS):
        raise FileExistsError("工作目录已有 Watermelon 研究，请另选目录。")
    cells = quality.metadata(raw / quality.METADATA)
    records = list(cells.values())
    groups = {cohort: select(records, cohort) for cohort in COHORTS}
    if any(not tags for tags, _ in groups.values()):
        raise ValueError("缺少可链接的单标签克隆。")
    union = set().union(*(tags for tags, _ in groups.values()))
    ordered = observations(records, union)
    matrix = _matrix(raw, ordered)
    validate_layers(raw / quality.METADATA, cells)
    features = coordinates(matrix, ordered)
    index = {c.cell: i for i, c in enumerate(ordered)}
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        for cohort, (tags, stats) in groups.items():
            chosen = observations(ordered, tags)
            _write(Path(temp) / cohort, chosen, features[[index[c.cell] for c in chosen]], stats)
        for cohort in COHORTS:
            (Path(temp) / cohort).rename(folder / cohort)


def main() -> None:
    """把已校验的两份原文件制成 strict 和 component 两套 Study，不自动计分。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="含 raw 子目录的工作目录")
    args = parser.parse_args()
    try:
        prepare(args.data)
        print("保留 review。发布矩阵与元数据的已知缺额见 quality.json。")
    except (OSError, ValueError, EOFError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
