"""Watermelon 数据盲检。只报告矩阵、文库与元数据的技术一致性，不输出表达或结局。"""

import argparse
import csv
import gzip
import json
import re
import sys
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benches.downloads import fingerprint
from benches.watermelon import fetch

METADATA = "GSE150949_metaData_with_lineage.txt.gz"
COUNTS = "GSE150949_pc9_count_matrix.csv.gz"

# GEO data_processing 的文库编号顺序和 GSM 编号顺序不一致。
DAYS = (0, 3, 3, 7, 7, 14, 14, 14, 14, 14, 14)


@dataclass(frozen=True)
class Record:
    """盲筛所用的元数据。cell 是隐含行名，tags 为空表示未检出谱系编号。"""

    cell: str
    library: int
    tags: tuple[str, ...]
    umi: int
    genes: int

    @property
    def day(self) -> int:
        """把已核对的文库号还原成采样日。"""
        return DAYS[self.library - 1]

    @property
    def branch(self) -> str:
        """只在结局日区分两次实验，不根据分选层决定是否入选。"""
        if self.day != 14:
            return ""
        return "rep1" if self.library < 9 else "rep2"


def _integer(value: str) -> int:
    """只解析元数据中非负整数，不在异常中泄露输入值。"""
    if not re.fullmatch(r"[0-9]{1,12}", value):
        raise ValueError("元数据存在不合规整数。")
    return int(value)


def metadata(path: Path) -> dict[str, Record]:
    """核对隐含行名、文库编号和日期。只取技术字段，忽略作者的克隆汇总和类型。"""
    cells = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        rows = csv.reader(f, delimiter="\t")
        header = ["cell", *next(rows, [])]
        fields = ["nGene", "nUMI", "sample_id", "time_point", "lineage_barcode"]
        if len(set(header)) != len(header) or not set(fields) <= set(header):
            raise ValueError("元数据表头缺字段或重复。")
        positions = [header.index(name) for name in fields]
        for row in rows:
            if len(row) != len(header) or not row[0] or row[0] in cells:
                raise ValueError("元数据列数有误、细胞编号重复或缺失。")
            cell = row[0]
            n_gene, n_umi, sample, timepoint, tag = (row[i] for i in positions)
            lib = _integer(sample)
            if (
                not 1 <= lib <= len(DAYS)
                or not cell.endswith("-" + str(lib))
                or DAYS[lib - 1] != _integer(timepoint)
            ):
                raise ValueError("细胞编号、文库或日期不符。")
            tags = () if tag == "NA" else tuple(tag.split(","))
            if len(set(tags)) != len(tags) or any(not re.fullmatch("[ACGT]{30}", t) for t in tags):
                raise ValueError("谱系标签的长度、字符或同一细胞内的唯一性不符。")
            cells[cell] = Record(cell, lib, tags, _integer(n_umi), _integer(n_gene))
    if not cells:
        raise ValueError("元数据缺少细胞。")
    return cells


def header(line: bytes, cells: dict[str, Record]) -> list[Record]:
    """按计数矩阵的细胞列顺序排列元数据，不依赖两个文件的原始行序。"""
    keys = next(csv.reader([line.decode("utf-8")]))[1:]
    if len(keys) != len(cells) or set(keys) != cells.keys():
        raise ValueError("表达矩阵和元数据的细胞编号并非一一对应。")
    return [cells[key] for key in keys]


def counts(stream: gzip.GzipFile, width: int) -> Iterator[np.ndarray]:
    """逐行校验非负整数与唯一基因，流式处理，避免展开整个表达矩阵。"""
    seen = set()
    for line in stream:
        name, sep, data = line.rstrip(b"\r\n").partition(b",")
        if name.startswith(b'"') and name.endswith(b'"'):
            name = name[1:-1]
        if not sep or not name or name in seen:
            raise ValueError("基因编号为空、重复或缺列。")
        seen.add(name)
        if (
            data.count(b",") != width - 1
            or b",," in data
            or data.startswith(b",")
            or data.endswith(b",")
        ):
            raise ValueError("表达计数的列数不符或有空值。")
        # 只允许十进制非负整数字面值。排除过长数字，防止整数解析或累加溢出。
        if data.translate(None, b"0123456789,") or re.search(rb"[0-9]{10}", data):
            raise ValueError("表达计数不是允许范围内的非负整数。")
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            values = np.fromstring(data, dtype=np.int64, sep=",")
        if len(values) != width or len(seen) > 1_000_000:
            raise ValueError("计数行无法完整解析或基因数超限。")
        yield values
    if not seen:
        raise ValueError("表达矩阵没有基因行。")


def _comparison(observed: np.ndarray, source: np.ndarray) -> dict[str, int]:
    """按细胞比对技术总计，只保留三种关系的数量。"""
    return {
        "equal": int((observed == source).sum()),
        "lower": int((observed < source).sum()),
        "higher": int((observed > source).sum()),
    }


def _quantiles(a: np.ndarray) -> dict[str, float] | None:
    """用线性插值，在缺额列中计算六个事先指定的位置。"""
    if not len(a):
        return None
    keys = ("min", "median", "p90", "p95", "p99", "max")
    points = np.quantile(a, [0, 0.5, 0.90, 0.95, 0.99, 1], method="linear")
    return dict(zip(keys, map(float, points), strict=True))


def _deficit(delta: np.ndarray, source: np.ndarray) -> dict:
    """以原元数据为分母，只报告缺额总数、比例和两个分布的分位数。"""
    have = delta > 0
    return {
        "total_deficit": int(delta.sum()),
        "affected_fraction": float(have.mean()),
        "overall_fraction": float(delta.sum() / source.sum()) if source.sum() else None,
        "deficit": _quantiles(delta[have]),
        "fraction": _quantiles(delta[have] / source[have]),
    }


def _audit(
    umi: np.ndarray, genes: np.ndarray, total: np.ndarray, detected: np.ndarray, retained: int
) -> dict:
    """逐列核查过滤计数的必要条件，给出若相容时缺失基因数的组合界。"""
    same = (umi > 0) == (genes > 0)
    inconsistent = (~same) | (genes < 0) | (umi < genes)
    return {
        "both": int(((umi > 0) & (genes > 0)).sum()),
        "different": int((~same).sum()),
        "invalid_count_order": int(inconsistent.sum()),
        "nUMI": _deficit(umi, total),
        "nGene": _deficit(genes, detected),
        "min_omitted_genes": int(max(genes.max(), (genes.sum() + 1) // 2)),
        "max_omitted_genes": int(genes.sum()),
        "retained_genes_under_three": int(retained),
        "compatible": not np.any(inconsistent) and retained == 0,
    }


def assess(raw: Path, collect: Callable[[list[Record], np.ndarray], None] | None = None) -> dict:
    """逐列计算总数和非零项数，独立对照 nUMI 和 nGene，保留异常而不修正。"""
    cells = metadata(raw / METADATA)
    size = len(cells)
    totals = np.zeros(size, dtype=np.int64)
    detected = np.zeros(size, dtype=np.int64)
    genes = 0
    retained = 0
    with gzip.GzipFile(raw / COUNTS, "rb") as f:
        order = header(f.readline(), cells)
        for genes, values in enumerate(counts(f, size), 1):
            totals += values
            detected += values > 0
            retained += int(np.count_nonzero(values) < 3)
            if collect is not None:
                collect(order, values)
    source_total = np.array([c.umi for c in order])
    source_genes = np.array([c.genes for c in order])
    umi = _comparison(totals, source_total)
    nz = _comparison(detected, source_genes)
    zero = int((totals == 0).sum())
    status = "matched"
    if umi["higher"] or nz["higher"] or zero:
        status = "stop"
    elif umi["lower"] or nz["lower"]:
        status = "review"
    return {
        "status": status,
        "audit": _audit(
            source_total - totals, source_genes - detected, source_total, source_genes, retained
        ),
        "cells": size,
        "genes": genes,
        "nUMI": umi,
        "nGene": nz,
        "zero_cells": zero,
        "sha256": {name: fingerprint(raw / name) for name in (METADATA, COUNTS)},
    }


def main() -> None:
    """打印受限的质量汇总。技术差异返回 3，文件格式错误返回 2。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="含 raw 子目录的本地工作目录")
    args = parser.parse_args()
    try:
        report = assess(args.data / "raw")
    except (OSError, EOFError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    if report != fetch.REVIEW:
        parser.error("技术核验结果与已审查的计数表不符。")
    if report["status"] != "matched":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
