"""只用 RNA 克隆键、文库和采样日划定 iEP 纳入范围。此模块没有结局字段。"""

import csv
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REPLICATES = ("r1", "r2")


@dataclass(frozen=True)
class Cell:
    """一个已分配克隆的细胞。用完整标识符区分相同序列的不同文库。"""

    cell: str
    clone: str
    day: str
    library: str
    replicate: str


def read(path: Path) -> list[Cell]:
    """盲筛只取四列。核对日和重复，包括随后排除的第 12 天。"""
    records = []
    seen = set()
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows, [])
        keys = ["clone_id", "cell.bc", "day", "assay"]
        if len(header) != len(set(header)) or not set(keys) <= set(header):
            raise ValueError("iEP 细胞表有缺失或重复的键列。")
        columns = [header.index(key) for key in keys]
        for row in rows:
            if len(row) != len(header):
                raise ValueError("iEP 表的列数不符。")
            clone, cell, day, assay = (row[i] for i in columns)
            if assay == "ATAC":
                continue
            if assay != "RNA" or day not in ("D3", "D12", "D21"):
                raise ValueError("iEP 细胞的测量或日期未知。")
            match = re.fullmatch(r"(r[12])_[0-9]+", clone)
            if not match or cell in seen:
                raise ValueError("iEP 克隆号格式有误或细胞号重复。")
            replicate = match[1]
            key = re.fullmatch(rf"(B4{day}-RNA-{replicate}-[1-9][0-9]*)-[ACGT]{{16}}-1", cell)
            if not key:
                raise ValueError("iEP 细胞与文库、重复或采样日不符。")
            seen.add(cell)
            if day != "D12":
                records.append(Cell(cell, clone, day, key[1], replicate))
    if not records:
        raise ValueError("iEP 细胞表中没有可用的 RNA 细胞。")
    return records


@dataclass(frozen=True)
class Cohort:
    """一个生物重复的早晚细胞。linked 指早晚均观测到，eligible 另要求至少两个早期细胞。"""

    early: list[Cell]
    late: list[Cell]
    linked: set[str]
    eligible: set[str]

    def summary(self) -> dict:
        """统计链接和双早克隆的文库容量，克隆可跨多个文库。"""
        lanes = {}
        for library in sorted({c.library for c in self.early}):
            counts = Counter(
                c.clone for c in self.early if c.library == library and c.clone in self.eligible
            )
            lanes[library] = {
                "cells": counts.total(),
                "clones": len(counts),
                "same_lane_pairs": sum(n >= 2 for n in counts.values()),
            }
        return {
            "early": len(self.early),
            "late": len(self.late),
            "linked": len(self.linked),
            "eligible": len(self.eligible),
            "linked_early_cells": sum(c.clone in self.linked for c in self.early),
            "linked_late_cells": sum(c.clone in self.linked for c in self.late),
            "lanes": lanes,
        }


def cohort(cells: list[Cell], replicate: str) -> Cohort:
    """从同一生物重复按早晚时间的交集定两个群体，不依赖观测类别。"""
    if replicate not in REPLICATES:
        raise ValueError("未知的 iEP 生物重复。")
    early = [c for c in cells if c.day == "D3" and c.replicate == replicate]
    late = [c for c in cells if c.day == "D21" and c.replicate == replicate]
    counts = Counter(c.clone for c in early)
    linked = set(counts).intersection(c.clone for c in late)
    return Cohort(early, late, linked, {clone for clone in linked if counts[clone] >= 2})
