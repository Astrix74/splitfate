"""把每克隆一份的早期合池表达与独立计量的晚期孔分开写表，不拟合跨克隆的变换。"""

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from benches.sisseq import fetch, quality


def role(record: quality.Record, total: float) -> str:
    """把早期与末期检查合并为互斥的纳入或排除原因，不按结局类型筛选。"""
    if not record.size:
        return "control"
    if total <= 0:
        return "empty_expression"
    return ("no_well", "single", "paired")[quality.valid(record, True)]


def _write(
    output: Path, records: list[quality.Record], genes: list[str], matrix: np.ndarray, report: dict
) -> None:
    """保留作者列序和两孔次序，原始珠校准计数不取整、不补值，也不展开成伪细胞。"""
    totals = matrix.sum(axis=1)
    roles = [role(r, total) for r, total in zip(records, totals, strict=True)]
    use = np.array([why in ("single", "paired") for why in roles])
    if not use.any():
        raise ValueError("SIS-seq 没有同时具备可用早期表达和有效末期孔的克隆。")
    linked = [r for r, keep in zip(records, use, strict=True) if keep]
    # 只按本池的计数和归一化。全部训练折的选基因和标准化留给后续建模入口。
    values = np.log1p(matrix[use] / totals[use, None] * 10_000)
    np.savez_compressed(
        output / "early.npz",
        clone=np.array([r.clone for r in linked]),
        library=np.array([r.library for r in linked]),
        cells_sorted=np.array([r.size for r in linked]),
        gene=np.array(genes),
        values=values,
    )
    late = [
        (r.clone, branch, counts)
        for r in linked
        for branch, counts in zip(quality.BRANCHES, r.counts, strict=True)
        if counts is not None
    ]
    if len(late) != report["eligible"] + report["paired"]:
        raise ValueError("SIS-seq 末期孔位数与资格记录不符。")
    counts = np.array([row[2] for row in late], dtype=np.float64)
    np.savez_compressed(
        output / "late.npz",
        clone=np.array([row[0] for row in late]),
        branch=np.array([row[1] for row in late]),
        outcome=np.array(quality.TYPES),
        counts=counts,
        proportions=counts / counts.sum(axis=1, keepdims=True),
    )
    with (output / "audit.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["clone", "library", "cells_sorted", "total", "detected", *quality.BRANCHES, "role"]
        )
        for r, total, detected, why in zip(
            records, totals, np.count_nonzero(matrix, axis=1), roles, strict=True
        ):
            writer.writerow([r.clone, r.library, r.size, int(total), detected, *r.status, why])
    (output / "checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def prepare(folder: Path, *, check_reference: bool = False) -> None:
    """只在正式方案固定后制表。先核对输入和技术条件，通过后才为有效孔保留单独的答案。"""
    target = folder / "data"
    if target.exists():
        raise FileExistsError("SIS-seq 工作目录已有制表结果，请另选目录。")
    raw = folder / "raw"
    report = quality.assess(raw, check_reference=check_reference)
    if not report["eligible"]:
        raise ValueError("SIS-seq 缺少合格研究单位。")
    records = quality.metadata(raw / fetch.SOFT, reveal=True)
    genes, matrix = quality.expression(raw / fetch.MATRIX, records)
    quality.verify(raw)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        output = Path(temp) / "data"
        output.mkdir()
        _write(output, records, genes, matrix, report)
        output.rename(target)


def main() -> None:
    """在仓库外写入早期输入、晚期判卷、私有列级记录和质量摘要。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="含 raw 子目录的工作目录")
    parser.add_argument("--reference", action="store_true", help="另核对 mm10 基因注释")
    args = parser.parse_args()
    try:
        prepare(args.data, check_reference=args.reference)
    except (OSError, ValueError, KeyError, EOFError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
