"""只按技术条件核对 SIS-seq 早期池和末期两孔的可用性，不汇总任何亚型或模型结果。"""

import argparse
import csv
import gzip
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from benches.downloads import fingerprint
from benches.sisseq import fetch

BRANCHES = ("sis1", "sis2")
TYPES = ("cdc1", "cdc2", "pdc")
# 这些名称只表示标题前缀，不能据此推断独立供体。
GROUPS = ("ILSGR0260r", "D9JS27", "JS91", "JS96")
MISSING = {"", "na", "n/a", "nan", "null", "-"}
STATES = ("missing", "partial", "invalid", "zero", "valid")
type Counts = tuple[float, ...]


def well(row: tuple[str, ...]) -> tuple[str, Counts | None]:
    """只判断三项能否构成有效分母。未测和实测零分开，不从填充对照推断缺项。"""
    if len(row) != len(TYPES):
        raise ValueError("SIS-seq 每孔必须有三个测量字段。")
    measured = []
    for token in row:
        if token.strip().casefold() not in MISSING:
            try:
                value = float(token)
            except ValueError:
                raise ValueError("末期计量字段含未知文本。") from None
            measured.append(value)
    if not measured:
        return "missing", None
    if not all(math.isfinite(v) and v >= 0 for v in measured):
        return "invalid", None
    if len(measured) != len(TYPES):
        return "partial", None
    total = sum(measured)
    if not math.isfinite(total):
        return "invalid", None
    if total == 0:
        return "zero", None
    return "valid", tuple(measured)


@dataclass(frozen=True)
class Record:
    """一份早期 RNA 文库和它的两个孔位。盲检阶段不保留实测值。"""

    clone: str
    size: int
    status: tuple[str, ...]
    counts: tuple[Counts | None, ...]

    @property
    def library(self) -> str:
        """返回表头直接给出的技术来源组，不赋予独立实验的含义。"""
        return self.clone.split("_", 1)[0]


def _record(fields: dict[str, str], *, reveal: bool) -> Record:
    """核对同期作者描述、早期分选数、孔位和技术来源。"""
    name = fields.get("title", "")
    if (
        name.split("_", 1)[0] not in GROUPS
        or "_" not in name
        or not name.split("_", 1)[1]
        or fields.get("accession") != fields["sample"]
        or not re.fullmatch("GSM[0-9]+", fields["sample"])
    ):
        raise ValueError("SIS-seq 的标题、来源或样本登录号不符。")
    size = fields.get("cells_sorted", "")
    if not re.fullmatch("[0-9]+", size) or int(size) > 11:
        raise ValueError("SIS-seq 早期分选数不符。")
    desc = "progenitor cells at day 2.5" if int(size) else "no cell sorted"
    if fields.get("description") != desc:
        raise ValueError("SIS-seq 空对照与实际分选数不符。")
    states = []
    counts = []
    for branch in BRANCHES:
        names = [f"{k}_{branch}" for k in TYPES]
        fillers = [f"{k}_fill_{branch}" for k in TYPES]
        if not set(names + fillers) <= fields.keys():
            raise ValueError("SIS-seq 的三项计数或填充对照缺列。")
        status, raw = well(tuple(fields[k] for k in names))
        states.append(status)
        counts.append(raw if reveal else None)
    return Record(name, int(size), tuple(states), tuple(counts))


def metadata(path: Path, *, reveal: bool = False) -> list[Record]:
    """按 SOFT 记录分块，不导入补充注释或联系人信息。每个 GSM 只能出现一次。"""
    seen = set()
    records = []
    fields = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            label, sep, value = line.rstrip("\r\n").partition(" = ")
            if not sep:
                continue
            if label == "^SAMPLE":
                if fields:
                    records.append(_record(fields, reveal=reveal))
                if value in seen:
                    raise ValueError("SIS-seq 样本登录号重复。")
                seen.add(value)
                fields = {"sample": value}
                continue
            if label == "!Sample_title":
                key = "title"
            elif label == "!Sample_geo_accession":
                key = "accession"
            elif label == "!Sample_characteristics_ch1":
                key, sep, value = value.partition(":")
                if not sep:
                    raise ValueError("SIS-seq 样本特征字段格式不符。")
                value = value.strip()
                if "_fill_" in key:
                    value = ""
            else:
                continue
            if key in fields:
                raise ValueError("SIS-seq 样本元数据字段重复。")
            fields[key] = value
    if fields:
        records.append(_record(fields, reveal=reveal))
    if not records or len({r.clone for r in records}) != len(records):
        raise ValueError("SIS-seq 缺少文库或有重复标题。")
    return records


def reference(path: Path, genes: list[str]) -> None:
    """逐行核查 2018 版 Rsubread mm10 GeneID，按每个基因首次出现去除重复外显子。"""
    if fingerprint(path) != fetch.REFERENCE_DIGEST:
        raise ValueError("mm10 基因注释的 SHA-256 不符。")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        observed = list(dict.fromkeys(row["GeneID"] for row in rows))
    if genes != observed:
        raise ValueError("计数表的基因标识或次序与 mm10 参考不符。")


def expression(path: Path, cells: list[Record]) -> tuple[list[str], np.ndarray]:
    """核对每列标题并保留按原始基因行序排列的每池计数，不拟合任何转换。"""
    genes = []
    data = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows, []) != ["", *(c.clone for c in cells)]:
            raise ValueError("SIS-seq 表头与样本标题或顺序不符。")
        for row in rows:
            if len(row) != len(cells) + 1 or not re.fullmatch(r"[0-9]+", row[0]):
                raise ValueError("SIS-seq 基因键或矩阵列数不符。")
            genes.append(row[0])
            try:
                data.append(np.asarray(row[1:], dtype=np.float64))
            except ValueError:
                raise ValueError("早期基因表达含无效计数。") from None
    if not genes or len(set(genes)) != len(genes):
        raise ValueError("基因键缺失或重复。")
    matrix = np.vstack(data).T
    if not np.isfinite(matrix).all() or np.any(matrix < 0) or np.any(matrix != np.floor(matrix)):
        raise ValueError("早期基因表达不是非负整数计数。")
    return genes, matrix


def verify(raw: Path) -> None:
    """核对两份固定输入，任何变化都要求重新审计来源。"""
    for name, expected in fetch.SHA256.items():
        if fingerprint(raw / name) != expected:
            raise ValueError(f"{name} 的 SHA-256 不符，请核查原始文件。")


def valid(record: Record, positive: bool) -> int:
    """只有合规非空早期池和非零表达才计入一个或两个可用分支。"""
    return record.status.count("valid") if positive and record.size else 0


def summary(records: list[Record], matrix: np.ndarray) -> dict:
    """只按早期条件和技术状态统计损耗。没有按亚型、克隆或表现分组的输出。"""
    positive = matrix.sum(axis=1) > 0
    branches = [valid(r, ok) for r, ok in zip(records, positive, strict=True)]
    nonempty = [r for r in records if r.size]
    usable = [r for r, ok in zip(records, positive, strict=True) if r.size and ok]
    size = Counter(r.size for r in records)

    def capacity(mask: list[bool]) -> dict[str, int]:
        """按固定资格同时报告至少一孔及双孔的容量。"""
        selected = [n for keep, n in zip(mask, branches, strict=True) if keep]
        return {"eligible": sum(n > 0 for n in selected), "paired": selected.count(2)}

    return {
        "sha256": fetch.SHA256,
        "columns": len(records),
        "genes": matrix.shape[1],
        "controls": size[0],
        "early_nonempty": len(nonempty),
        "early_usable": len(usable),
        "nonempty_zero_expression": len(nonempty) - len(usable),
        "over_ten": size[11],
        "early_pool_sizes": {str(n): size[n] for n in range(12)},
        "well_status": {
            branch: {stat: sum(r.status[i] == stat for r in nonempty) for stat in STATES}
            for i, branch in enumerate(BRANCHES)
        },
        "eligible_branches": {
            branch: sum(r.status[i] == "valid" for r in usable) for i, branch in enumerate(BRANCHES)
        },
        **capacity([True] * len(records)),
        "up_to_ten": capacity([r.size <= 10 for r in records]),
        "source_groups": {
            k: {
                "columns": sum(r.library == k for r in records),
                **capacity([r.library == k for r in records]),
            }
            for k in GROUPS
        },
    }


def assess(raw: Path, *, check_reference: bool = False) -> dict:
    """复核指纹、样本键、计数和合格分母，不留末期原值，不对任何真实样本制表。"""
    verify(raw)
    records = metadata(raw / fetch.SOFT)
    genes, matrix = expression(raw / fetch.MATRIX, records)
    if check_reference:
        reference(raw / fetch.REFERENCE, genes)
    return {"checked_gene_ids": check_reference, **summary(records, matrix)}


def main() -> None:
    """只输出质量摘要与候选数量。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="含 raw 子目录的工作目录")
    parser.add_argument("--reference", action="store_true", help="对照下载的 mm10 基因注释")
    args = parser.parse_args()
    try:
        report = assess(args.data / "raw", check_reference=args.reference)
    except (ValueError, KeyError, OSError, EOFError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
