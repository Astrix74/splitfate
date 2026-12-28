"""将两份 GEO 表达矩阵按细胞编号与 Figshare 条码对应，质控后用无条码细胞建立状态。"""

import argparse
import csv
import gzip
import io
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
from scipy.io import mmread
from scipy.sparse import csc_array, csr_array, vstack

from benches.expression import Array, normalize
from benches.fatemap import fetch
from benches.fatemap.barcodes import (
    EXPERIMENTS,
    Barcodes,
    Experiment,
    Samples,
    check_samples,
    read_barcodes,
)
from benches.fatemap.states import MARKERS, classify

HERE = Path(__file__).parent


@dataclass(frozen=True)
class Culture:
    """一个样本通过质控的细胞和稀疏计数。两份培养合并前核对基因编号和名称。"""

    cells: Array
    genes: Array
    counts: csr_array


def quality(counts: csr_array, symbols: Array, experiment: Experiment) -> Array:
    """复现每个样本的表达质控。只用至少三个细胞测到的基因计算检出数和线粒体占比。"""
    detected = np.bincount(counts.indices, minlength=len(symbols)) >= 3
    # 不复制整个稀疏矩阵。用各行的非零列号计算合格基因数。
    totals = counts @ detected.astype(np.int32)
    mito = counts @ (detected & np.char.startswith(symbols, "MT-")).astype(np.int32)
    n_genes = np.diff(np.r_[0, np.cumsum(detected[counts.indices], dtype=np.int32)][counts.indptr])
    return np.asarray(
        (n_genes > 200)
        & (n_genes < experiment.max_genes)
        & (100 * mito < experiment.max_mito * totals)
    )


def read_ids(raw: Path, sample: str) -> Array:
    """从表达矩阵列名去掉固定的 10x 尾号。原顺序保留到矩阵与编号一起排序。"""
    with gzip.open(raw / f"{sample}_barcodes.tsv.gz", "rt", encoding="ascii") as stream:
        ids = [line.strip() for line in stream]
    if len(set(ids)) != len(ids) or not all(cell.endswith("-1") for cell in ids):
        raise ValueError(f"{sample} 的细胞编号重复或尾号有误。")
    return np.asarray([cell[:-2] for cell in ids])


def read_culture(raw: Path, sample: str, cells: Array, experiment: Experiment) -> Culture:
    """一次只展开一个稀疏文库。先按编号排列行列，消除原始细胞和基因顺序对后续计算的影响。"""
    with gzip.open(raw / f"{sample}_features.tsv.gz", "rt", encoding="utf-8") as stream:
        genes = np.asarray([line.rstrip().split("\t")[:2] for line in stream])
    counts = csr_array(mmread(raw / f"{sample}_matrix.mtx.gz", spmatrix=False).T, dtype=np.int32)
    if counts.shape != (len(cells), len(genes)) or len(set(genes[:, 0])) != len(genes):
        raise ValueError(f"{sample} 的矩阵维度与细胞或基因不符，或基因编号重复。")
    counts.eliminate_zeros()
    keep = quality(counts, genes[:, 1], experiment)
    rows = np.flatnonzero(keep)[np.argsort(cells[keep])]
    columns = np.argsort(genes[:, 0])
    filtered = counts[rows][:, columns]
    filtered.sort_indices()
    return Culture(cells[rows], genes[columns], filtered)


def paired(ids: Samples, barcodes: Barcodes, minimum: int) -> int:
    """在指定的 GEO 细胞内数两份都有的克隆，用于核对表达质控前后和 FM04 的入选条件。"""
    clones = barcodes.clones(minimum)
    by_sample = [{clones[i, c] for c in cells if (i, c) in clones} for i, cells in enumerate(ids)]
    return len(by_sample[0] & by_sample[1])


def write_cells(
    data: Path, cultures: list[Culture], barcodes: Barcodes, experiment: Experiment, eligible: bool
) -> dict[str, list[int]]:
    """写出本地谱系表。只有入选研究才做分类和标志基因题，未入选实验只保留跨实验核对所需的条码。"""
    if not np.array_equal(cultures[0].genes, cultures[1].genes):
        raise ValueError("两份培养的基因编号或名称不同。")
    keys = [(i, cell) for i, culture in enumerate(cultures) for cell in culture.cells.tolist()]
    samples = np.asarray([i for i, _ in keys])
    ids = np.asarray([f"{experiment.samples[i].split('_')[0]}:{cell}" for i, cell in keys])
    # 无达标条码和完全无读段分别拟合。未获克隆编号的多重命中不能混入任何一套参考细胞。
    qualifying = barcodes.qualifying(experiment.minimum)
    reference = np.asarray([key not in qualifying for key in keys])
    strict = np.asarray([cell not in barcodes.seen[i] for i, cell in keys])
    assignments = barcodes.clones(experiment.minimum)
    clones = [assignments.get(key, "") for key in keys]
    columns: dict[str, Array] = {}
    if eligible:
        # 质控只决定保留哪些细胞。归一化用该细胞原始总量，选基因时不使用带条码细胞的表达。
        matrix = normalize(csc_array(vstack([x.counts for x in cultures], format="csc")))
        symbols = cultures[0].genes[:, 1]
        states = classify(matrix, symbols, samples, reference)
        columns.update(states.labels)
        original = classify(matrix, symbols, samples, strict)
        columns.update({f"strict_{key}": values for key, values in original.labels.items()})
        for marker in MARKERS:
            (gene,) = np.flatnonzero(symbols == marker)
            columns[marker] = matrix[:, [gene]].toarray().ravel()
        # 通用体检仍只读 values。两种参考口径下的原始投影供位置核对和换种子使用。
        np.savez_compressed(
            data / "features.npz",
            cell=ids,
            values=states.features,
            uncentered=states.uncentered,
            strict_uncentered=original.uncentered,
        )
    # day=0 以这次唯一的终点采样为时间原点，不推断实际培养天数。
    with (
        gzip.GzipFile(data / "cells.csv.gz", "wb", mtime=0) as packed,
        io.TextIOWrapper(packed, encoding="utf-8", newline="") as stream,
    ):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["cell", "clone", "day", "culture", "reference", "strict_reference", *columns]
        )
        for j, (i, _) in enumerate(keys):
            writer.writerow(
                [
                    ids[j],
                    clones[j],
                    0,
                    experiment.samples[i].split("_")[0],
                    int(reference[j]),
                    int(strict[j]),
                    *(col[j] for col in columns.values()),
                ]
            )
    return {
        name: [int(np.sum(mask & (samples == i))) for i in range(2)]
        for name, mask in (("reference", reference), ("strict_reference", strict))
    }


def prepare(folder: Path, name: str) -> None:
    """从已核验的原文生成一项研究和筛选记录。FM04 未达门槛时只参与条码核对。"""
    experiment = EXPERIMENTS[name]
    data = folder / experiment.study / "data"
    raw = folder / "raw"
    start = perf_counter()
    fetch.verify(raw, name)
    ids = [read_ids(raw, sample) for sample in experiment.samples]
    all_ids: Samples = set(ids[0].tolist()), set(ids[1].tolist())
    barcodes = read_barcodes(
        raw / f"{name}.tsv.gz", all_ids, count_rows=name == "FM01", minimum=experiment.minimum
    )
    check_samples(all_ids, barcodes.seen, experiment.overlaps)
    matched = perf_counter()
    cultures = [
        read_culture(raw, sample, cells, experiment)
        for sample, cells in zip(experiment.samples, ids, strict=True)
    ]
    filtered: Samples = set(cultures[0].cells.tolist()), set(cultures[1].cells.tolist())
    pairs = paired(filtered, barcodes, experiment.minimum)
    eligible = name != "FM04" or pairs >= 50
    if eligible and not (HERE / experiment.study / "study.toml").is_file():
        raise ValueError(f"{name} 已达到入选门槛，请核对原始文件与筛选规则。")
    cleaned = perf_counter()
    data.mkdir(parents=True, exist_ok=True)
    reference = write_cells(data, cultures, barcodes, experiment, eligible)
    audit = {
        "samples": experiment.samples,
        "overlaps": experiment.overlaps,
        "minimum": experiment.minimum,
        "before_qc": [len(x) for x in all_ids],
        "after_qc": [len(x) for x in filtered],
        **reference,
        "pairs_before_qc": paired(all_ids, barcodes, experiment.minimum),
        "pairs": pairs,
        "included": eligible,
    }
    if name == "FM04":
        audit["pairs_at_4_before_qc"] = paired(all_ids, barcodes, 4)
        audit["pairs_at_4"] = paired(filtered, barcodes, 4)
    if eligible:
        shutil.copyfile(HERE / experiment.study / "study.toml", data.parent / "study.toml")
    (data / "screening.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(name, audit, flush=True)
    print(
        f"核对条码 / Barcodes {matched - start:.2f} s · 表达质控 / Quality control {cleaned - matched:.2f} s · 制表 / Preparation {perf_counter() - cleaned:.2f} s",
        flush=True,
    )


def main() -> None:
    """依次处理各实验，单次只保留一对培养的矩阵。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="工作目录。 Working directory.")
    parser.add_argument(
        "--experiment", choices=EXPERIMENTS, help="只整理一项实验。 Prepare one experiment."
    )
    args = parser.parse_args()
    try:
        for name in [args.experiment] if args.experiment else EXPERIMENTS:
            prepare(args.data, name)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
