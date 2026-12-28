"""先体检再计算各研究的上限和分类对照，独立核对跨实验条码，只发布汇总。"""

import argparse
import csv
import gzip
import json
import os
import sys
from dataclasses import asdict, replace
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np

from benches.downloads import fingerprint
from benches.fatemap.barcodes import EXPERIMENTS
from benches.fatemap.states import SENSITIVITY
from splitfate import Study, load_study, make_bench, run, run_study, save

RESULTS = Path(__file__).parent / "results"
STUDIES = ("wm989", "wm983b", "untreated")


def screening(folder: Path) -> dict[str, object]:
    """在表达质控后的全部可靠条码上两两求交集。包括只测到一侧的克隆和未满入选门槛的 FM04。"""
    records = {}
    codes = {}
    for name, experiment in EXPERIMENTS.items():
        data = folder / experiment.study / "data"
        audit = json.loads((data / "screening.json").read_text(encoding="utf-8"))
        first, second = experiment.samples
        cultures: dict[str, set[str]] = {first.split("_")[0]: set(), second.split("_")[0]: set()}
        with gzip.open(data / "cells.csv.gz", "rt", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["clone"]:
                    cultures[row["culture"]].add(row["clone"])
        a, b = cultures.values()
        if len(a & b) != audit["pairs"]:
            raise ValueError(f"{name} 的成对克隆数与制表记录不符，请重新制表。")
        codes[name] = a | b
        records[name] = {**audit, "clones": len(codes[name])}
    return {
        "experiments": records,
        "shared_barcodes": {
            f"{a}_{b}": len(codes[a] & codes[b]) for a, b in combinations(codes, 2)
        },
    }


def sensitivity(study: Study, path: Path) -> dict[str, object]:
    """体检通过后只替换状态列，按编号对齐，保留同一批克隆、分支和重抽样设置。"""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        labels = {
            row["cell"]: tuple(row[name] for name in SENSITIVITY) for row in csv.DictReader(stream)
        }
    rows = np.asarray([labels[cell] for cell in study.cells.cell])
    question = next(q for q in study.questions if q.key == "fate")
    results: dict[str, object] = {}
    for name, states in zip(SENSITIVITY, rows.T, strict=True):
        changed = replace(study, cells=replace(study.cells, type=states), questions=(question,))
        point = run(make_bench(changed, question), learning_curve=False).timepoints[0]
        results[name] = {
            "pairs": point.counts.pairs,
            "classes": point.classes,
            "ceiling": asdict(point.ceiling),
        }
    return results


def summarize(path: Path) -> dict[str, object]:
    """保留正式题及五道数值题的公开汇总，含每份至少两个细胞的重算结果。逐克隆表只写入临时目录。"""
    study = load_study(path / "study.toml")
    result = run_study(study, walk=False, learning_curve=False)
    if not result.questions:
        raise ValueError(f"{study.name} 的体检未通过，请先运行 splitfate check。")
    with TemporaryDirectory() as tmp:
        save(result, tmp)
        summary: dict[str, object] = json.loads((Path(tmp) / "study.json").read_bytes())
    summary["sensitivity"] = sensitivity(study, path / "data/cells.csv.gz")
    return summary


def write_summary(path: Path, summary: dict[str, object], start: float) -> None:
    """完整结果核对后写入汇总目录。耗时和 SHA-256 只打印，不影响复算指纹。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{path.name} · {perf_counter() - start:.2f} s · SHA-256 {fingerprint(path)}", flush=True)


def main() -> None:
    """默认复算全部结果，也可指定一项研究或单独核对条码。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="工作目录。 Working directory.")
    parser.add_argument("--out", type=Path, default=RESULTS, help="汇总目录。 Summary directory.")
    parser.add_argument(
        "--only",
        choices=["screening", *STUDIES],
        help="只算一项。 Run one analysis.",
    )
    args = parser.parse_args()
    try:
        if args.only in (None, "screening"):
            start = perf_counter()
            write_summary(args.out / "screening.json", screening(args.data), start)
        for study in STUDIES:
            if args.only not in (None, study):
                continue
            start = perf_counter()
            write_summary(
                args.out / f"{study}.json",
                summarize(args.data / study),
                start,
            )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
