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
from threadpoolctl import threadpool_limits

from benches.downloads import fingerprint
from benches.fatemap import diagnostics, states
from benches.fatemap.barcodes import EXPERIMENTS
from splitfate import Array, Study, load_study, make_bench, run, run_study, save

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


def profile(study: Study, labels: Array, reference: Array, paired: Array) -> dict[str, object]:
    """按六类汇总质控后的全部细胞。培养占比以各自的细胞数为分母，标志基因用未减均值的对数表达。"""
    cells = study.cells
    samples = cells.columns["culture"]
    cultures = {str(name): samples == name for name in np.unique(samples)}
    tagged = cells.clone != ""
    if np.any(tagged & reference):
        raise ValueError("参考细胞里出现了有克隆编号的细胞，请重新制表。")
    markers = {gene: cells.columns[gene].astype(float) for gene in states.MARKERS}
    result: dict[str, object] = {}
    for label in np.unique(labels):
        members = labels == label
        size = int(members.sum())
        row: dict[str, object] = {
            "cells": size,
            "paired_cells": int(np.sum(members & paired)),
            "by_culture": {name: float(members[mask].mean()) for name, mask in cultures.items()},
            "marker_means": {
                gene: float(values[members].mean()) for gene, values in markers.items()
            },
        }
        # 两个方向都列出，分别回答“该类中多少是参考细胞”和“参考细胞有多少落在该类”。
        for key, mask in (("reference", reference), ("tagged", tagged)):
            count = int(np.sum(mask & members))
            row[key] = {
                "cells": count,
                "share_of_class": count / size,
                "share_of_group": count / int(mask.sum()),
            }
        result[str(label)] = row
    return result


def score_states(
    study: Study,
    labels: Array,
    paired: diagnostics.Pairs,
    features: Array,
    reference: Array,
    k: int,
) -> dict[str, object]:
    """按固定分类计算上限、按培养校正的上限和比例差，再单独核对更换初始中心的影响。"""
    summary = diagnostics.composition(paired, labels)
    estimate = None
    if len(np.unique(labels[paired.selected])) == 1:
        summary.update(ceiling=None, adjusted=None, reason="no_variation")
    else:
        question = next(q for q in study.questions if q.key == "fate")
        changed = replace(study, cells=replace(study.cells, type=labels), questions=(question,))
        point = run(make_bench(changed, question), learning_curve=False).timepoints[0]
        estimate = point.ceiling.estimate
        summary["ceiling"] = asdict(point.ceiling)
        summary["adjusted"] = asdict(point.adjusted) if point.adjusted is not None else None
    summary["seed_range"] = diagnostics.seed_range(paired, features, reference, k, estimate)
    return summary


def sensitivity(study: Study, data: Path, paired: diagnostics.Pairs) -> dict[str, object]:
    """体检通过后按细胞编号对齐两套投影和分类。所有对照共用成对克隆和抽样设置。"""
    with gzip.open(data / "cells.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        by_id = {row["cell"]: row for row in csv.DictReader(stream)}
    rows = [by_id[cell] for cell in study.cells.cell]
    results: dict[str, object] = {}
    samples = study.cells.columns["culture"]
    with np.load(data / "features.npz", allow_pickle=False) as archive, threadpool_limits(limits=1):
        index = {cell: i for i, cell in enumerate(archive["cell"])}
        order = [index[cell] for cell in study.cells.cell]
        for rule, prefix in (("no_qualifying_barcode", ""), ("no_reads", "strict_")):
            reference = np.asarray([row[prefix + "reference"] == "1" for row in rows])
            raw = archive[prefix + "uncentered"][order]
            centered = states.center(raw, samples, reference)
            scores = {}
            for name, k in {"type": 6, **states.SENSITIVITY}.items():
                labels = np.asarray([row[prefix + name] for row in rows])
                features = raw if name.startswith("uncentered") else centered
                scores[name] = score_states(study, labels, paired, features, reference, k)
            main = np.asarray([row[prefix + "type"] for row in rows])
            results[rule] = {
                **scores.pop("type"),
                "cultures": paired.cultures.tolist(),
                "reference_cells": int(reference.sum()),
                "components": raw.shape[1],
                "distance": {
                    "uncentered": diagnostics.distance(paired, raw),
                    "centered": diagnostics.distance(paired, centered),
                },
                "profile": profile(study, main, reference, paired.selected),
                "alternatives": scores,
            }
    return results


def summarize(path: Path) -> dict[str, object]:
    """正式题和五道数值题共用一次体检。无变异的题保留原因，不影响其余题和分类对照。"""
    study = load_study(path / "study.toml")
    paired = diagnostics.pairs(study.cells.clone, study.cells.columns["culture"])
    selected = []
    for q in study.questions:
        values = (
            study.cells.type
            if q.outcome == "type"
            else study.cells.columns[q.outcome].astype(float)
        )
        if len(np.unique(values[paired.selected])) != 1:
            selected.append(q.key)
    result = run_study(study, questions=selected, walk=False, learning_curve=False)
    if not result.questions:
        raise ValueError(f"{study.name} 的体检未通过，请先运行 splitfate check。")
    with TemporaryDirectory() as tmp:
        save(result, tmp)
        summary = json.loads((Path(tmp) / "study.json").read_bytes())
    scored = {q["key"]: q for q in summary["questions"]}
    summary["questions"] = [
        scored.get(q.key, {"key": q.key, "name": q.name, "result": None, "reason": "no_variation"})
        for q in study.questions
    ]
    summary["settings"]["coordinates"] = study.coordinates
    summary["sensitivity_settings"] = {
        "kmeans_seeds": list(states.SEEDS),
        "kmeans_n_init": states.INITIALIZATIONS,
        "swaps": diagnostics.SWAPS,
        "swap_seed": diagnostics.SWAP_SEED,
    }
    summary["sensitivity"] = sensitivity(study, path / "data", paired)
    return dict(summary)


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
