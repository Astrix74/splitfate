"""校验五次抽样账目，在同一抽样的克隆上保留原始方法、校准与全部配对指标。"""

import argparse
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from benches.downloads import fingerprint
from benches.frozen import verify_history
from benches.method_comparison import MAX_CELLS, METHODS, method_study, unanswered
from benches.metrics import peer_metrics
from benches.reliability import audit
from benches.research import point
from splitfate import Result, Study, load_study, paired_scores, run_study, save


def ledger(source: dict, main: dict) -> dict[str, Any]:
    """只核验旧汇总能证明的事实，只有种子 0 有本次重建的逐细胞表。"""
    batches = source["samples"]
    if (
        source["max_cells"] != MAX_CELLS
        or [v["sample_seed"] for v in batches] != list(range(5))
        or batches[0]["inputs"] != main["inputs"]
    ):
        raise ValueError("旧表种子、输入或预算未对齐。")
    expected = {"walk", "walk_fit", "forest", "logistic", *METHODS, *(m + "_fit" for m in METHODS)}
    errors = []
    rows = []
    for b in batches:
        if set(b["entries"]) != expected or set(b["unanswered"]) != set(METHODS):
            raise ValueError("方法或缺答计数缺失。")
        inputs = {v["name"]: v for v in b["inputs"]}
        if set(inputs) != {"features.npz", "cells.csv.gz", *(m + ".csv" for m in METHODS)}:
            raise ValueError("输入名单不全。")
        if any(
            not re.fullmatch("[a-f0-9]{64}", v["sha256"]) or v["rows"] <= 0 for v in inputs.values()
        ):
            raise ValueError("历史指纹或行数无效。")
        values = {k: v["score"]["estimate"] for k, v in b["entries"].items()}
        for k, v in b["entries"].items():
            for name, key in (("logistic", "versus_baseline"), ("walk_fit", "versus_walk")):
                errors.append(abs(values[k] - values[name] - v[key]["estimate"]))
            if k in METHODS:
                errors.append(abs(values[k] - values["walk"] - b["versus_raw_walk"][k]["estimate"]))
            if b["sample_seed"] == 0:
                base = main["questions"][0]["result"]["entries"][k]["score"]
                errors.extend(
                    abs(v["score"][s] - base[s]) for s in ("estimate", "low", "high", "se")
                )
        rows.append(values)
    if not np.isfinite(errors).all() or max(errors) > 1e-10:
        raise ValueError("历史分差无法还原。")
    return {
        "batches": len(batches),
        "max_error": max(errors),
        "values": rows,
        "checks": len(errors),
        "unanswered": [b["unanswered"] for b in batches],
    }


def evaluate(
    study: Study, tables: dict[str, Path], budget: int, *, extra: tuple[str, ...] = ()
) -> tuple[dict[str, Any], Result]:
    """重用公共计分器完成克隆留出校准，额外比较同一方法校准前后和相对游走的分差。"""
    if set(tables) != {*METHODS, *extra}:
        raise ValueError("未收到完整方法表。")
    selected = method_study(study, budget, sample_seed=0)
    missing = unanswered(selected, tables)
    report = run_study(selected, questions=["fate"], fates=tables, learning_curve=False)
    result = point(report)
    rows = sorted(result.clones, key=lambda r: r.clone)
    p = np.array([list(r.branches.values()) for r in rows])
    forecasts = {k: np.array([r.forecasts[k] for r in rows]) for k in result.entries}
    stats = audit(p, forecasts, study.seed)
    stats["metrics"] = peer_metrics(result, study.seed)
    stats["unanswered"] = missing
    stats["calibration"] = {
        name: asdict(paired_scores(result, name, result, [name + "_fit"])[name + "_fit"])
        for name in ("walk", *tables)
    }
    stats["raw_walk"] = {
        k: asdict(v) for k, v in paired_scores(result, "walk", result, list(tables)).items()
    }
    stats["calibrated_walk"] = {
        k: asdict(v)
        for k, v in paired_scores(
            result, "walk_fit", result, [name + "_fit" for name in tables]
        ).items()
    }
    stats["inputs"] = [asdict(v) for v in report.inputs]
    stats["sampled_cells"] = int(np.sum(selected.cells.clone == "")) + int(
        np.sum(
            (selected.cells.clone != "")
            & np.isin(selected.cells.day, selected.questions[0].start_days)
        )
    )
    return stats, result


def main() -> None:
    """从显式列出的原始命运表判卷，保存每份答案与新旧证据的区别。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("larry", "celltag"))
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, action="append", required=True)
    parser.add_argument("--wot", action="store_true")
    args = parser.parse_args()
    ref = Path(__file__).parent / args.name / "results"
    old = json.loads((ref / "methods.json").read_text())
    history = ledger(json.loads((ref / "sampling.json").read_text()), old)
    tables = {p.stem: p for p in args.table}
    if len(tables) != len(args.table):
        raise ValueError("请勿重复提交相同方法。")
    study = load_study(args.study)
    stats, result = evaluate(study, tables, MAX_CELLS, extra=("wot",) if args.wot else ())
    if stats["sampled_cells"] != MAX_CELLS:
        raise ValueError("细胞预算没有对齐。")
    args.out.mkdir(exist_ok=True, parents=True)
    save(result, args.out / "private")
    checks = {v["name"]: v["sha256"] for v in old["inputs"]}
    stats["old_hashes"] = {k: fingerprint(tables[k]) == checks[k + ".csv"] for k in METHODS}
    stats["ledger"] = history
    # 原表的名单和重抽误差单独核对，新增答卷不参与旧表验收。
    original = {
        **stats,
        "models": {k: v for k, v in stats["models"].items() if k not in ("wot", "wot_fit")},
    }
    try:
        stats["precision"] = verify_history(original, old["questions"][0]["result"], 1e-6)
    except ValueError as exc:
        stats["precision_error"] = str(exc)
    with (args.out / "graph.json").open("x") as file:
        json.dump(stats, file, indent=2, allow_nan=False)
    if "precision_error" in stats:
        raise ValueError(stats["precision_error"])


if __name__ == "__main__":
    main()
