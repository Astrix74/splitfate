"""两套小鼠培养实验共用的判卷和汇总步骤，确保游走与三种已发表的方法使用同一批细胞。"""

import csv
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from benches.research import checked_config, point, progress, summary, write_report
from methods.common import sample_unbarcoded
from splitfate import (
    Result,
    Study,
    load_study,
    paired_scores,
    run_study,
)

METHODS = ("cellrank", "cospar", "transport")
# 三份命运表生成时所用的 --max-cells。只限制方法能看到的细胞，不裁掉判卷用的结局。
MAX_CELLS = 9000


def method_study(study: Study, max_cells: int, *, sample_seed: int | None = None) -> Study:
    """在培养主问题上复用三种方法的抽样。保留全部带条码细胞，晚期的只供体检和计分。"""
    question = next(q for q in study.questions if q.key == "fate")
    cells = study.cells
    tagged = cells.clone != ""
    early = np.isin(cells.day, question.start_days)
    eligible = ~tagged & (early | np.isin(cells.day, question.fate_days))
    pool = list(zip(cells.day[eligible].tolist(), cells.cell[eligible].tolist(), strict=True))
    seed = study.seed if sample_seed is None else sample_seed
    sample = sample_unbarcoded(pool, int((tagged & early).sum()), max_cells, seed)
    keep = tagged | np.isin(cells.cell, list(sample))
    subset = replace(
        cells,
        cell=cells.cell[keep],
        clone=cells.clone[keep],
        day=cells.day[keep],
        type=cells.type[keep],
        columns={key: values[keep] for key, values in cells.columns.items()},
        features=cells.features[keep] if cells.features is not None else None,
    )
    return replace(study, cells=subset, questions=(question,))


def versus_raw_walk(point: Result) -> dict[str, object]:
    """只比较相同克隆和相同细胞抽样上的三份预测与原始游走。"""
    differences = paired_scores(point, "walk", point, METHODS)
    return {name: asdict(delta) for name, delta in differences.items()}


def unanswered(study: Study, tables: dict[str, Path]) -> dict[str, int]:
    """核对早期编号，防止误用其他抽样的表。只有无条码细胞可以缺行。"""
    cells = study.cells
    early = np.isin(cells.day, study.questions[0].start_days)
    allowed = set(cells.cell[early])
    required = set(cells.cell[early & (cells.clone != "")])
    counts = {}
    for name, path in tables.items():
        try:
            with path.open(encoding="utf-8-sig", newline="") as file:
                submitted = {row["cell"] for row in csv.DictReader(file, strict=True)}
        except (KeyError, csv.Error) as exc:
            raise ValueError(f"{path} 无法读取 cell 列，请检查表头和格式。") from exc
        if submitted - allowed:
            raise ValueError(f"{path} 含本次抽样以外的细胞，请核对抽样种子。")
        if missing := required - submitted:
            raise ValueError(f"{path} 缺少 {len(missing)} 个带条码早期细胞的答案。")
        counts[name] = len(allowed - submitted)
    return counts


def compare(folder: Path, fates: Path, destination: Path, *, optional: bool = False) -> None:
    """三张命运表齐全时单独重判培养主问题，另存相对未校准游走的配对分差。"""
    tables = {name: fates / f"{name}.csv" for name in METHODS}
    missing = [path.name for path in tables.values() if not path.is_file()]
    if missing:
        if optional:
            print(f"未重算 methods.json，缺少 {'、'.join(missing)}。")
            return
        raise ValueError(f"缺少命运表，请先生成 {'、'.join(missing)}。")
    path = checked_config(destination.parent.parent, folder)
    study = method_study(load_study(path), MAX_CELLS)
    unanswered(study, tables)
    result = run_study(study, questions=["fate"], fates=tables, progress=progress)
    report = summary(result)
    report["versus_raw_walk"] = versus_raw_walk(point(result))
    write_report(report, destination)
