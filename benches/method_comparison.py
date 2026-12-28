"""两套小鼠培养实验共用的判卷和汇总步骤，确保游走与三种已发表的方法使用同一批细胞。"""

import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from methods.common import sample_unbarcoded
from splitfate import (
    Result,
    Study,
    StudyResult,
    load_study,
    make_bench,
    run,
    run_study,
    save,
    show,
)

_METHODS = ("cellrank", "cospar", "transport")
# 三份命运表生成时所用的 --max-cells。只限制方法能看到的细胞，不裁掉判卷用的结局。
_MAX_CELLS = 9000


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


def versus_raw_walk(study: Study, point: Result) -> dict[str, object]:
    """只把评估克隆和已有的原始预测交回判卷程序。第一份预测表是未校准的游走，分差仍按克隆配对重抽。"""
    question = next(q for q in study.questions if q.key == "fate")
    bench = make_bench(study, question)
    assert isinstance(bench.outcomes, dict)
    clones = [row.clone for row in point.clones]
    keep = np.isin(bench.outcomes["clone"], clones)
    outcomes = {key: values[keep] for key, values in bench.outcomes.items()}
    predictions = {
        ("raw_walk" if name == "walk" else name): {
            "clone": clones,
            **{
                label: [row.forecasts[name][i] for row in point.clones]
                for i, label in enumerate(point.classes)
            },
        }
        for name in ("walk", *_METHODS)
    }
    result = run(replace(bench, observations=None, outcomes=outcomes), predictions=predictions)
    return {name: asdict(result.entries[name].versus_baseline) for name in _METHODS}


def summary(result: StudyResult) -> dict[str, Any]:
    """读取公开接口写出的研究汇总，随临时目录清除同批生成的逐克隆表。"""
    with TemporaryDirectory() as folder:
        save(_checked(result), folder)
        data: dict[str, Any] = json.loads((Path(folder) / "study.json").read_bytes())
    return data


def _checked(result: StudyResult) -> StudyResult:
    """体检要求停止时显示原因，避免用一份空的成绩单覆盖已有结果。"""
    if not result.questions:
        show(result)
        raise SystemExit(3)
    return result


def point(result: StudyResult, key: str = "fate") -> Result:
    """按题目短名取培养实验的预测结果，调整配置里的题序不影响两个对照。"""
    answer = next(q.result for q in _checked(result).questions if q.key == key)
    assert answer is not None
    return answer


def progress(index: int, total: int, name: str) -> None:
    """判卷耗时较久，在每道题开算时说明进度。"""
    print(f"正在计算第 {index}/{total} 题，{name}", flush=True)


def write_report(report: dict[str, Any], destination: Path) -> None:
    """各项对照都成功后才写入汇总，拒绝无法用标准 JSON 表示的数值。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"已保存 results/{destination.name}", flush=True)


def compare(folder: Path, fates: Path, destination: Path, *, optional: bool = False) -> None:
    """三张命运表齐全时单独重判培养主问题，另存相对未校准游走的配对分差。"""
    tables = {name: fates / f"{name}.csv" for name in _METHODS}
    missing = [path.name for path in tables.values() if not path.is_file()]
    if missing:
        if optional:
            print(f"未重算 methods.json，缺少 {'、'.join(missing)}。")
            return
        raise ValueError(f"缺少命运表，请先生成 {'、'.join(missing)}。")
    study = method_study(load_study(folder / "culture/study.toml"), _MAX_CELLS)
    result = run_study(study, questions=["fate"], fates=tables, progress=progress)
    report = summary(result)
    report["versus_raw_walk"] = versus_raw_walk(study, point(result))
    write_report(report, destination)
