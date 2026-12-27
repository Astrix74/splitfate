"""先体检再判 LARRY 三项研究，保存不含克隆明细的汇总。三份命运表齐全时另判培养实验的主问题。"""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

if __name__ == "__main__":
    # 直接按文件名运行时，Python 只把脚本所在目录加入搜索路径。抽样函数在仓库根目录的 methods 下。
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    # 在载入 NumPy 前限制矩阵运算的线程，避免与并行训练的树争用处理器。
    for variable in (
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        os.environ[variable] = "1"

import numpy as np
from sklearn.metrics import roc_auc_score  # type: ignore[import-untyped]

from methods.common import sample_unbarcoded
from splitfate import (
    Study,
    StudyResult,
    TimeResult,
    load_study,
    make_bench,
    run,
    run_study,
    save,
    show,
)

_FOLDER = Path(__file__).parent
_STUDIES = ("culture", "transplant", "cytokines")
_METHODS = ("cellrank", "cospar", "transport")
# 三份命运表生成时所用的 --max-cells。只限制方法能看到的细胞，不裁掉判卷用的结局。
_MAX_CELLS = 9000


def method_study(study: Study, max_cells: int) -> Study:
    """在培养主问题上复用三种方法的抽样。保留全部带条码细胞，晚期的只供体检和计分。"""
    question = next(q for q in study.questions if q.key == "fate")
    cells = study.cells
    tagged = cells.clone != ""
    early = np.isin(cells.day, question.start_days)
    eligible = ~tagged & (early | np.isin(cells.day, question.fate_days))
    pool = list(zip(cells.day[eligible].tolist(), cells.cell[eligible].tolist(), strict=True))
    sample = sample_unbarcoded(pool, int((tagged & early).sum()), max_cells, study.seed)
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


def versus_raw_walk(study: Study, point: TimeResult) -> dict[str, object]:
    """只把评估克隆和已有的原始预测交回判卷程序。第一份预测表是未校准的游走，分差仍按组配对重抽。"""
    question = next(q for q in study.questions if q.key == "fate")
    bench = make_bench(study, question)
    assert isinstance(bench.outcomes, dict)
    groups = [row.group for row in point.groups]
    keep = np.isin(bench.outcomes["group"], groups)
    outcomes = {key: values[keep] for key, values in bench.outcomes.items()}
    predictions = {
        ("raw_walk" if name == "walk" else name): {
            "group": groups,
            **{
                label: [row.forecasts[name][i] for row in point.groups]
                for i, label in enumerate(point.classes)
            },
        }
        for name in ("walk", *_METHODS)
    }
    result = run(replace(bench, observations=None, outcomes=outcomes), predictions=predictions)
    return {name: asdict(result.entries[name].versus_baseline) for name in _METHODS}


def summary(result: StudyResult) -> dict[str, Any]:
    """读取公开接口写出的研究汇总，随临时目录清除同批生成的逐组表。"""
    with TemporaryDirectory() as folder:
        save(result, folder)
        data: dict[str, Any] = json.loads((Path(folder) / "study.json").read_bytes())
    return data


def _checked(result: StudyResult) -> StudyResult:
    """体检要求停止时显示原因，避免用一份空的成绩单覆盖已有结果。"""
    if not result.questions:
        show(result)
        raise SystemExit(3)
    return result


def _point(result: StudyResult, key: str) -> TimeResult:
    """按题目短名取培养实验的预测结果，调整配置里的题序不影响两个对照。"""
    answer = next(q.result for q in result.questions if q.key == key)
    assert answer is not None
    return answer.timepoints[0]


def sensitivity(study: Study, fate: TimeResult, path: Path) -> dict[str, object]:
    """只换坐标再判主问题。把正式坐标下的留出预测一起交卷，得到两份逻辑回归得分差的配对区间。"""
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    with np.load(path, allow_pickle=False) as archive:
        ids, values = archive["cell"], archive["values"]
    cells = study.cells
    if ids.ndim != 1 or len(ids) != len(cells.cell) or set(ids) != set(cells.cell):
        raise ValueError(f"{path.name} 的细胞编号与谱系表不符，请重新运行 prepare.py。")
    if values.ndim != 2 or len(values) != len(ids):
        raise ValueError(f"{path.name} 应为每个细胞提供一行坐标，请重新运行 prepare.py。")
    index = {cell: i for i, cell in enumerate(ids)}
    aligned = values[[index[cell] for cell in cells.cell]]
    day2 = replace(study, cells=replace(cells, features=aligned), inputs=())
    original: dict[str, list[str] | list[float]] = {
        "group": [g.group for g in fate.groups],
        **{
            name: [g.forecasts["logistic"][i] for g in fate.groups]
            for i, name in enumerate(fate.classes)
        },
    }
    result = run_study(
        day2,
        questions=["fate"],
        predictions={"all_days": original},
        walk=False,
        learning_curve=False,
    )
    entries = _point(_checked(result), "fate").entries
    return {
        "input": {"name": path.name, "sha256": digest, "rows": len(ids)},
        "score": asdict(entries["logistic"].score),
        "all_days_minus_day2": asdict(entries["all_days"].versus_baseline),
    }


def fatescore(study: Study, point: TimeResult) -> dict[str, int | float]:
    """按 fatescore 的标签定义筛选 myeloid 的评估克隆，用原始随机游走的克隆平均概率算 AUROC。"""
    cells = study.cells
    question = next(q for q in study.questions if q.key == "myeloid")
    early = set(cells.clone[np.isin(cells.day, question.start_days)]) - {""}
    # 原作者的 02b_labels.py 合并两天、两孔的全部成熟细胞，按细胞数投票，不能平均两孔的比例。
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for i in np.flatnonzero(np.isin(cells.day, question.fate_days)):
        if cells.clone[i] in early and cells.type[i] not in ("", "Undifferentiated"):
            counts[cells.clone[i]][cells.type[i]] += 1

    # 99_calibrated_table.py 要求至少三个成熟后代。并列时中性粒优先，其次是单核，再是其他类型。
    labels = {}
    for clone, types in counts.items():
        if types.total() >= 3:
            most = max(types.values())
            if types["Neutrophil"] == most or types["Monocyte"] == most:
                labels[clone] = types["Neutrophil"] == most

    # 本题只有两个终点类型，walk 已对每个早期细胞给出两类内的概率，再在克隆内取平均。
    column = point.classes.index("Neutrophil")
    groups = [g for g in point.groups if g.group in labels]
    target = [labels[g.group] for g in groups]
    if len(set(target)) < 2:
        raise ValueError("符合 fatescore 筛法的评估克隆不足两类，无法计算 AUROC。")
    scores = [g.forecasts["walk"][column] for g in groups]
    return {
        "eligible": len(labels),
        "eligible_neutrophil": sum(labels.values()),
        "groups": len(groups),
        "neutrophil": sum(target),
        "auroc": float(roc_auc_score(target, scores)),
    }


def _progress(index: int, total: int, name: str) -> None:
    """判卷耗时较久，在每道题开算时说明进度。"""
    print(f"正在计算第 {index}/{total} 题，{name}", flush=True)


def write_summary(name: str, study: Study, result: StudyResult, data: Path) -> None:
    """培养实验另做坐标和文献对照。所有对照完成后才写出这项研究的汇总。"""
    report = summary(_checked(result))
    if name == "methods":
        report["versus_raw_walk"] = versus_raw_walk(study, _point(result, "fate"))
    if name == "culture":
        report["fatescore"] = fatescore(study, _point(result, "myeloid"))
        print("正在用第 2 天的坐标复算逻辑回归", flush=True)
        report["sensitivity"] = sensitivity(
            study, _point(result, "fate"), data / "culture/data/features_day2.npz"
        )
    path = _FOLDER / "results" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"已保存 results/{path.name}", flush=True)


def main() -> None:
    """依次判三项研究。也可只复算一项，或等三份逐细胞命运表生成后单独给它们打分。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=(*_STUDIES, "methods"), help="只运行指定的一项")
    parser.add_argument("--data", type=Path, default=_FOLDER, help="包含各研究子目录的文件夹")
    parser.add_argument("--fates", type=Path, default=_FOLDER / "fates", help="逐细胞命运表目录")
    args = parser.parse_args()
    tables = {name: args.fates / f"{name}.csv" for name in _METHODS}
    try:
        for name in _STUDIES:
            if args.study is None or args.study == name:
                study = load_study(args.data / name / "study.toml")
                result = run_study(study, progress=_progress)
                write_summary(name, study, result, args.data)
        if args.study in (None, "methods"):
            missing = [path.name for path in tables.values() if not path.is_file()]
            if missing:
                if args.study == "methods":
                    parser.error(f"缺少命运表，请先生成 {'、'.join(missing)}。")
                print(f"未重算 methods.json，缺少 {'、'.join(missing)}。")
                return
            study = method_study(load_study(args.data / "culture/study.toml"), _MAX_CELLS)
            result = run_study(study, questions=["fate"], fates=tables, progress=_progress)
            write_summary("methods", study, result, args.data)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
