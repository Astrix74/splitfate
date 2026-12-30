"""先体检再判 LARRY 三项研究，保存不含克隆明细的汇总。三份命运表齐全时另判培养实验的主问题。"""

import argparse
import os
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from hashlib import file_digest
from pathlib import Path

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

from benches.method_comparison import compare
from benches.research import checked_config, point, progress, summary, write_report
from splitfate import Result, Study, StudyResult, load_study, run_study

_FOLDER = Path(__file__).parent
_STUDIES = ("culture", "transplant", "cytokines")


def sensitivity(study: Study, fate: Result, path: Path) -> dict[str, object]:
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
        "clone": [g.clone for g in fate.clones],
        **{
            name: [g.forecasts["logistic"][i] for g in fate.clones]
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
    entries = point(result).entries
    return {
        "input": {"name": path.name, "sha256": digest, "rows": len(ids)},
        "score": asdict(entries["logistic"].score),
        "all_days_minus_day2": asdict(entries["all_days"].versus_baseline),
    }


def fatescore(study: Study, point: Result) -> dict[str, int | float]:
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
    clones = [g for g in point.clones if g.clone in labels]
    target = [labels[g.clone] for g in clones]
    if len(set(target)) < 2:
        raise ValueError("符合 fatescore 筛法的评估克隆不足两类，无法计算 AUROC。")
    scores = [g.forecasts["walk"][column] for g in clones]
    return {
        "eligible": len(labels),
        "eligible_neutrophil": sum(labels.values()),
        "clones": len(clones),
        "neutrophil": sum(target),
        "auroc": float(roc_auc_score(target, scores)),
    }


def write_summary(name: str, study: Study, result: StudyResult, data: Path) -> None:
    """培养实验另做坐标和文献对照。所有对照完成后才写出这项研究的汇总。"""
    report = summary(result)
    if name == "culture":
        report["fatescore"] = fatescore(study, point(result, "myeloid"))
        print("正在用第 2 天的坐标复算逻辑回归", flush=True)
        report["sensitivity"] = sensitivity(
            study, point(result, "fate"), data / "culture/data/features_day2.npz"
        )
    write_report(report, _FOLDER / "results" / f"{name}.json")


def main() -> None:
    """依次判三项研究。也可只复算一项，或等三份逐细胞命运表生成后单独给它们打分。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=(*_STUDIES, "methods"), help="只运行指定的一项")
    parser.add_argument("--data", type=Path, default=_FOLDER, help="包含各研究子目录的文件夹")
    parser.add_argument("--fates", type=Path, default=_FOLDER / "fates", help="逐细胞命运表目录")
    args = parser.parse_args()
    try:
        for name in _STUDIES:
            if args.study is None or args.study == name:
                study = load_study(checked_config(_FOLDER, args.data, f"{name}/study.toml"))
                result = run_study(study, progress=progress)
                write_summary(name, study, result, args.data)
        if args.study in (None, "methods"):
            compare(
                args.data, args.fates, _FOLDER / "results/methods.json", optional=args.study is None
            )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
