"""先体检，再判 CellTag-multi 的两道题和主问题的两项坐标对照。仓库只保留汇总。"""

import argparse
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    # 在载入 NumPy 前固定矩阵运算线程数，避免并行求和改变末位。
    for variable in (
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        os.environ[variable] = "1"

import numpy as np
from scipy.spatial import cKDTree

from benches.downloads import fingerprint
from splitfate import (
    Array,
    Study,
    StudyResult,
    TimeResult,
    load_study,
    make_bench,
    run_study,
    save,
    show,
)
from splitfate import run as grade

# 仅用于两天是否混合的检查。正式游走的邻居数由 splitfate 决定。
NEIGHBORS = 15


def progress(index: int, total: int, name: str) -> None:
    """体检通过后，在每道题开始时显示进度。"""
    print(f"正在计算第 {index}/{total} 题，{name}", flush=True)


def fate(result: StudyResult) -> TimeResult:
    """取主问题的逐克隆留出预测。任一套坐标的体检要求停止时都保留上次汇总。"""
    if not result.questions:
        show(result)
        raise SystemExit(3)
    answer = next(q.result for q in result.questions if q.key == "fate")
    assert answer is not None
    return answer.timepoints[0]


def paired(study: Study, first: TimeResult, second: TimeResult, method: str) -> dict[str, float]:
    """只交两套坐标中同一方法的留出预测，按克隆配对重抽。公开判卷接口以第一份为参照。"""
    question = next(q for q in study.questions if q.key == "fate")
    bench = make_bench(study, question)
    assert isinstance(bench.outcomes, dict)
    groups = {row.group for row in first.groups}
    if groups != {row.group for row in second.groups} or first.classes != second.classes:
        raise ValueError("两套坐标的评估克隆或结局类型不同，无法配对。")
    keep = np.isin(bench.outcomes["group"], list(groups))
    outcomes = {key: values[keep] for key, values in bench.outcomes.items()}
    predictions = {
        name: {
            "group": [row.group for row in point.groups],
            **{
                label: [row.forecasts[method][i] for row in point.groups]
                for i, label in enumerate(point.classes)
            },
        }
        for name, point in (("first", first), ("second", second))
    }
    result = grade(
        replace(bench, observations=None, outcomes=outcomes),
        predictions=predictions,
        learning_curve=False,
    )
    return asdict(result.entries["second"].versus_baseline)


def rescore(study: Study, features: Array, *, walk: bool) -> TimeResult:
    """只替换特征，沿用原来的克隆分组、折数和种子。对照不重复计算学习曲线。"""
    changed = replace(study, cells=replace(study.cells, features=features), inputs=())
    return fate(run_study(changed, questions=["fate"], walk=walk, learning_curve=False))


def early_models(study: Study, original: TimeResult, path: Path) -> dict[str, object]:
    """按细胞编号对齐只用早期无编号细胞建立的坐标，比较两种早期模型的得分。"""
    with np.load(path, allow_pickle=False) as data:
        ids, values = data["cell"], data["values"]
    cells = study.cells
    if ids.ndim != 1 or len(ids) != len(cells.cell) or set(ids) != set(cells.cell):
        raise ValueError(f"{path.name} 的细胞编号与谱系表不符，请重新运行 prepare.py。")
    if cells.features is None or values.shape != cells.features.shape:
        raise ValueError(f"{path.name} 的坐标形状与正式坐标不同，请重新运行 prepare.py。")
    index = {cell: i for i, cell in enumerate(ids)}
    early = rescore(study, values[[index[c] for c in cells.cell]], walk=False)
    return {
        "input": {"name": path.name, "sha256": fingerprint(path), "rows": len(ids)},
        **{
            model: {
                "score": asdict(early.entries[model].score),
                "all_days_minus_early": paired(study, early, original, model),
            }
            for model in ("logistic", "forest")
        },
    }


def day_shift(study: Study) -> tuple[Array, dict[str, int | float]]:
    """在原坐标的无编号细胞中检查两天的混合程度，再把全部晚期细胞平移到早期均值。"""
    cells = study.cells
    assert cells.features is not None
    untagged = cells.clone == ""
    late = cells.day == 5
    points = cells.features[untagged]
    is_late = late[untagged]
    early = np.flatnonzero(~is_late)
    if not len(early) or not is_late.any() or len(points) <= NEIGHBORS:
        raise ValueError("两天都需要无编号细胞，且总数要大于诊断使用的邻居数。")
    # 按行号排除自己。若有相同坐标，自己可能不在首位，甚至不在返回的候选中。
    _, indices = cKDTree(points).query(points[early], k=NEIGHBORS + 1, workers=1)
    other = indices != early[:, None]
    neighbors = indices[other & (other.cumsum(axis=1) <= NEIGHBORS)]
    shifted = cells.features.copy()
    shifted[late] -= points[is_late].mean(axis=0) - points[early].mean(axis=0)
    return shifted, {
        "early_untagged": len(early),
        "late_untagged": int(is_late.sum()),
        "late_fraction": float(is_late.mean()),
        "neighbors": NEIGHBORS,
        "late_neighbor_fraction": float(is_late[neighbors].mean()),
    }


def walk_diagnostic(study: Study, original: TimeResult) -> dict[str, object]:
    """比较平移前后的游走及校准答卷。单核细胞比例先在每个克隆内按分支等权，再按克隆平均。"""
    features, mixing = day_shift(study)
    shifted = rescore(study, features, walk=True)
    mono = original.classes.index("Mono")
    observed = [
        np.mean([branch[mono] for branch in row.branches.values()]) for row in original.groups
    ]
    return {
        **mixing,
        "mono_observed": float(np.mean(observed)),
        **{
            method: {
                "score": asdict(shifted.entries[method].score),
                "shifted_minus_original": paired(study, original, shifted, method),
                "mono_original": float(
                    np.mean([g.forecasts[method][mono] for g in original.groups])
                ),
                "mono_shifted": float(np.mean([g.forecasts[method][mono] for g in shifted.groups])),
            }
            for method in ("walk", "walk_fit")
        },
    }


def run(folder: Path, destination: Path) -> None:
    """正式题和两个对照依次运行，全部成功后才写入不含逐克隆明细的汇总。"""
    study = load_study(folder / "culture/study.toml")
    result = run_study(study, progress=progress)
    original = fate(result)
    with TemporaryDirectory() as tmp:
        save(result, tmp)
        summary = json.loads((Path(tmp) / "study.json").read_bytes())
    print("正在用仅由早期细胞建立的坐标复算早期模型", flush=True)
    start = perf_counter()
    early = early_models(study, original, folder / "culture/data/features_early.npz")
    print(f"早期坐标对照用时 {perf_counter() - start:.1f} 秒，正在对齐两天均值复算游走", flush=True)
    start = perf_counter()
    walk = walk_diagnostic(study, original)
    print(f"游走诊断用时 {perf_counter() - start:.1f} 秒", flush=True)
    summary["sensitivity"] = {"early_only": early, "day_shift": walk}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"已保存 results/{destination.name}", flush=True)


def main() -> None:
    """从工作目录中的谱系表和特征复算仓库内的汇总。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="制表时指定的工作目录")
    args = parser.parse_args()
    try:
        run(args.data, Path(__file__).parent / "results/culture.json")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
