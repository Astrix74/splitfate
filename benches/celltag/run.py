"""判 CellTag-multi 的两道题和两项坐标对照，也可单独比较主问题的逐细胞命运表。"""

import argparse
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path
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
from scipy.spatial.distance import cdist

from benches.downloads import fingerprint
from benches.method_comparison import compare, point, progress, summary, write_report
from splitfate import Array, Study, TimeResult, load_study, make_bench, run_study
from splitfate import run as grade

# 只用于比较平移前后的跨日近邻。正式游走的邻居数由 splitfate 决定。
NEIGHBORS = 15
_FOLDER = Path(__file__).parent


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
    return point(run_study(changed, questions=["fate"], walk=walk, learning_curve=False))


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


def neighbor_fractions(points: Array) -> dict[str, float]:
    """前半为早期，后半为晚期。两个方向分别数异日近邻，并列者平分最后几个名额。"""
    half = len(points) // 2
    fractions = {}
    for name, first, opposite in (
        ("early_to_late", 0, slice(half, None)),
        ("late_to_early", half, slice(None, half)),
    ):
        hits = 0.0
        # 分块计算，避免同时保留完整的距离矩阵及其排序副本。只排除自身，保留同坐标的其他细胞。
        for start in range(first, first + half, 128):
            block = points[start : min(start + 128, first + half)]
            distances = cdist(block, points, metric="sqeuclidean")
            np.fill_diagonal(distances[:, start:], np.inf)
            cutoff = np.partition(distances, NEIGHBORS - 1, axis=1)[:, NEIGHBORS - 1, None]
            closer, tied = distances < cutoff, distances == cutoff
            remaining = NEIGHBORS - closer.sum(axis=1)
            hits += float(closer[:, opposite].sum())
            hits += float((remaining * tied[:, opposite].sum(axis=1) / tied.sum(axis=1)).sum())
        fractions[name] = hits / (NEIGHBORS * half)
    return fractions


def day_shift(study: Study) -> tuple[Array, dict[str, object]]:
    """按两天全部无编号细胞的均值平移晚期坐标，在同一份等量样本上比较平移前后的两个方向。"""
    cells = study.cells
    assert cells.features is not None
    untagged = cells.clone == ""
    late = cells.day == 5
    points = cells.features[untagged]
    is_late = late[untagged]
    early, later = np.flatnonzero(~is_late), np.flatnonzero(is_late)
    size = min(2000, len(early), len(later))
    if 2 * size <= NEIGHBORS:
        raise ValueError("两天的无编号细胞等量抽样后，细胞总数要大于诊断使用的邻居数。")
    # 保留原汇总在全体无编号细胞上记录的单向比例，供核对旧结果。排除自身时不能假定它排在首位。
    _, indices = cKDTree(points).query(points[early], k=NEIGHBORS + 1, workers=1)
    other = indices != early[:, None]
    neighbors = indices[other & (other.cumsum(axis=1) <= NEIGHBORS)]
    shifted = cells.features.copy()
    shifted[late] -= points[is_late].mean(axis=0) - points[early].mean(axis=0)

    rng = np.random.default_rng(study.seed)
    ids = cells.cell[untagged]
    sample = np.concatenate(
        [rng.choice(rows[np.argsort(ids[rows])], size, replace=False) for rows in (early, later)]
    )
    return shifted, {
        "early_untagged": len(early),
        "late_untagged": len(later),
        "late_fraction": float(is_late.mean()),
        "neighbors": NEIGHBORS,
        "late_neighbor_fraction": float(is_late[neighbors].mean()),
        "sample_per_day": size,
        "before_alignment": neighbor_fractions(points[sample]),
        "after_alignment": neighbor_fractions(shifted[untagged][sample]),
    }


def walk_diagnostic(study: Study, original: TimeResult) -> dict[str, object]:
    """比较平移前后的游走及校准答卷。单核细胞比例先在每个克隆内按分支等权，再按克隆平均。"""
    features, neighbors = day_shift(study)
    shifted = rescore(study, features, walk=True)
    mono = original.classes.index("Mono")
    observed = [
        np.mean([branch[mono] for branch in row.branches.values()]) for row in original.groups
    ]
    return {
        **neighbors,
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
    original = point(result)
    report = summary(result)
    print("正在用仅由早期细胞建立的坐标复算早期模型", flush=True)
    start = perf_counter()
    early = early_models(study, original, folder / "culture/data/features_early.npz")
    print(f"早期坐标对照用时 {perf_counter() - start:.1f} 秒，正在对齐两天均值复算游走", flush=True)
    start = perf_counter()
    walk = walk_diagnostic(study, original)
    print(f"游走诊断用时 {perf_counter() - start:.1f} 秒", flush=True)
    report["sensitivity"] = {"early_only": early, "day_shift": walk}
    write_report(report, destination)


def main() -> None:
    """从工作目录中的谱系表和特征复算仓库内的汇总。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="制表时指定的工作目录")
    parser.add_argument("--fates", type=Path, help="指定逐细胞命运表目录时，只重算 methods.json")
    args = parser.parse_args()
    try:
        if args.fates is None:
            run(args.data, _FOLDER / "results/culture.json")
        else:
            compare(args.data, args.fates, _FOLDER / "results/methods.json")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
