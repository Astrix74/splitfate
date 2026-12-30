"""判 CellTag-multi 的两道题和两项坐标对照，也可单独比较主问题的逐细胞命运表。"""

import argparse
import os
import sys
from dataclasses import asdict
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
from scipy.spatial.distance import cdist

from benches.coordinates import early_models, paired, rescore
from benches.method_comparison import compare
from benches.research import checked_config, point, progress, summary, write_report
from splitfate import Array, Result, Study, load_study, run_study

# 只用于比较平移前后的跨日近邻。正式游走的邻居数由 splitfate 决定。
NEIGHBORS = 15
_FOLDER = Path(__file__).parent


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
        "neighbors": NEIGHBORS,
        "sample_per_day": size,
        "before_alignment": neighbor_fractions(points[sample]),
        "after_alignment": neighbor_fractions(shifted[untagged][sample]),
    }


def walk_diagnostic(study: Study, original: Result) -> dict[str, object]:
    """比较平移前后的游走及校准答卷。单核细胞比例先在每个克隆内按分支等权，再按克隆平均。"""
    features, neighbors = day_shift(study)
    shifted = rescore(study, features, walk=True)
    mono = original.classes.index("Mono")
    observed = [
        np.mean([branch[mono] for branch in row.branches.values()]) for row in original.clones
    ]
    return {
        **neighbors,
        "mono_observed": float(np.mean(observed)),
        **{
            method: {
                "score": asdict(shifted.entries[method].score),
                "shifted_minus_original": paired(original, shifted, method),
                "mono_original": float(
                    np.mean([g.forecasts[method][mono] for g in original.clones])
                ),
                "mono_shifted": float(np.mean([g.forecasts[method][mono] for g in shifted.clones])),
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
            checked_config(_FOLDER, args.data)
            run(args.data, _FOLDER / "results/culture.json")
        else:
            compare(args.data, args.fates, _FOLDER / "results/methods.json")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
