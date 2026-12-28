"""把起点决定不了的部分按分支拆开，并逐类计算上限和得分。"""

from collections.abc import Mapping, Sequence

import numpy as np

from ..types import (
    Array,
    ClassShare,
    Exam,
    UndecidedParts,
)
from .shares import (
    bootstrap_interval,
    clone_statistics,
    different_pairs,
    sample_means,
    score_ratios,
)


def graded_deviation(exam: Exam) -> float:
    """从数值试卷的评估克隆还原原单位的 √M，分支检验和拆分均以此为参照。"""
    assert exam.spreads is not None
    indices = np.flatnonzero(exam.graded)
    clones = clone_statistics(
        [exam.branches[i] for i in indices], [exam.spreads[i] for i in indices]
    )
    return clones.deviation() * clones.scale


def split_undecided(exam: Exam, draws: int, seed: int) -> UndecidedParts | None:
    """在全部成对克隆中筛出每个分支都有重复记录的克隆，单独估计分支内混合和分支间差异。"""
    if exam.records is None:
        return None
    sizes = [r.reshape(len(r), -1).sum(axis=1) for r in exam.records]
    indices = [i for i, size in enumerate(sizes) if len(size) >= 2 and np.all(size >= 2)]
    if len(indices) < 50:
        return None
    branches = [exam.branches[i] for i in indices]
    spreads = None if exam.spreads is None else [exam.spreads[i] for i in indices]
    clones = clone_statistics(branches, spreads)
    if not np.any(clones.variance) and np.all(clones.means == clones.means[0]):
        return None
    if exam.spreads is not None:
        deviation = clones.deviation() * clones.scale
        # 读表已逐条核对过原始结局。只有拆分克隆的变化幅度更小时，才需要更紧的上界。
        # 汇总后只剩均值和方差，m 条等权记录偏离均值最多 √((m−1)v)。
        if deviation < 1e-46 or (
            deviation < graded_deviation(exam)
            and any(
                np.any(
                    np.abs(exam.branches[i]) + np.sqrt((sizes[i] - 1) * exam.spreads[i])
                    > 1e9 * deviation
                )
                for i in indices
            )
        ):
            return None
    mixtures = []
    for i in indices:
        size = sizes[i]
        # 分支内抽两条不同的记录。类别直接数异类对，数值把总体方差换成样本方差。
        if exam.spreads is None:
            different = different_pairs(exam.records[i].astype(float)) / (size * (size - 1))
        else:
            different = exam.spreads[i] / clones.scale / clones.scale * size / (size - 1)
            different.sort()
        mixtures.append(different.mean())
    _, (undecided, within) = score_ratios(clones, [np.asarray(mixtures)], draws, seed)
    return UndecidedParts(
        len(indices), bootstrap_interval(within), bootstrap_interval(undecided - within)
    )


def by_class(
    branches: Sequence[Array],
    classes: Sequence[str],
    forecasts: Mapping[str, Array],
    draws: int,
    seed: int,
) -> tuple[ClassShare, ...]:
    """按评估克隆或全部成对克隆拆开类别题。每类只计自己的损失，稀有类别仍参与总变异。"""
    if not classes:
        return ()
    p = np.concatenate(branches, dtype=float)
    sizes = np.array([len(b) for b in branches])
    starts = sizes.cumsum() - sizes
    n = len(sizes)
    # 直接求其他类的和。某一类的概率接近 1 时，做减法会抹掉少见结局。
    other = np.zeros_like(p)
    other[:, 1:] = np.cumsum(p[:, :-1], axis=1)
    other[:, :-1] += np.cumsum(p[:, :0:-1], axis=1)[:, ::-1]
    sums = np.add.reduceat(p, starts, axis=0)
    rest = np.add.reduceat(other, starts, axis=0)
    y = sums / sizes[:, None]
    z = rest / sizes[:, None]
    appeared = np.count_nonzero(y, axis=0)
    # 不同分支中，前一个属于本类而后一个属于其他类的概率为 π_k − A_k 的克隆内项。
    across = (sums * rest - np.add.reduceat(p * other, starts, axis=0)) / (sizes * (sizes - 1))[
        :, None
    ]
    variance = y * z
    marginal = y.mean(axis=0) * z.mean(axis=0)
    total = (marginal + (marginal - variance.mean(axis=0)) / (n - 1)).sum()
    # 一次生成与总成绩同序的抽样，所有类别和所有答卷共用。单类缺失只影响该类的区间。
    selected = np.flatnonzero(appeared >= 20)
    if not len(selected):
        return ()
    columns = []
    for k in selected:
        columns.extend([y[:, k], z[:, k], variance[:, k], across[:, k]])
        columns.extend((f[:, k] - y[:, k]) ** 2 + variance[:, k] for f in forecasts.values())
    samples = sample_means(columns, draws, seed).reshape(
        len(selected), 4 + len(forecasts), draws + 1
    )
    results = []
    for k, (a, b, within, different, *loss) in zip(selected, samples, strict=True):
        t = a * b + (a * b - within) / (n - 1)
        valid = t > 0
        ceiling, *scores = [bootstrap_interval(1 - v[valid] / t[valid]) for v in [different, *loss]]
        results.append(
            ClassShare(
                classes[int(k)],
                int(appeared[k]),
                float(t[0] / total),
                ceiling,
                dict(zip(forecasts, scores, strict=True)),
            )
        )
    return tuple(results)
