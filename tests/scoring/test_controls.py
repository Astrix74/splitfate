"""用独立对照检查分支顺序、环境差异和打乱配对。"""

from dataclasses import replace
from itertools import combinations, permutations, product

import numpy as np
import pytest

from splitfate.scoring.breakdown import by_class
from splitfate.scoring.controls import agreement, branch_order_p, shuffled
from splitfate.scoring.shares import split_shares
from splitfate.types import Array, Interval
from tests.data.samples import example_exam
from tests.scoring.intervals import compare_interval


def test_shuffling_breaks_pairing() -> None:
    """每个克隆在两孔的细胞类型相同，上限恰好满分。打乱一孔的克隆编号后只剩碰巧一致。"""
    rng = np.random.default_rng(7)
    first = np.eye(2)[rng.integers(2, size=10000)]
    paired = tuple(np.stack((first, first), axis=1))
    shuffled = tuple(np.stack((first, rng.permutation(first)), axis=1))
    assert 1 - split_shares(paired, first)[2] == 1
    assert abs(1 - split_shares(shuffled, first)[2]) < 0.02


def test_branch_order_threshold_and_alignment() -> None:
    """门槛按全部成对克隆计算，分支对齐看名字。克隆内结局相同时，置换应全部打平。"""
    exam = example_exam()
    names = (("A", "B"),) * 48 + (("C", "D", "E"),) * 12
    branches = (np.eye(2),) * 48 + (np.full((3, 2), 0.5),) * 12
    # 后半数有观测，单看评估克隆时只有 60% 的标签相同。
    exam = replace(exam, branches=branches, branch_names=names, graded=np.arange(60) >= 30)
    assert branch_order_p(exam, 0) == 1 / 1001
    missing = replace(exam, branch_names=(("B", "D"),) + names[1:])
    assert branch_order_p(missing, 0) is None
    # 去掉 5 个单分支克隆后，仍有 44/55 的克隆使用 A、B 标签。
    single = replace(
        exam,
        branch_names=(("B",),) * 5 + names[4:-1],
        branches=(np.eye(2)[:1],) * 5 + branches[4:-1],
    )
    assert branch_order_p(single, 0) == 1 / 1001
    tied = replace(exam, branches=(np.full((2, 2), 0.5),) * 48 + branches[48:])
    assert branch_order_p(tied, 0) == 1


def test_permutations_are_independent_across_clones() -> None:
    """两个克隆三分支的排列完全相同时统计量最大。独立重排后恰好打平的概率为 1/6。"""
    exam = replace(
        example_exam(),
        clones=("1", "2"),
        classes=("a", "b", "c"),
        branches=(np.eye(3),) * 2,
        branch_names=(("A", "B", "C"),) * 2,
        graded=np.ones(2, dtype=bool),
    )
    p = branch_order_p(exam, 3)
    assert p == branch_order_p(exam, 3)
    assert p == pytest.approx(1 / 6, abs=0.04)
    # 改成三种互不相同的比例后，仍只有两个克隆排列相同时才打平。应数到完全相同的次数。
    proportions = np.array([[0.8, 0.1, 0.1], [0.3, 0.3, 0.4], [0.1, 0.3, 0.6]])
    assert branch_order_p(replace(exam, branches=(proportions,) * 2), 3) == p


@pytest.mark.parametrize("seed", [38, 974])
def test_branch_names_and_exact_ties(seed: int) -> None:
    """两类三分支时，可按各位置正票数算整数统计量，逐次对照右尾，避免浮点误差漏计平局。"""
    votes = (np.random.default_rng(seed).random((80, 3)) < [0.66, 0.42, 0.46]).astype(int)
    if seed == 38:
        votes = votes[np.argsort(np.arange(80).astype(str))]

    def distance(counts: np.ndarray) -> np.ndarray:
        """三对分支票差的平方和与实际统计量只差固定正因子。"""
        return ((counts - np.roll(counts, 1, axis=-1)) ** 2).sum(axis=-1)

    # 先排 [0, 1]，再排 [1, 0]，从固定的 1,000 次置换中算出含平局的精确尾数。
    indices = np.random.default_rng(0).permuted(
        np.broadcast_to(np.arange(3), (1000, 80, 3)), axis=-1
    )
    counts = (indices < votes.sum(axis=1)[:, None]).sum(axis=1)
    tail = np.count_nonzero(distance(counts) >= distance(votes.sum(axis=0)))
    if seed == 38:
        assert np.count_nonzero(distance(counts) == distance(votes.sum(axis=0))) == 3
    for order in permutations(range(3)):
        exam = replace(
            example_exam(),
            branches=tuple(np.eye(2)[votes[:, order]]),
            branch_names=(("A", "B", "C"),) * len(votes),
        )
        assert branch_order_p(exam, 0) == (tail + 1) / 1001


def test_agreement_against_record_pairs() -> None:
    """直接枚举记录对。两对环境只部分重合，必须对克隆一起重抽，再按各对的克隆数加权。"""
    rng = np.random.default_rng(21)
    records = [[rng.integers(3, size=1 + (i + j) % 4) for j in range(3)] for i in range(24)]
    for i, row in enumerate(records):
        if i < 5:
            row[0] = np.array([], int)
        if i >= 16:
            row[2] = np.array([], int)
    counts = np.array([[np.bincount(b, minlength=3) for b in row] for row in records])
    pairs = [(0, 1), (1, 2)]

    def matches(a: Array, b: Array) -> float:
        """不同长度的两份记录各选一条，逐对比较类别。"""
        return float(np.equal.outer(a, b).mean())

    kernel = np.zeros((3, 3, 24, 24))
    for e, f, i, j in product(range(3), range(3), range(24), range(24)):
        if len(records[i][e]) and len(records[j][f]):
            kernel[e, f, i, j] = matches(records[i][e], records[j][f])

    def direct(sample: Array) -> float:
        """不同位置即两次独立抽取，即使两次抽到同一个克隆，也参加碰巧一致率的计算。"""
        top = bottom = 0.0
        for e, f in pairs:
            ids = sample[(counts[sample, e].sum(1) > 0) & (counts[sample, f].sum(1) > 0)]
            m = len(ids)
            left, right = np.where(~np.eye(m, dtype=bool))
            a, b = ids[left], ids[right]
            top += m * (kernel[e, f, ids, ids].mean() - kernel[e, f, a, b].mean())
            bottom += m * (1 - (kernel[e, e, a, b].mean() + kernel[f, f, a, b].mean()) / 2)
        return top / bottom

    n, r = agreement(counts, pairs, 80, 12, 5)
    assert n == 24 and r is not None
    values = np.array([direct(s) for s in np.random.default_rng(12).integers(n, size=(80, n))])
    compare_interval(
        r, Interval(direct(np.arange(n)), *np.quantile(values, [0.025, 0.975]), values.std(ddof=1))
    )


def test_environment_thresholds() -> None:
    """同一克隆参与多对也只计一次。五个克隆才纳入某一对，合计二十个克隆才出结果，两边各自恒定的对跳过。"""
    counts = np.zeros((21, 4, 2), int)
    counts[:, 0] = np.eye(2)[np.arange(21) % 2]
    counts[:15, 1] = counts[:15, 0]
    counts[14:19, 2] = counts[14:19, 0]
    counts[:4, 3] = counts[:4, 0]
    pairs = [(0, 1), (0, 2), (0, 3)]
    assert agreement(counts, pairs, 50, 0, 5) == (19, None)
    counts[19, 2] = counts[19, 0]
    n, r = agreement(counts, pairs, 50, 0, 5)
    assert n == 20 and r is not None and r.estimate == pytest.approx(1)
    assert agreement(counts, pairs, 50, 0, 7) == (15, None)
    assert agreement(np.tile(np.eye(2), (20, 1, 1)), [(0, 1)], 50, 0, 5) == (0, None)


@pytest.mark.parametrize("shift", [0.0, 0.2])
def test_known_environment_bias(shift: float) -> None:
    """克隆效应为 ±0.2，两环境各有相反的固定偏移。协方差为 0.04，各自的二元方差为 0.25 减偏移平方。"""
    truth = 0.04 / (0.25 - shift**2)
    raw = []
    corrected = []
    for seed in range(16):
        rng = np.random.default_rng(seed)
        effect = rng.choice([-0.2, 0.2], size=(300, 1))
        probabilities = 0.5 + effect + np.array([shift, -shift])
        a = rng.binomial(5, probabilities)
        counts = np.stack((a, 5 - a), axis=2)
        branches = counts / 5
        raw.append(1 - split_shares(branches, branches.mean(1))[2])
        n, r = agreement(counts, [(0, 1)], 50, seed + 100, 5)
        assert n == 300 and r is not None
        corrected.append(r.estimate)
    assert abs(np.mean(corrected) - truth) < 0.02
    if shift:
        assert np.mean(raw) < truth - 0.12
        names = (("A", "B"),) * 300
        exam = replace(example_exam(), branches=tuple(branches), branch_names=names)
        assert branch_order_p(exam, 0) < 0.01
        assert shuffled(branches, names, 0).mean < -0.1
    else:
        assert abs(np.mean(raw) - truth) < 0.02


def test_shuffled_null_distribution() -> None:
    """两分支独立抽取三类记录，克隆没有任何影响。在 200 个独立样本中统计对照的误报率。"""
    alarms = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        branches = rng.multinomial(4, [0.2, 0.3, 0.5], size=(60, 2)) / 4
        control = shuffled(branches, (("A", "B"),) * 60, 1000 + seed)
        assert control is not None
        alarms += control.p < 0.05
    assert 0.02 <= alarms / 200 <= 0.09


def test_shuffled_ties_and_missing_branches() -> None:
    """两个环境各自固定一种结局，打乱后仍是负一，所有平局都计入右尾。只有一个常见名字时不做对照。"""
    data = np.tile(np.eye(2), (20, 1, 1))
    names = (("A", "B"),) * 20
    assert shuffled(data, names[:-1] + (("A", "C"),), 0) is None
    control = shuffled(data, names, 0)
    assert control is not None and (control.mean, control.sd, control.p) == (-1, 0, 1)
    assert shuffled(data[:, ::-1], names, 0) == control


def test_numeric_shuffle_moves_means_and_variances_together() -> None:
    """每个克隆有两或三个分支，每个分支两条记录。独立重排整对记录，再用平方差的定义核对 200 轮。"""
    data = np.random.default_rng(7).normal(size=(25, 3, 2))
    data[:, :, 1] *= np.arange(1, 26)[:, None]
    names = (("A", "B"),) * 15 + (("A", "B", "C"),) * 8 + (("A", "C"),) * 2
    present = np.array([[label in clone for label in "ABC"] for clone in names])
    rows = [row[mask] for row, mask in zip(data, present, strict=True)]
    branches = [row.mean(1) for row in rows]
    spreads = [row.var(1) for row in rows]
    control = shuffled(branches, names, 14, spreads)
    assert control is not None
    rng = np.random.default_rng(14)
    samples = np.broadcast_to(data, (201, *data.shape)).copy()
    # B 覆盖前 23 个克隆，A 覆盖全部，C 覆盖末 10 个克隆，按覆盖的克隆编号序列分配同一批随机数。
    for j in (1, 0, 2):
        ids = np.flatnonzero(present[:, j])
        order = rng.permuted(np.broadcast_to(ids, (200, len(ids))), axis=1)
        samples[1:, ids, j] = data[order, j]
    means = np.nanmean(np.where(present[None, :, :, None], samples, np.nan), axis=(2, 3))
    second = np.nanmean(np.where(present[None, :, :, None], samples**2, np.nan), axis=(2, 3))
    i, j = np.triu_indices(25, k=1)
    total = ((second[:, i] + second[:, j]) / 2 - means[:, i] * means[:, j]).mean(1)
    differences = []
    for left, right in combinations(range(3), 2):
        delta = samples[:, :, left, :, None] - samples[:, :, right, None, :]
        differences.append(
            np.where(present[:, left] & present[:, right], (delta**2).mean((2, 3)) / 2, np.nan)
        )
    limits = 1 - np.nanmean(differences, axis=0).mean(1) / total
    assert (control.mean, control.sd, control.p) == pytest.approx(
        (limits[1:].mean(), limits[1:].std(ddof=1), (1 + sum(limits[1:] >= limits[0])) / 201),
        abs=1e-12,
    )
    renamed = tuple(tuple(reversed(clone)) for clone in names)
    assert (
        shuffled([p[::-1] for p in branches], renamed, 14, [v[::-1] for v in spreads]).p
        == control.p
    )


def test_small_probabilities_remain_visible_in_controls() -> None:
    """接近 1 的概率会舍入到 1，但少见类别仍有正的份额。两孔和各克隆比例相同，调整后上限是零。"""
    branches = np.tile([1.0, 1e-17], (20, 2, 1))
    classes = by_class(branches, ("a", "b"), {}, 100, 0)
    assert len(classes) == 2
    for part in classes:
        assert part.share == pytest.approx(0.5, abs=1e-12)
        assert abs(part.ceiling.estimate) < 1e-12
    n, r = agreement(branches, [(0, 1)], 100, 0, 5)
    assert n == 20 and r is not None and abs(r.estimate) < 1e-12
