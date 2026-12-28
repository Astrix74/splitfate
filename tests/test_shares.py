"""用手算、独立实现和已知真值的模拟检验计分、配对抽样和分支标签检查。"""

from dataclasses import replace
from itertools import combinations, permutations, product

import numpy as np
import pytest

from splitfate.scoring.breakdown import by_class, split_undecided
from splitfate.scoring.controls import agreement, branch_order_p, shuffled
from splitfate.scoring.shares import grade, split_shares
from splitfate.types import Array, Interval, UndecidedParts
from tests.data.samples import example_exam, single_result


def test_hand_calculation() -> None:
    """四组中有三组分支一致。跨组偶合率为 5/12，固定猜各半的损失为 1/2。"""
    branches = tuple(np.eye(2)[[[0, 0], [0, 0], [1, 1], [0, 1]]])
    f = np.full((4, 2), 0.5)
    parts = split_shares(branches, f)
    assert parts == pytest.approx((1 / 7, 3 / 7, 3 / 7), abs=1e-12)
    result = grade(branches, {"各半": f}, draws=2000, seed=0)
    assert result.ceiling.estimate == pytest.approx(4 / 7, abs=1e-12)
    entry = result.entries["各半"]
    assert (entry.score.estimate, entry.missed.estimate, result.undecided.estimate) == parts
    assert entry.accuracy == 5 / 8  # 并列时选第一类，最后一组贡献 1/2。
    np.testing.assert_array_equal(result.agreements, [1, 1, 1, 0])
    np.testing.assert_array_equal(result.clues["各半"], [0.5, 0.5, 0.5, -0.5])


@pytest.mark.parametrize("bad", [[1.1, -0.1], [0.5, 0.49], [0.5, 0.51], [np.nan, 0], [0, np.inf]])
def test_invalid_probabilities(bad: list[float]) -> None:
    """单独使用公式时，任一分支或预测行的非法概率都应指出来源。"""
    branches = np.eye(2)[[[0, 0], [1, 1]]]
    forecast = np.eye(2)
    with pytest.raises(ValueError, match="预测"):
        split_shares(branches, np.array([bad, forecast[1]]))
    branches[1, 0] = bad
    with pytest.raises(ValueError, match="分支"):
        split_shares(branches, forecast)


def test_probability_tolerance() -> None:
    """分支和预测的概率和恰好落在允许的两端时，都应能计分。"""
    p = np.diag([0.999999, 1.000001])
    assert np.isfinite(split_shares((p, p), p)).all()


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_numbers(bad: float) -> None:
    """分支平均和预测只要含有非有限值，就要在计算前报错。"""
    branches = np.array([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="预测.*有限"):
        split_shares(branches, np.array([bad, 0]))
    branches[0, 1] = bad
    with pytest.raises(ValueError, match="分支.*有限"):
        split_shares(branches, np.zeros(2))


def test_uneven_branches_and_relabeling() -> None:
    """直接枚举不同分支和不同组的有序对，验证两层等权、三项之和和类别改名。"""
    rng = np.random.default_rng(42)
    branches = tuple(rng.dirichlet(np.ones(3), size=b) for b in (5, 2, 3, 2))
    f = rng.dirichlet(np.ones(3), size=len(branches))
    y = np.array([p.mean(axis=0) for p in branches])
    agreement = [np.mean([a @ b for a, b in permutations(p, 2)]) for p in branches]
    chance = np.mean([a @ b for a, b in permutations(y, 2)])
    # 按照真实类别分别求到独热向量的平方距离，再依组内各类占比加权。
    loss = np.mean([q @ ((pred - np.eye(3)) ** 2).sum(axis=1) for q, pred in zip(y, f)])
    parts = split_shares(branches, f)
    assert abs(sum(parts) - 1) < 1e-12
    assert parts[0] == pytest.approx(1 - loss / (1 - chance), abs=1e-12)
    assert parts[2] == pytest.approx((1 - np.mean(agreement)) / (1 - chance), abs=1e-12)
    original = grade(branches, {"预测": f}, draws=200, seed=22)
    np.testing.assert_allclose(original.agreements, agreement, atol=1e-12, rtol=0)
    swapped = grade(tuple(p[::-1] for p in branches), {"预测": f}, draws=200, seed=22)
    renamed = grade(tuple(p[:, [2, 0, 1]] for p in branches), {}, draws=200, seed=22)
    for result in (renamed, swapped):
        _compare_interval(result.ceiling, original.ceiling)
    _compare_interval(swapped.entries["预测"].score, original.entries["预测"].score)
    assert not renamed.entries and not renamed.clues


def _compare_interval(actual: Interval, expected: Interval) -> None:
    """对照独立求出的点估计、两端分位数和同批有效样本的标准误。"""
    assert (actual.estimate, actual.low, actual.high, actual.se) == pytest.approx(
        (expected.estimate, expected.low, expected.high, expected.se), abs=1e-12
    )


def test_paired_intervals_and_extra_forecast() -> None:
    """公共样例直接按红球方差重算所有抽样。多交答卷不得改变已有结果的任何一位。"""
    exam = example_exam()
    reference = single_result().timepoints[0]
    forecasts = {
        name: np.array([group.forecasts[name] for group in reference.groups])
        for name in reference.entries
    }
    before = grade(exam.branches, {"logistic": forecasts["logistic"]}, 2000, 0)
    result = grade(exam.branches, forecasts, 2000, 0)
    assert result.ceiling == before.ceiling
    assert result.entries["logistic"] == before.entries["logistic"]
    assert list(result.entries) == list(forecasts)
    assert result.entries["logistic"].versus_baseline == Interval(0, 0, 0, 0)
    _compare_interval(result.ceiling, reference.ceiling)
    _compare_interval(result.undecided, reference.undecided)
    for name, entry in result.entries.items():
        expected = reference.entries[name]
        _compare_interval(entry.score, expected.score)
        _compare_interval(entry.missed, expected.missed)
        _compare_interval(entry.versus_baseline, expected.versus_baseline)
        assert entry.accuracy == pytest.approx(expected.accuracy, abs=1e-12)
    parts = split_undecided(exam, 2000, 0)
    assert parts is not None and reference.undecided_parts is not None
    _compare_interval(parts.within, reference.undecided_parts.within)
    _compare_interval(parts.between, reference.undecided_parts.between)


def test_single_class_resamples_are_discarded() -> None:
    """两组各自全同且类别相反，只有同时抽到两组时才有分数。修正后总变异恰为 1。"""
    branches = tuple(np.eye(2)[[[0, 0], [1, 1]]])
    result = grade(branches, {"各半": np.full((2, 2), 0.5)}, 2000, 17)
    assert result.ceiling == Interval(1, 1, 1, 0)
    assert result.entries["各半"].score == Interval(0.5, 0.5, 0.5, 0)
    with pytest.raises(ValueError, match="变异"):
        split_shares((branches[0], branches[0]), np.full((2, 2), 0.5))
    with pytest.raises(ValueError, match="标准误"):
        grade(branches, {}, draws=1, seed=17)


def test_tiny_positive_weight_is_not_a_single_class() -> None:
    """两类权重悬殊时，直接用 1 减接近 1 的一致率会把小类别抹掉。"""
    weights = np.array([[1.0, 1e-17], [1.0, 1e-17]])
    p = weights / weights.sum(axis=1, keepdims=True)
    result = grade((p, p), {"固定": p}, 100, 0)
    assert result.ceiling == Interval(0, 0, 0, 0)
    assert result.entries["固定"].score == Interval(0, 0, 0, 0)
    assert result.undecided == Interval(1, 1, 1, 0)


def test_negative_scores_and_estimates_are_kept() -> None:
    """分支总是相反时上限为负。把每个猜测都押错的答卷也须按原值报告。"""
    opposite = (np.eye(2),) * 10
    result = grade(opposite, {}, 100, 1)
    assert result.ceiling == Interval(-1, -1, -1, 0)
    assert result.undecided == Interval(2, 2, 2, 0)
    pure = tuple(np.eye(2)[[[0, 0], [1, 1]]])
    assert split_shares(pure, np.eye(2)[::-1]) == (-1, 2, 0)


def test_known_ceiling_and_coverage() -> None:
    """两种起点各半，第一类概率分别是 0.2 和 0.8。真实上限为 0.3² / 0.5²。"""
    truth = 0.36
    estimates = []
    covered = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        probabilities = rng.choice([0.2, 0.8], size=300)
        sizes = rng.integers(2, 6, size=300)
        outcomes = np.eye(2)[(rng.random((300, 5)) < probabilities[:, None]).astype(int)]
        branches = tuple(p[:b] for p, b in zip(outcomes, sizes))
        ceiling = grade(branches, {}, 2000, seed + 1000).ceiling
        estimates.append(ceiling.estimate)
        covered += ceiling.low <= truth <= ceiling.high
    assert abs(np.mean(estimates) - truth) < 0.02
    assert 0.88 <= covered / len(estimates) <= 0.99


def test_no_signal_and_leaked_answers() -> None:
    """独立抛两次硬币，区分偷看组内答案和固定猜各半。后者也检验三倍标准误的误报率。"""
    estimates = []
    false_alarms = 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        outcomes = np.eye(2)[rng.integers(2, size=(300, 2))]
        forecasts = {"固定": np.full((300, 2), 0.5), "偷看答案": outcomes.mean(axis=1)}
        result = grade(tuple(outcomes), forecasts, 2000, seed + 1000)
        estimates.append(result.ceiling.estimate)
        leaked = result.entries["偷看答案"].missed
        assert leaked.estimate < -3 * leaked.se
        fixed = result.entries["固定"].missed
        false_alarms += fixed.estimate < -3 * fixed.se
    assert abs(np.mean(estimates)) < 0.02
    assert false_alarms <= 2


def test_shuffling_breaks_pairing() -> None:
    """两份完全相同的分支给出满分上限，打乱其中一份后只剩碰巧一致。"""
    rng = np.random.default_rng(7)
    first = np.eye(2)[rng.integers(2, size=10000)]
    paired = tuple(np.stack((first, first), axis=1))
    shuffled = tuple(np.stack((first, rng.permutation(first)), axis=1))
    assert 1 - split_shares(paired, first)[2] == 1
    assert abs(1 - split_shares(shuffled, first)[2]) < 0.02


def test_fleiss_kappa_limit() -> None:
    """等量独热分支视作分类评定，按各组各类票数独立计算大样本 Fleiss κ。"""
    rng = np.random.default_rng(1)
    n, b, k = 20000, 4, 3
    shared = rng.integers(k, size=(n, 1))
    votes = np.where(rng.random((n, b)) < 0.7, shared, rng.integers(k, size=(n, b)))
    ratings = np.eye(k)[votes]
    counts = ratings.sum(axis=1)
    agreement = (counts * (counts - 1)).sum() / (n * b * (b - 1))
    chance = ((counts.sum(axis=0) / (n * b)) ** 2).sum()
    kappa = (agreement - chance) / (1 - chance)
    ceiling = 1 - split_shares(tuple(ratings), np.full((n, k), 1 / k))[2]
    assert abs(ceiling - kappa) < 1e-4


def _split_counts(
    records: tuple[np.ndarray, ...] | None, draws: int, seed: int
) -> UndecidedParts | None:
    """从两类计数还原分支平均，供独立生成的拆分样本使用。"""
    exam = example_exam()
    if records is not None:
        branches = tuple(r / r.sum(axis=1, keepdims=True) for r in records)
        exam = replace(exam, branches=branches)
    return split_undecided(replace(exam, records=records), draws, seed)


def test_within_and_between_simulations() -> None:
    """各分支独立抽六次时扣除抽样误差，同一分支只重复一种结局时混合量为零。"""
    estimates = []
    for seed in range(30):
        rng = np.random.default_rng(seed)
        counts = rng.binomial(6, rng.uniform(size=(300, 1)), size=(300, 2))
        mixed = _split_counts(tuple(np.stack((counts, 6 - counts), axis=2)), 100, seed)
        assert mixed is not None
        estimates.append(mixed.between.estimate)
        pure = 6 * np.eye(2, dtype=int)[rng.integers(2, size=(300, 2))]
        parts = _split_counts(tuple(pure), 100, seed)
        assert parts is not None and parts.within == Interval(0, 0, 0, 0)
    assert abs(np.mean(estimates)) < 0.02


def test_split_uses_only_eligible_groups() -> None:
    """正好 50 组合格时才拆分。另加不合格组不能改变分母，负的分支间差异要保留。"""
    counts = (np.array([[1, 1], [2, 2], [3, 3]]),) * 50
    sparse = (np.array([[1, 0], [3, 0]]),) * 12
    assert _split_counts(None, 200, 0) is None
    assert _split_counts(counts[:-1] + sparse, 200, 0) is None
    assert _split_counts((np.array([[2, 0], [3, 0]]),) * 50 + sparse, 200, 0) is None
    parts = _split_counts(counts + sparse, 200, 0)
    assert parts is not None and parts.groups == 50
    within = (1 + 2 / 3 + 3 / 5) / 3 / 0.5
    assert parts.within.estimate == pytest.approx(within, abs=1e-12)
    assert parts.between.estimate == pytest.approx(1 - within, abs=1e-12)


def test_branch_order_threshold_and_alignment() -> None:
    """门槛按全部成对组计算，分支对齐看名字。组内结局相同时，置换应全部打平。"""
    exam = example_exam()
    names = (("A", "B"),) * 48 + (("C", "D", "E"),) * 12
    branches = (np.eye(2),) * 48 + (np.full((3, 2), 0.5),) * 12
    # 后半数有观测，单看评估组时只有 60% 的标签相同。
    exam = replace(exam, branches=branches, branch_names=names, graded=np.arange(60) >= 30)
    assert branch_order_p(exam, 0) == 1 / 1001
    missing = replace(exam, branch_names=(("B", "D"),) + names[1:])
    assert branch_order_p(missing, 0) is None
    # 去掉 5 个单分支组后，仍有 44/55 的组使用 A、B 标签。
    single = replace(
        exam,
        branch_names=(("B",),) * 5 + names[4:-1],
        branches=(np.eye(2)[:1],) * 5 + branches[4:-1],
    )
    assert branch_order_p(single, 0) == 1 / 1001
    tied = replace(exam, branches=(np.full((2, 2), 0.5),) * 48 + branches[48:])
    assert branch_order_p(tied, 0) == 1


def test_permutations_are_independent_across_groups() -> None:
    """两组三分支的排列完全相同时统计量最大。独立重排后恰好打平的概率为 1/6。"""
    exam = replace(
        example_exam(),
        groups=("1", "2"),
        classes=("a", "b", "c"),
        branches=(np.eye(3),) * 2,
        branch_names=(("A", "B", "C"),) * 2,
        graded=np.ones(2, dtype=bool),
    )
    p = branch_order_p(exam, 3)
    assert p == branch_order_p(exam, 3)
    assert p == pytest.approx(1 / 6, abs=0.04)
    # 改成三种互不相同的比例后，仍只有两组排列相同时才打平。应数到完全相同的次数。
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


def test_numeric_hand_calculation() -> None:
    """四组耗时的组平均是 13、13、17、17。逐条平均平方误差为 5，跨组平方差的一半为 19/3。"""
    branches = np.array([[12, 14], [14, 12], [16, 18], [18, 16]])
    forecast = np.full(4, 15)
    shares = split_shares(branches, forecast)
    assert shares == pytest.approx((4 / 19, 9 / 19, 6 / 19), abs=1e-12)
    assert abs(sum(shares) - 1) < 1e-12
    result = grade(branches, {"固定": forecast}, 2000, 0)
    assert result.ceiling.estimate == pytest.approx(13 / 19, abs=1e-12)
    assert result.typical_errors.mean_guess == pytest.approx(np.sqrt(19 / 3))
    assert result.typical_errors.full_start == pytest.approx(np.sqrt(2))
    assert result.entries["固定"].typical_error == pytest.approx(np.sqrt(5))
    assert result.entries["固定"].accuracy is None
    with pytest.raises(ValueError, match="变异"):
        split_shares(np.ones((4, 2)), forecast)
    with pytest.raises(ValueError, match="形状"):
        split_shares(branches, forecast[:, None])
    with pytest.raises(ValueError, match="方差"):
        split_shares(branches, forecast, np.zeros((4, 1)))
    with pytest.raises(ValueError, match="非负"):
        split_shares(branches, forecast, -np.ones_like(branches))


def test_numeric_icc_and_unpaired_outcomes() -> None:
    """分支数相同时，用单因素方差分析的组间、组内均方独立计算 ICC(1)，再打乱配对。"""
    rng = np.random.default_rng(53)
    y = rng.normal(size=(300, 1)) + rng.normal(size=(300, 4))
    n, b = y.shape
    ms_between = b * y.mean(axis=1).var(ddof=1)
    ms_within = ((y - y.mean(axis=1, keepdims=True)) ** 2).sum() / (n * (b - 1))
    icc = (ms_between - ms_within) / (ms_between + (b - 1) * ms_within)
    assert 1 - split_shares(y, np.zeros(n))[2] == pytest.approx(icc, abs=1e-12)
    first = rng.normal(size=20000)
    paired = np.column_stack((first, rng.permutation(first)))
    assert abs(1 - split_shares(paired, first)[2]) < 0.02


def test_numeric_signal_and_coverage() -> None:
    """起点由两个独立的单位方差分量相加。模型只知道第一个，每个分支另有单位方差的噪声。"""
    estimates = []
    covered = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        known, hidden = rng.normal(size=(2, 300))
        y = (known + hidden)[:, None] + rng.normal(size=(300, 5))
        branches = tuple(row[:b] for row, b in zip(y, rng.integers(2, 6, size=len(y))))
        result = grade(branches, {"观测": known}, 2000, seed + 1000)
        estimates.append((result.ceiling.estimate, result.entries["观测"].score.estimate))
        covered += result.ceiling.low <= 2 / 3 <= result.ceiling.high
    np.testing.assert_allclose(np.mean(estimates, axis=0), [2 / 3, 1 / 3], atol=0.02, rtol=0)
    assert 0.88 <= covered / len(estimates) <= 0.99


def test_numeric_repeated_records() -> None:
    """起点、分支、记录三层独立噪声方差分别为 2、1、1。每个分支的六条记录共用分支噪声。"""
    estimates = []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        start = rng.normal(scale=np.sqrt(2), size=(300, 1, 1))
        branch = rng.normal(size=(300, 2, 1))
        y = start + branch + rng.normal(size=(300, 2, 6))
        exam = replace(
            example_exam(),
            classes=(),
            branches=tuple(y.mean(axis=2)),
            spreads=tuple(y.var(axis=2)),
            records=tuple(np.full((len(y), 2), 6)),
        )
        parts = split_undecided(exam, 100, seed)
        assert parts is not None
        estimates.append((parts.within.estimate, parts.between.estimate))
    np.testing.assert_allclose(np.mean(estimates, axis=0), [0.25, 0.25], atol=0.02, rtol=0)


def test_tiny_resampled_variation() -> None:
    """只抽到前两组时总变异极小。用独立枚举的有效轮次检查这些轮次没有把区间拉宽。"""
    y = np.array([[0, 0], [1e-8, 1e-8], [1, 1]])
    indices = np.random.default_rng(8).integers(3, size=(2000, 3))
    samples = y[indices, 0]
    variance = samples.var(axis=1, ddof=1)
    scores = 1 - ((samples - 0.5) ** 2).mean(1)[variance > 1e-12] / variance[variance > 1e-12]
    result = grade(y, {"固定": np.full(3, 0.5)}, 2000, 8)
    interval = result.entries["固定"].score
    assert (interval.low, interval.high, interval.se) == pytest.approx(
        (*np.quantile(scores, [0.025, 0.975]), scores.std(ddof=1)), abs=1e-12
    )


@pytest.mark.parametrize("small", [True, False])
def test_extreme_public_formula(small: bool) -> None:
    """公开公式不能返回无穷或泄露下标错误。极大数的完美预测若可计算，必须正好得满分。"""
    values = np.array([0.0, 1e-200] if small else [-1e308, 1e308])
    branches = np.repeat(values[:, None], 2, axis=1)
    if small:
        with pytest.raises(ValueError, match="单位"):
            split_shares(branches, np.ones(2))
    else:
        try:
            result = split_shares(branches, values)
        except ValueError as exc:
            assert "单位" in str(exc)
        else:
            assert result == (1.0, 0.0, 0.0)


def test_class_scores_against_record_pairs() -> None:
    """分支数和记录数都不等。枚举跨组、同组的记录对，分别求每一类的总变异和未决定部分。"""
    rng = np.random.default_rng(75)
    n = 24
    records = [[np.eye(3)[rng.integers(3, size=3 + j)] for j in range(2 + i % 3)] for i in range(n)]
    branches = tuple(np.array([b.mean(0) for b in row]) for row in records)
    f = rng.dirichlet([1, 2, 3], n)
    forecasts = {"甲": f, "乙": f[:, ::-1]}

    def distance(a: Array, b: Array) -> Array:
        """两条记录属于不同类别时，两类各分到一半差异，其余为零。"""
        return ((a[:, None] - b[None, :]) ** 2).mean(axis=(0, 1)) / 2

    total = np.mean(
        [
            np.mean([distance(a, b) for a, b in product(x, z)], axis=0)
            for x, z in combinations(records, 2)
        ],
        axis=0,
    )
    within = np.mean(
        [np.mean([distance(a, b) for a, b in combinations(row, 2)], axis=0) for row in records],
        axis=0,
    )
    parts = by_class(branches, ("a", "b", "c"), forecasts, 100, 8)
    overall = grade(branches, forecasts, 100, 8)
    assert len(parts) == 3
    share = np.array([c.share for c in parts])
    limits = np.array([c.ceiling.estimate for c in parts])
    np.testing.assert_allclose(share, total / total.sum(), atol=1e-12, rtol=0)
    np.testing.assert_allclose(limits, 1 - within / total, atol=1e-12, rtol=0)
    assert abs(share @ limits - overall.ceiling.estimate) < 1e-12
    for key, prediction in forecasts.items():
        loss = np.mean(
            [
                np.mean([((b - p) ** 2).mean(0) for b in row], axis=0)
                for p, row in zip(prediction, records, strict=True)
            ],
            axis=0,
        )
        scores = np.array([c.scores[key].estimate for c in parts])
        np.testing.assert_allclose(total * (1 - scores), loss, atol=1e-12, rtol=0)
        assert abs(share @ scores - overall.entries[key].score.estimate) < 1e-12
        assert abs(total.sum() * (1 - overall.entries[key].score.estimate) - loss.sum()) < 1e-12


def test_binary_class_intervals_and_rare_groups() -> None:
    """二元题两类使用相同的一批抽样，连误差范围也应与总成绩相同。第 20 个不同组才达到报告门槛。"""
    exam = example_exam()
    parts = by_class(exam.branches, exam.classes, exam.predictions, 2000, 7)
    overall = grade(exam.branches, exam.predictions, 2000, 7)
    assert len(parts) == 2
    for c in parts:
        assert c.share == pytest.approx(0.5)
        _compare_interval(c.ceiling, overall.ceiling)
        for key, entry in overall.entries.items():
            _compare_interval(c.scores[key], entry.score)
    for n in (19, 20):
        data = np.eye(3)[[[0, 1]] * n + [[0, 0]] * 21]
        result = by_class(data, ("a", "b", "c"), {}, 50, 4)
        assert [c.groups for c in result] == ([n + 21] if n == 19 else [n + 21, 20])
        if n == 19:
            assert result[0].share == pytest.approx(0.5)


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
    _compare_interval(
        r, Interval(direct(np.arange(n)), *np.quantile(values, [0.025, 0.975]), values.std(ddof=1))
    )


def test_environment_thresholds() -> None:
    """同一克隆参与多对也只计一次。五组才纳入某一对，合计二十组才出结果，两边各自恒定的对跳过。"""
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
    """每组有两或三个分支，每支两条记录。独立重排整对记录，再用平方差的定义核对 200 轮。"""
    data = np.random.default_rng(7).normal(size=(25, 3, 2))
    data[:, :, 1] *= np.arange(1, 26)[:, None]
    names = (("A", "B"),) * 15 + (("A", "B", "C"),) * 8 + (("A", "C"),) * 2
    present = np.array([[label in group for label in "ABC"] for group in names])
    rows = [row[mask] for row, mask in zip(data, present, strict=True)]
    branches = [row.mean(1) for row in rows]
    spreads = [row.var(1) for row in rows]
    control = shuffled(branches, names, 14, spreads)
    assert control is not None
    rng = np.random.default_rng(14)
    samples = np.broadcast_to(data, (201, *data.shape)).copy()
    # B 覆盖前 23 组，A 覆盖全部，C 覆盖末 10 组，按覆盖的组号序列分配同一批随机数。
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
    renamed = tuple(tuple(reversed(group)) for group in names)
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
