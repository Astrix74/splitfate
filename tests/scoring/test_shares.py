"""用手算、独立实现和已知真值的模拟检验计分、配对抽样和分支标签检查。"""

from itertools import permutations

import numpy as np
import pytest

from splitfate.scoring.breakdown import split_undecided
from splitfate.scoring.shares import grade, split_shares
from splitfate.types import Interval
from tests.data.samples import example_exam, single_result
from tests.scoring.intervals import compare_interval


def test_hand_calculation() -> None:
    """四个克隆中有三个克隆分支一致。跨克隆偶合率为 5/12，固定猜各半的损失为 1/2。"""
    branches = tuple(np.eye(2)[[[0, 0], [0, 0], [1, 1], [0, 1]]])
    f = np.full((4, 2), 0.5)
    parts = split_shares(branches, f)
    assert parts == pytest.approx((1 / 7, 3 / 7, 3 / 7), abs=1e-12)
    result = grade(branches, {"各半": f}, draws=2000, seed=0)
    assert result.ceiling.estimate == pytest.approx(4 / 7, abs=1e-12)
    entry = result.entries["各半"]
    assert (entry.score.estimate, entry.missed.estimate, result.undecided.estimate) == parts
    assert entry.accuracy == 5 / 8  # 并列时选第一类，最后一个克隆贡献 1/2。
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
    """直接枚举不同分支和不同克隆的有序对，验证两层等权、三项之和和类别改名。"""
    rng = np.random.default_rng(42)
    branches = tuple(rng.dirichlet(np.ones(3), size=b) for b in (5, 2, 3, 2))
    f = rng.dirichlet(np.ones(3), size=len(branches))
    y = np.array([p.mean(axis=0) for p in branches])
    agreement = [np.mean([a @ b for a, b in permutations(p, 2)]) for p in branches]
    chance = np.mean([a @ b for a, b in permutations(y, 2)])
    # 按照真实类别分别求到独热向量的平方距离，再依克隆内各类占比加权。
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
        compare_interval(result.ceiling, original.ceiling)
    compare_interval(swapped.entries["预测"].score, original.entries["预测"].score)
    assert not renamed.entries and not renamed.clues


def test_paired_intervals_and_extra_forecast() -> None:
    """公共样例直接按红色细胞方差重算所有抽样。多交答卷不得改变已有结果的任何一位。"""
    exam = example_exam()
    reference = single_result()
    forecasts = {
        name: np.array([clone.forecasts[name] for clone in reference.clones])
        for name in reference.entries
    }
    before = grade(exam.branches, {"logistic": forecasts["logistic"]}, 2000, 0)
    result = grade(exam.branches, forecasts, 2000, 0)
    assert result.ceiling == before.ceiling
    assert result.entries["logistic"] == before.entries["logistic"]
    assert list(result.entries) == list(forecasts)
    assert result.entries["logistic"].versus_baseline == Interval(0, 0, 0, 0)
    compare_interval(result.ceiling, reference.ceiling)
    compare_interval(result.undecided, reference.undecided)
    for name, entry in result.entries.items():
        expected = reference.entries[name]
        compare_interval(entry.score, expected.score)
        compare_interval(entry.missed, expected.missed)
        compare_interval(entry.versus_baseline, expected.versus_baseline)
        assert entry.accuracy == pytest.approx(expected.accuracy, abs=1e-12)
    parts = split_undecided(exam, 2000, 0)
    assert parts is not None and reference.undecided_parts is not None
    compare_interval(parts.within, reference.undecided_parts.within)
    compare_interval(parts.between, reference.undecided_parts.between)


def test_single_class_resamples_are_discarded() -> None:
    """两个克隆各自全同且类别相反，只有同时抽到两个克隆时才有分数。修正后总变异恰为 1。"""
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
    """两孔的细胞独立分化为等可能的两类，区分偷看克隆内答案和固定猜各半。后者也检验三倍标准误的误报率。"""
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


def test_fleiss_kappa_limit() -> None:
    """等量独热分支视作分类评定，按各克隆各类票数独立计算大样本 Fleiss κ。"""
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


def test_numeric_hand_calculation() -> None:
    """四个克隆耗时的克隆平均是 13、13、17、17。逐条平均平方误差为 5，跨克隆平方差的一半为 19/3。"""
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
    """分支数相同时，用单因素方差分析的克隆间、克隆内均方独立计算 ICC(1)，再打乱配对。"""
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


def test_tiny_resampled_variation() -> None:
    """只抽到前两个克隆时总变异极小。用独立枚举的有效轮次检查这些轮次没有把区间拉宽。"""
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


def test_public_numeric_limits() -> None:
    """分支内方差计入尺度，过大的整数偏移须在给出错误分数前拒绝。"""
    y = np.array([[0, 1], [2, 3]], dtype=np.int64)
    f = np.array([0, 2], dtype=np.int64)
    assert split_shares(y, f)[0] == pytest.approx(7 / 9)
    with pytest.raises(ValueError, match="减去"):
        split_shares(y + 10**16, f + 10**16)
    with pytest.raises(ValueError, match="单位"):
        split_shares(y * 1e-50, f * 1e-50)
    with pytest.raises(ValueError, match="减去"):
        split_shares(y, f + 10**10)
    assert split_shares(np.zeros_like(y), np.full(2, 1e9), np.ones_like(y))[0] == pytest.approx(
        -1e18
    )
