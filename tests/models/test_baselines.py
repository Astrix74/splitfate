"""用独立交卷、已知信号和刻意改动的结局，核对分组、训练和留出预测。"""

from dataclasses import replace

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from splitfate.models.baselines import (
    CLASSIFIERS,
    REGRESSORS,
    SHARED_CLASSIFIERS,
    SHARED_REGRESSORS,
)
from splitfate.models.fitting import cross_fit
from splitfate.models.folds import fold_numbers
from splitfate.types import Array, Exam
from tests.data.samples import example_exam


def _exam(features: Array, branches: Array, rows: Array | None = None) -> Exam:
    """把模拟的特征和两份结局装成试题。默认每个克隆恰好一条观测。"""
    n = len(branches)
    return Exam(
        classes=tuple(str(i) for i in range(branches.shape[2])) if branches.ndim == 3 else (),
        clones=tuple(f"g{i:04d}" for i in range(n)),
        branches=tuple(branches),
        records=None,
        spreads=tuple(np.zeros_like(branches)) if branches.ndim == 2 else None,
        branch_names=(("a", "b"),) * n,
        rows=np.arange(n) if rows is None else rows,
        features=features,
        predictions={},
        graded=np.ones(n, dtype=bool),
    )


def _score(exam: Exam, predictions: Array) -> float:
    """按 docs/specs/scoring.md 独立计算得分，不依赖判卷模块。"""
    y = np.array([p.mean(0) for p in exam.branches])[exam.graded]
    f = predictions[exam.graded]
    n = len(y)
    pi = y.mean(0)
    chance = pi @ pi - ((y - pi) ** 2).sum() / (n * (n - 1))
    return float(1 - np.mean(1 - 2 * (f * y).sum(1) + (f * f).sum(1)) / (1 - chance))


def test_folds_follow_names() -> None:
    """各次重复都应均衡分折。打乱克隆的排列后，按名字查到的折号仍然相同。"""
    clones = ("9", "10", "1", "2", "a", "b", "c", "d")
    folds = fold_numbers(clones, 3, 5, 17)
    assert folds.shape == (5, len(clones))
    assert np.issubdtype(folds.dtype, np.integer)
    for row in folds:
        assert sorted(np.bincount(row)) == [2, 3, 3]
    assert len(np.unique(folds, axis=0)) > 1
    assert not np.array_equal(folds, fold_numbers(clones, 3, 5, 18))
    reversed_folds = fold_numbers(clones[::-1], 3, 5, 17)
    np.testing.assert_array_equal(folds, reversed_folds[:, ::-1])
    assert sorted(fold_numbers(("a", "b"), 5, 1, 0)[0]) == [0, 1]


def test_training_and_prediction_rows() -> None:
    """第三个克隆只有一个分支，只供训练。第四个克隆没有观测，既不能训练，也没有预测。"""
    exam = _exam(
        np.array([[0.6], [0.5], [0.8], [0.2]]),
        np.eye(2)[[[0, 1], [1, 1], [0, 0], [1, 0]]],
        np.array([0, 2, 1, 0]),
    )
    exam = replace(
        exam,
        branches=(*exam.branches[:2], exam.branches[2][:1], exam.branches[3]),
        branch_names=(("a", "b"), ("a", "b"), ("a",), ("a", "b")),
        graded=np.array([True, True, False, False]),
    )
    fitted = []

    class Recorder:
        """用第一列作概率，另外记下每次训练收到的样本和权重。"""

        def fit(self, x: Array, y: Array, weight: Array) -> None:
            """保留实例本身，便于检查工厂有没有逐折创建新模型。"""
            fitted.append((self, x, y, weight))

        def predict(self, x: Array) -> Array:
            """让同一克隆两行给出不同的概率，检查克隆内平均。"""
            return np.column_stack((x, 1 - x))

    result = cross_fit(exam, Recorder, np.array([[0, 1, 1, 0]]), seed=0)
    np.testing.assert_allclose(result[:2], [[0.4, 0.6], [0.8, 0.2]])
    assert np.isnan(result[2:]).all()
    assert len(fitted) == 2 and fitted[0][0] is not fitted[1][0]
    _, x, y, weight = fitted[0]
    np.testing.assert_array_equal(x[:, 0], [0.8, 0.5])
    np.testing.assert_array_equal(y, [[0, 1], [1, 0]])
    np.testing.assert_array_equal(weight, [1, 1])
    _, x, y, weight = fitted[1]
    np.testing.assert_array_equal(x[:, 0], [0.2, 0.6])
    np.testing.assert_array_equal(y, [[0.5, 0.5], [0.5, 0.5]])
    np.testing.assert_array_equal(weight, [0.5, 0.5])


def test_no_observations_or_no_training_clones() -> None:
    """没有考题时所有预测留空。如果有考题却没有办法训练，不能偷用留出克隆。"""
    exam = example_exam()
    empty = replace(exam, rows=np.empty(0, dtype=int), features=np.empty((0, 0)))
    folds = fold_numbers(exam.clones, 3, 1, 0)
    assert np.isnan(cross_fit(empty, CLASSIFIERS["logistic"], folds, 0)).all()
    with pytest.raises(ValueError, match="训练克隆"):
        cross_fit(exam, CLASSIFIERS["logistic"], np.zeros_like(folds), 0)


@pytest.mark.parametrize(("fraction", "size"), [(0.1, 1), (0.25, 1), (0.5, 2), (0.75, 3), (1, 5)])
def test_learning_curve_samples_whole_clones(fraction: float, size: int) -> None:
    """每折有五个候选克隆，观测数各不相同。抽样要保留整个克隆并向下取整，至少留一个克隆。"""
    rows = np.repeat(np.arange(10), np.arange(1, 11))
    exam = _exam(rows[:, None], np.tile(np.eye(2), (10, 1, 1)), rows)
    folds = fold_numbers(exam.clones, 2, 3, 5)
    samples = []

    class CheckSample:
        """用克隆编号作为特征，核对训练和预测是否重叠。"""

        def fit(self, x: Array, y: Array, weight: Array) -> None:
            """按克隆统计行数，检查抽中的克隆是否包含所有观测。"""
            self.clones, counts = np.unique(x[:, 0], return_counts=True)
            np.testing.assert_array_equal(counts, self.clones + 1)
            assert len(self.clones) == size
            samples.append(tuple(self.clones))

        def predict(self, x: Array) -> Array:
            """验证留出不受训练量影响。"""
            assert not np.isin(x, self.clones).any()
            return np.full((len(x), 2), 0.5)

    for seed in (1, 1, 2):
        assert np.isfinite(cross_fit(exam, CheckSample, folds, seed, fraction)).all()
    assert len(samples) == 18 and samples[:6] == samples[6:12]
    if fraction < 1:
        assert samples[:6] != samples[12:]


@pytest.mark.parametrize("name", ["logistic", "forest"])
def test_reproducibility_and_holdout(name: str) -> None:
    """抽取部分训练克隆后再测。行序不能影响任何预测，换掉一个克隆的结局也不能影响它自己。"""
    assert tuple(CLASSIFIERS) == ("logistic", "forest")
    rng = np.random.default_rng(31)
    rows = np.repeat(np.arange(120), 3)
    features = np.column_stack((rows % 4, rng.normal(size=len(rows))))
    exam = _exam(features, np.eye(2)[rng.integers(2, size=(120, 2))], rows)
    folds = fold_numbers(exam.clones, 2, 1, 5)

    def run(data: Exam) -> Array:
        """所有比较共用同一套折号、抽样种子和训练比例。"""
        return cross_fit(data, CLASSIFIERS[name], folds, seed=7, fraction=0.75)

    result = run(exam)
    assert result.tobytes() == run(exam).tobytes()
    order = rng.permutation(len(rows))
    shuffled = replace(exam, rows=rows[order], features=features[order])
    assert result.tobytes() == run(shuffled).tobytes()
    changed = replace(exam, branches=(1 - exam.branches[0], *exam.branches[1:]))
    assert not np.array_equal(changed.branches[0].mean(0), exam.branches[0].mean(0))
    variant = run(changed)
    held = folds[0] == folds[0, 0]
    assert result[held].tobytes() == variant[held].tobytes()
    assert not np.array_equal(result[~held], variant[~held])


@pytest.mark.parametrize("name", ["logistic", "forest"])
def test_noise(name: str) -> None:
    """即使克隆内两份结局相同，和结局独立的观测也不该拿到高分。"""
    rng = np.random.default_rng(100)
    outcomes = np.eye(2)[rng.integers(2, size=(800, 1))].repeat(2, axis=1)
    exam = _exam(rng.normal(size=(800, 3)), outcomes)
    result = cross_fit(exam, CLASSIFIERS[name], fold_numbers(exam.clones, 3, 1, 7), seed=7)
    assert _score(exam, result) <= 0.03


def test_logistic_renamed_classes() -> None:
    """重命名使三类结局循环换列。原题的强信号应学得到，改名不应改变得分。"""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 3))
    outcomes = np.eye(3)[x.argmax(1)][:, None].repeat(2, axis=1)
    exam = _exam(x, outcomes)
    renamed = replace(_exam(x, outcomes[:, :, [1, 2, 0]]), classes=("a", "b", "c"))
    folds = fold_numbers(exam.clones, 5, 1, 0)
    before = _score(exam, cross_fit(exam, CLASSIFIERS["logistic"], folds, 0))
    after = _score(renamed, cross_fit(renamed, CLASSIFIERS["logistic"], folds, 0))
    assert before > 0.7
    assert after == pytest.approx(before, abs=1e-3)


def test_manual_submission() -> None:
    """交卷人独立按折训练，先平均克隆内预测再平均五次重复，结果应与直接交模型相同。"""
    exam = example_exam()
    folds = fold_numbers(exam.clones, 3, 5, 11)
    y = np.array([p.mean(0) for p in exam.branches])
    rows = np.repeat(exam.rows, 2)
    x = np.repeat(exam.features, 2, axis=0)
    x[1::2] += 0.5
    exam = replace(exam, rows=rows, features=x)
    submitted = np.empty((5, len(y), 2))
    for r, assignment in enumerate(folds):
        for fold in range(3):
            train = assignment[rows] != fold
            model = CLASSIFIERS["logistic"]()
            model.fit(x[train], y[rows[train]], np.full(train.sum(), 0.5))
            submitted[r, assignment == fold] = model.predict(x[~train]).reshape(-1, 2, 2).mean(1)
    expected = submitted.mean(0)
    actual = cross_fit(exam, CLASSIFIERS["logistic"], folds, seed=11)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    assert _score(exam, actual) == pytest.approx(_score(exam, expected), abs=1e-12)


@pytest.mark.parametrize("name", ["logistic", "forest"])
def test_single_class_and_missing_column(name: str) -> None:
    """只见一类时直接预测它。再给一个克隆两类混合的结局，未见过的中间一列仍须为零。"""
    model = CLASSIFIERS[name]()
    x = np.array([[2.0]])
    model.fit(x, np.array([[0, 0, 1]]), np.ones(1))
    np.testing.assert_array_equal(model.predict(x), [[0, 0, 1]])
    model = CLASSIFIERS[name]()
    model.fit(x, np.array([[0.25, 0, 0.75]]), np.ones(1))
    probabilities = model.predict(x)
    assert probabilities[0, 1] == 0
    np.testing.assert_allclose(probabilities, [[0.25, 0, 0.75]], atol=0.05)


@pytest.mark.parametrize("shared", [False, True])
def test_two_clones_tie(shared: bool) -> None:
    """两个克隆各有一类，内层每次只能常量预测，所有候选同分。用最小的 C 手工核对最终拟合。"""
    x = np.array([[0.0], [2.0], [4.0]])
    y = np.eye(2)[[0, 1, 1]]
    weights = np.array([1, 0.5, 0.5])
    model = SHARED_CLASSIFIERS["logistic_shared"]() if shared else CLASSIFIERS["logistic"]()
    model.fit(x, y, weights)
    scaled = StandardScaler().fit_transform(x, sample_weight=weights)
    expected = LogisticRegression(alpha=1000).fit(scaled, [0, 1, 1], sample_weight=weights)
    np.testing.assert_allclose(model.predict(x), expected.predict_proba(scaled), atol=1e-8)


@pytest.mark.parametrize("clones", [2, 3])
def test_constant_features(clones: int) -> None:
    """每个克隆七行，缺席类的对数概率在整折相等。两克隆的舍入反例分别落入外层和内层。"""
    rows = np.repeat(np.arange(clones), 7)
    x = np.column_stack((rows, np.full(len(rows), np.log(1e-6))))
    original = x.copy()
    model = CLASSIFIERS["logistic"]()
    with np.errstate(invalid="raise"):
        model.fit(x, np.eye(2)[rows % 2], np.full(len(x), 1 / 7))
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(model.scaler.transform(x)[:, 1], 0)
    assert model.scaler.scale_[1] == 1
    changed = x.copy()
    changed[:, 1] = 0
    np.testing.assert_array_equal(model.predict(changed), model.predict(x))


def test_scaling_without_constants() -> None:
    """无常数列时用原来的加权标准化作对照，逐位检查训练和留出特征。"""
    rng = np.random.default_rng(91)
    x = rng.normal(size=(21, 5))
    weight = np.full(21, 1 / 7)
    held = rng.normal(size=(4, 5))
    model = CLASSIFIERS["logistic"]()
    model.fit(x, np.eye(2)[np.repeat([0, 1, 0], 7)], weight)
    reference = StandardScaler().fit(x, sample_weight=weight)
    for features in (x, held):
        assert model.scaler.transform(features).tobytes() == reference.transform(features).tobytes()


@pytest.mark.parametrize("numeric", [False, True])
def test_shared_scale_fit(numeric: bool) -> None:
    """独立按克隆分组、缩放和选参，核对不等行数且含常数列的留出预测。"""
    # 两个反例中，内层若误用逐列标准化，都会选中另一档正则强度。
    rng = np.random.default_rng(11 if numeric else 6)
    sizes = np.arange(1, 13)
    clones = np.arange(len(sizes))
    rows = np.repeat(clones, sizes)
    x = rng.normal(size=(len(rows), 3)) * [0.1, 8, 0]
    x[:, 1] += rows
    x[:, 2] = np.log(1e-6)
    y = clones > 5
    target = clones.astype(float) if numeric else np.eye(2)[y.astype(int)]
    weight = 1 / sizes[rows]
    factory = (
        SHARED_REGRESSORS["ridge_shared"] if numeric else SHARED_CLASSIFIERS["logistic_shared"]
    )

    def predict(train: Array, test: Array, alpha: float) -> Array:
        """用各克隆的一阶矩和中心二阶矩算共用尺度，直接以原标签拟合。"""
        mean = np.mean([x[rows == i].mean(0) for i in train], axis=0)
        scale = np.sqrt(np.mean([np.mean((x[rows == i] - mean) ** 2) for i in train]))
        use = np.isin(rows, train)
        estimator = Ridge(alpha=alpha) if numeric else LogisticRegression(alpha=alpha)
        labels = target if numeric else y
        estimator.fit((x[use] - mean) / scale, labels[rows[use]], sample_weight=weight[use])
        features = (test - mean) / scale
        return estimator.predict(features) if numeric else estimator.predict_proba(features)

    def loss(alpha: float) -> float:
        """逐折平均每个验证克隆的预测，用平方误差之和比较候选。"""
        total = 0.0
        order = np.random.default_rng(0).permutation(clones)
        for fold in range(3):
            held = order[fold::3]
            train = np.setdiff1d(clones, held)
            fitted = predict(train, x, alpha)
            for i in held:
                total += np.sum((fitted[rows == i].mean(0) - target[i]) ** 2)
        return total

    best = min((1000, 100, 10, 1), key=loss)
    held = rng.normal(size=(6, 3))
    model = factory()
    model.fit(x, target[rows], weight)
    np.testing.assert_allclose(model.predict(held), predict(clones, held, best), atol=1e-10, rtol=0)
    constant = np.full_like(x, np.log(1e-6))
    model.fit(constant, target[rows], weight)
    np.testing.assert_array_equal(model.scaler.scale_, 1)
    np.testing.assert_array_equal(model.scaler.transform(constant), 0)


@pytest.mark.parametrize("numeric", [False, True])
def test_shared_scale_holdout(numeric: bool) -> None:
    """改掉一个留出克隆的结局和特征，同折其他克隆的预测不能改变。"""
    rng = np.random.default_rng(73)
    x = rng.normal(size=(24, 2)) * [1, 10]
    y = rng.normal(size=(24, 2))
    exam = _exam(x, y if numeric else np.eye(2)[(y > 0).astype(int)])
    folds = fold_numbers(exam.clones, 3, 1, 9)
    factory = (
        SHARED_REGRESSORS["ridge_shared"] if numeric else SHARED_CLASSIFIERS["logistic_shared"]
    )
    before = cross_fit(exam, factory, folds, 9)
    changed = replace(exam, branches=(1 - exam.branches[0], *exam.branches[1:]))
    held = folds[0] == folds[0, 0]
    np.testing.assert_array_equal(before[held], cross_fit(changed, factory, folds, 9)[held])
    x[0] = 1e6
    held[0] = False
    np.testing.assert_array_equal(before[held], cross_fit(changed, factory, folds, 9)[held])


def test_scaling_stays_inside_each_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    """追踪标准化看到的克隆，验证内层三折、外层重训都只取各自训练克隆，而且每个克隆一起进出。"""
    sizes = np.arange(1, 13)
    rows = np.repeat(np.arange(12), sizes)
    exam = _exam(rows[:, None], np.eye(2)[np.arange(12) % 2][:, None].repeat(2, 1), rows)
    folds = fold_numbers(exam.clones, 2, 1, 0)
    seen = set()
    original = StandardScaler.fit

    def tracked_fit(scaler: StandardScaler, x: Array, *, sample_weight: Array) -> StandardScaler:
        """仍用真实的标准化器训练，同时核对每个克隆的行数和总权重。"""
        clones, counts = np.unique(x[:, 0], return_counts=True)
        np.testing.assert_array_equal(counts, sizes[clones])
        np.testing.assert_allclose(sample_weight, 1 / sizes[x[:, 0]])
        seen.add(frozenset(clones))
        return original(scaler, x, sample_weight=sample_weight)

    monkeypatch.setattr(StandardScaler, "fit", tracked_fit)
    cross_fit(exam, CLASSIFIERS["logistic"], folds, seed=0)
    assert len(seen) == 8
    for fold in range(2):
        outer = frozenset(np.flatnonzero(folds[0] != fold))
        assert outer in seen
        inner = [clones for clones in seen if clones < outer]
        assert len(inner) == 3 and all(len(clones) == 4 for clones in inner)
        assert all(sum(g in clones for clones in inner) == 2 for g in outer)


def test_forest_proportions_and_prediction_order() -> None:
    """手工把克隆均值展开成加权分类样本，核对森林的训练参数和单线程预测。"""
    x = np.arange(60, dtype=float)[:, None]
    weights = np.tile([1, 0.5, 0.5], 20)
    y = np.tile([[0, 1], [0.75, 0.25], [0.75, 0.25]], (20, 1))
    expected = RandomForestClassifier(
        n_estimators=400, min_samples_leaf=10, random_state=0, n_jobs=1
    )
    expected.fit(x.repeat(2, 0), np.tile([0, 1], 60), sample_weight=(y * weights[:, None]).ravel())
    model = CLASSIFIERS["forest"]()
    model.fit(x, y, weights)
    assert model.predict(x).tobytes() == expected.predict_proba(x).tobytes()


@pytest.mark.parametrize(
    ("output", "reason"),
    [
        ([0.5], "形状"),
        ([np.inf, 0], "有限"),
        ([np.inf, -np.inf], "有限"),
        ([np.nan, 1], "有限"),
        ([1j, 1 - 1j], "实数"),
        ([-0.1, 1.1], "负"),
        ([1e308, 1e308], "和"),
        ([0.5, 0.500002], "和"),
    ],
)
def test_invalid_predictions(output: list[complex], reason: str) -> None:
    """拦下无效的自定义模型答卷，能定位到具体行时指出行号。"""

    class Invalid:
        """模拟返回非法概率的自定义模型。"""

        def fit(self, x: Array, y: Array, weight: Array) -> None:
            """只记录要预测的类别数。"""
            self.classes = y.shape[1]

        def predict(self, x: Array) -> Array:
            """其余行合法，只有末行有错或列数不对。"""
            answer = np.full(
                (len(x), len(output)), 1 / self.classes, dtype=np.result_type(*output, float)
            )
            answer[-1] = output
            return answer

    exam = example_exam()
    with pytest.raises(ValueError, match=reason) as error:
        cross_fit(exam, Invalid, fold_numbers(exam.clones, 3, 1, 0), 0)
    if reason not in ("形状", "实数"):
        assert "第 20 行" in str(error.value)


@pytest.mark.parametrize("name", ["ridge", "forest"])
def test_regression_holdout_and_noise(name: str) -> None:
    """观测全是噪声时不应拿高分。把一个克隆结局改成极端值，不能改变同折任何克隆的预测。"""
    rng = np.random.default_rng(100)
    y = rng.normal(size=(800, 1)).repeat(2, 1)
    exam = _exam(rng.normal(size=(800, 2)), y)
    assignment = fold_numbers(exam.clones, 2, 1, 0)
    predicted = cross_fit(exam, REGRESSORS[name], assignment, 0)
    assert predicted.shape == (len(y),)
    assert 1 - np.mean((predicted - y[:, 0]) ** 2) / y[:, 0].var(ddof=1) <= 0.03
    changed = replace(exam, branches=(np.array([1e9, 1e9]), *exam.branches[1:]))
    alternative = cross_fit(changed, REGRESSORS[name], assignment, 0)
    held = assignment[0] == assignment[0, 0]
    np.testing.assert_array_equal(predicted[held], alternative[held])
    assert not np.array_equal(predicted[~held], alternative[~held])


@pytest.mark.parametrize("shared", [False, True])
def test_ridge_two_clone_tie(shared: bool) -> None:
    """内层只有一个训练克隆时，每档都猜同一常数。手工按克隆等权标准化、用最强正则重新拟合。"""
    x = np.array([[0.0], [2.0], [4.0]])
    y = np.array([-3.0, 2.0, 2.0])
    weights = np.array([1, 0.5, 0.5])
    model = SHARED_REGRESSORS["ridge_shared"]() if shared else REGRESSORS["ridge"]()
    model.fit(x, y, weights)
    scaled = StandardScaler().fit_transform(x, sample_weight=weights)
    expected = Ridge(alpha=1000).fit(scaled, y, sample_weight=weights)
    np.testing.assert_allclose(model.predict(x), expected.predict(scaled), atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    ("bad", "reason"),
    [(np.nan, "有限"), (np.inf, "有限"), (-1.01e100, "1e100"), (1j, "实数"), ([1.0], "形状")],
)
def test_invalid_numeric_predictions(bad: object, reason: str) -> None:
    """数值答卷每行应给一个有限实数，不能把单列矩阵误当作一维预测。"""

    class Invalid:
        """提交形状、类型或范围错误的预测，确保检查发生在平均之前。"""

        def fit(self, x: Array, y: Array, weight: Array) -> None:
            """检查训练时收到的是一维的克隆平均。"""
            assert y.ndim == 1

        def predict(self, x: Array) -> Array:
            """每行都交回同一种无效值。"""
            return np.array([bad] * len(x))

    exam = _exam(np.ones((4, 1)), np.arange(8).reshape(4, 2))
    with pytest.raises(ValueError, match=reason) as error:
        cross_fit(exam, Invalid, fold_numbers(exam.clones, 2, 1, 0), 0)
    if reason not in ("形状", "实数"):
        assert "第 1 行" in str(error.value)
