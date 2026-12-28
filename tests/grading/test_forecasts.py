"""核对模型创建、学习曲线、留出预测和训练失败的提示。"""

from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from splitfate import Array, InputError, run, save
from splitfate.models.baselines import CLASSIFIERS
from splitfate.scoring.shares import grade
from tests.grading.examples import two_clones


@pytest.mark.parametrize(
    ("step", "detail"), [("create", "创建"), ("fit", "fit"), ("predict", "predict")]
)
def test_failed_model(step: str, detail: str) -> None:
    """在三个可能失败的用户调用处保留原始异常和答卷名。"""
    problem = RuntimeError("维度不一致")
    factory = Mock()
    if step == "create":
        factory.side_effect = problem
    else:
        getattr(factory.return_value, step).side_effect = problem
    with pytest.raises(InputError, match=rf"试验模型.*{detail}.*维度不一致") as error:
        run(two_clones(), models={"试验模型": factory}, learning_curve=False)
    assert error.value.__cause__ is problem


def test_prediction_error_identifies_entry_and_row() -> None:
    """概率有误时，两种语言都应指向答卷和预测行，不能泄露框架的包装类名。"""
    factory = Mock()
    factory.return_value.predict.side_effect = lambda x: np.full((len(x), 2), 0.7)
    with pytest.raises(InputError) as error:
        run(two_clones(), models={"mine": factory}, learning_curve=False)
    assert "TrackedModel" not in str(error.value)
    assert "mine" in error.value.zh and "predict" in error.value.zh and "第 1 行" in error.value.zh
    assert "mine" in error.value.en and "predict" in error.value.en and "row 1" in error.value.en
    assert error.value.en.isascii()


def test_learning_curve(monkeypatch: pytest.MonkeyPatch) -> None:
    """让预测随训练量变化，用独立构造的 75% 和 100% 答卷核对涨幅的整个配对区间。"""
    sizes = []

    class BySize:
        """只按训练克隆数出概率，便于直接重建每档预测。"""

        def fit(self, x: Array, y: Array, weight: Array) -> None:
            """克隆内观测数不同也应按整个克隆计数。"""
            self.size = len(np.unique(x))
            sizes.append(self.size)

        def predict(self, x: Array) -> Array:
            """以训练克隆占八个克隆的比例作为第一类的预测概率。"""
            return np.tile([self.size / 8, 1 - self.size / 8], (len(x), 1))

    clones = np.repeat(np.arange(8), 2)
    obs = np.repeat(np.arange(8), np.arange(1, 9))
    bench = replace(
        two_clones(),
        folds=2,
        repeats=1,
        outcomes={"clone": clones, "branch": list("AB" * 8), "outcome": clones % 2},
        observations={"clone": obs, "x": obs},
    )
    # 完整默认训练已在复现测试中覆盖。这里单独记录提交模型每折收到的数据。
    monkeypatch.setattr("splitfate.grading.analysis.CLASSIFIERS", {})
    entry = run(bench, models={"按量": BySize}).entries["按量"]
    assert entry.source == "model"
    assert sizes == [4, 4] + [n for n in range(1, 5) for _ in range(6)]
    curve = entry.learning_curve
    assert curve is not None and [p.clones for p in curve.points] == [1, 2, 3, 4]
    branches = tuple(np.eye(2)[clones % 2].reshape(8, 2, 2))
    forecasts = {"较少": np.tile([3 / 8, 5 / 8], (8, 1)), "全部": np.tile([0.5, 0.5], (8, 1))}
    expected = grade(branches, forecasts, 2000, 0).entries["全部"]
    assert curve.gain == expected.versus_baseline and curve.gain.se > 0
    assert curve.points[-1].score == expected.score


def test_order_labels_and_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """打乱行序、交换分支、重命名类别都不应改变成绩。单改留出克隆的结局不应影响自己的预测。"""
    # 让一部分组的两个分支不同，特征仍有明显信号。这里单独对比多次重训的逻辑回归。
    monkeypatch.setattr(
        "splitfate.grading.analysis.CLASSIFIERS", {"logistic": CLASSIFIERS["logistic"]}
    )
    clones = np.arange(40).repeat(2)
    labels = clones % 2
    labels[1::10] = 1 - labels[1::10]
    outcomes = {"clone": clones, "branch": np.tile(["A", "B"], 40), "outcome": labels}
    obs = {"clone": clones, "x": clones % 2 + np.tile([-0.1, 0.1], 40)}
    bench = replace(two_clones(), repeats=1, folds=2, outcomes=outcomes, observations=obs)
    original = run(bench, learning_curve=False)
    order = np.random.default_rng(9).permutation(len(clones))
    reordered = replace(
        bench,
        outcomes={k: v[order] for k, v in outcomes.items()},
        observations={k: v[order] for k, v in obs.items()},
    )
    save(original, tmp_path / "original")
    save(run(reordered, learning_curve=False), tmp_path / "reordered")
    for file in ("result.json", "clones.csv"):
        assert (tmp_path / "original" / file).read_bytes() == (
            tmp_path / "reordered" / file
        ).read_bytes()
    swapped = replace(bench, outcomes={**outcomes, "branch": outcomes["branch"][::-1]})
    alternate = run(swapped, learning_curve=False)
    assert alternate.ceiling == original.ceiling and alternate.entries == original.entries
    renamed = replace(bench, outcomes={**outcomes, "outcome": np.where(labels, "a", "z")})
    result = run(renamed, learning_curve=False)
    assert result.ceiling.estimate == pytest.approx(original.ceiling.estimate, abs=1e-12)
    score = original.entries["logistic"].score.estimate
    assert score > 0.1 and result.entries["logistic"].score.estimate == pytest.approx(
        score, abs=1e-3
    )
    changed = replace(bench, outcomes={**outcomes, "outcome": np.where(clones == 0, 1, labels)})
    before = original.clones
    after = run(changed, learning_curve=False).clones
    assert before[0].forecasts == after[0].forecasts
    assert any(x.forecasts != y.forecasts for x, y in zip(before, after, strict=True))


def test_noise() -> None:
    """每个克隆两次结局完全一致，但纯噪声观测不能让内置方法得到高分。"""
    rng = np.random.default_rng(100)
    labels = rng.integers(2, size=800)
    clones = np.arange(len(labels))
    bench = replace(
        two_clones(),
        folds=2,
        repeats=1,
        seed=7,
        outcomes={
            "clone": clones.repeat(2),
            "branch": list("AB" * len(clones)),
            "outcome": labels.repeat(2),
        },
        observations={"clone": clones, "x": rng.normal(size=len(clones))},
    )
    assert all(e.score.estimate <= 0.03 for e in run(bench, learning_curve=False).entries.values())


@pytest.mark.parametrize("numeric", [True, False])
def test_leak_and_false_alarms(numeric: bool) -> None:
    """两孔的细胞独立分化为等可能的两类，提交克隆内答案与固定各半两种预测，统计 200 个种子中的真实报警和误报。"""
    alarms = 0
    ceilings = []
    clones = np.arange(60)

    def answer(y: Array) -> dict[str, Array]:
        """同一份二元预测按题型交成一个数或两列概率。"""
        return {"clone": clones, "value": y} if numeric else {"clone": clones, "0": 1 - y, "1": y}

    fixed = answer(np.full(len(clones), 0.5))
    for seed in range(200):
        labels = np.random.default_rng(seed).integers(2, size=(60, 2))
        # 分支名只在本克隆内有意义，检验报警率时不重复做环境对照和标签置换。
        outcomes = {
            "clone": clones.repeat(2),
            "branch": np.arange(120),
            "value" if numeric else "outcome": labels.ravel(),
        }
        bench = replace(two_clones(), observations=None, outcomes=outcomes, seed=seed + 1000)
        result = run(bench, predictions={"固定": fixed, "偷看": answer(labels.mean(axis=1))})
        ceilings.append(result.ceiling.estimate)
        assert result.entries["偷看"].conclusion == "above_ceiling"
        alarms += result.entries["固定"].conclusion == "above_ceiling"
    assert alarms <= 2
    assert abs(np.mean(ceilings)) < 0.02


@pytest.mark.parametrize(("branches", "a", "b"), [(4, 2, 3), (3, 2, 5), (2, 1, 9)])
def test_identical_mixtures_have_no_evidence(branches: int, a: int, b: int) -> None:
    """各克隆各分支都按相同比例混合，猜这个比例时，所有差距理论上都为零。"""
    clones = np.arange(64)
    outcomes = {
        "clone": np.repeat(clones, 2 * branches),
        "branch": np.tile(np.repeat(np.arange(branches), 2), len(clones)),
        "outcome": list("ab") * (branches * len(clones)),
        "weight": [a, b] * (branches * len(clones)),
    }
    guess = {"clone": clones, "a": [a / (a + b)] * len(clones), "b": [b / (a + b)] * len(clones)}
    bench = replace(two_clones(), outcomes=outcomes, observations=None)
    result = run(bench, predictions={"固定比例": guess})
    assert result.entries["固定比例"].conclusion == "no_evidence"


@pytest.mark.parametrize("pool_size", [1, 2])
def test_reused_model_instances(pool_size: int) -> None:
    """同一实例无论连续出现，还是隔一折再次出现，都可能记住本次留出克隆。"""
    models = [Mock() for _ in range(pool_size)]
    for model in models:
        model.predict.side_effect = lambda x: np.full((len(x), 2), 0.5)
    factory = Mock(side_effect=models * 10)
    with pytest.raises(InputError) as error:
        run(two_clones(), models={"记忆模型": factory}, learning_curve=False)
    assert "记忆模型" in error.value.zh and "同一个" in error.value.zh
    assert "same" in error.value.en and "instance" in error.value.en
    assert models[0].fit.call_count == 1


def test_model_tracking_releases_unused_instances() -> None:
    """新建的模型允许相等且不可哈希，判卷也不能为了检查复用而持有全部旧模型。"""
    from weakref import WeakValueDictionary

    live = WeakValueDictionary()

    class Fresh:
        """每折构造全新实例，测试时记录仍然存活的模型。"""

        def __init__(self) -> None:
            """创建本折时，最多只有上一折的对象还在赋值语句左侧。"""
            assert len(live) <= 1
            live[id(self)] = self

        def __eq__(self, other: object) -> bool:
            """所有实例的输出一样，身份却不同。"""
            return isinstance(other, Fresh)

        def fit(self, x: Array, y: Array, weight: Array) -> None:
            """常数概率无需学习参数。"""

        def predict(self, x: Array) -> Array:
            """每个类别各猜一半。"""
            return np.full((len(x), 2), 0.5)

    run(two_clones(), models={"新模型": Fresh}, learning_curve=False)


@pytest.mark.parametrize(
    ("total", "accepted"),
    [
        (0.999999, True),
        (1.000001, True),
        (np.nextafter(0.999999, 0), False),
        (np.nextafter(1.000001, 2), False),
    ],
)
def test_model_and_table_probability_bounds(total: float, accepted: bool) -> None:
    """用同一行概率分别交模型和预测表，两个端点和相邻的越界浮点数都应判定一致。"""

    class Rounded:
        """固定返回可能位于舍入边界的概率。"""

        def fit(self, x: Array, y: Array, weight: Array) -> None:
            """固定答卷不从训练数据估计参数。"""

        def predict(self, x: Array) -> Array:
            """每条观测都返回同一行，避免平均时改变边界。"""
            return np.tile([total, 0], (len(x), 1))

    table = {"clone": ["a", "b"], "0": [total, total], "1": [0, 0]}
    bench = replace(two_clones(), repeats=1)
    if accepted:
        result = run(
            bench, models={"模型": Rounded}, predictions={"表": table}, learning_curve=False
        )
        assert result.entries["模型"].score == result.entries["表"].score
    else:
        with pytest.raises(InputError, match="概率"):
            run(bench, models={"模型": Rounded}, learning_curve=False)
        with pytest.raises(InputError, match="概率"):
            run(bench, predictions={"表": table}, learning_curve=False)


def test_rotating_slotted_models() -> None:
    """轮换两个不能弱引用的模型时，第三折必须在旧实例再次接受训练前报错。"""

    class Slot:
        """实例只保存已训练的次数，不提供弱引用槽。"""

        __slots__ = ("calls",)

        def __init__(self) -> None:
            """每个实例都从未训练状态开始。"""
            self.calls = 0

        def fit(self, x: Array, y: Array, weight: Array) -> None:
            """把训练次数记在本实例上，便于追查重复训练。"""
            self.calls += 1

        def predict(self, x: Array) -> Array:
            """输出有效概率，让判卷继续到下一个留出折。"""
            return np.full((len(x), 2), 0.5)

    first, second = Slot(), Slot()
    factory = Mock(side_effect=[first, second] * 5)
    with pytest.raises(InputError, match="同一个模型实例"):
        run(two_clones(), models={"轮换": factory}, learning_curve=False)
    assert factory.call_count == 3 and first.calls == second.calls == 1
    run(two_clones(), models={"新建": Slot}, learning_curve=False)
