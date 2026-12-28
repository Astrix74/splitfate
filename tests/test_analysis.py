"""从公开入口提交试题和答卷，核对判卷规则、学习曲线、泄漏检查和结果文件。"""

import csv
import json
from dataclasses import astuple, replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from splitfate import Array, Bench, InputError, Interval, load_bench, run, save
from splitfate.models.baselines import CLASSIFIERS, fold_numbers
from splitfate.scoring.rules import classify_score
from splitfate.scoring.shares import grade
from splitfate.types import Counts, TimeResult

_HAND = Path(__file__).parent / "data" / "hand"
_QUICK = Path(__file__).parents[1] / "benches" / "quickstart"


@pytest.mark.parametrize(
    ("lower", "missed", "expected"),
    [
        (-0.2, Interval(-0.31, -0.5, -0.1, 0.1), "above_ceiling"),
        (0, Interval(0.4, 0.1, 0.7, 0.15), "no_evidence"),
        (0.1, Interval(0.4, 0.1, 0.7, 0.15), "room_to_improve"),
        (0.1, Interval(0.2, 0.0, 0.4, 0.1), "near_ceiling"),
        # 刚好三个标准误不触发报警，使用二进制可精确表示的数检验边界。
        (0.1, Interval(-0.375, -0.6, -0.1, 0.125), "near_ceiling"),
        (1e-9, Interval(-1e-9, -1e-9, -1e-9, 0), "no_evidence"),
        (2e-9, Interval(1e-9, 1e-9, 1e-9, 0), "near_ceiling"),
        (2e-9, Interval(2e-9, 2e-9, 2e-9, 0), "room_to_improve"),
        (0, Interval(-2e-9, -2e-9, -2e-9, 0), "above_ceiling"),
    ],
)
def test_conclusion_priority(lower: float, missed: Interval, expected: str) -> None:
    """逐条检查 docs/specs/grading.md，特别是上限接近零也应优先发现泄漏。"""
    assert classify_score(Interval(0.3, lower, 0.6, 0.15), missed) == expected


def test_no_observations() -> None:
    """无观测时可只求上限，也可给手算答卷判分，第一份外部答卷是固定基准。"""
    bench = load_bench(_HAND / "bench.toml")
    empty = run(bench)
    assert empty.entries == {}
    assert empty.ceiling.estimate == pytest.approx(4 / 7, abs=1e-12)
    assert empty.timepoints[0].warnings == ("few_groups", "rare_outcomes")
    # 只要有分支包含多条记录，就有必要解释为什么这批组还不能拆分。
    repeated = {"group": list("aaabb"), "branch": list("AABAB"), "outcome": list("00011")}
    partial = run(replace(bench, outcomes=repeated))
    assert partial.timepoints[0].warnings == ("few_groups", "rare_outcomes", "few_replicates")
    answer = {"group": list("1234"), "a": [1, 1, 0, 0.5], "b": [0, 0, 1, 0.5]}
    scores = run(bench, predictions={"各半": _HAND / "predictions.csv", "对照": answer})
    assert scores.ceiling == empty.ceiling
    assert list(scores.entries) == ["各半", "对照"]
    first = scores.entries["各半"]
    assert first.source == "predictions" and first.learning_curve is None
    assert first.score.estimate == pytest.approx(1 / 7, abs=1e-12)
    assert first.missed.estimate == pytest.approx(3 / 7, abs=1e-12)
    assert first.versus_baseline == Interval(0, 0, 0, 0)
    assert scores.entries["对照"].versus_baseline.estimate > 0
    with pytest.raises(InputError, match="观测表.*模型.*预测表"):
        run(bench, models={"外部": Mock})


def test_independent_times() -> None:
    """同名组在两个时刻的分支和预测不同。倒序交卷也要按时刻匹配，分别计算上限和得分。"""
    bench = replace(
        _two_groups(),
        observations=None,
        outcomes={
            "time": [2] * 4 + [1] * 4,
            "group": list("aabbaabb"),
            "branch": list("AB" * 4),
            "outcome": list("01010011"),
        },
    )
    answer = {
        "group": list("abba"),
        "time": [2, 1, 2, 1],
        "0": [0.5, 0, 0.5, 1],
        "1": [0.5, 1, 0.5, 0],
    }
    first, last = run(bench, predictions={"一份答卷": answer}).timepoints
    assert (first.time, last.time) == (1, 2)
    assert first.ceiling.estimate == first.entries["一份答卷"].score.estimate == 1
    assert last.ceiling.estimate == -1 and last.entries["一份答卷"].score.estimate == 0
    assert last.groups[0].forecasts["一份答卷"] == (0.5, 0.5)


@pytest.mark.parametrize(
    ("model", "prediction"), [("forest", "新"), ("新", "logistic"), ("新", "ridge"), ("新", "新")]
)
def test_duplicate_names(model: str, prediction: str) -> None:
    """在读取预测表或开始训练之前拦截重名，不允许后一份静默覆盖前一份。"""
    bench = load_bench(_QUICK / "bench.toml")
    with pytest.raises(InputError, match="重名") as error:
        run(bench, models={model: Mock}, predictions={prediction: "missing.csv"})
    assert ("forest" if model == "forest" else prediction) in str(error.value)


def _two_groups() -> Bench:
    """两类各一组，第一组有多条观测。每折只剩一类，可快速跑完整默认训练和学习曲线。"""
    return Bench(
        "双组试题",
        "能猜出颜色吗？",
        "同一个袋子",
        "抽完放回",
        outcomes={"group": list("aabb"), "branch": list("ABAB"), "outcome": list("0011")},
        observations={"group": list("aab"), "x": [1, 0, 1]},
    )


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
        run(_two_groups(), models={"试验模型": factory}, learning_curve=False)
    assert error.value.__cause__ is problem


def test_prediction_error_identifies_entry_and_row() -> None:
    """概率有误时，两种语言都应指向答卷和预测行，不能泄露框架的包装类名。"""
    factory = Mock()
    factory.return_value.predict.side_effect = lambda x: np.full((len(x), 2), 0.7)
    with pytest.raises(InputError) as error:
        run(_two_groups(), models={"mine": factory}, learning_curve=False)
    assert "TrackedModel" not in str(error.value)
    assert "mine" in error.value.zh and "predict" in error.value.zh and "第 1 行" in error.value.zh
    assert "mine" in error.value.en and "predict" in error.value.en and "row 1" in error.value.en
    assert error.value.en.isascii()


def test_counts_and_alignment() -> None:
    """让成对组缺观测、单分支组有观测，再让观测和预测各多一组，核对两种上限和明细。"""
    bench = replace(
        _two_groups(),
        outcomes={
            "group": list("aabbccde"),
            "branch": list("ABABABAA"),
            "outcome": list("00011110"),
        },
        observations={"group": list("acdX"), "x": [0, 1, 1, 0]},
        repeats=1,
    )
    answer = {"group": list("acX"), "0": [1, 0.5, 0], "1": [0, 0.5, 1]}
    point = run(bench, predictions={"预测": answer}, learning_curve=False).timepoints[0]
    assert point.counts == Counts(2, 3, 3, 2, 1, 1, {"预测": 1})
    assert point.ceiling.estimate == 1
    assert point.all_pairs_ceiling == run(replace(bench, observations=None)).ceiling
    assert point.all_pairs_ceiling.estimate < 1
    assert [row.group for row in point.groups] == ["a", "c"]
    assert point.groups[1].forecasts["预测"] == (0.5, 0.5)
    assert point.groups[1].clues["预测"] == 0.5
    assert all(entry.learning_curve is None for entry in point.entries.values())


@pytest.mark.parametrize("n", [49, 50])
def test_few_groups_threshold(n: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """成对组始终有 89 个，拥有观测的评估组不足 50 个时才提醒误差范围很宽。"""
    monkeypatch.setattr("splitfate.grading.analysis.CLASSIFIERS", {})
    bench = load_bench(_QUICK / "bench.toml")
    with (_QUICK / "predictions.csv").open(encoding="utf-8") as stream:
        paired = [row["group"] for row in csv.DictReader(stream)]
    observations = {"group": paired[:n], "x": [1] * n}
    point = run(replace(bench, observations=observations), learning_curve=False).timepoints[0]
    assert (point.counts.pairs, point.counts.graded) == (89, n)
    assert ("few_groups" in point.warnings) == (n < 50)


def test_parts_and_branch_warnings() -> None:
    """拆分用全部成对组，单分支不干扰。另检验权重、分支条件不同和分支名对不上的提示。"""
    bench = load_bench(_QUICK / "bench.toml")
    repeated = {
        "group": np.repeat(np.arange(60), 4),
        "branch": list("AABB" * 60),
        "outcome": list("0011" * 60),
    }
    point = run(replace(bench, outcomes=repeated, observations=None)).timepoints[0]
    assert point.undecided_parts is not None and point.undecided_parts.groups == 60
    outcomes = {
        "group": np.repeat(np.arange(50), 2),
        "branch": list("AB" * 50),
        "outcome": list("01" * 50),
        "weight": [2] * 100,
    }
    weighted = replace(bench, observations=None, outcomes=outcomes)
    assert run(weighted).timepoints[0].warnings == ("weighted", "branch_order_suspect")
    varied = replace(weighted, outcomes={**outcomes, "branch": np.arange(100)})
    assert run(varied).timepoints[0].warnings == ("weighted", "branch_order_unchecked")
    # 筛选后有足够多的组，却只有一种结局，不能错误地说成组数不足。
    one_class = {
        "group": np.repeat(np.arange(51), [4] * 50 + [2]),
        "branch": list("AB" * 101),
        "outcome": [0] * 200 + [1, 1],
    }
    subset = run(replace(weighted, outcomes=one_class)).timepoints[0]
    assert subset.undecided_parts is None and "few_replicates" not in subset.warnings


def test_default_files_and_additional_entry(tmp_path: Path) -> None:
    """相同种子重复默认判卷，三份文件应逐字节相同。多交一份答卷也不改变既有成绩。"""
    bench = _two_groups()
    path = tmp_path / "answer.csv"
    path.write_text("group,0,1\nb,0.2,0.8\na,0.8,0.2\n", encoding="utf-8")
    name = "<script>alert(1)</script>"
    answers = {name: path}
    result = run(bench, predictions=answers)
    save(result, tmp_path / "first", html=True)
    save(run(bench, predictions=answers), tmp_path / "second", html=True)
    for file in ("result.json", "groups.csv", "report.html"):
        content = (tmp_path / "first" / file).read_bytes()
        assert content == (tmp_path / "second" / file).read_bytes()
        assert str(tmp_path).encode() not in content
    page = (tmp_path / "first/report.html").read_text(encoding="utf-8")
    assert name not in page and "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert page.count("评估组不足 50 个") == 1
    data = json.loads((tmp_path / "first/result.json").read_bytes())
    assert data["schema_version"] == 2
    assert set(data["software"]) == {"splitfate", "python", "numpy", "scipy", "scikit-learn"}
    assert data["settings"] == {
        "seed": 0,
        "folds": 5,
        "repeats": 5,
        "draws": 2000,
        "permutations": 1000,
        "shuffles": 200,
        "learning_curve": True,
        "fractions": [0.25, 0.5, 0.75, 1.0],
        "learning_repeats": 3,
    }
    assert data["inputs"] == [
        {"name": path.name, "sha256": sha256(path.read_bytes()).hexdigest(), "rows": 2}
    ]
    point = data["timepoints"][0]
    assert set(point) == {
        "time",
        "classes",
        "counts",
        "ceiling",
        "undecided",
        "undecided_parts",
        "all_pairs_ceiling",
        "by_class",
        "all_pairs_by_class",
        "rare_classes",
        "adjusted",
        "shuffled",
        "typical_errors",
        "entries",
        "warnings",
    }
    assert list(point["entries"]) == ["logistic", "forest", name]
    assert point["entries"]["forest"]["learning_curve"] is not None
    assert point["entries"][name]["learning_curve"] is None
    extra = run(bench, predictions={**answers, "附加": path})
    assert extra.ceiling == result.ceiling
    assert {n: extra.entries[n] for n in result.entries} == result.entries


def test_learning_curve(monkeypatch: pytest.MonkeyPatch) -> None:
    """让预测随训练量变化，用独立构造的 75% 和 100% 答卷核对涨幅的整个配对区间。"""
    sizes = []

    class BySize:
        """只按训练组数出概率，便于直接重建每档预测。"""

        def fit(self, x: Array, y: Array, weight: Array) -> None:
            """组内观测数不同也应按整组计数。"""
            self.size = len(np.unique(x))
            sizes.append(self.size)

        def predict(self, x: Array) -> Array:
            """以训练组占八组的比例作为第一类的预测概率。"""
            return np.tile([self.size / 8, 1 - self.size / 8], (len(x), 1))

    groups = np.repeat(np.arange(8), 2)
    obs = np.repeat(np.arange(8), np.arange(1, 9))
    bench = replace(
        _two_groups(),
        folds=2,
        repeats=1,
        outcomes={"group": groups, "branch": list("AB" * 8), "outcome": groups % 2},
        observations={"group": obs, "x": obs},
    )
    # 完整默认训练已在复现测试中覆盖。这里单独记录提交模型每折收到的数据。
    monkeypatch.setattr("splitfate.grading.analysis.CLASSIFIERS", {})
    entry = run(bench, models={"按量": BySize}).entries["按量"]
    assert entry.source == "model"
    assert sizes == [4, 4] + [n for n in range(1, 5) for _ in range(6)]
    curve = entry.learning_curve
    assert curve is not None and [p.groups for p in curve.points] == [1, 2, 3, 4]
    branches = tuple(np.eye(2)[groups % 2].reshape(8, 2, 2))
    forecasts = {"较少": np.tile([3 / 8, 5 / 8], (8, 1)), "全部": np.tile([0.5, 0.5], (8, 1))}
    expected = grade(branches, forecasts, 2000, 0).entries["全部"]
    assert curve.gain == expected.versus_baseline and curve.gain.se > 0
    assert curve.points[-1].score == expected.score


def test_order_labels_and_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """打乱行序、交换分支、重命名类别都不应改变成绩。单改留出组的结局不应影响自己的预测。"""
    # 让一部分组的两个分支不同，特征仍有明显信号。这里单独对比多次重训的逻辑回归。
    monkeypatch.setattr(
        "splitfate.grading.analysis.CLASSIFIERS", {"logistic": CLASSIFIERS["logistic"]}
    )
    groups = np.arange(40).repeat(2)
    labels = groups % 2
    labels[1::10] = 1 - labels[1::10]
    outcomes = {"group": groups, "branch": np.tile(["A", "B"], 40), "outcome": labels}
    obs = {"group": groups, "x": groups % 2 + np.tile([-0.1, 0.1], 40)}
    bench = replace(_two_groups(), repeats=1, folds=2, outcomes=outcomes, observations=obs)
    original = run(bench, learning_curve=False)
    order = np.random.default_rng(9).permutation(len(groups))
    reordered = replace(
        bench,
        outcomes={k: v[order] for k, v in outcomes.items()},
        observations={k: v[order] for k, v in obs.items()},
    )
    save(original, tmp_path / "original")
    save(run(reordered, learning_curve=False), tmp_path / "reordered")
    for file in ("result.json", "groups.csv"):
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
    changed = replace(bench, outcomes={**outcomes, "outcome": np.where(groups == 0, 1, labels)})
    before = original.timepoints[0].groups
    after = run(changed, learning_curve=False).timepoints[0].groups
    assert before[0].forecasts == after[0].forecasts
    assert any(x.forecasts != y.forecasts for x, y in zip(before, after, strict=True))


def test_noise() -> None:
    """每组两次结局完全一致，但纯噪声观测不能让内置方法得到高分。"""
    rng = np.random.default_rng(100)
    labels = rng.integers(2, size=800)
    groups = np.arange(len(labels))
    bench = replace(
        _two_groups(),
        folds=2,
        repeats=1,
        seed=7,
        outcomes={
            "group": groups.repeat(2),
            "branch": list("AB" * len(groups)),
            "outcome": labels.repeat(2),
        },
        observations={"group": groups, "x": rng.normal(size=len(groups))},
    )
    assert all(e.score.estimate <= 0.03 for e in run(bench, learning_curve=False).entries.values())


@pytest.mark.parametrize("numeric", [True, False])
def test_leak_and_false_alarms(numeric: bool) -> None:
    """独立抛两次硬币，提交组内答案与固定各半两种预测，统计 200 个种子中的真实报警和误报。"""
    alarms = 0
    ceilings = []
    groups = np.arange(60)

    def answer(y: Array) -> dict[str, Array]:
        """同一份二元预测按题型交成一个数或两列概率。"""
        return {"group": groups, "value": y} if numeric else {"group": groups, "0": 1 - y, "1": y}

    fixed = answer(np.full(len(groups), 0.5))
    for seed in range(200):
        labels = np.random.default_rng(seed).integers(2, size=(60, 2))
        # 分支名只在本组内有意义，检验报警率时不重复做环境对照和标签置换。
        outcomes = {
            "group": groups.repeat(2),
            "branch": np.arange(120),
            "value" if numeric else "outcome": labels.ravel(),
        }
        bench = replace(_two_groups(), observations=None, outcomes=outcomes, seed=seed + 1000)
        result = run(bench, predictions={"固定": fixed, "偷看": answer(labels.mean(axis=1))})
        ceilings.append(result.ceiling.estimate)
        assert result.entries["偷看"].conclusion == "above_ceiling"
        alarms += result.entries["固定"].conclusion == "above_ceiling"
    assert alarms <= 2
    assert abs(np.mean(ceilings)) < 0.02


@pytest.mark.parametrize(("branches", "a", "b"), [(4, 2, 3), (3, 2, 5), (2, 1, 9)])
def test_identical_mixtures_have_no_evidence(branches: int, a: int, b: int) -> None:
    """各组各分支都按相同比例混合，猜这个比例时，所有差距理论上都为零。"""
    groups = np.arange(64)
    outcomes = {
        "group": np.repeat(groups, 2 * branches),
        "branch": np.tile(np.repeat(np.arange(branches), 2), len(groups)),
        "outcome": list("ab") * (branches * len(groups)),
        "weight": [a, b] * (branches * len(groups)),
    }
    guess = {"group": groups, "a": [a / (a + b)] * len(groups), "b": [b / (a + b)] * len(groups)}
    bench = replace(_two_groups(), outcomes=outcomes, observations=None)
    result = run(bench, predictions={"固定比例": guess})
    assert result.entries["固定比例"].conclusion == "no_evidence"


@pytest.mark.parametrize("pool_size", [1, 2])
def test_reused_model_instances(pool_size: int) -> None:
    """同一实例无论连续出现，还是隔一折再次出现，都可能记住本次留出组。"""
    models = [Mock() for _ in range(pool_size)]
    for model in models:
        model.predict.side_effect = lambda x: np.full((len(x), 2), 0.5)
    factory = Mock(side_effect=models * 10)
    with pytest.raises(InputError) as error:
        run(_two_groups(), models={"记忆模型": factory}, learning_curve=False)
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

    run(_two_groups(), models={"新模型": Fresh}, learning_curve=False)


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

    table = {"group": ["a", "b"], "0": [total, total], "1": [0, 0]}
    bench = replace(_two_groups(), repeats=1)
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
        run(_two_groups(), models={"轮换": factory}, learning_curve=False)
    assert factory.call_count == 3 and first.calls == second.calls == 1
    run(_two_groups(), models={"新建": Slot}, learning_curve=False)


def test_numeric_files_and_group_identities(tmp_path: Path) -> None:
    """手算例子走公开入口，核对误差单位、分支平均、逐组线索和没有观测时的固定基准。"""
    folder = _HAND.parent / "numeric"
    bench = replace(load_bench(folder / "bench.toml"), observations=None)
    fixed = {"固定": folder / "predictions.csv"}
    before = run(bench, predictions=fixed)
    other = {"group": list("1234"), "value": [12, 11, 18, 15]}
    result = run(bench, predictions={**fixed, "另一份": other})
    save(result, tmp_path)
    data = json.loads((tmp_path / "result.json").read_text())
    point = data["timepoints"][0]
    assert before.ceiling == result.ceiling and before.entries["固定"] == result.entries["固定"]
    assert point["classes"] == [] and data["bench"]["unit"] == "秒"
    assert point["warnings"] == ["few_groups"]  # 每组恰好占四分之一，未超过门槛。
    assert point["typical_errors"] == pytest.approx(
        {"mean_guess": np.sqrt(19 / 3), "full_start": np.sqrt(2)}
    )
    first = point["entries"]["固定"]
    assert first["accuracy"] is None and first["typical_error"] == pytest.approx(np.sqrt(5))
    assert first["score"]["estimate"] == pytest.approx(4 / 19)
    assert result.entries["固定"].versus_baseline == Interval(0, 0, 0, 0)
    with (tmp_path / "groups.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert json.loads(rows[0]["branches"]) == {"A": [12], "B": [14]}
    assert json.loads(rows[0]["forecasts"]) == {"固定": [15], "另一份": [12]}
    assert np.mean([float(row["agreement"]) for row in rows]) == pytest.approx(
        result.ceiling.estimate
    )
    for name, entry in result.entries.items():
        assert np.mean([json.loads(row["clues"])[name] for row in rows]) == pytest.approx(
            entry.missed.estimate
        )


def test_same_binary_question() -> None:
    """不等分支数、记录数和不同组间的取值比例，按 0/1 和两类分别读表、抽样、拆分。"""
    rng = np.random.default_rng(42)
    groups = np.arange(100)
    ids = np.repeat(groups, rng.integers(2, 6, len(groups)))
    counts = rng.integers(2, 8, len(ids))
    p = rng.uniform(size=len(groups))
    values = rng.binomial(1, np.repeat(p[ids], counts))
    common = {"group": np.repeat(ids, counts), "branch": np.repeat(np.arange(len(ids)), counts)}
    bench = replace(_two_groups(), observations=None, outcomes={**common, "outcome": values})
    classes = run(bench, predictions={"答卷": {"group": groups, "0": 1 - p, "1": p}}).timepoints[0]
    numbers = run(
        replace(bench, outcomes={**common, "value": values}),
        predictions={"答卷": {"group": groups, "value": p}},
    ).timepoints[0]
    for a, b in (
        (numbers.ceiling, classes.ceiling),
        (numbers.undecided, classes.undecided),
        (numbers.entries["答卷"].score, classes.entries["答卷"].score),
        (numbers.entries["答卷"].missed, classes.entries["答卷"].missed),
        (numbers.undecided_parts.within, classes.undecided_parts.within),
        (numbers.undecided_parts.between, classes.undecided_parts.between),
    ):
        assert astuple(a) == pytest.approx(astuple(b), abs=1e-12)


def test_numeric_scale_and_shift() -> None:
    """将结局和预测先平移再放大。完整重训后，两份内置模型和表的分数不变，误差按原单位换算。"""
    rng = np.random.default_rng(19)
    ids = np.arange(120)
    x = rng.normal(size=len(ids))
    start = x + rng.normal(size=len(ids))
    y = start[:, None] + rng.normal(size=(len(ids), 4))

    def evaluate(offset: float, multiplier: float) -> TimeResult:
        """各分支有两条记录，缺少观测的末十组只参与全部成对组的分析。"""
        bench = replace(
            _two_groups(),
            repeats=1,
            folds=2,
            unit="厘米",
            outcomes={
                "group": ids.repeat(4),
                "branch": list("AABB" * len(ids)),
                "value": (y.ravel() + offset) * multiplier,
            },
            observations={"group": ids[:-10], "x": x[:-10]},
        )
        table = {"group": ids, "value": (x + offset) * multiplier}
        return run(bench, predictions={"预测": table}, learning_curve=False).timepoints[0]

    a, b = evaluate(0, 1), evaluate(1e6, 1000)
    assert list(a.entries) == ["ridge", "forest", "预测"]
    assert a.counts.unobserved_pairs == 10 and a.undecided_parts.groups == 120
    assert a.ceiling != a.all_pairs_ceiling
    for p, q in [
        (a.ceiling, b.ceiling),
        (a.all_pairs_ceiling, b.all_pairs_ceiling),
        (a.undecided_parts.within, b.undecided_parts.within),
        (a.undecided_parts.between, b.undecided_parts.between),
    ]:
        assert astuple(p) == pytest.approx(astuple(q), abs=1e-9)
    assert np.array(astuple(a.typical_errors)) * 1000 == pytest.approx(
        astuple(b.typical_errors), rel=1e-9
    )
    for name, before in a.entries.items():
        after = b.entries[name]
        for field in ("score", "missed", "versus_baseline"):
            assert astuple(getattr(before, field)) == pytest.approx(
                astuple(getattr(after, field)), abs=1e-9
            )
        assert before.typical_error * 1000 == pytest.approx(after.typical_error, rel=1e-9)
        assert before.conclusion == after.conclusion


def test_numeric_model_table_and_curve(monkeypatch: pytest.MonkeyPatch) -> None:
    """直接交 Ridge 和按相同五轮折号独立训练后交表应得到同样成绩。另检查学习曲线也计入分支内变异。"""
    monkeypatch.setattr("splitfate.grading.analysis.REGRESSORS", {})
    ids = np.arange(30)
    rng = np.random.default_rng(26)
    x = rng.normal(size=(len(ids), 2))
    y = 2 * x[:, :1] + rng.normal(size=(len(ids), 4))
    bench = replace(
        _two_groups(),
        folds=3,
        repeats=5,
        outcomes={"group": ids.repeat(4), "branch": list("AABB" * len(ids)), "value": y.ravel()},
        observations={"group": ids.repeat(2), "x": x.ravel()},
    )
    folds = fold_numbers(tuple(map(str, ids)), 3, 5, 0)
    predictions = np.empty(folds.shape)
    for i, assignment in enumerate(folds):
        for fold in range(3):
            held = assignment == fold
            model = Ridge().fit(
                x[~held].reshape(-1, 1),
                y[~held].mean(1).repeat(2),
                sample_weight=np.full(2 * sum(~held), 0.5),
            )
            predictions[i, held] = model.predict(x[held].reshape(-1, 1)).reshape(-1, 2).mean(1)
    table = {"group": ids, "value": predictions.mean(0)}
    entries = run(bench, models={"直接交": Ridge}, predictions={"表": table}).entries
    assert astuple(entries["表"].score) == pytest.approx(
        astuple(entries["直接交"].score), abs=1e-12
    )
    curve = entries["直接交"].learning_curve
    assert [p.groups for p in curve.points] == [5, 10, 15, 20]
    expected = run(bench, predictions={"三轮": {"group": ids, "value": predictions[:3].mean(0)}})
    assert astuple(curve.points[-1].score) == pytest.approx(
        astuple(expected.entries["三轮"].score), abs=1e-12
    )


@pytest.mark.parametrize(
    ("low", "high", "advice"),
    [(-1e-46, 1e-46, "单位"), (-1e9, -1e9 + 2, "减去")],
)
def test_numeric_scale_boundaries(low: float, high: float, advice: str, tmp_path: Path) -> None:
    """两端各占一半时，标准差是两端之差的一半。两条下限各测等号和相邻的浮点数。"""
    bench = replace(_two_groups(), observations=None)
    limit = 1e9 * ((high - low) / 2)
    answer = {"极端": {"group": list("ab"), "value": [limit, 0]}}
    for direction in [-np.inf, 0, np.inf]:
        # 绝对下限两端对称移动，避免只改一端时，差值又舍入回原值。
        end = high if direction == 0 else np.nextafter(high, direction)
        start = -end if low == -high else low
        table = {"group": list("aabb"), "branch": list("ABAB"), "value": [start, end] * 2}
        trial = replace(bench, outcomes=table)
        if direction < 0:
            with pytest.raises(InputError, match=advice):
                run(trial, predictions=answer)
            continue
        result = run(trial, predictions=answer)
        entry = result.entries["极端"]
        assert np.isfinite(astuple(entry.score)).all() and entry.score.se > 0
        assert np.isfinite(astuple(result.timepoints[0].typical_errors)).all()
        assert entry.typical_error == pytest.approx(
            np.sqrt(np.mean([(v - f) ** 2 for v in (start, end) for f in (limit, 0)])),
            rel=1e-14,
            abs=0,
        )
        save(result, tmp_path)
        assert json.loads((tmp_path / "result.json").read_bytes())["timepoints"]


def test_smallest_resampled_variation(tmp_path: Path) -> None:
    """重抽两次第一组时，总变异只略高于舍弃门槛，接近上限的预测造成的极端负分仍应能保存。"""
    table = {"group": list("aabb"), "branch": list("ABAB"), "value": [0, 3e-52, 2.01e-46, 2.01e-46]}
    bench = replace(_two_groups(), observations=None, outcomes=table)
    result = run(bench, predictions={"极端": {"group": ["a", "b"], "value": [1e-37, 1e-37]}})
    entry = result.entries["极端"]
    # 两个分支各占一半，第一组内部的方差为 (3e-52 / 2)²。
    assert entry.score.low == pytest.approx(-1e-74 / (1.5e-52) ** 2)
    assert np.isfinite(astuple(entry.score)).all()
    assert entry.typical_error == pytest.approx(
        np.sqrt(np.mean((1e-37 - np.array(table["value"])) ** 2)), rel=1e-14, abs=0
    )
    save(result, tmp_path)


def test_large_prediction_can_be_saved(tmp_path: Path) -> None:
    """远超结局大小的合法预测会产生极大负分，标准误和 JSON 仍应为有限数。"""
    bench = replace(load_bench(_HAND.parent / "numeric" / "bench.toml"), observations=None)
    result = run(bench, predictions={"极端": {"group": list("1234"), "value": [1e9, 0, 0, 0]}})
    assert np.isfinite(result.entries["极端"].score.se)
    with pytest.raises(InputError, match="极端.*value.*减去"):
        run(bench, predictions={"极端": {"group": list("1234"), "value": [1e100, 0, 0, 0]}})
    save(result, tmp_path)


def test_numeric_row_order_and_branch_names(tmp_path: Path) -> None:
    """同一批多分支加权记录改换输入行序后文件逐字节相同，分支改名也不能改变得分和置换判断。"""
    rng = np.random.default_rng(7)
    groups = np.arange(64)
    values = rng.normal(size=(64, 3, 3)) + np.arange(3)[None, :, None] * 2
    data = {
        "group": groups.repeat(9),
        "branch": np.tile(list("AAABBBCCC"), len(groups)),
        "value": values.ravel(),
        "weight": rng.uniform(0.5, 1.5, size=values.size),
    }
    answer = {"group": groups, "value": rng.normal(size=len(groups))}
    bench = replace(_two_groups(), observations=None, outcomes=data)
    first = run(bench, predictions={"预测": answer})
    assert first.timepoints[0].warnings == ("weighted", "branch_order_suspect")
    order = rng.permutation(len(data["group"]))
    shuffled = replace(bench, outcomes={k: v[order] for k, v in data.items()})
    second = run(shuffled, predictions={"预测": {k: v[::-1] for k, v in answer.items()}})
    for i, result in enumerate((first, second)):
        save(result, tmp_path / str(i), html=True)
    for file in ("result.json", "groups.csv", "report.html"):
        assert (tmp_path / "0" / file).read_bytes() == (tmp_path / "1" / file).read_bytes()
    swapped = replace(bench, outcomes={**data, "branch": data["branch"][::-1]})
    other = run(swapped, predictions={"预测": answer})
    assert first.ceiling == other.ceiling and first.entries == other.entries
    assert first.timepoints[0].warnings == other.timepoints[0].warnings


def test_numeric_model_output_before_averaging(monkeypatch: pytest.MonkeyPatch) -> None:
    """同一组的两笔巨大预测互相抵消，不能等平均后再检查模型是否越界。"""
    monkeypatch.setattr("splitfate.grading.analysis.REGRESSORS", {})

    class Cancel:
        """每组中间一行贡献正确答案，前后两行的数值超出可用精度。"""

        def fit(self, x: Array, y: Array, weight: Array) -> None:
            """预测只依赖观测，不需要学习参数。"""

        def predict(self, x: Array) -> Array:
            """按组内行号生成一正一负两个极值。"""
            return np.where(x[:, 0] == 1, 3 * x[:, 1], (1 - x[:, 0]) * 1e100)

    groups = np.arange(8)
    x = groups % 2
    bench = replace(
        _two_groups(),
        observations={"group": groups.repeat(3), "row": np.tile(np.arange(3), 8), "x": x.repeat(3)},
        outcomes={"group": groups.repeat(2), "branch": list("AB" * 8), "value": x.repeat(2)},
    )
    with pytest.raises(InputError, match="抵消.*第 1 行.*减去") as error:
        run(bench, models={"抵消": Cancel})
    assert "TrackedModel" not in str(error.value)


def test_numeric_training_only_outlier(monkeypatch: pytest.MonkeyPatch) -> None:
    """训练专用组的极值不参与估计评估组的变化幅度，仍须在创建模型前查出。"""
    factory = Mock(side_effect=AssertionError("不应开始训练"))
    monkeypatch.setattr("splitfate.grading.analysis.REGRESSORS", {"ridge": factory})
    data = {"group": list("aabbc"), "branch": list("ABABA"), "value": [1, 1, 3, 3, 1e16]}
    bench = replace(_two_groups(), outcomes=data, observations={"group": list("abc"), "x": [0] * 3})
    with pytest.raises(InputError, match="value.*减去"):
        run(bench, learning_curve=False)
    factory.assert_not_called()


@pytest.mark.parametrize(("base", "step"), [(0, 1e-200), (1e6, 2**-33), (0, 1)])
def test_numeric_split_rechecks_subset(base: float, step: float) -> None:
    """十个单记录组只撑大主样本的变化幅度。能拆分时，同一分支和跨分支的差异均为步长平方的四分之一。"""
    data = {
        "group": np.repeat(np.arange(60), [4] * 50 + [2] * 10),
        "branch": list("AABB" * 50 + "AB" * 10),
        "value": [base, base + step, base, base] * 50 + [base + 1] * 20,
    }
    point = run(replace(_two_groups(), outcomes=data, observations=None)).timepoints[0]
    if step == 1:
        assert point.undecided_parts is not None
        assert point.undecided_parts.within.estimate == pytest.approx(4 / 3)
        assert point.undecided_parts.between.estimate == pytest.approx(0)
        assert "split_unstable" not in point.warnings
    else:
        assert point.undecided_parts is None
        assert "split_unstable" in point.warnings and "few_replicates" not in point.warnings


@pytest.mark.parametrize("step", [1e-20, 1e-10, 1e-8])
def test_numeric_branch_resolution(step: float) -> None:
    """总体标准差约为 0.4，只有超过其十亿分之一的同向差异才应触发分支警告。"""
    data = {
        "group": np.arange(60).repeat(2),
        "branch": list("AB" * 60),
        "value": [0, step] * 48 + [1, 1] * 12,
    }
    point = run(replace(_two_groups(), outcomes=data, observations=None)).timepoints[0]
    assert ("branch_order_suspect" in point.warnings) == (step > 4e-10)


@pytest.mark.parametrize("step", [0.1, 1e6, 1e8])
def test_numeric_error_resolution(step: float) -> None:
    """总体标准差约为 5e15，微小误差在预测和看清起点两项里应遵循同一尺度。"""
    data = {"group": list("aabb"), "branch": list("ABAB"), "value": [0, 0, 1e16, 1e16]}
    bench = replace(_two_groups(), outcomes=data, observations=None)
    table = {"group": ["a", "b"], "value": [step, 1e16]}
    entry = run(bench, predictions={"已知偏差": table}).entries["已知偏差"]
    assert entry.typical_error == pytest.approx(0 if step < 5e6 else step / np.sqrt(2))
    data["value"][1] = step
    point = run(bench).timepoints[0]
    assert point.typical_errors.full_start == pytest.approx(0 if step < 5e6 else step / 2)


def test_tied_majorities_renaming() -> None:
    """两类各占一半，但除去一类后有 19 组，除去另一类后有 20 组。两种命名都要提示。"""
    for a, b in [("a", "b"), ("b", "a")]:
        data = {
            "group": np.repeat(np.arange(37), [2] * 35 + [8] * 2),
            "branch": list("AB" * 35 + "AAAABBBB" * 2),
            "outcome": [a] * 36 + [b] * 34 + [a, b, b, b] * 4,
        }
        point = run(replace(_two_groups(), outcomes=data, observations=None)).timepoints[0]
        assert "rare_outcomes" in point.warnings


def test_graded_and_all_pairs_class_scopes(monkeypatch: pytest.MonkeyPatch) -> None:
    """一个类型只在第 20 个成对组上达到门槛，这一组没有观测，只能参与全部成对组的上限。"""
    monkeypatch.setattr("splitfate.grading.analysis.CLASSIFIERS", {})
    groups = np.arange(40)
    data = {
        "group": groups.repeat(2),
        "branch": list("AB" * 40),
        "outcome": list("ab" * 20 + "aa" * 20),
    }
    graded = groups[1:]
    bench = replace(_two_groups(), outcomes=data, observations={"group": graded, "x": graded})
    answer = {"group": graded, "a": np.ones(39), "b": np.zeros(39)}
    point = run(bench, predictions={"甲": answer}).timepoints[0]
    assert point.rare_classes == ("b",)
    assert [(c.name, c.groups) for c in point.by_class] == [("a", 39)]
    assert list(point.by_class[0].scores) == ["甲"]
    assert [(c.name, c.groups) for c in point.all_pairs_by_class] == [("a", 40), ("b", 20)]
    assert all(not c.scores for c in point.all_pairs_by_class)
    assert point.adjusted is not None and point.shuffled is not None
    assert point.entries["甲"].versus_walk is None


def test_sources_and_paired_walk_comparison(tmp_path: Path) -> None:
    """换用第二份答卷作配对参照，逐项核对差值、误差范围和标准误。外部答卷的来源也要保留。"""
    groups = np.arange(60)
    rng = np.random.default_rng(31)
    labels = rng.integers(2, size=(60, 2))
    data = {"group": groups.repeat(2), "branch": list("AB" * 60), "outcome": labels.ravel()}
    bench = replace(_two_groups(), outcomes=data, observations=None)
    forecasts = {}
    for name in ("普通", "walk_fit", "方法"):
        p = rng.random(60)
        forecasts[name] = {"group": groups, "0": 1 - p, "1": p}
    with pytest.raises(InputError, match="walk_fit.*重名"):
        run(bench, predictions=forecasts)
    base = run(
        bench,
        predictions={
            "普通": forecasts["普通"],
            "参照": forecasts["walk_fit"],
            "方法": forecasts["方法"],
        },
    )
    result = run(
        bench, predictions=forecasts, sources={"walk_fit": "walk", "方法": "fates"}, walk="walk_fit"
    )
    assert [e.source for e in result.entries.values()] == ["predictions", "walk", "fates"]
    assert result.entries["walk_fit"].versus_walk == Interval(0, 0, 0, 0)
    assert result.ceiling == base.ceiling
    draws = np.random.default_rng(0).integers(60, size=(2000, 60))
    # 读表先按字符串组号排序，抽样下标也要先映射回生成数据时的行号。
    indices = np.argsort(groups.astype(str))[np.vstack((groups, draws))]
    y = labels.mean(1)[indices]
    total = y.mean(1) * (1 - y.mean(1)) + y.var(1, ddof=1) / 60
    for name, entry in result.entries.items():
        assert (
            replace(entry, source="predictions", versus_walk=None)
            == base.entries["参照" if name == "walk_fit" else name]
        )
        f = forecasts[name]["1"]
        reference = forecasts["walk_fit"]["1"]
        gain = ((reference[indices] - y) ** 2 - (f[indices] - y) ** 2).mean(1) / total
        assert astuple(entry.versus_walk) == pytest.approx(
            (gain[0], *np.quantile(gain[1:], [0.025, 0.975]), gain[1:].std(ddof=1)), abs=1e-12
        )
    save(result, tmp_path, html=True)
    saved = json.loads((tmp_path / "result.json").read_bytes())["timepoints"][0]
    assert saved["entries"]["方法"]["source"] == "fates"
    assert (
        saved["entries"]["方法"]["versus_walk"]["estimate"]
        == result.entries["方法"].versus_walk.estimate
    )
    with pytest.raises(InputError, match="walk_fit"):
        run(bench, predictions={"普通": forecasts["普通"]}, walk="walk_fit")


def test_numeric_controls_without_class_results() -> None:
    """数值题有共同分支名时也要做打乱对照，逐类结果和按环境调整的上限只用于类别题。"""
    data = {
        "group": np.arange(20).repeat(2),
        "branch": list("AB" * 20),
        "value": np.arange(20).repeat(2),
    }
    point = run(replace(_two_groups(), outcomes=data, observations=None)).timepoints[0]
    assert point.by_class == point.all_pairs_by_class == point.rare_classes == ()
    assert point.adjusted is None
    assert point.shuffled is not None and point.shuffled.p == 1 / 201


def test_shifted_environments_warn_without_changing_scores() -> None:
    """两类克隆等量，第一孔和第二孔的 a 比例相差四成。调整后的上限只作解释，差距仍以主上限为准。"""
    ids = np.arange(60)
    # 克隆的共同影响是正负两成，方差为 0.04。两孔总体比例为 0.7 和 0.3，各自方差都是 0.21。
    a = np.tile([9, 5, 5, 1], 30)
    data = {
        "group": ids.repeat(20),
        "branch": np.tile(np.repeat(["A", "B"], 10), 60),
        "outcome": np.where(np.tile(np.arange(10), 120) < a.repeat(10), "a", "b"),
    }
    table = {"group": ids, "a": np.full(60, 0.5), "b": np.full(60, 0.5)}
    point = run(
        replace(_two_groups(), observations=None, outcomes=data), predictions={"各半": table}
    ).timepoints[0]
    assert "branch_order_suspect" in point.warnings
    assert abs(point.ceiling.estimate) < 0.02
    assert abs(point.adjusted.estimate - 0.04 / 0.21) < 0.02
    assert point.shuffled.mean < -0.1
    entry = point.entries["各半"]
    assert entry.missed.estimate == pytest.approx(point.ceiling.estimate - entry.score.estimate)


def test_numeric_split_reuses_validated_boundary() -> None:
    """全部评估组都能拆分时，原表已验证每条记录恰好不超过十亿倍，不能因汇总后丢失极值而误拒。"""
    data = {
        "group": np.arange(50).repeat(8),
        "branch": list("AAAABBBB" * 50),
        "value": [1e9 - 2, 1e9 - 2, 1e9, 1e9] * 100,
    }
    point = run(replace(_two_groups(), outcomes=data, observations=None)).timepoints[0]
    assert point.undecided_parts is not None
    assert point.undecided_parts.within.estimate == pytest.approx(4 / 3)
    assert "split_unstable" not in point.warnings
