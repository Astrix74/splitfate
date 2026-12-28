"""用数值题检验量纲、误差和模型输出边界。"""

import csv
import json
from dataclasses import astuple, replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from splitfate import Array, InputError, Interval, load_bench, run, save
from splitfate.models.baselines import fold_numbers
from splitfate.types import TimeResult
from tests.data.paths import HAND
from tests.grading.examples import two_groups


def test_numeric_files_and_group_identities(tmp_path: Path) -> None:
    """手算例子走公开入口，核对误差单位、分支平均、逐组线索和没有观测时的固定基准。"""
    folder = HAND.parent / "numeric"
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
    bench = replace(two_groups(), observations=None, outcomes={**common, "outcome": values})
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
            two_groups(),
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
        two_groups(),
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
    bench = replace(two_groups(), observations=None)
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
    bench = replace(two_groups(), observations=None, outcomes=table)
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
    bench = replace(load_bench(HAND.parent / "numeric" / "bench.toml"), observations=None)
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
    bench = replace(two_groups(), observations=None, outcomes=data)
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
        two_groups(),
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
    bench = replace(two_groups(), outcomes=data, observations={"group": list("abc"), "x": [0] * 3})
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
    point = run(replace(two_groups(), outcomes=data, observations=None)).timepoints[0]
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
    point = run(replace(two_groups(), outcomes=data, observations=None)).timepoints[0]
    assert ("branch_order_suspect" in point.warnings) == (step > 4e-10)


@pytest.mark.parametrize("step", [0.1, 1e6, 1e8])
def test_numeric_error_resolution(step: float) -> None:
    """总体标准差约为 5e15，微小误差在预测和看清起点两项里应遵循同一尺度。"""
    data = {"group": list("aabb"), "branch": list("ABAB"), "value": [0, 0, 1e16, 1e16]}
    bench = replace(two_groups(), outcomes=data, observations=None)
    table = {"group": ["a", "b"], "value": [step, 1e16]}
    entry = run(bench, predictions={"已知偏差": table}).entries["已知偏差"]
    assert entry.typical_error == pytest.approx(0 if step < 5e6 else step / np.sqrt(2))
    data["value"][1] = step
    point = run(bench).timepoints[0]
    assert point.typical_errors.full_start == pytest.approx(0 if step < 5e6 else step / 2)


def test_numeric_controls_without_class_results() -> None:
    """数值题有共同分支名时也要做打乱对照，逐类结果和按环境调整的上限只用于类别题。"""
    data = {
        "group": np.arange(20).repeat(2),
        "branch": list("AB" * 20),
        "value": np.arange(20).repeat(2),
    }
    point = run(replace(two_groups(), outcomes=data, observations=None)).timepoints[0]
    assert point.by_class == point.all_pairs_by_class == point.rare_classes == ()
    assert point.adjusted is None
    assert point.shuffled is not None and point.shuffled.p == 1 / 201


def test_numeric_split_reuses_validated_boundary() -> None:
    """全部评估组都能拆分时，原表已验证每条记录恰好不超过十亿倍，不能因汇总后丢失极值而误拒。"""
    data = {
        "group": np.arange(50).repeat(8),
        "branch": list("AAAABBBB" * 50),
        "value": [1e9 - 2, 1e9 - 2, 1e9, 1e9] * 100,
    }
    point = run(replace(two_groups(), outcomes=data, observations=None)).timepoints[0]
    assert point.undecided_parts is not None
    assert point.undecided_parts.within.estimate == pytest.approx(4 / 3)
    assert "split_unstable" not in point.warnings
