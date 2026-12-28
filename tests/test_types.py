"""从公共样例核对类型约定、逐组数据和成绩之间的对应关系。"""

import csv
from pathlib import Path

import numpy as np
import pytest

from splitfate.types import Bench, BenchInfo, InputFile, Interval
from tests.data.samples import example_exam, multi_result, single_result


def _rows(path: Path) -> list[dict[str, str]]:
    """按表头读取一张样例表，保持文件里的组顺序。"""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def test_bench_defaults_and_public_fields() -> None:
    """路径和内存表可以混用，公开的试题说明里不能带入这两份数据。"""
    bench = Bench(
        name="试抽",
        question="下一颗是什么颜色？",
        same_start="同一个袋子",
        shared="抽完放回",
        outcomes=Path("private/outcomes.csv"),
        observations={"group": ["01"], "red": [1]},
    )
    assert (bench.seed, bench.folds, bench.repeats) == (0, 5, 5)
    assert BenchInfo.from_bench(bench) == BenchInfo(
        "试抽", "下一颗是什么颜色？", "同一个袋子", "抽完放回", None, None, None
    )
    assert InputFile("private/table.csv", "a" * 64, 2).name == "table.csv"
    assert InputFile(r"private\table.csv", "a" * 64, 2).name == "table.csv"


def test_exam_alignment() -> None:
    """检查各组的观测、分支、记录条数和预测是否能按同一下标取出。"""
    exam = example_exam()
    assert exam.groups == tuple(sorted(exam.groups))
    assert exam.classes == ("blue", "red")
    assert exam.graded.dtype == np.bool_
    assert exam.graded.shape == (len(exam.groups),)
    assert exam.records is not None
    assert exam.rows.shape == (len(exam.features),)
    np.testing.assert_array_equal(exam.rows, np.arange(len(exam.groups)))
    for i, branch in enumerate(exam.branches):
        assert branch.shape == (len(exam.branch_names[i]), len(exam.classes))
        counts = exam.records[i]
        np.testing.assert_array_equal(branch, counts / counts.sum(axis=1, keepdims=True))
    for forecast in exam.predictions.values():
        assert forecast.shape == (len(exam.groups), len(exam.classes))
        np.testing.assert_allclose(forecast[exam.graded].sum(axis=1), 1)


def test_hand_example() -> None:
    """从四组手算表独立求出一致率、不同组碰巧一致的概率和预测损失。"""
    folder = Path(__file__).parent / "data" / "hand"
    rows = _rows(folder / "outcomes.csv")
    forecasts = _rows(folder / "predictions.csv")
    assert [r["group"] for r in forecasts] == ["1", "2", "3", "4"]
    assert all(r["a"] == r["b"] == "0.5" for r in forecasts)
    assert [r["group"] for r in rows] == [r["group"] for r in forecasts for _ in range(2)]
    pairs = [(a, b) for a in rows for b in rows if a != b]
    same = [a["outcome"] == b["outcome"] for a, b in pairs if a["group"] == b["group"]]
    other = [a["outcome"] == b["outcome"] for a, b in pairs if a["group"] != b["group"]]
    total = 1 - np.mean(other)
    ceiling = 1 - (1 - np.mean(same)) / total
    score = 1 - 0.5 / total
    assert (score, ceiling - score, 1 - ceiling) == pytest.approx((1 / 7, 3 / 7, 3 / 7), abs=1e-12)


def test_shortcuts_require_one_timepoint() -> None:
    """简写只引用唯一时间点的成绩，多时间点必须提示如何选择。"""
    result = single_result()
    assert result.ceiling is result.timepoints[0].ceiling
    assert result.entries is result.timepoints[0].entries
    multiple = multi_result()
    for name in ("ceiling", "entries"):
        with pytest.raises(ValueError, match=r"result\.timepoints"):
            getattr(multiple, name)


def test_results_match_individual_groups() -> None:
    """按 docs/specs/scoring.md 的通用公式重算两份样例，核对答卷、拆分、学习曲线和结论。"""
    multiple = multi_result()
    assert multiple.schema_version == 2
    assert multiple.settings["shuffles"] == 200 and "scipy" in multiple.software
    assert multiple.timepoints[-1].ceiling.estimate < 0
    assert multiple.timepoints[-1].undecided.estimate > 1
    assert any(e.score.estimate < 0 for e in multiple.timepoints[-1].entries.values())

    for point in (*single_result().timepoints, *multiple.timepoints):
        n = point.counts.graded
        assert n == point.counts.pairs == len(point.groups)
        branches = np.array([list(g.branches.values()) for g in point.groups])
        y = branches.mean(axis=1)
        pi = y.mean(axis=0)
        total = 1 - pi @ pi + ((y - pi) ** 2).sum() / (n * (n - 1))
        agreement = (branches[:, 0] * branches[:, 1]).sum(axis=1)
        np.testing.assert_allclose([g.agreement for g in point.groups], agreement)
        assert point.ceiling.estimate == pytest.approx(1 - (1 - agreement.mean()) / total)
        assert point.ceiling == point.all_pairs_ceiling
        assert not point.rare_classes
        assert point.adjusted is not None and point.shuffled is not None
        assert [c.name for c in point.by_class] == list(point.classes)
        for k, c in enumerate(point.by_class):
            assert c.groups == np.count_nonzero(y[:, k])
            assert c.share == 0.5 and c.ceiling == point.ceiling
            assert c.scores == {name: e.score for name, e in point.entries.items()}
            assert point.all_pairs_by_class[k].ceiling == c.ceiling
            assert point.all_pairs_by_class[k].scores == {}
        assert point.undecided.estimate == pytest.approx(1 - point.ceiling.estimate)
        parts = point.undecided_parts
        assert parts is not None and parts.groups == n
        assert parts.within.estimate + parts.between.estimate == pytest.approx(
            point.undecided.estimate
        )
        baseline = point.entries["logistic"]
        assert baseline.versus_baseline == Interval(0, 0, 0, 0)
        for name, entry in point.entries.items():
            f = np.array([g.forecasts[name] for g in point.groups])
            dot = (f * y).sum(axis=1)
            loss = np.mean(1 - 2 * dot + (f * f).sum(axis=1))
            score = entry.score.estimate
            assert score == pytest.approx(1 - loss / total)
            assert entry.missed.estimate == pytest.approx(point.ceiling.estimate - score)
            assert entry.versus_baseline.estimate == pytest.approx(score - baseline.score.estimate)
            assert entry.accuracy == pytest.approx(y[np.arange(n), f.argmax(axis=1)].mean())
            np.testing.assert_allclose([g.clues[name] for g in point.groups], agreement - dot)
            if entry.missed.estimate < -3 * entry.missed.se:
                assert entry.conclusion == "above_ceiling"
            elif entry.missed.low > 0:
                assert entry.conclusion == "room_to_improve"
            else:
                assert entry.conclusion == "near_ceiling"
            curve = entry.learning_curve
            if entry.source == "predictions":
                assert curve is None
            else:
                assert curve is not None
                assert [p.groups for p in curve.points] == [10, 20, 30, 40]
                assert curve.points[-1].score == entry.score
                assert curve.gain.estimate == pytest.approx(score - curve.points[-2].score.estimate)
