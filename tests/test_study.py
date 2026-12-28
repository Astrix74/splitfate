"""从谱系表走完体检和判卷，用可枚举的克隆、刻意改坏的数据和留出预测核对研究流程。"""

from dataclasses import replace
from hashlib import sha256
from itertools import cycle
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from splitfate import Cells, InputError, Question, Study, load_study, run_study
from splitfate.demos.clones import exact_scores, write_study
from splitfate.models import CLASSIFIERS, cross_fit, fold_numbers
from splitfate.types import Check, InputFile
from splitfate.walk import fate_probabilities

_QUICK = Path(__file__).parents[1] / "benches" / "quickstart"
_FATE = Question("fate", "成熟类型", "后代会变成哪一类？", "同一祖先", (6,), "well")


def _study(rows: list[tuple[str, str, str, str]], question: Question = _FATE) -> Study:
    """按克隆、孔、结局、附加列写出微型谱系表。孔为空的是早期观测。"""
    clone, well, label, other = np.asarray(rows).T
    cells = Cells(
        np.arange(len(rows)).astype(str),
        clone,
        np.where(well == "", 2, 6),
        label,
        {"well": well, "other": other},
        np.arange(len(rows), dtype=float)[:, None],
    )
    return Study("两孔", "同一祖先", cells, (question,), folds=2, repeats=1)


def test_reused_model_between_questions(monkeypatch: pytest.MonkeyPatch) -> None:
    """第二题少一个克隆，八组的留出折改变。轮用两个旧模型会把第一题的答案带进第二题。"""
    monkeypatch.setattr("splitfate.analysis.CLASSIFIERS", {})
    rows = []
    for i in range(20):
        clone = f"{i:02}"
        rows.append((clone, "", "", ""))
        rows.extend((clone, well, "AB"[i % 2], "") for well in "ab")
        if i < 19:
            rows.extend((clone, well, "AB"[i % 2], "later") for well in "ab")
    first = replace(_FATE, start_days=(2,))
    second = replace(first, key="later", fate_days=(8,))
    study = _study(rows, first)
    study.cells.day[study.cells.columns["other"] == "later"] = 8
    study = replace(study, questions=(first, second), seed=6)

    class Memory:
        """用特征识别曾经训练过的克隆，没见过的就猜各占一半。"""

        def __init__(self) -> None:
            """每个新实例都从空白开始。"""
            self.known: dict[float, np.ndarray] = {}

        def fit(self, x: np.ndarray, y: np.ndarray, weight: np.ndarray) -> None:
            """把本折训练组的答案加入记忆。"""
            self.known.update(zip(x[:, 0], y, strict=True))

        def predict(self, x: np.ndarray) -> np.ndarray:
            """只按已有记忆回答留出组。"""
            return np.array([self.known.get(v, [0.5, 0.5]) for v in x[:, 0]])

    reuse = cycle([Memory(), Memory()])
    with pytest.raises(InputError, match="同一个模型实例"):
        run_study(study, models={"memory": reuse.__next__}, walk=False, learning_curve=False)


def test_walk_excludes_tagged_late_cells_and_held_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    """实算游走和校准。逐位检查改一组的结局、全换晚期特征和打乱类型时各自不该改变的部分。"""
    study = replace(
        load_study(_QUICK / "study.toml"),
        folds=3,
        repeats=2,
        seed=7,
        accepted={"similarity": "主动替换特征，核对游走的输入范围"},
    )
    cells = study.cells
    early = cells.day == 2
    tagged = cells.clone != ""
    late = ~early & tagged
    allowed = np.r_[np.flatnonzero(early), np.flatnonzero(~early & ~tagged)]
    graph = Mock(wraps=fate_probabilities)
    monkeypatch.setattr("splitfate.study.fate_probabilities", graph)
    monkeypatch.setattr("splitfate.analysis.CLASSIFIERS", {"logistic": CLASSIFIERS["logistic"]})
    calibrated = Mock(wraps=cross_fit)
    trained = Mock(wraps=cross_fit)
    monkeypatch.setattr("splitfate.study.cross_fit", calibrated)
    monkeypatch.setattr("splitfate.analysis.cross_fit", trained)

    def forecasts(data: Cells) -> dict[str, dict[str, tuple[float, ...]]]:
        """核对两次拟合的折号和训练组，并按组取出预测。"""
        report = run_study(replace(study, cells=data), learning_curve=False)
        result = report.questions[0].result
        assert result is not None
        assert list(result.entries) == ["logistic", "walk", "walk_fit"]
        assert all(e.versus_walk is not None for e in result.entries.values())
        assert result.entries["walk_fit"].versus_walk.estimate == 0
        assert trained.call_count == calibrated.call_count == graph.call_count
        exam, factory, folds, seed = calibrated.call_args.args
        original = trained.call_args.args
        np.testing.assert_array_equal(folds, fold_numbers(exam.groups, 3, 2, 7))
        np.testing.assert_array_equal(folds, original[2])
        np.testing.assert_array_equal(exam.rows, original[0].rows)
        assert seed == original[3] == 7 and factory is CLASSIFIERS["logistic"]
        features, starts, ends, codes, classes = graph.call_args.args
        np.testing.assert_array_equal(features, cells.features[allowed])
        assert len(starts) == early.sum() and len(ends) == (~early & ~tagged).sum()
        assert classes == ("A", "B", "C") and set(codes) == {-1, 0, 1, 2}
        return {row.group: row.forecasts for row in result.timepoints[0].groups}

    first = forecasts(cells)
    labels = cells.type.copy()
    labels[late & (cells.clone == "g0001") & (labels == "C")] = "A"
    changed = forecasts(replace(cells, type=labels))
    assert first["g0001"] == changed["g0001"]
    assert any(first[g]["walk_fit"] != changed[g]["walk_fit"] for g in first)
    rng = np.random.default_rng(11)
    mature = late & np.isin(labels, ["A", "B", "C"])
    labels[mature] = rng.permutation(labels[mature])
    features = cells.features.copy()
    features[late] = rng.normal(0, 1e5, size=features[late].shape)
    shuffled = forecasts(replace(cells, type=labels, features=features))
    assert all(first[g]["walk"] == shuffled[g]["walk"] for g in first)


def test_fate_tables_and_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """预先交卷可覆盖训练组，忽略只有观测的组。按原预测取平均，校准的特征仍应一行一个细胞。"""
    study = replace(load_study(_QUICK / "study.toml"), folds=2, repeats=1)
    cells = study.cells
    answer = tmp_path / "cells.csv"
    used = (
        (cells.day == 2)
        & np.isin(cells.clone, cells.clone[(cells.day == 6) & (cells.type != "未分化")])
        & (cells.clone != "")
    )
    indices = np.flatnonzero(used)[::-1]
    answer.write_text(
        "cell,B,C,A\n"
        + "".join(
            f"{cells.cell[i]},{0.25 + 0.25 * (j % 2)},{0.5 * (j % 2)},{0.75 * (1 - j % 2)}\n"
            for j, i in enumerate(indices)
        )
    )
    spy = Mock(wraps=cross_fit)
    monkeypatch.setattr("splitfate.study.cross_fit", spy)
    monkeypatch.setattr("splitfate.analysis.CLASSIFIERS", {})
    path = _QUICK / "predictions.csv"
    report = run_study(
        study,
        fates={"mine": answer},
        predictions={"r": path, "s": path},
        walk=False,
        learning_curve=False,
    )
    result = report.questions[0].result
    assert result is not None and report.inputs == result.inputs
    assert report.inputs == (
        *study.inputs,
        InputFile(answer.name, sha256(answer.read_bytes()).hexdigest(), len(indices)),
        InputFile(path.name, sha256(path.read_bytes()).hexdigest(), 89),
    )
    assert [result.entries[name].source for name in ("mine", "mine_fit")] == ["fates", "fates"]
    assert all(e.versus_walk is None for e in result.entries.values())
    assert "walk_unavailable" not in result.timepoints[0].warnings
    assert spy.call_count == 1
    exam = spy.call_args.args[0]
    assert len(exam.features) == len(indices) and len(np.unique(exam.rows)) == 115
    np.testing.assert_array_equal(
        np.unique(exam.features[:, 1]), np.log(np.array([0.25, 0.5]) + 1e-6)
    )
    for row in result.timepoints[0].groups:
        fraction = (np.flatnonzero(cells.clone[indices] == row.group) % 2).mean()
        assert row.forecasts["mine"] == pytest.approx(
            (0.75 * (1 - fraction), 0.25 + 0.25 * fraction, 0.5 * fraction)
        )


def test_no_mixing_notice_when_walk_cannot_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """晚期细胞充足但全部没有注释时，体检仍看坐标。实际没有用晚期细胞的答卷就不提示得分受影响。"""
    study = replace(load_study(_QUICK / "study.toml"), folds=2, repeats=1)
    study.cells.type[study.cells.clone == ""] = ""
    monkeypatch.setattr("splitfate.analysis.CLASSIFIERS", {"logistic": CLASSIFIERS["logistic"]})
    report = run_study(study, learning_curve=False)
    assert report.checks[-1].code == "mixing" and report.checks[-1].status == "warn"
    point = report.questions[0].result.timepoints[0]
    assert "walk_unavailable" in point.warnings and "poor_mixing" not in point.warnings


def test_strata_keep_held_predictions(monkeypatch: pytest.MonkeyPatch) -> None:
    """每层二十个评估组。第一层的两孔完全相同，第二层全部相反，另有一组只报数量。"""
    rows = []
    for i in range(41):
        rows.extend([(str(i), "", "", "")] * (1 if i < 20 else 2 if i < 40 else 4))
        rows.append((str(i), "A", str(i % 2), "b"))
        rows.append((str(i), "B", str(i % 2 if i < 20 else 1 - i % 2), "a" if i < 20 else "b"))
    rows.extend([("unseen", "A", "1", "a"), ("unseen", "B", "0", "a")])
    study = _study(rows, replace(_FATE, start_days=(2,), strata=("other", "start_cells")))
    model = Mock(side_effect=lambda: Mock(predict=lambda x: np.full((len(x), 2), 0.5)))
    monkeypatch.setattr("splitfate.analysis.CLASSIFIERS", {})
    question = run_study(study, models={"half": model}, learning_curve=False).questions[0]
    assert model.call_count == 2
    assert "walk_unavailable" in question.result.timepoints[0].warnings
    strata = {(s.column, s.value): s for s in question.strata}
    assert [s.groups for s in question.strata] == [20, 21, 20, 20, 1]
    one = strata["start_cells", "1"]
    two = strata["start_cells", "2"]
    small = strata["start_cells", "3+"]
    assert strata["other", "a"].ceiling == one.ceiling
    # 第一层二十组各猜一半，损失 1/2，两个不同组异类的概率为 10/19。
    assert one.ceiling.estimate == 1 and one.scores["half"].estimate == pytest.approx(1 / 20)
    assert two.ceiling.estimate == -1 and two.scores["half"].estimate == 0
    assert small.ceiling is None and not small.scores


def test_variants_use_all_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    """同名克隆在两批的结局相反。先去掉小孔可保留前二十组，分批后各批内部则完全一致。"""
    rows = []
    for i in range(21):
        if i < 2:
            rows.append((str(i), "", "", ""))
        for batch in ("0", "1"):
            for well, n in [("A", 3), ("B", 1 if i < 20 else 0)]:
                rows.extend([(str(i), well, batch, batch)] * n)
        rows.append((str(i), "C", "0", "0"))
    study = replace(
        _study(rows, replace(_FATE, start_days=(2,))),
        batch="other",
        accepted={"collisions": "刻意让两批祖先重名"},
    )
    monkeypatch.setattr("splitfate.analysis.CLASSIFIERS", {})
    answer = run_study(study, walk=False).questions[0]
    assert answer.result.timepoints[0].counts.graded == 2
    two, five, split = answer.variants
    assert (two.rule, two.groups, two.ceiling.estimate) == ("min2", 20, 0)
    assert (five.rule, five.groups, five.ceiling) == ("min5", 0, None)
    assert (split.rule, split.groups, split.ceiling.estimate) == ("split_batch", 41, 1)


def test_condition_pairs() -> None:
    """同一条件的两个重复方向相反、细胞数为三比一。跨条件直接枚举不同克隆的全部配对。"""
    rows = []
    for i in range(20):
        rows.extend([(str(i), "A", str(i % 2), "x")] * 3)
        rows.append((str(i), "A", str(1 - i % 2), "y"))
        rows.append((str(i), "B", str(i % 2), "x"))
        if i < 7:
            rows.append((str(i), "C", str(i % 2), "x"))
    rows.append(("0", "D", "0", "x"))
    study = _study(rows, replace(_FATE, repeat="other"))
    report = run_study(study)
    question = report.questions[0]
    assert question.result is None and not question.variants and not question.strata
    pairs = {(p.first, p.second): p for p in question.conditions}
    assert pairs["A", "D"].groups == 1 and pairs["A", "D"].agreement is None
    assert len(pairs) == 10 and pairs["A", "A"].agreement.estimate == pytest.approx(-1)
    assert pairs["A", "C"].groups == 7 and pairs["A", "C"].agreement is None
    assert pairs["B", "B"].agreement is None and pairs["B", "B"].groups == 0
    x = np.array([[0.75, 0.25], [0.25, 0.75]] * 10)
    z = np.eye(2)[np.arange(20) % 2]
    different = ~np.eye(20, dtype=bool)
    chance = (x @ z.T)[different].mean()
    total = 1 - ((x @ x.T + z @ z.T)[different]).mean() / 2
    assert pairs["A", "B"].agreement.estimate == pytest.approx((0.75 - chance) / total)


@pytest.mark.parametrize("fault", ["shift", "collisions", "environment"])
def test_faults(tmp_path: Path, fault: str) -> None:
    """错行必须停止，轻度撞车只提醒，孔间差异由判卷后的分支检查和打乱对照揭示。"""
    study = load_study(write_study(tmp_path, 0, groups=400, fault=fault))
    q = replace(study.questions[0], start_days=(), strata=())
    report = run_study(replace(study, questions=(q,)))
    early, late, _, collisions = report.checks
    if fault == "shift":
        assert early.status == "pass" and late.status == "stop" and not report.questions
    elif fault == "collisions":
        assert collisions.status == "warn" and report.questions
        assert 0.05 <= collisions.values["phi"] < 0.30
    else:
        assert early.status == late.status == collisions.status == "pass"
        point = report.questions[0].result.timepoints[0]
        assert "branch_order_suspect" in point.warnings and point.shuffled.mean < 0
        exact = exact_scores()
        pi = np.array([exact[k] for k in "ABC"])
        biased = 0.75 * pi + [0.25, 0, 0]
        expected = 0.75**2 * (1 - pi @ pi) * exact["ceiling"] / (1 - biased @ biased)
        assert point.adjusted.estimate == pytest.approx(expected, abs=0.05)


def test_selection_stop_and_acceptance(monkeypatch: pytest.MonkeyPatch) -> None:
    """只体检选中的题目。全研究被拦截时没有进度回调，写明理由后保留原始停止记录。"""
    study = _study(
        [("a", "A", "a", ""), ("a", "B", "a", ""), ("b", "A", "b", ""), ("b", "B", "b", "")]
    )
    study = replace(study, questions=(_FATE, replace(_FATE, key="next", name="第二题")))
    stop = Check("collisions", "stop", "next")

    def inspect(selected: Study) -> tuple[Check, ...]:
        """只让第二道题停止，模拟题目各自的条码检查。"""
        return (stop,) if any(q.key == "next" for q in selected.questions) else ()

    monkeypatch.setattr("splitfate.study.inspect", inspect)
    progress = Mock()
    blocked = run_study(study, progress=progress)
    assert blocked.checks == (stop,) and not blocked.questions
    progress.assert_not_called()
    assert len(run_study(study, questions=["fate"]).questions) == 1
    accepted = {"collisions": "核查过独立批次"}
    report = run_study(replace(study, accepted=accepted), progress=progress)
    assert report.accepted == accepted and report.checks == (stop,)
    assert [call.args for call in progress.call_args_list] == [(1, 2, "成熟类型"), (2, 2, "第二题")]
    assert all(not q.result.entries for q in report.questions)
    with pytest.raises(InputError, match="absent"):
        run_study(study, questions=["absent"])
    with pytest.raises(InputError, match="一道题"):
        run_study(study, predictions={"x": {}})


@pytest.mark.parametrize("name", ["walk", "walk_fit", "mine_fit", "mine", "forest"])
def test_name_conflicts(name: str) -> None:
    """所有自动生成的名字都要在读取答卷前查重，关闭游走也不能占用内置名称。"""
    study = load_study(_QUICK / "study.toml")
    with pytest.raises(InputError, match="重名"):
        run_study(study, fates={"mine": {}}, predictions={name: {}}, walk=False)


def test_numeric_stratum_and_minimum() -> None:
    """一层内二十组各有两孔，每孔五个数。均值预测全对，误差只剩同一孔内的方差。"""
    rows = []
    for i in range(20):
        for well in ("A", "B"):
            rows.extend((str(i), well, "X", str(i % 2 + j)) for j in range(5))
    question = replace(_FATE, outcome="other", strata=("well",))
    study = _study(rows, question)
    answer = {"group": np.arange(20), "value": np.arange(20) % 2 + 2}
    result = run_study(study, predictions={"mean": answer}).questions[0]
    assert not result.result.timepoints[0].classes
    assert "walk_unavailable" not in result.result.timepoints[0].warnings
    # 孔内方差为 2，组均值各有一半相差 1。两孔同分布，预测损失等于同组差异。
    expected = 1 - 2 / (2 + 0.25 * 20 / 19)
    (level,) = result.strata
    assert level.value == "A" and level.groups == 20
    assert level.scores["mean"].estimate == pytest.approx(expected)
    assert level.ceiling.estimate == pytest.approx(expected)
    assert all(v.groups == 20 and v.ceiling == level.ceiling for v in result.variants)
    with pytest.raises(InputError, match="start_days"):
        run_study(study, fates={"x": {}})


def test_row_order_and_missing_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
    """保留无结局观测、缺观测的成对组和全空分层列，倒排细胞后所有成绩和抽样都应逐位一致。"""
    rows = []
    for i in range(24):
        if i < 22:
            rows.extend([(str(i), "", "", "")] * 3)
        rows.extend((str(i), well, str(i % 2), "") for well in ("A", "B"))
    rows.extend([("extra", "", "", ""), ("", "A", "0", ""), ("", "B", "1", "")])
    q = replace(_FATE, start_days=(2,), strata=("other", "start_cells"))
    study = _study(rows, q)
    cells = study.cells
    reversed_cells = Cells(
        cells.cell[::-1],
        cells.clone[::-1],
        cells.day[::-1],
        cells.type[::-1],
        {k: v[::-1] for k, v in cells.columns.items()},
        cells.features[::-1],
    )
    monkeypatch.setattr("splitfate.analysis.CLASSIFIERS", {})
    actual = run_study(study, learning_curve=False)
    assert actual == run_study(replace(study, cells=reversed_cells), learning_curve=False)
    question = actual.questions[0]
    assert [(s.column, s.groups) for s in question.strata] == [("start_cells", 22)]
    point = question.result.timepoints[0]
    assert (point.counts.unmatched_observations, point.counts.unobserved_pairs) == (1, 2)
    assert point.entries["walk"].source == point.entries["walk_fit"].source == "walk"


def test_walk_and_fit_stay_below_expression_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """多个独立样本的游走和校准只能利用表达。按组留出，用均值减小小样本评分的波动。"""
    monkeypatch.setattr("splitfate.analysis.CLASSIFIERS", {"logistic": CLASSIFIERS["logistic"]})
    scores = []
    for seed in range(3):
        study = load_study(write_study(tmp_path, seed, groups=400))
        report = run_study(replace(study, folds=2, repeats=1), learning_curve=False)
        entries = report.questions[0].result.entries
        scores.append([entries[k].score.estimate for k in ("walk", "walk_fit", "logistic")])
    means = np.mean(scores, axis=0)
    assert (means > 0).all() and (means <= exact_scores()["seen_only"] + 0.04).all()
