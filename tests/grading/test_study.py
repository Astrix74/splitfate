"""从谱系表走完体检和判卷，用可枚举的克隆、刻意改坏的数据和留出预测核对研究流程。"""

from dataclasses import replace
from hashlib import sha256
from itertools import cycle
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from splitfate import Cells, InputError, Question, Study, load_study, run_study
from splitfate.models.baselines import CLASSIFIERS
from splitfate.models.fitting import cross_fit
from splitfate.models.folds import fold_numbers
from splitfate.models.walk import fate_probabilities
from splitfate.simulation import exact_scores, write_study
from splitfate.types import Check, InputFile
from tests.data.paths import QUICKSTART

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
    return Study("两孔", cells, (question,), folds=2, repeats=1)


def test_reused_model_between_questions(monkeypatch: pytest.MonkeyPatch) -> None:
    """第二题少一个克隆，八个克隆的留出折改变。轮用两个旧模型会把第一题的答案带进第二题。"""
    monkeypatch.setattr("splitfate.grading.analysis.CLASSIFIERS", {})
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
            """把本折训练克隆的答案加入记忆。"""
            self.known.update(zip(x[:, 0], y, strict=True))

        def predict(self, x: np.ndarray) -> np.ndarray:
            """只按已有记忆回答留出克隆。"""
            return np.array([self.known.get(v, [0.5, 0.5]) for v in x[:, 0]])

    reuse = cycle([Memory(), Memory()])
    with pytest.raises(InputError, match="同一个模型实例"):
        run_study(study, models={"memory": reuse.__next__}, walk=False, learning_curve=False)


def test_walk_excludes_tagged_late_cells_and_held_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    """实算游走和校准。逐位检查改一个克隆的结局、全换晚期特征和打乱类型时各自不该改变的部分。"""
    study = replace(
        load_study(QUICKSTART / "study.toml"),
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
    monkeypatch.setattr("splitfate.grading.study.fate_probabilities", graph)
    monkeypatch.setattr(
        "splitfate.grading.analysis.CLASSIFIERS", {"logistic": CLASSIFIERS["logistic"]}
    )
    calibrated = Mock(wraps=cross_fit)
    trained = Mock(wraps=cross_fit)
    monkeypatch.setattr("splitfate.grading.study.cross_fit", calibrated)
    monkeypatch.setattr("splitfate.grading.forecasts.cross_fit", trained)

    def forecasts(data: Cells) -> dict[str, dict[str, tuple[float, ...]]]:
        """核对两次拟合的折号和训练克隆，并按克隆取出预测。"""
        report = run_study(replace(study, cells=data), learning_curve=False)
        result = report.questions[0].result
        assert result is not None
        assert list(result.entries) == ["logistic", "walk", "walk_fit"]
        assert all(e.versus_walk is not None for e in result.entries.values())
        assert result.entries["walk_fit"].versus_walk.estimate == 0
        assert trained.call_count == calibrated.call_count == graph.call_count
        exam, factory, folds, seed = calibrated.call_args.args
        original = trained.call_args.args
        np.testing.assert_array_equal(folds, fold_numbers(exam.clones, 3, 2, 7))
        np.testing.assert_array_equal(folds, original[2])
        np.testing.assert_array_equal(exam.rows, original[0].rows)
        assert seed == original[3] == 7 and factory is CLASSIFIERS["logistic"]
        features, starts, ends, codes, classes = graph.call_args.args
        np.testing.assert_array_equal(features, cells.features[allowed])
        assert len(starts) == early.sum() and len(ends) == (~early & ~tagged).sum()
        assert classes == ("A", "B", "C") and set(codes) == {-1, 0, 1, 2}
        return {row.clone: row.forecasts for row in result.clones}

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
    """预先交卷可覆盖训练克隆，忽略只有观测的克隆。按原预测取平均，校准的特征仍应一行一个细胞。"""
    study = replace(load_study(QUICKSTART / "study.toml"), folds=2, repeats=1)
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
    monkeypatch.setattr("splitfate.grading.study.cross_fit", spy)
    monkeypatch.setattr("splitfate.grading.analysis.CLASSIFIERS", {})
    path = QUICKSTART / "predictions.csv"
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
    assert "walk_unavailable" not in result.warnings
    assert spy.call_count == 1
    exam = spy.call_args.args[0]
    assert len(exam.features) == len(indices) and len(np.unique(exam.rows)) == 115
    np.testing.assert_array_equal(
        np.unique(exam.features[:, 1]), np.log(np.array([0.25, 0.5]) + 1e-6)
    )
    for row in result.clones:
        fraction = (np.flatnonzero(cells.clone[indices] == row.clone) % 2).mean()
        assert row.forecasts["mine"] == pytest.approx(
            (0.75 * (1 - fraction), 0.25 + 0.25 * fraction, 0.5 * fraction)
        )


def test_strata_keep_held_predictions(monkeypatch: pytest.MonkeyPatch) -> None:
    """每层二十个评估克隆。第一层的两孔完全相同，第二层全部相反，另有一个克隆只报数量。"""
    rows = []
    for i in range(41):
        rows.extend([(str(i), "", "", "")] * (1 if i < 20 else 2 if i < 40 else 4))
        rows.append((str(i), "A", str(i % 2), "b"))
        rows.append((str(i), "B", str(i % 2 if i < 20 else 1 - i % 2), "a" if i < 20 else "b"))
    rows.extend([("unseen", "A", "1", "a"), ("unseen", "B", "0", "a")])
    study = _study(rows, replace(_FATE, start_days=(2,), strata=("other", "start_cells")))
    model = Mock(side_effect=lambda: Mock(predict=lambda x: np.full((len(x), 2), 0.5)))
    monkeypatch.setattr("splitfate.grading.analysis.CLASSIFIERS", {})
    question = run_study(study, models={"half": model}, learning_curve=False).questions[0]
    assert model.call_count == 2
    assert "walk_unavailable" in question.result.warnings
    strata = {(s.column, s.value): s for s in question.strata}
    assert [s.clones for s in question.strata] == [20, 21, 20, 20, 1]
    one = strata["start_cells", "1"]
    two = strata["start_cells", "2"]
    small = strata["start_cells", "3+"]
    assert strata["other", "a"].ceiling == one.ceiling
    # 第一层二十个克隆各猜一半，损失 1/2，两个不同克隆异类的概率为 10/19。
    assert one.ceiling.estimate == 1 and one.scores["half"].estimate == pytest.approx(1 / 20)
    assert two.ceiling.estimate == -1 and two.scores["half"].estimate == 0
    assert small.ceiling is None and not small.scores


def test_variants_use_all_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    """同名克隆在两批的结局相反。先去掉小孔可保留前二十个克隆，分批后各批内部则完全一致。"""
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
    monkeypatch.setattr("splitfate.grading.analysis.CLASSIFIERS", {})
    answer = run_study(study, walk=False).questions[0]
    assert answer.result.counts.graded == 2
    two, five, split = answer.variants
    assert (two.rule, two.clones, two.ceiling.estimate) == ("min2", 20, 0)
    assert (five.rule, five.clones, five.ceiling) == ("min5", 0, None)
    assert (split.rule, split.clones, split.ceiling.estimate) == ("split_batch", 41, 1)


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
    assert pairs["A", "D"].clones == 1 and pairs["A", "D"].agreement is None
    assert len(pairs) == 10 and pairs["A", "A"].agreement.estimate == pytest.approx(-1)
    assert pairs["A", "C"].clones == 7 and pairs["A", "C"].agreement is None
    assert pairs["B", "B"].agreement is None and pairs["B", "B"].clones == 0
    x = np.array([[0.75, 0.25], [0.25, 0.75]] * 10)
    z = np.eye(2)[np.arange(20) % 2]
    different = ~np.eye(20, dtype=bool)
    chance = (x @ z.T)[different].mean()
    total = 1 - ((x @ x.T + z @ z.T)[different]).mean() / 2
    assert pairs["A", "B"].agreement.estimate == pytest.approx((0.75 - chance) / total)


@pytest.mark.parametrize("fault", ["shift", "collisions", "environment"])
def test_faults(tmp_path: Path, fault: str) -> None:
    """错行必须停止，轻度撞车只提醒，孔间差异由判卷后的分支检查和打乱对照揭示。"""
    study = load_study(write_study(tmp_path, 0, clones=400, fault=fault))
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
        point = report.questions[0].result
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

    monkeypatch.setattr("splitfate.grading.study.inspect", inspect)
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
    study = load_study(QUICKSTART / "study.toml")
    with pytest.raises(InputError, match="重名"):
        run_study(study, fates={"mine": {}}, predictions={name: {}}, walk=False)


def test_numeric_stratum_and_minimum() -> None:
    """一层内二十个克隆各有两孔，每孔五个数。均值预测全对，误差只剩同一孔内的方差。"""
    rows = []
    for i in range(20):
        for well in ("A", "B"):
            rows.extend((str(i), well, "X", str(i % 2 + j)) for j in range(5))
    question = replace(_FATE, outcome="other", strata=("well",))
    study = _study(rows, question)
    answer = {"clone": np.arange(20), "value": np.arange(20) % 2 + 2}
    result = run_study(study, predictions={"mean": answer}).questions[0]
    assert not result.result.classes
    assert "walk_unavailable" not in result.result.warnings
    # 孔内方差为 2，克隆均值各有一半相差 1。两孔同分布，预测损失等于同一克隆差异。
    expected = 1 - 2 / (2 + 0.25 * 20 / 19)
    (level,) = result.strata
    assert level.value == "A" and level.clones == 20
    assert level.scores["mean"].estimate == pytest.approx(expected)
    assert level.ceiling.estimate == pytest.approx(expected)
    assert all(v.clones == 20 and v.ceiling == level.ceiling for v in result.variants)
    with pytest.raises(InputError, match="start_days"):
        run_study(study, fates={"x": {}})


def test_row_order_and_missing_outcomes(monkeypatch: pytest.MonkeyPatch) -> None:
    """保留无结局观测、缺观测的成对克隆和全空分层列，倒排细胞后所有成绩和抽样都应逐位一致。"""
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
    monkeypatch.setattr("splitfate.grading.analysis.CLASSIFIERS", {})
    actual = run_study(study, learning_curve=False)
    assert actual == run_study(replace(study, cells=reversed_cells), learning_curve=False)
    question = actual.questions[0]
    assert [(s.column, s.clones) for s in question.strata] == [("start_cells", 22)]
    point = question.result
    assert (point.counts.unmatched_observations, point.counts.unobserved_pairs) == (1, 2)
    assert point.entries["walk"].source == point.entries["walk_fit"].source == "walk"


def test_walk_and_fit_stay_below_expression_limit(tmp_path: Path) -> None:
    """各方法只能利用表达，用多个独立样本的均分核对表达的信息上限。"""
    scores = []
    for seed in range(3):
        study = load_study(write_study(tmp_path, seed, clones=400))
        report = run_study(replace(study, folds=2, repeats=1), learning_curve=False)
        entries = report.questions[0].result.entries
        scores.append(
            [entries[k].score.estimate for k in ("walk", "walk_fit", "logistic", "forest")]
        )
    means = np.mean(scores, axis=0)
    assert (means > 0).all() and (means <= exact_scores()["seen_only"] + 0.04).all()


def test_study_metadata() -> None:
    """记录哪一批细胞用来建坐标；没有声明时不虚构来源。"""
    study = _study([(k, b, k, "") for k in "AB" for b in "12"])
    for coordinates in (None, "early", "unbarcoded"):
        result = run_study(replace(study, coordinates=coordinates))
        assert result.settings["coordinates"] == coordinates


def test_prepare_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """三道预测题各自只筛一次结局，且复用已读试卷。"""
    from splitfate.data import bench, tables
    from splitfate.grading import analysis, study

    task = _study([(k, b, k, "") for k in "AB" for b in "12"])
    task = replace(task, questions=tuple(replace(_FATE, key=f"q{i}") for i in range(3)))
    rows = Mock(wraps=bench._fate_rows)
    read = Mock(wraps=tables.read_exam)
    monkeypatch.setattr(bench, "_fate_rows", rows)
    for module in (analysis, study):
        monkeypatch.setattr(module, "read_exam", read)
    assert len(run_study(task).questions) == 3
    assert rows.call_count == read.call_count == 3


def test_subset_scale(tmp_path: Path) -> None:
    """主样本可计分，子集变化小于可计算范围时保留克隆数和有效主成绩。"""
    from splitfate import save

    rows = [
        (str(i), b, "cell", str(j * 1e-200 if i < 20 else 1.0))
        for i in range(40)
        for j, b in enumerate("AB")
    ]
    task = _study(rows, replace(_FATE, outcome="other", strata=("stage",)))
    cells = task.cells
    task = replace(
        task,
        cells=replace(cells, columns={**cells.columns, "stage": np.repeat(["early", "late"], 40)}),
    )
    predictions = {"one": {"clone": [str(i) for i in range(40)], "value": np.ones(40)}}
    result = run_study(task, predictions=predictions)
    part = result.questions[0].strata[0]
    assert part.clones == 20 and part.ceiling is None and not part.scores
    save(result, tmp_path)


def test_batch_scale() -> None:
    """按批次拆开同名条码后样本变化过小时，不让辅助筛法中止主判卷。"""
    rows = [
        (str(i), b, "cell", str(j * 1e-200 if i < 20 else 1.0))
        for i in range(40)
        for j, b in enumerate("AB")
    ]
    task = _study(rows, replace(_FATE, outcome="other"))
    cells = task.cells
    batch = np.array(["a"] * 40 + ["a", "b"] * 20)
    task = replace(
        task,
        cells=replace(cells, columns={**cells.columns, "batch": batch}),
        batch="batch",
        accepted={"collisions": "模拟数据已核对"},
    )
    variant = run_study(task).questions[0].variants[-1]
    assert variant.rule == "split_batch" and variant.clones == 20 and variant.ceiling is None
