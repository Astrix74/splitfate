"""从公开入口提交试题和答卷，核对判卷规则、学习曲线、泄漏检查和结果文件。"""

import csv
import json
from dataclasses import astuple, replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from splitfate import InputError, Interval, load_bench, run, save
from splitfate.types import Counts
from tests.data.paths import HAND, QUICKSTART
from tests.grading.examples import two_groups


def test_no_observations() -> None:
    """无观测时可只求上限，也可给手算答卷判分，第一份外部答卷是固定基准。"""
    bench = load_bench(HAND / "bench.toml")
    empty = run(bench)
    assert empty.entries == {}
    assert empty.ceiling.estimate == pytest.approx(4 / 7, abs=1e-12)
    assert empty.timepoints[0].warnings == ("few_groups", "rare_outcomes")
    # 只要有分支包含多条记录，就有必要解释为什么这批组还不能拆分。
    repeated = {"group": list("aaabb"), "branch": list("AABAB"), "outcome": list("00011")}
    partial = run(replace(bench, outcomes=repeated))
    assert partial.timepoints[0].warnings == ("few_groups", "rare_outcomes", "few_replicates")
    answer = {"group": list("1234"), "a": [1, 1, 0, 0.5], "b": [0, 0, 1, 0.5]}
    scores = run(bench, predictions={"各半": HAND / "predictions.csv", "对照": answer})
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
        two_groups(),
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
    bench = load_bench(QUICKSTART / "bench.toml")
    with pytest.raises(InputError, match="重名") as error:
        run(bench, models={model: Mock}, predictions={prediction: "missing.csv"})
    assert ("forest" if model == "forest" else prediction) in str(error.value)


def test_counts_and_alignment() -> None:
    """让成对组缺观测、单分支组有观测，再让观测和预测各多一组，核对两种上限和明细。"""
    bench = replace(
        two_groups(),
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
    bench = load_bench(QUICKSTART / "bench.toml")
    with (QUICKSTART / "predictions.csv").open(encoding="utf-8") as stream:
        paired = [row["group"] for row in csv.DictReader(stream)]
    observations = {"group": paired[:n], "x": [1] * n}
    point = run(replace(bench, observations=observations), learning_curve=False).timepoints[0]
    assert (point.counts.pairs, point.counts.graded) == (89, n)
    assert ("few_groups" in point.warnings) == (n < 50)


def test_parts_and_branch_warnings() -> None:
    """拆分用全部成对组，单分支不干扰。另检验权重、分支条件不同和分支名对不上的提示。"""
    bench = load_bench(QUICKSTART / "bench.toml")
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
    bench = two_groups()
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


def test_tied_majorities_renaming() -> None:
    """两类各占一半，但除去一类后有 19 组，除去另一类后有 20 组。两种命名都要提示。"""
    for a, b in [("a", "b"), ("b", "a")]:
        data = {
            "group": np.repeat(np.arange(37), [2] * 35 + [8] * 2),
            "branch": list("AB" * 35 + "AAAABBBB" * 2),
            "outcome": [a] * 36 + [b] * 34 + [a, b, b, b] * 4,
        }
        point = run(replace(two_groups(), outcomes=data, observations=None)).timepoints[0]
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
    bench = replace(two_groups(), outcomes=data, observations={"group": graded, "x": graded})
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
    bench = replace(two_groups(), outcomes=data, observations=None)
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
        replace(two_groups(), observations=None, outcomes=data), predictions={"各半": table}
    ).timepoints[0]
    assert "branch_order_suspect" in point.warnings
    assert abs(point.ceiling.estimate) < 0.02
    assert abs(point.adjusted.estimate - 0.04 / 0.21) < 0.02
    assert point.shuffled.mean < -0.1
    entry = point.entries["各半"]
    assert entry.missed.estimate == pytest.approx(point.ceiling.estimate - entry.score.estimate)
