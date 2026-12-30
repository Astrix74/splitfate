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
from tests.grading.examples import two_clones


@pytest.mark.parametrize("numeric", [False, True])
def test_shared_scale_default(numeric: bool, small_forest: None) -> None:
    """只在显式启用且有观测时增加内置线性模型，原有答卷的预测和成绩逐一相同。"""
    config = HAND.parent / "numeric" if numeric else QUICKSTART
    bench = replace(load_bench(config / "bench.toml"), folds=2, repeats=1)
    first = "ridge" if numeric else "logistic"
    extra = first + "_shared"
    default = run(bench, learning_curve=False)
    enabled = run(bench, learning_curve=False, shared_scale=True)
    assert list(default.entries) == [first, "forest"]
    assert list(enabled.entries) == [first, "forest", extra]
    assert enabled.entries[extra].source == "builtin"
    for name, entry in default.entries.items():
        assert enabled.entries[name] == entry
        for a, b in zip(default.clones, enabled.clones, strict=True):
            assert a.forecasts[name] == b.forecasts[name]
    assert not run(replace(bench, observations=None), shared_scale=True).entries


@pytest.mark.parametrize("name", ["logistic_shared", "ridge_shared"])
def test_shared_scale_names(name: str) -> None:
    """两种共用尺度名称始终保留，模型和预测表都不能冒用。"""
    with pytest.raises(InputError, match=name):
        run(two_clones(), models={name: Mock})
    with pytest.raises(InputError, match=name):
        run(two_clones(), predictions={name: "missing.csv"}, shared_scale=True)


def test_no_observations() -> None:
    """无观测时可只求上限，也可给手算答卷判分，第一份外部答卷是固定基准。"""
    bench = load_bench(HAND / "bench.toml")
    empty = run(bench)
    assert empty.entries == {}
    assert empty.ceiling.estimate == pytest.approx(4 / 7, abs=1e-12)
    assert empty.warnings == ("few_clones", "rare_outcomes")
    # 只要有分支包含多条记录，就有必要解释为什么这批克隆还不能拆分。
    repeated = {"clone": list("aaabb"), "branch": list("AABAB"), "outcome": list("00011")}
    partial = run(replace(bench, outcomes=repeated))
    assert partial.warnings == ("few_clones", "rare_outcomes", "few_replicates")
    answer = {"clone": list("1234"), "a": [1, 1, 0, 0.5], "b": [0, 0, 1, 0.5]}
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
    """让成对克隆缺观测、单分支克隆有观测，再让观测和预测各多一个克隆，核对两种上限和明细。"""
    bench = replace(
        two_clones(),
        outcomes={
            "clone": list("aabbccde"),
            "branch": list("ABABABAA"),
            "outcome": list("00011110"),
        },
        observations={"clone": list("acdX"), "x": [0, 1, 1, 0]},
        repeats=1,
    )
    answer = {"clone": list("acX"), "0": [1, 0.5, 0], "1": [0, 0.5, 1]}
    point = run(bench, predictions={"预测": answer}, learning_curve=False)
    assert point.counts == Counts(2, 3, 3, 2, 1, 1, {"预测": 1})
    assert point.ceiling.estimate == 1
    assert point.all_pairs_ceiling == run(replace(bench, observations=None)).ceiling
    assert point.all_pairs_ceiling.estimate < 1
    assert [row.clone for row in point.clones] == ["a", "c"]
    assert point.clones[1].forecasts["预测"] == (0.5, 0.5)
    assert point.clones[1].clues["预测"] == 0.5
    assert all(entry.learning_curve is None for entry in point.entries.values())


@pytest.mark.parametrize("n", [49, 50])
def test_few_clones_threshold(n: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """成对克隆始终有 89 个，拥有观测的评估克隆不足 50 个时才提醒误差范围很宽。"""
    monkeypatch.setattr("splitfate.grading.analysis.CLASSIFIERS", {})
    bench = load_bench(QUICKSTART / "bench.toml")
    with (QUICKSTART / "predictions.csv").open(encoding="utf-8") as stream:
        paired = [row["clone"] for row in csv.DictReader(stream)]
    observations = {"clone": paired[:n], "x": [1] * n}
    point = run(replace(bench, observations=observations), learning_curve=False)
    assert (point.counts.pairs, point.counts.graded) == (89, n)
    assert ("few_clones" in point.warnings) == (n < 50)


def test_parts_and_branch_warnings() -> None:
    """拆分用全部成对克隆，单分支不干扰。另检验权重、分支条件不同和分支名对不上的提示。"""
    bench = load_bench(QUICKSTART / "bench.toml")
    repeated = {
        "clone": np.repeat(np.arange(60), 4),
        "branch": list("AABB" * 60),
        "outcome": list("0011" * 60),
    }
    point = run(replace(bench, outcomes=repeated, observations=None))
    assert point.undecided_parts is not None and point.undecided_parts.clones == 60
    outcomes = {
        "clone": np.repeat(np.arange(50), 2),
        "branch": list("AB" * 50),
        "outcome": list("01" * 50),
        "weight": [2] * 100,
    }
    weighted = replace(bench, observations=None, outcomes=outcomes)
    assert run(weighted).warnings == ("weighted", "branch_order_suspect")
    varied = replace(weighted, outcomes={**outcomes, "branch": np.arange(100)})
    assert run(varied).warnings == ("weighted", "branch_order_unchecked")
    # 筛选后有足够多的克隆，却只有一种结局，不能错误地说成克隆数不足。
    one_class = {
        "clone": np.repeat(np.arange(51), [4] * 50 + [2]),
        "branch": list("AB" * 101),
        "outcome": [0] * 200 + [1, 1],
    }
    subset = run(replace(weighted, outcomes=one_class))
    assert subset.undecided_parts is None and "few_replicates" not in subset.warnings


def test_default_files_and_additional_entry(tmp_path: Path) -> None:
    """相同种子重复默认判卷，三份文件应逐字节相同。多交一份答卷也不改变既有成绩。"""
    bench = two_clones()
    path = tmp_path / "answer.csv"
    path.write_text("clone,0,1\nb,0.2,0.8\na,0.8,0.2\n", encoding="utf-8")
    name = "<script>alert(1)</script>"
    answers = {name: path}
    result = run(bench, predictions=answers)
    save(result, tmp_path / "first", html=True)
    save(run(bench, predictions=answers), tmp_path / "second", html=True)
    for file in ("result.json", "clones.csv", "report.html"):
        content = (tmp_path / "first" / file).read_bytes()
        assert content == (tmp_path / "second" / file).read_bytes()
        assert str(tmp_path).encode() not in content
    page = (tmp_path / "first/report.html").read_text(encoding="utf-8")
    assert name not in page and "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert page.count("评估克隆不足 50 个") == 1
    data = json.loads((tmp_path / "first/result.json").read_bytes())
    assert data["schema_version"] == 3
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
    point = data
    assert set(point) == {
        "software",
        "schema_version",
        "bench",
        "settings",
        "inputs",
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
    """两类各占一半，但除去一类后有 19 个克隆，除去另一类后有 20 个克隆。两种命名都要提示。"""
    for a, b in [("a", "b"), ("b", "a")]:
        data = {
            "clone": np.repeat(np.arange(37), [2] * 35 + [8] * 2),
            "branch": list("AB" * 35 + "AAAABBBB" * 2),
            "outcome": [a] * 36 + [b] * 34 + [a, b, b, b] * 4,
        }
        point = run(replace(two_clones(), outcomes=data, observations=None))
        assert "rare_outcomes" in point.warnings


def test_graded_and_all_pairs_class_scopes(monkeypatch: pytest.MonkeyPatch) -> None:
    """一个类型只在第 20 个成对克隆上达到门槛，这个克隆没有观测，只能参与全部成对克隆的上限。"""
    monkeypatch.setattr("splitfate.grading.analysis.CLASSIFIERS", {})
    clones = np.arange(40)
    data = {
        "clone": clones.repeat(2),
        "branch": list("AB" * 40),
        "outcome": list("ab" * 20 + "aa" * 20),
    }
    graded = clones[1:]
    bench = replace(two_clones(), outcomes=data, observations={"clone": graded, "x": graded})
    answer = {"clone": graded, "a": np.ones(39), "b": np.zeros(39)}
    point = run(bench, predictions={"甲": answer})
    assert point.rare_classes == ("b",)
    assert [(c.name, c.clones) for c in point.by_class] == [("a", 39)]
    assert list(point.by_class[0].scores) == ["甲"]
    assert [(c.name, c.clones) for c in point.all_pairs_by_class] == [("a", 40), ("b", 20)]
    assert all(not c.scores for c in point.all_pairs_by_class)
    assert point.adjusted is not None and point.shuffled is not None
    assert point.entries["甲"].versus_walk is None


def test_sources_and_paired_walk_comparison(tmp_path: Path) -> None:
    """换用第二份答卷作配对参照，逐项核对差值、误差范围和标准误。外部答卷的来源也要保留。"""
    clones = np.arange(60)
    rng = np.random.default_rng(31)
    labels = rng.integers(2, size=(60, 2))
    data = {"clone": clones.repeat(2), "branch": list("AB" * 60), "outcome": labels.ravel()}
    bench = replace(two_clones(), outcomes=data, observations=None)
    forecasts = {}
    for name in ("普通", "walk_fit", "方法"):
        p = rng.random(60)
        forecasts[name] = {"clone": clones, "0": 1 - p, "1": p}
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
    from splitfate.data.tables import read_exam
    from splitfate.grading.analysis import grade_exam

    exam, inputs = read_exam(bench, forecasts)
    result = grade_exam(bench, exam, inputs, {}, True, {"walk_fit": "walk", "方法": "fates"})
    assert [e.source for e in result.entries.values()] == ["predictions", "walk", "fates"]
    assert result.entries["walk_fit"].versus_walk == Interval(0, 0, 0, 0)
    assert result.ceiling == base.ceiling
    draws = np.random.default_rng(0).integers(60, size=(2000, 60))
    # 读表先按字符串克隆编号排序，抽样下标也要先映射回生成数据时的行号。
    indices = np.argsort(clones.astype(str))[np.vstack((clones, draws))]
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
    saved = json.loads((tmp_path / "result.json").read_bytes())
    assert saved["entries"]["方法"]["source"] == "fates"
    assert (
        saved["entries"]["方法"]["versus_walk"]["estimate"]
        == result.entries["方法"].versus_walk.estimate
    )
    with pytest.raises(InputError, match="walk_fit"):
        grade_exam(bench, replace(exam, predictions={}), inputs, {}, False, {"walk_fit": "walk"})


def test_shifted_environments_warn_without_changing_scores() -> None:
    """两类克隆等量，第一孔和第二孔的 a 比例相差四成。调整后的上限只作解释，差距仍以主上限为准。"""
    ids = np.arange(60)
    # 克隆的共同影响是正负两成，方差为 0.04。两孔总体比例为 0.7 和 0.3，各自方差都是 0.21。
    a = np.tile([9, 5, 5, 1], 30)
    data = {
        "clone": ids.repeat(20),
        "branch": np.tile(np.repeat(["A", "B"], 10), 60),
        "outcome": np.where(np.tile(np.arange(10), 120) < a.repeat(10), "a", "b"),
    }
    table = {"clone": ids, "a": np.full(60, 0.5), "b": np.full(60, 0.5)}
    point = run(
        replace(two_clones(), observations=None, outcomes=data), predictions={"各半": table}
    )
    assert "branch_order_suspect" in point.warnings
    assert abs(point.ceiling.estimate) < 0.02
    assert abs(point.adjusted.estimate - 0.04 / 0.21) < 0.02
    assert point.shuffled.mean < -0.1
    entry = point.entries["各半"]
    assert entry.missed.estimate == pytest.approx(point.ceiling.estimate - entry.score.estimate)


def test_public_sources() -> None:
    """不能用来源参数把外部预测伪装成内置模型的满分答卷。"""
    table = {"clone": ["a", "b"], "0": [1, 0], "1": [0, 1]}
    with pytest.raises(TypeError, match="sources"):
        run(
            two_clones(),
            predictions={"logistic": table},
            sources={"logistic": "walk"},
            learning_curve=False,
        )
    with pytest.raises(TypeError, match="walk"):
        run(two_clones(), predictions={"x": table}, walk="x")
    with pytest.raises(InputError, match="重名"):
        run(two_clones(), models={"mine": Mock()}, predictions={"mine": table})
