"""用已提交的汇总核对 CellTag-multi 的体检、两种筛法、与 LARRY 的对照及双语首页。"""

import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from benches import coordinates, research
from benches.celltag import run
from splitfate import Cells, Question, Result, Study, run_study

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "benches/celltag"
STUDY = ROOT / "docs/research/celltag.md"
MIXING = ROOT / "docs/research/mixing.md"


def report(bench: str = "celltag") -> dict[str, Any]:
    """读取判卷脚本保存的研究汇总，避免离线测试依赖原始数据。"""
    return json.loads((ROOT / "benches" / bench / "results/culture.json").read_bytes())


def shown(value: dict[str, float]) -> str:
    """从未舍入的估计值和区间端点换算成绩单分数。"""
    point, low, high = (100 * value[k] for k in ("estimate", "low", "high"))
    return f"{point:.1f} [{low:.1f}, {high:.1f}]"


@pytest.fixture(scope="module")
def study() -> Study:
    """两天各十五个无编号细胞，晚期比早期整体偏移 94。另放一个只有晚期记录的成对克隆，不能混入分差。"""
    rows = [("", 2.5, "", "", float(i)) for i in range(15)]
    rows.extend(("", 5, "Mono" if i % 2 else "Lym", "A", float(i + 94)) for i in range(15))
    for i, kinds in enumerate(("MM", "ML", "LM", "LL", "MM", "LL", "ML")):
        clone = f"clone-{i}"
        if i < 6:
            rows.append((clone, 2.5, "", "", i + 0.5))
        for well, kind in zip("AB", kinds, strict=True):
            rows.append((clone, 5, "Mono" if kind == "M" else "Lym", well, i + 0.1))
    # 第二个克隆在 A 中多出一个单核细胞，两个分支仍然必须等权。
    rows.append(("clone-1", 5, "Mono", "A", 105.0))
    clones, days, labels, cultures, values = map(np.asarray, zip(*rows, strict=True))
    cells = Cells(
        np.array([f"cell-{i}" for i in range(len(rows))]),
        clones,
        days,
        labels,
        {"culture": cultures},
        values[:, None],
    )
    question = Question("fate", "命运", "类型比例", "共同培养", (5,), "culture", (2.5,))
    return Study("小样本", cells, (question,), folds=2, repeats=1)


@pytest.fixture(scope="module")
def original(study: Study) -> Result:
    """同一份主问题留出预测供各对照共用。"""
    return research.point(run_study(study, learning_curve=False))


def test_day_shift(study: Study) -> None:
    """距离和两天均值都排除带编号细胞，移位则覆盖所有晚期行且不改原坐标。"""
    cells = study.cells
    before = cells.features.copy()
    shifted, neighbors = run.day_shift(study)
    assert neighbors == {
        "early_untagged": 15,
        "late_untagged": 15,
        "neighbors": 15,
        "sample_per_day": 15,
        "before_alignment": {"early_to_late": 1 / 15, "late_to_early": 1 / 15},
        "after_alignment": {"early_to_late": 8 / 15, "late_to_early": 8 / 15},
    }
    np.testing.assert_array_equal(cells.features, before)
    np.testing.assert_array_equal(shifted, before - 94 * (cells.day == 5)[:, None])


def test_neighbor_fractions() -> None:
    """早期细胞更密时，两个方向不能互换。用逐行排序核对分块查找，并核对完全并列时的比例。"""
    rng = np.random.default_rng(9)
    early = rng.normal(size=(160, 3))
    late = rng.normal(scale=4, size=(160, 3))
    points = np.vstack((early, late))
    expected = []
    for i, row in enumerate(points):
        distances = np.linalg.norm(points - row, axis=1)
        distances[i] = np.inf
        neighbors = np.argsort(distances)[:15]
        expected.append(np.mean((neighbors < 160) != (i < 160)))
    actual = run.neighbor_fractions(points)
    assert actual["early_to_late"] == pytest.approx(np.mean(expected[:160]))
    assert actual["late_to_early"] == pytest.approx(np.mean(expected[160:]))
    assert actual["early_to_late"] < actual["late_to_early"]
    tied = run.neighbor_fractions(np.zeros_like(points))
    assert list(tied.values()) == pytest.approx([160 / 319] * 2)


def test_early_models(study: Study, original: Result, tmp_path: Path) -> None:
    """同一套坐标换行序，两种模型的配对差及区间都应为零。重复编号必须拒绝。"""
    path = tmp_path / "early.npz"
    cells = study.cells
    np.savez(path, cell=cells.cell[::-1], values=cells.features[::-1])
    extra = coordinates.early_models(study, original, path)
    assert extra["input"] == {
        "name": path.name,
        "sha256": sha256(path.read_bytes()).hexdigest(),
        "rows": len(cells.cell),
    }
    for model in ("logistic", "forest"):
        assert extra[model]["score"] == asdict(original.entries[model].score)
        assert extra[model]["all_days_minus_early"] == pytest.approx(
            {"estimate": 0, "low": 0, "high": 0, "se": 0}, abs=1e-12
        )
    ids = cells.cell.copy()
    ids[0] = ids[1]
    np.savez(path, cell=ids, values=cells.features)
    with pytest.raises(ValueError, match="细胞编号"):
        coordinates.early_models(study, original, path)


def test_walk_diagnostic(study: Study, original: Result) -> None:
    """逐克隆取两份培养的均值。原始和校准游走的分差分别与相应的正式成绩比较。"""
    extra = run.walk_diagnostic(study, original)
    assert extra["mono_observed"] == pytest.approx(0.5)
    for model in ("walk", "walk_fit"):
        entry = extra[model]
        base = original.entries[model].score.estimate
        assert entry["shifted_minus_original"]["estimate"] == pytest.approx(
            entry["score"]["estimate"] - base
        )
        assert 0 <= entry["mono_shifted"] <= 1
        column = original.classes.index("Mono")
        assert entry["mono_original"] == pytest.approx(
            np.mean([row.forecasts[model][column] for row in original.clones])
        )


def test_paired(study: Study, original: Result) -> None:
    """成对比较按克隆编号对齐，与行序无关。调换两份答卷应同时反转符号和区间端点。"""
    reversed_clones = tuple(
        replace(row, forecasts={"forest": row.forecasts["logistic"]})
        for row in reversed(original.clones)
    )
    candidate = replace(original, clones=reversed_clones)
    gap = coordinates.paired(candidate, original, "forest")
    assert gap == pytest.approx(asdict(original.entries["forest"].versus_baseline), abs=1e-12)
    opposite = coordinates.paired(original, candidate, "forest")
    assert opposite["low"] == pytest.approx(-gap["high"])
    assert opposite["high"] == pytest.approx(-gap["low"])
    with pytest.raises(ValueError, match="无法配对"):
        coordinates.paired(original, replace(candidate, clones=reversed_clones[1:]), "forest")


def test_stop_preserves_summary(tmp_path: Path) -> None:
    """体检停止时必须显示原因并保留旧汇总，不能写入空成绩。"""
    target = tmp_path / "culture.json"
    target.write_bytes(b"before")
    with (
        patch.object(run, "load_study"),
        patch.object(run, "run_study") as grade,
        patch.object(research, "show") as show,
        pytest.raises(SystemExit) as exc,
    ):
        grade.return_value.questions = ()
        run.run(tmp_path, target)
    assert exc.value.code == 3
    show.assert_called_once_with(grade.return_value)
    assert target.read_bytes() == b"before"


def test_reference() -> None:
    """主问题的两个上限独立从克隆表核算。加入未成熟类型或筛成较大克隆时分母都要重算。"""
    data = report()
    assert (data["study"]["cells"], data["study"]["clones"]) == (82784, 5970)
    assert data["study"]["days"] == [2.5, 5]
    assert not data["accepted"]
    checks = data["checks"]
    assert {c["day"]: c["status"] for c in checks if c["code"] == "similarity"} == {
        2.5: "pass",
        5: "pass",
    }
    assert next(c for c in checks if c["code"] == "libraries")["values"]["checked"] == 9
    assert {c["question"]: c["status"] for c in checks if c["code"] == "collisions"} == {
        "fate": "skip",
        "including_immature": "skip",
    }
    main, expanded = data["questions"]
    assert shown(main["result"]["all_pairs_ceiling"]) == "49.9 [45.4, 54.2]"
    assert shown(main["result"]["ceiling"]) == "48.2 [40.5, 55.4]"
    assert set(expanded["result"]["classes"]) - set(main["result"]["classes"]) == {
        "MPP",
        "MPP/GMP",
        "MEP",
    }
    for q, expected, column, minimum in (
        (main, (1136, 382, 1197), "mature_min2", (607, 226)),
        (expanded, (1458, 432, 1333), "known_min2", (814, 272)),
    ):
        point = q["result"]
        assert "clones" not in point
        assert tuple(point["counts"][k] for k in ("pairs", "graded", "training")) == expected
        assert list(point["entries"]) == ["logistic", "forest", "walk", "walk_fit"]
        variant = next(v for v in q["variants"] if v["rule"] == "min2")
        stratum = next(s for s in q["strata"] if s["column"] == column)
        assert (variant["clones"], stratum["clones"]) == minimum
        assert stratum["scores"].keys() == point["entries"].keys()


def test_method_sample() -> None:
    """另判三份命运表时只缩小游走图，评估克隆、起点上限和早期模型保持原样。"""
    culture = report()
    data = json.loads((FOLDER / "results/methods.json").read_bytes())
    assert data["settings"]["seed"] == 0
    assert data["study"]["cells"] == culture["study"]["cells"] - 47_813 + 9_000
    assert data["inputs"][:2] == culture["inputs"]
    (question,) = data["questions"]
    assert question["key"] == "fate"
    result = question["result"]
    main = culture["questions"][0]["result"]
    assert result["counts"]["graded"] == main["counts"]["graded"]
    assert result["ceiling"] == main["ceiling"]
    entries = result["entries"]
    for method in ("logistic", "forest"):
        assert entries[method]["score"] == main["entries"][method]["score"]
    assert entries["walk"]["score"] != main["entries"]["walk"]["score"]
    guide = STUDY.read_text(encoding="utf-8")
    for key, label in zip(
        ("walk", "cellrank", "cospar", "transport"),
        ("随机游走", "CellRank", "CoSpar", "最优传输"),
        strict=True,
    ):
        fitted = entries[key + "_fit"]
        walk = "—" if key == "walk" else shown(fitted["versus_walk"])
        scores = (entries[key]["score"], fitted["score"], fitted["versus_baseline"])
        assert "| " + " | ".join([label, *map(shown, scores), walk]) + " |" in guide
    # 抽样前后的游走得分相差很大，说明和两个首页都要写明。
    full, sampled = (
        f"{100 * row['walk']['score']['estimate']:.1f}" for row in (main["entries"], entries)
    )
    for path in (STUDY, ROOT / "README.md"):
        assert f"得 {full} 分，用这" in path.read_text(encoding="utf-8")
        assert f"得 {sampled} 分" in path.read_text(encoding="utf-8")
    english = (ROOT / "README.en.md").read_text(encoding="utf-8")
    assert f"scored {full} with" in english and f"and {sampled} with this sample" in english
    for method in ("cellrank", "cospar", "transport"):
        assert entries[method]["source"] == entries[method + "_fit"]["source"] == "fates"
        assert data["versus_raw_walk"][method]["estimate"] == pytest.approx(
            entries[method]["score"]["estimate"] - entries["walk"]["score"]["estimate"]
        )


def test_comparisons() -> None:
    """两份培养研究都引用各自的评估上限，两个敏感性对照同时列出全部成对和有早期观测的口径。"""
    text = STUDY.read_text(encoding="utf-8")
    for bench, label in (("larry", "LARRY"), ("celltag", "CellTag-multi")):
        main = report(bench)["questions"][0]["result"]
        row = [
            label,
            main["counts"]["graded"],
            shown(main["ceiling"]),
            *(shown(main["entries"][m]["score"]) for m in ("logistic", "forest")),
        ]
        assert "| " + " | ".join(map(str, row)) + " |" in text
    for q, label, column in zip(
        report()["questions"], ("七类", "十类"), ("mature_min2", "known_min2"), strict=True
    ):
        point = q["result"]
        variant = next(v for v in q["variants"] if v["rule"] == "min2")
        subset = next(s for s in q["strata"] if s["column"] == column)
        for minimum, pairs, ceiling, clones, graded, scores in [
            (
                1,
                point["counts"]["pairs"],
                point["all_pairs_ceiling"],
                point["counts"]["graded"],
                point["ceiling"],
                {k: v["score"] for k, v in point["entries"].items()},
            ),
            (
                2,
                variant["clones"],
                variant["ceiling"],
                subset["clones"],
                subset["ceiling"],
                subset["scores"],
            ),
        ]:
            row = [
                label,
                minimum,
                pairs,
                shown(ceiling),
                clones,
                shown(graded),
                *(f"{100 * v['estimate']:.1f}" for v in scores.values()),
            ]
            assert "| " + " | ".join(map(str, row)) + " |" in text


def test_sensitivity_results() -> None:
    """核对真实数据上的邻居比例和移位诊断，分差必须从未舍入的两份成绩按规定方向相减。"""
    data = report()
    main = data["questions"][0]["result"]
    early = data["sensitivity"]["early_only"]
    shift = data["sensitivity"]["day_shift"]
    assert early["input"]["name"] == "features_early.npz"
    assert early["input"]["rows"] == data["study"]["cells"]
    assert early["input"]["sha256"] != data["inputs"][1]["sha256"]
    assert (shift["early_untagged"], shift["late_untagged"]) == (3106, 42298)
    assert shift["neighbors"] == 15
    assert shift["sample_per_day"] == 2000
    # 在同一批样本上独立用树查找，两个方向各有 2,000 × 15 个邻居名额。
    for field, forward, reverse in (("before_alignment", 231, 274), ("after_alignment", 4, 1350)):
        assert shift[field]["early_to_late"] == forward / 30_000
        assert shift[field]["late_to_early"] == reverse / 30_000
    assert round(shift["mono_observed"], 3) == 0.738
    assert round(shift["walk"]["mono_original"], 3) == 0.465
    assert round(shift["walk"]["mono_shifted"], 3) == 0.593
    assert round(shift["walk"]["score"]["estimate"], 3) == 0.003
    for method in ("logistic", "forest"):
        standard = main["entries"][method]["score"]["estimate"]
        assert early[method]["all_days_minus_early"]["estimate"] == pytest.approx(
            standard - early[method]["score"]["estimate"]
        )
    for method in ("walk", "walk_fit"):
        standard = main["entries"][method]["score"]["estimate"]
        assert shift[method]["shifted_minus_original"]["estimate"] == pytest.approx(
            shift[method]["score"]["estimate"] - standard
        )


def test_sensitivity_readme() -> None:
    """逐行检查两张对照表，正文中的邻居比例与单核细胞比例也必须来自成绩单。"""
    data = report()
    main = data["questions"][0]["result"]
    early = data["sensitivity"]["early_only"]
    shift = data["sensitivity"]["day_shift"]
    lines = MIXING.read_text(encoding="utf-8").splitlines()
    assert any(
        f"各抽取 {shift['sample_per_day']:,} 个" in line
        and f"最近的 {shift['neighbors']} 个" in line
        for line in lines
    )
    for key, label in (("early_to_late", "早期到晚期"), ("late_to_early", "晚期到早期")):
        before = shift["before_alignment"][key]
        after = shift["after_alignment"][key]
        assert f"| {label} | {100 * before:.2f}% | {100 * after:.2f}% |" in lines
    mono = next(line for line in lines if "实际比例" in line and "单核细胞" in line)
    assert f"{100 * shift['mono_observed']:.1f}%" in mono
    early_lines = STUDY.read_text(encoding="utf-8").splitlines()
    for key, name in (("logistic", "逻辑回归"), ("forest", "随机森林")):
        row = [
            name,
            shown(main["entries"][key]["score"]),
            shown(early[key]["score"]),
            shown(early[key]["all_days_minus_early"]),
        ]
        assert "| " + " | ".join(row) + " |" in early_lines
    for key, name in (("walk", "直接使用"), ("walk_fit", "校准后")):
        row = [
            name,
            shown(main["entries"][key]["score"]),
            shown(shift[key]["score"]),
            shown(shift[key]["shifted_minus_original"]),
            f"{100 * shift[key]['mono_original']:.1f}%",
            f"{100 * shift[key]['mono_shifted']:.1f}%",
        ]
        assert "| " + " | ".join(row) + " |" in lines


def test_missing_training_class(study: Study) -> None:
    """训练用单孔克隆的独有类别不能在更换比较参照时丢失。"""
    cells = study.cells
    changed = replace(
        cells,
        cell=np.append(cells.cell, ["a0", "a1"]),
        clone=np.append(cells.clone, ["solo", "solo"]),
        day=np.append(cells.day, [2.5, 5]),
        type=np.append(cells.type, ["", "Extra"]),
        features=np.vstack((cells.features, [[1.2], [1.2]])),
        columns={"culture": np.append(cells.columns["culture"], ["", "A"])},
    )
    study = replace(study, cells=changed)
    answer = research.point(run_study(study, walk=False, learning_curve=False))
    assert "Extra" in answer.classes
    assert coordinates.paired(answer, answer, "forest")["estimate"] == 0
