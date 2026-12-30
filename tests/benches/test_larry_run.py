"""用小谱系离线核对 LARRY 汇总和两个对照，再核对研究说明、双语首页。"""

import json
import math
import re
import sys
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from benches import method_comparison, research
from benches.celltag import run as celltag
from benches.larry import run
from methods.common import read_study
from splitfate import Cells, Question, Study, StudyResult, load_study, run_study, save

_ROOT = Path(__file__).parents[2]
_FOLDER = _ROOT / "benches/larry"


def _read(name: str) -> dict[str, Any]:
    """只读仓库里的汇总，测试机不需要下载表达矩阵或安装三种已发表的方法。"""
    data: dict[str, Any] = json.loads((_FOLDER / "results" / f"{name}.json").read_bytes())
    return data


def _culture() -> Study:
    """构造两孔大小不同、类型并列、其他类型占多数和只有单孔的克隆，供两项对照共用。"""
    names = {"N": "Neutrophil", "M": "Monocyte", "B": "Baso"}
    # 前三个克隆的主导类型依次为中性粒、单核和中性粒。末克隆只出现在一个孔中。
    families = [("NN", "MM"), ("N", "MMM"), ("N", "NN"), ("N", "M"), ("N", "MBBB"), ("MMM", "")]
    rows = []
    for i, pair in enumerate(families):
        clone = f"secret-clone-{i}"
        rows.append((clone, 2.0, "", ""))
        for well, types in zip(("A", "B"), pair, strict=True):
            rows.extend((clone, 4.0 if well == "A" else 6.0, names[k], well) for k in types)
    rows.extend([("", 4.0, "Monocyte", "A"), ("", 6.0, "Neutrophil", "B")])
    clones, days, kinds, wells = map(np.asarray, zip(*rows, strict=True))
    cells = Cells(
        cell=np.array([f"private-cell-{i}" for i in range(len(rows))]),
        clone=clones,
        day=days,
        type=kinds,
        columns={"well": wells, "library": np.where(days == 4, "first", "last")},
        features=np.random.default_rng(42).normal(size=(len(rows), 2)),
    )
    fate = Question("fate", "类型", "各类占多少？", "分孔前一起培养", (4, 6), "well", (2,))
    myeloid = replace(fate, key="myeloid", keep=("Monocyte", "Neutrophil"))
    compare = replace(fate, key="conditions", start_days=(), repeat="library")
    return Study("微型培养实验", cells, (myeloid, fate, compare), folds=2, repeats=1)


@pytest.fixture(scope="module")
def graded() -> tuple[Study, StudyResult]:
    """只训练一次小模型，同时覆盖完整汇总、逐克隆读数和用新坐标重新判卷。"""
    study = _culture()
    return study, run_study(study, learning_curve=False)


def test_summary(graded: tuple[Study, StudyResult], tmp_path: Path) -> None:
    """汇总与公开保存接口逐字段一致，只有计数和统计量，不得泄露克隆、细胞、预测和路径。"""
    study, result = graded
    first = result.questions[0].result
    assert first and first.clones
    assert result.questions[-1].conditions
    save(result, tmp_path)
    assert not (tmp_path / "clones-conditions.csv").exists()
    text = json.dumps(research.summary(result), allow_nan=False)
    assert json.loads(text) == json.loads((tmp_path / "study.json").read_bytes())
    assert not any(item in text for item in ("forecasts", "branches", "clues", str(tmp_path)))
    assert all(name not in text for name in (*study.cells.cell, *study.cells.clone) if name)


def test_summary_in_memory(
    graded: tuple[Study, StudyResult], monkeypatch: pytest.MonkeyPatch
) -> None:
    """研究脚本只取内存汇总，大批量比较不应写出任何临时逐克隆文件。"""
    from splitfate import summarize

    _, result = graded
    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: pytest.fail("写入临时文件"))
    assert research.summary(result) == summarize(result)
    assert "forecasts" not in json.dumps(summarize(result))


def test_method_inputs(
    graded: tuple[Study, StudyResult], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """误选数据目录或给出其他批次的早期细胞时，不得判卷或覆盖成绩。"""
    data, target = tmp_path / "work", tmp_path / "dataset"
    for folder in (data, target):
        (folder / "culture").mkdir(parents=True)
        (folder / "culture/study.toml").write_text(f'name="{folder.name}"')
    for name in method_comparison.METHODS:
        (data / f"{name}.csv").write_text("cell\nforeign\n")
    monkeypatch.setattr(method_comparison, "load_study", lambda path: graded[0])
    monkeypatch.setattr(method_comparison, "run_study", lambda *a, **kw: pytest.fail("提前判卷"))
    dest = target / "results/methods.json"
    with pytest.raises(ValueError, match="配置"):
        method_comparison.compare(data, data, dest)
    (data / "culture/study.toml").write_text('name="dataset"')
    with pytest.raises(ValueError, match="抽样"):
        method_comparison.compare(data, data, dest)
    assert not dest.exists()


def test_fatescore(graded: tuple[Study, StudyResult]) -> None:
    """并列归中性粒，单核按两孔总数胜出。只给三个合格且有留出预测的克隆计分。"""
    study, result = graded
    answer = result.questions[0].result
    assert answer is not None
    point = answer
    # 随机游走把两个阳性都排在单核之前，校准版却全是平局。取错类别列也会改变结果。
    probabilities = (0.9, 0.1, 0.6, 0.2, 0.0)
    clones = tuple(
        replace(g, forecasts={"walk": (1 - p, p), "walk_fit": (0.5, 0.5)})
        for g, p in zip(point.clones, probabilities, strict=True)
    )
    comparison = run.fatescore(study, replace(point, clones=clones))
    assert comparison == {
        "eligible": 4,
        "eligible_neutrophil": 2,
        "clones": 3,
        "neutrophil": 2,
        "auroc": 1.0,
    }


def test_sensitivity(
    graded: tuple[Study, StudyResult], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """错序保存相同坐标时分差及配对区间都应为零。重复编号不能静默覆盖另一个细胞。"""
    study, result = graded
    answer = result.questions[1].result
    assert answer is not None
    point = answer
    file = tmp_path / "culture/data/features_day2.npz"
    file.parent.mkdir(parents=True)
    monkeypatch.setattr(run, "_FOLDER", tmp_path)
    cells = study.cells
    assert cells.features is not None
    np.savez(file, cell=cells.cell[::-1], values=cells.features[::-1])
    run.write_summary("culture", study, result, tmp_path)
    text = (tmp_path / "results/culture.json").read_text(encoding="utf-8")
    assert not any(key in text for key in ("secret-clone-", "private-cell-", str(tmp_path)))
    report = json.loads(text)
    assert report["fatescore"]["clones"] == 3
    extra = report["sensitivity"]
    assert extra["input"] == {
        "name": file.name,
        "sha256": sha256(file.read_bytes()).hexdigest(),
        "rows": len(cells.cell),
    }
    assert extra["score"] == asdict(point.entries["logistic"].score)
    assert extra["all_days_minus_day2"] == pytest.approx(
        {"estimate": 0, "low": 0, "high": 0, "se": 0}, abs=1e-12
    )
    ids = cells.cell.copy()
    ids[0] = ids[1]
    np.savez(file, cell=ids, values=cells.features)
    with pytest.raises(ValueError, match="细胞编号"):
        run.sensitivity(study, point, file)


def test_check_stops_grading(
    graded: tuple[Study, StudyResult], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """体检停止后公开接口返回空题克隆，脚本也必须停止，不能用空报告覆盖已有结果。"""
    study, result = graded
    monkeypatch.setattr(run, "_FOLDER", tmp_path)
    path = tmp_path / "results/culture.json"
    path.parent.mkdir()
    path.write_text("旧成绩", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        run.write_summary("culture", study, replace(result, questions=()), tmp_path)
    assert exc.value.code == 3
    assert path.read_text(encoding="utf-8") == "旧成绩"


@pytest.mark.parametrize("bench", [run, celltag])
def test_select_methods(
    bench: Any, graded: tuple[Study, StudyResult], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """命运表缺一份时不覆盖旧结果，齐全时只给 fate 交三份表，临时输入路径不进成绩单。"""
    tables = tmp_path / "tables"
    tables.mkdir()
    monkeypatch.setattr(bench, "_FOLDER", tmp_path)
    (tmp_path / "culture").mkdir()
    (tmp_path / "culture/study.toml").write_text('name="demo"')
    selection = ["--study", "methods"] if bench is run else []
    monkeypatch.setattr(
        sys,
        "argv",
        ["run.py", *selection, "--data", str(tmp_path), "--fates", str(tables)],
    )
    names = ("cellrank", "cospar", "transport")
    for name in names[:2]:
        (tables / f"{name}.csv").touch()
    output = tmp_path / "results/methods.json"
    output.parent.mkdir()
    output.write_text("旧成绩", encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        bench.main()
    assert output.read_text(encoding="utf-8") == "旧成绩"

    (tables / "transport.csv").touch()
    study, result = graded
    monkeypatch.setattr(method_comparison, "MAX_CELLS", 7)
    selected = method_comparison.method_study(study, 7)
    early = np.isin(selected.cells.day, selected.questions[0].start_days)
    for name in names:
        (tables / f"{name}.csv").write_text("cell\n" + "\n".join(selected.cells.cell[early]))

    def load(path: Path) -> Study:
        """检查单项运行也从指定研究目录读取配置。"""
        assert path == tmp_path / "culture/study.toml"
        return study

    def score(selected: Study, **kwargs: Any) -> StudyResult:
        """检查交卷参数后使用模拟成绩，避免离线测试启动外部方法或重新训练。"""
        assert len(selected.cells.cell) == len(study.cells.cell) - 1
        assert set(selected.cells.cell[selected.cells.clone != ""]) == set(study.cells.cell[:-2])
        assert kwargs["questions"] == ["fate"]
        assert kwargs["fates"] == {name: tables / f"{name}.csv" for name in names}
        # 三份测试答卷都照抄原始游走，因此相对于它的配对分差和区间都必须为零。
        question = result.questions[1]
        assert question.result
        point = question.result
        clones = tuple(
            replace(g, forecasts={**g.forecasts, **dict.fromkeys(names, g.forecasts["walk"])})
            for g in point.clones
        )
        answer = replace(point, clones=clones)
        return replace(result, questions=(replace(question, result=answer),))

    monkeypatch.setattr(method_comparison, "load_study", load)
    monkeypatch.setattr(method_comparison, "run_study", score)
    bench.main()
    assert list(output.parent.iterdir()) == [output]
    report = json.loads(output.read_bytes())
    assert report["study"]["clones"] == 6
    assert set(report["versus_raw_walk"]) == set(names)
    for interval in report["versus_raw_walk"].values():
        assert set(interval.values()) == {0}
    assert str(tmp_path) not in output.read_text(encoding="utf-8")


@pytest.mark.parametrize("sample_seed", [None, 3])
def test_same_sample_for_walk_and_methods(sample_seed: int | None) -> None:
    """独立从方法入口取出坐标，核对游走逐行使用同一份抽样。判卷仍保留全部带条码的细胞。"""
    path = _ROOT / "benches/quickstart/study.toml"
    states, _, _, _ = read_study(path, "fate", 400, sample_seed=sample_seed)
    study = load_study(path)
    sample = method_comparison.method_study(study, 400, sample_seed=sample_seed)
    assert sample.seed == study.seed
    if sample_seed is not None:
        default = method_comparison.method_study(study, 400)
        assert not np.array_equal(default.cells.cell, sample.cells.cell)
    cells = sample.cells
    allowed = (cells.clone == "") | (cells.day == 2)
    order = np.lexsort((cells.cell[allowed], cells.day[allowed]))
    np.testing.assert_array_equal(cells.features[allowed][order], states.features)
    tagged = study.cells.clone != ""
    np.testing.assert_array_equal(cells.cell[cells.clone != ""], study.cells.cell[tagged])
    assert sample.inputs == study.inputs


def _interval(value: dict[str, float], expected: tuple[float, float, float]) -> None:
    """核对已发布汇总。点估计允许相差 0.001，区间端点允许相差 0.01。"""
    assert value["estimate"] == pytest.approx(expected[0], abs=0.001)
    assert (value["low"], value["high"]) == pytest.approx(expected[1:], abs=0.01)
    assert value["se"] > 0


def test_culture_reference() -> None:
    """逐题核对成对、评估和训练克隆，防止更换筛法后仍以原上限解释新得分。"""
    report = _read("culture")
    expected = {
        "fate": (788, 307, 1407, (0.701, 0.668, 0.733)),
        "fate_day6": (504, 171, 991, (0.662, 0.619, 0.703)),
        "myeloid": (520, 215, 1007, (0.636, 0.584, 0.686)),
        "myeloid_day6": (309, 105, 704, (0.571, 0.490, 0.638)),
        "maturity_day4": (362, 146, 828, (0.886, 0.863, 0.905)),
        "maturity_day6": (292, 93, 643, (0.899, 0.877, 0.916)),
    }
    assert [q["key"] for q in report["questions"]] == list(expected)
    for question in report["questions"]:
        pairs, graded, training, interval = expected[question["key"]]
        point = question["result"]
        counts = point["counts"]
        assert (counts["pairs"], counts["graded"], counts["training"]) == (pairs, graded, training)
        _interval(point["all_pairs_ceiling"], interval)
        names = (
            ["logistic", "forest", "walk", "walk_fit"] if point["classes"] else ["ridge", "forest"]
        )
        assert list(point["entries"]) == names
        for name in names[:2]:
            curve = point["entries"][name]["learning_curve"]
            assert [p["fraction"] for p in curve["points"]] == [0.25, 0.5, 0.75, 1.0]
            assert curve["gain"]["se"] > 0
    main = report["questions"][0]
    # 谱系研究只对评估克隆分层，两个起始群和三档早期细胞数应分别覆盖全部 307 个克隆。
    strata = {(s["column"], s["value"]): s["clones"] for s in main["strata"]}
    assert strata == {
        ("population", "Lin-Kit+Sca1+"): 89,
        ("population", "Lin-Kit+Sca1-"): 218,
        ("start_cells", "1"): 193,
        ("start_cells", "2"): 74,
        ("start_cells", "3+"): 40,
    }
    point = main["result"]
    _interval(point["ceiling"], (0.680, 0.627, 0.729))
    by_class = {c["name"]: c["ceiling"]["estimate"] for c in point["all_pairs_by_class"]}
    assert by_class == pytest.approx(
        {
            "Baso": 0.81,
            "Meg": 0.76,
            "Neutrophil": 0.68,
            "Monocyte": 0.68,
            "Mast": 0.66,
            "Erythroid": 0.35,
            "Eos": 0.28,
        },
        abs=0.01,
    )
    entries = point["entries"]
    _interval(entries["logistic"]["score"], (0.384, 0.324, 0.441))
    _interval(entries["logistic"]["missed"], (0.296, 0.238, 0.357))
    _interval(entries["forest"]["score"], (0.356, 0.312, 0.401))
    _interval(entries["forest"]["missed"], (0.324, 0.270, 0.379))
    assert entries["walk"]["score"]["estimate"] == pytest.approx(0.143, abs=0.001)
    assert entries["walk_fit"]["score"]["estimate"] == pytest.approx(0.342, abs=0.001)
    parts = point["undecided_parts"]
    assert parts["clones"] == 458
    total = parts["within"]["estimate"] + parts["between"]["estimate"]
    assert total == pytest.approx(0.329, abs=0.001)
    _interval(parts["within"], (0.179, 0.157, 0.204))
    _interval(parts["between"], (0.150, 0.120, 0.185))
    extra = report["sensitivity"]
    difference = entries["logistic"]["score"]["estimate"] - extra["score"]["estimate"]
    assert extra["all_days_minus_day2"]["estimate"] == pytest.approx(difference, abs=1e-12)
    auc = report["fatescore"]
    assert (auc["eligible"], auc["eligible_neutrophil"]) == (567, 293)
    assert (auc["clones"], auc["neutrophil"]) == (190, 115)
    assert auc["auroc"] == pytest.approx(0.785391304347826)


def test_other_studies() -> None:
    """移植只估上限。细胞因子要把同条件内的文库对照与跨条件的比较分开。"""
    (day9,) = _read("transplant")["questions"]
    point = day9["result"]
    assert day9["key"] == "day9" and point["counts"]["pairs"] == 56
    assert not point["entries"]
    # 在原始样本中固定合格的小鼠对，只对进入比较的克隆重抽，抽样时不重新筛选小鼠对。
    for key, expected in (
        ("ceiling", (0.548, 0.403, 0.674)),
        ("adjusted", (0.559, 0.410, 0.687)),
    ):
        actual = tuple(point[key][field] for field in ("estimate", "low", "high"))
        assert actual == pytest.approx(expected, abs=0.0005)
    day4, day6 = _read("cytokines")["questions"]
    assert [day4["key"], day6["key"]] == ["day4", "day6"]
    # 第 6 天没有 SCF 条件下的成熟结局，只有四种条件可比。
    for day, total in ((day4, 15), (day6, 10)):
        assert day["result"] is None and len(day["conditions"]) == total
    pairs = {
        (c["first"], c["second"]): c["agreement"]["estimate"]
        for c in day6["conditions"]
        if c["agreement"]
    }
    diagonal = [v for (a, b), v in pairs.items() if a == b]
    assert (min(diagonal), max(diagonal)) == pytest.approx((0.72, 0.80), abs=0.01)
    assert pairs["G-csf", "M-csf"] == pytest.approx(0.62, abs=0.01)
    assert pairs["M-csf", "full cocktail"] == pytest.approx(0.26, abs=0.01)


def test_methods_reference() -> None:
    """三种外部方法要同时交原始与校准答卷。增加答卷不能改变主问题的上限和基准成绩。"""
    report = _read("methods")
    (question,) = report["questions"]
    assert question["key"] == "fate"
    point = question["result"]
    culture = _read("culture")
    main = culture["questions"][0]["result"]
    assert point["ceiling"] == main["ceiling"]
    assert point["counts"]["graded"] == main["counts"]["graded"]
    entries = point["entries"]
    # 仅把原有的入图细胞换成抽样，余下的带条码晚期细胞全部留给体检和计分。
    assert report["study"]["cells"] == culture["study"]["cells"] - 86_223 + 9_000
    for name in ("logistic", "forest"):
        for field, value in main["entries"][name].items():
            if field != "versus_walk":
                assert entries[name][field] == value
    assert entries["walk"]["score"]["estimate"] == pytest.approx(0.107, abs=0.001)
    assert entries["walk_fit"]["score"]["estimate"] == pytest.approx(0.328, abs=0.001)
    for method, raw, calibrated, raw_gap, fitted_gap in (
        ("cellrank", 0.225, 0.346, (0.118, 0.060, 0.175), (0.018, -0.003, 0.038)),
        ("cospar", 0.209, 0.342, (0.101, 0.044, 0.162), (0.015, -0.011, 0.040)),
        ("transport", 0.191, 0.334, (0.084, 0.028, 0.138), (0.006, -0.013, 0.025)),
    ):
        assert any(f["name"] == method + ".csv" for f in report["inputs"])
        for name, score in ((method, raw), (method + "_fit", calibrated)):
            assert entries[name]["source"] == "fates"
            assert entries[name]["score"]["estimate"] == pytest.approx(score, abs=0.001)
            assert entries[name]["versus_walk"]["se"] > 0
        fitted = entries[method + "_fit"]
        direct = report["versus_raw_walk"][method]
        _interval(direct, raw_gap)
        _interval(fitted["versus_walk"], fitted_gap)
        assert direct["estimate"] == pytest.approx(
            entries[method]["score"]["estimate"] - entries["walk"]["score"]["estimate"]
        )
        assert direct["low"] > 0
        assert fitted["versus_walk"]["low"] < 0 < fitted["versus_walk"]["high"]
        assert fitted["versus_baseline"]["high"] < 0


def _shown(value: dict[str, float], signed: bool = False) -> str:
    """说明中按百分制保留一位小数，配对分差保留方向。"""
    fmt = "+.1f" if signed else ".1f"
    center, low, high = (format(100 * value[k], fmt) for k in ("estimate", "low", "high"))
    return f"{center} [{low}, {high}]"


def test_readme_results() -> None:
    """逐行核对研究说明的克隆数、分数和区间，尤其防止张冠李戴或将分差方向写反。"""
    lines = (_ROOT / "docs/research/larry.md").read_text(encoding="utf-8").splitlines()

    def row(name: str, *values: str | int) -> None:
        """表中只比较一行的单元格，避免相同的数字在别处出现时也通过。"""
        assert "| " + " | ".join(map(str, (name, *values))) + " |" in lines

    def paragraph(key: str, *values: str) -> None:
        """正文中的数值必须和相应的研究或对照出现在同一段。"""
        line = next(line for line in lines if key in line)
        for value in values:
            assert value in line, (key, value)

    culture = _read("culture")
    for q in culture["questions"]:
        point = q["result"]
        c = point["counts"]
        row(
            q["name"],
            c["pairs"],
            c["graded"],
            c["training"],
            _shown(point["all_pairs_ceiling"]),
            _shown(point["ceiling"]),
        )
    main = culture["questions"][0]
    point = main["result"]
    model = point["entries"]["logistic"]
    paragraph(
        "[分孔培养]",
        f"{point['counts']['graded']} 个",
        _shown(point["ceiling"]),
        f"{100 * model['score']['estimate']:.1f} 分",
        _shown(model["missed"]),
    )
    paragraph("按克隆重抽", f"{culture['settings']['draws']:,} 次")
    sizes = {s["value"]: s["clones"] for s in main["strata"] if s["column"] == "start_cells"}
    paragraph("只测到一个细胞", f"{sizes['1']} 个")
    parts = point["undecided_parts"]
    paragraph(
        "各有至少两个成熟细胞",
        f"{parts['clones']} 个",
        _shown(parts["within"]),
        _shown(parts["between"]),
    )
    paragraph("增加训练量", _shown(model["learning_curve"]["gain"], True))
    extra = culture["sensitivity"]
    paragraph(
        "只用早期细胞建立坐标", _shown(extra["score"]), _shown(extra["all_days_minus_day2"], True)
    )
    auc = culture["fatescore"]
    paragraph(
        "符合论文筛法",
        *(f"{auc[key]} 个" for key in ("eligible", "eligible_neutrophil", "clones", "neutrophil")),
        f"AUROC {auc['auroc']:.3f}",
    )

    day9 = _read("transplant")["questions"][0]["result"]
    paragraph(
        "[移植到不同小鼠]",
        f"{day9['counts']['pairs']} 个",
        _shown(day9["ceiling"]),
        _shown(day9["adjusted"]),
    )
    days = [
        {(c["first"], c["second"]): c for c in q["conditions"]}
        for q in _read("cytokines")["questions"]
    ]
    for label, key in [
        ("G-CSF 与 M-CSF", ("G-csf", "M-csf")),
        ("M-CSF 与全套因子", ("M-csf", "full cocktail")),
    ]:
        values = []
        for day in days:
            pair = day[key]
            values.extend([pair["clones"], _shown(pair["agreement"]) if pair["agreement"] else "—"])
        row(label, *values)
    same = [
        c["agreement"]["estimate"] * 100
        for (a, b), c in days[1].items()
        if a == b and c["agreement"]
    ]
    paragraph("不同测序文库的一致程度", f"{min(same):.1f} 到 {max(same):.1f}")

    labels = {
        "logistic": "逻辑回归",
        "forest": "随机森林",
        "walk": "随机游走",
        "cellrank": "CellRank",
        "cospar": "CoSpar",
        "transport": "最优传输",
    }
    methods = _read("methods")
    entries = methods["questions"][0]["result"]["entries"]
    paragraph("同一批抽样", "9,000", "随机游走")
    paragraph("86,223", _shown(point["entries"]["walk_fit"]["score"]).split()[0])
    for key, entry in entries.items():
        label = labels[key.removesuffix("_fit")] + ("，校准后" if key.endswith("_fit") else "")
        comparison = entry["versus_walk"]
        if key in ("cellrank", "cospar", "transport"):
            comparison = methods["versus_raw_walk"][key]
        row(
            label,
            _shown(entry["score"]),
            "—" if key == "logistic" else _shown(entry["versus_baseline"], True),
            "—" if key in ("walk", "walk_fit") else _shown(comparison, True),
        )
    # 正文把三种外部方法的得分范围向外取整。校准前后都要与表格一致。
    ranges = []
    for suffix in ("", "_fit"):
        scores = [
            100 * entries[name + suffix]["score"]["estimate"]
            for name in ("cellrank", "cospar", "transport")
        ]
        ranges.append(f"{math.floor(min(scores))} 到 {math.ceil(max(scores))} 分")
    paragraph("直接使用时得", *ranges)


@pytest.mark.parametrize("name", ["README.md", "README.en.md"])
def test_homepage_results(name: str) -> None:
    """用研究汇总核对两版首页的终端节选及解读，避免把全部成对克隆和评估克隆混用。"""
    text = (_ROOT / name).read_text(encoding="utf-8")
    intro, rest = text.split("```text\n", 1)
    card, body = rest.split("\n```", 1)
    culture = {q["key"]: q for q in _read("culture")["questions"]}
    main = culture["fate"]
    point = main["result"]
    graded = point["counts"]["graded"]
    assert str(graded) in re.findall(r"\d+", intro.strip().splitlines()[-1])

    def points(interval: dict[str, float]) -> str:
        """从未舍入的估计值直接换算分数，尤其不能用显示的两项相减来核对差距。"""
        return f"{100 * interval['estimate']:.1f}"

    def decimals(line: str) -> list[str]:
        """按出现顺序取带小数的分数，忽略中英文字宽造成的空格差异。"""
        return re.findall(r"-?\d+\.\d+", line)

    rows = card.splitlines()
    assert decimals(rows[0]) == decimals(_shown(point["ceiling"]))
    assert decimals(rows[-1]) == [points(point["undecided"])]
    for method, entry in point["entries"].items():
        row = next(line for line in rows if line.split()[:1] == [method])
        assert decimals(row) == [*decimals(_shown(entry["score"])), points(entry["missed"])]

    model = point["entries"]["logistic"]
    assert decimals(body.strip().splitlines()[0]) == [
        points(model["score"]),
        points(point["ceiling"]),
        points(model["missed"]),
    ]
    # 论文的 AUROC 和这里的概率得分不通用，研究记录只比较两种方法的先后。
    entries = culture["myeloid"]["result"]["entries"]
    assert entries["logistic"]["score"]["estimate"] > entries["walk"]["score"]["estimate"]
