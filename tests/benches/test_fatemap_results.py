"""离线核对公开成绩单、输入指纹和中英文首页，防止误发逐细胞或逐克隆记录。"""

import csv
import json
import re
from pathlib import Path

import pytest

from benches.downloads import fingerprint
from benches.fatemap import fetch, run, states
from benches.fatemap.barcodes import EXPERIMENTS

ROOT = Path(__file__).parents[2]
FOLDER = ROOT / "benches/fatemap"
RESEARCH = ROOT / "docs/research/fatemap.md"


def test_sources() -> None:
    """每份文库的三件原始文件和每个实验的一个条码表都必须有合法的 SHA-256。"""
    hashes = fetch.geo_hashes()
    assert set(EXPERIMENTS) == set(fetch.MEMBERS)
    assert len(hashes) == 3 * 2 * len(EXPERIMENTS)
    for value in (*hashes.values(), *fetch.MEMBERS.values(), fetch.TAIL_SHA256):
        assert re.fullmatch("[0-9a-f]{64}", value)


@pytest.mark.parametrize("study", run.STUDIES)
def test_published_summary(study: str) -> None:
    """主结果与筛选表一致。两份首页都报完整区间，敏感性对照仍用同一批克隆。"""
    path = run.RESULTS / f"{study}.json"
    guide = RESEARCH.read_text(encoding="utf-8")
    assert fingerprint(path) in (FOLDER / "README.md").read_text(encoding="utf-8")
    raw = path.read_text(encoding="utf-8")
    assert not re.search(r"[ACGT]{50}|GSM\d+:[ACGT]{16}", raw)
    data = json.loads(raw)
    assert not data["accepted"]
    assert data["settings"]["coordinates"] == "unbarcoded"
    assert data["sensitivity_settings"] == {
        "kmeans_seeds": list(range(5)),
        "kmeans_n_init": 10,
        "swaps": 10_000,
        "swap_seed": 0,
    }
    assert not any(check["status"] == "stop" for check in data["checks"])
    assert any(
        check["code"] == "collisions" and check["status"] == "skip" for check in data["checks"]
    )
    screen = json.loads((run.RESULTS / "screening.json").read_bytes())
    name = next(key for key, x in EXPERIMENTS.items() if x.study == study)
    record = screen["experiments"][name]
    assert record["included"]
    assert record["clones"] == data["study"]["clones"]
    assert sum(record["after_qc"]) == data["study"]["cells"]
    assert set(data["sensitivity"]) == {"no_qualifying_barcode", "no_reads"}
    for rule, result in data["sensitivity"].items():
        profile = result["profile"].values()
        counts = record["strict_reference" if rule == "no_reads" else "reference"]
        assert sum(row["reference"]["cells"] for row in profile) == sum(counts)
        assert result["reference_cells"] == sum(counts)
        assert result["components"] == 50
        assert result["cultures"] == [sample.split("_")[0] for sample in record["samples"]]
        assert set(result["distance"]) == {"centered", "uncentered"}
        for distance in result["distance"].values():
            assert distance["observed"] >= 0
            assert 0 < distance["swap_mean"] < distance["swap_p95"]
        for key in ("reference", "tagged"):
            assert sum(row[key]["share_of_group"] for row in profile) == pytest.approx(1.0)
        for sample in record["samples"]:
            column = sample.split("_")[0]
            assert sum(row["by_culture"][column] for row in profile) == pytest.approx(1.0)
        assert set(result["alternatives"]) == set(states.SENSITIVITY)
        assert len(result["profile"]) == 6
        assert sum(row["cells"] for row in result["profile"].values()) == data["study"]["cells"]
        for row in result["profile"].values():
            assert set(row["marker_means"]) == set(states.MARKERS)
            assert len(row["by_culture"]) == 2
    strict = data["sensitivity"]["no_reads"]
    if name == "FM06":
        assert strict["ceiling"] is None and strict["reason"] == "no_variation"
    else:
        assert f"{100 * strict['ceiling']['estimate']:.1f}" in guide
    assert [q["key"] for q in data["questions"]] == [
        "fate",
        *(gene.lower() for gene in states.MARKERS),
    ]
    for q in data["questions"]:
        point = q["result"]
        if (name, q["key"]) == ("FM06", "vcam1"):
            assert point is None and q["reason"] == "no_variation"
            continue
        assert "clones" not in point and point["entries"] == {}
        assert point["counts"]["pairs"] == record["pairs"]
        assert point["ceiling"] == point["all_pairs_ceiling"]
        min2 = next(v for v in q["variants"] if v["rule"] == "min2")
        assert (min2["ceiling"] is None) == (min2["clones"] < 20)
    main = data["sensitivity"]["no_qualifying_barcode"]
    for field in ("ceiling", "adjusted"):
        assert data["questions"][0]["result"][field] == main[field]
    for home in (ROOT / "README.md", ROOT / "README.en.md", RESEARCH):
        lines = home.read_text(encoding="utf-8").splitlines()
        line = next(s for s in lines if f"results/{study}.json" in s)
        assert str(record["pairs"]) in line.replace(",", "")
        for item in (main, main["alternatives"]["uncentered"]):
            v, lo, hi = (100 * item["ceiling"][k] for k in ("estimate", "low", "high"))
            assert f"{v:.1f} [{lo:.1f}, {hi:.1f}]" in line


@pytest.mark.parametrize("study", run.STUDIES)
@pytest.mark.parametrize("rule", ["no_reads", "no_qualifying_barcode"])
def test_classification_checks(study: str, rule: str) -> None:
    """逐项核对两种类别比例、绝对差和换种子范围。不能忽略无变异的重复。"""
    data = json.loads((run.RESULTS / f"{study}.json").read_bytes())
    result = data["sensitivity"][rule]
    num_pairs = data["questions"][0]["result"]["counts"]["pairs"]
    for row in (result, *result["alternatives"].values()):
        assert row["pairs"] == num_pairs
        assert row["classes"] == list(row["composition"])
        parts = row["composition"].values()
        for field in ("clone_shares", "cell_shares"):
            for i in range(2):
                assert sum(part[field][i] for part in parts) == pytest.approx(1.0)
        shares = (part["clone_shares"] for part in parts)
        assert row["total_variation"] == pytest.approx(sum(abs(x - y) for x, y in shares) / 2)
        assert all(0 <= p["clones_both"] <= p["clones_any"] <= row["pairs"] for p in parts)
        seeds = row["seed_range"]
        values = seeds["estimates"]
        valid = [v for v in values if v is not None]
        assert len(values) == 5
        assert seeds["min"] == min(valid, default=None)
        assert seeds["max"] == max(valid, default=None)
        if row["ceiling"] is None:
            assert len(row["classes"]) == 1 and row["reason"] == "no_variation"
            assert row["adjusted"] is None and values[0] is None
        else:
            assert values[0] == row["ceiling"]["estimate"]
            assert row["adjusted"] is not None


@pytest.mark.parametrize("study", run.STUDIES)
def test_posthoc_tables(study: str) -> None:
    """核对说明里的两个克隆类数和距离对照，防止抄反两种平移方式或把随机均值当成实测距离。"""
    guide = RESEARCH.read_text(encoding="utf-8")
    data = json.loads((run.RESULTS / f"{study}.json").read_bytes())
    main = data["sensitivity"]["no_qualifying_barcode"]
    name = next(key for key, x in EXPERIMENTS.items() if x.study == study)
    for prefix, title in (("", "减"), ("uncentered_", "不减")):
        scores = []
        for k in (3, 4, 6, 8, 12, 15):
            if k == 6:
                item = main["alternatives"]["uncentered"] if prefix else main
            else:
                item = main["alternatives"][f"{prefix}k{k}"]
            scores.append(f"{100 * item['ceiling']['estimate']:.1f}")
        assert f"| {name} | {title} | " + " | ".join(scores) + " |" in guide
    distances = [
        f"{main['distance'][key][field]:.2f}"
        for key in ("uncentered", "centered")
        for field in ("observed", "swap_mean", "swap_p95")
    ]
    assert f"| {name} | " + " | ".join(distances) + " |" in guide


def test_reproduction() -> None:
    """每次更新成绩单后，实测时间表的指纹和说明要一同更新。"""
    guide = (FOLDER / "README.md").read_text(encoding="utf-8")
    with (run.RESULTS / "reproduction.tsv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert [row["study"] for row in rows] == list(run.STUDIES)
    for row in rows:
        assert fingerprint(run.RESULTS / f"{row['study']}.json") == row["sha256"]
        assert (
            " | ".join(row[key] for key in ("prepare_s", "prepare_mib", "run_s", "run_mib"))
            in guide
        )


def test_screening() -> None:
    """乳腺癌的两种条码下限都要检查，所有独立实验两两比较，汇总的指纹可核对。"""
    path = run.RESULTS / "screening.json"
    screen = json.loads(path.read_bytes())
    assert fingerprint(path) in (FOLDER / "README.md").read_text(encoding="utf-8")
    assert set(screen["experiments"]) == set(EXPERIMENTS)
    assert len(screen["shared_barcodes"]) == 6
    assert screen["shared_barcodes"]["FM01_FM06"] == 0
    breast = screen["experiments"]["FM04"]
    assert not breast["included"]
    assert max(breast["pairs"], breast["pairs_at_4"]) < 50
