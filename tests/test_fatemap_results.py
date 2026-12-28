"""离线核对公开成绩单、输入指纹和中英文首页，防止误发逐细胞或逐克隆记录。"""

import json
import re
from pathlib import Path

import pytest

from benches.downloads import fingerprint
from benches.fatemap import fetch, run, states
from benches.fatemap.barcodes import EXPERIMENTS

ROOT = Path(__file__).parents[1]
FOLDER = ROOT / "benches/fatemap"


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
    guide = (FOLDER / "README.md").read_text(encoding="utf-8")
    assert fingerprint(path) in guide
    raw = path.read_text(encoding="utf-8")
    assert not re.search(r"[ACGT]{50}|GSM\d+:[ACGT]{16}", raw)
    data = json.loads(raw)
    assert not data["accepted"]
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
        for key in ("reference", "tagged"):
            assert sum(row[key]["share_of_group"] for row in profile) == pytest.approx(1.0)
        for sample in record["samples"]:
            column = sample.split("_")[0]
            assert sum(row["by_culture"][column] for row in profile) == pytest.approx(1.0)
        assert set(result["alternatives"]) == set(states.SENSITIVITY)
        assert all(row["pairs"] == record["pairs"] for row in result["alternatives"].values())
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
        assert "groups" not in point and point["entries"] == {}
        assert point["counts"]["pairs"] == record["pairs"]
        assert point["ceiling"] == point["all_pairs_ceiling"]
        min2 = next(v for v in q["variants"] if v["rule"] == "min2")
        assert (min2["ceiling"] is None) == (min2["groups"] < 20)
    ceiling = data["questions"][0]["result"]["ceiling"]
    assert ceiling == data["sensitivity"]["no_qualifying_barcode"]["ceiling"]
    estimate, low, high = (100 * ceiling[k] for k in ("estimate", "low", "high"))
    for home in ("README.md", "README.en.md"):
        lines = (ROOT / home).read_text(encoding="utf-8").splitlines()
        line = next(s for s in lines if f"benches/fatemap/results/{study}.json" in s)
        assert str(record["pairs"]) in line.replace(",", "")
        assert f"{estimate:.1f} [{low:.1f}, {high:.1f}]" in line
        if strict["ceiling"] is not None:
            v, lo, hi = (100 * strict["ceiling"][k] for k in ("estimate", "low", "high"))
            assert f"{v:.1f} [{lo:.1f}, {hi:.1f}]" in line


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
