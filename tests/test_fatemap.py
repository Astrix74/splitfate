"""用虚构的条码和稀疏表达矩阵，离线核对 FateMap 的配对、质控、分类和汇总。"""

import csv
import gzip
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.io import mmwrite
from scipy.sparse import csc_array, csr_array

from benches import expression
from benches.downloads import fingerprint
from benches.fatemap import fetch, prepare, run, states
from benches.fatemap.barcodes import EXPERIMENTS, check_samples, read_barcodes

ROW_HEADER = "cellID\tBC50StarcodeD8\tBC40StarcodeD8\tsampleNum\n"
UMI_HEADER = "cellID\tUMI\tOriginalBarcode\tBC50StarcodeD8\tBC40\tBC30\tBC30D6\tSampleNum\n"


@pytest.mark.parametrize("reverse", [False, True])
def test_read_counts_and_lineages(tmp_path: Path, reverse: bool) -> None:
    """FM01 的重复行要计数。先筛弱命中，后按 cellID 排除多条强命中，包括跨样本冲突。"""
    a, b = "A" * 50, "T" * 50
    rows = []
    for cell, code, sample, n in [
        ("a", a, 1, 4),
        ("a", b, 1, 3),
        ("a", b, 3, 8),
        ("b", a, 1, 4),
        ("b", b, 1, 4),
        ("c", a, 1, 4),
        ("c", a, 2, 4),
        ("d", a[:-1], 1, 7),
        ("e", b, 2, 4),
        ("f", b, 1, 3),
    ]:
        rows.extend([f"{cell}\t{code}\t{a[:40]}\t{sample}\n"] * n)
    path = tmp_path / "rows.gz"
    if reverse:
        rows.reverse()
    path.write_bytes(gzip.compress((ROW_HEADER + "".join(rows)).encode()))
    result = read_barcodes(path, ({"a", "b", "c", "d", "f"}, {"e"}), count_rows=True, minimum=4)
    assert result.clones(4) == {(0, "a"): a, (1, "e"): b}
    assert result.seen == ({"a", "b", "c", "d", "f"}, {"c", "e"})
    with pytest.raises(ValueError, match="UMI"):
        read_barcodes(path, ({"a"}, set()), count_rows=False, minimum=3)


def test_distinct_umis(tmp_path: Path) -> None:
    """同一 UMI 在同一细胞、条码和样本内只算一次，不同克隆的 UMI 不可相互抵消。"""
    a, b = "A" * 50, "C" * 50
    rows = [
        f"{cell}\t{umi}\tignored\t{code}\tx\ty\tz\t1\n"
        for cell, code, umis in [
            ("a", a, "123"),
            ("a", b, "112"),
            ("b", b, "112"),
            ("c", b, "123"),
            ("c", a, "123"),
        ]
        for umi in umis
    ]
    path = tmp_path / "reads.gz"
    path.write_bytes(gzip.compress((UMI_HEADER + "".join(rows)).encode()))
    result = read_barcodes(path, ({"a", "b", "c"}, set()), count_rows=False, minimum=3)
    assert result.clones(3) == {(0, "a"): a}
    assert result.clones(2) == {(0, "b"): b}


def test_samples() -> None:
    """编号在两份中偶尔重合可以接受。交换文库、数量变化或出现并列时停止。"""
    ids = ({"a", "b", "c"}, {"c", "d", "e"})
    seen = ({"a", "b", "c"}, {"d", "e"})
    expected = ((3, 0), (1, 2))
    check_samples(ids, seen, expected)
    with pytest.raises(ValueError, match="对应关系"):
        check_samples(ids, seen[::-1], expected)
    with pytest.raises(ValueError, match="对应关系"):
        check_samples(ids, seen, ((3, 0), (0, 2)))
    with pytest.raises(ValueError, match="对应关系"):
        check_samples(ids, ids[:1] * 2, ((3, 3), (1, 1)))


def test_quality() -> None:
    """表达质控按文库去稀有基因，检出数和线粒体百分比等于上下界时均剔除。"""
    values = np.ones((5, 204), dtype=int)
    values[:, -3:] = 0
    values[0, 200] = 0
    values[0, -1] = 1  # 这个基因只有一个细胞测到。
    values[1, 201] = values[2, 201] = values[3, 201] = 1
    values[4, 0] = 100
    symbols = np.asarray(["MT-A"] + ["G"] * 203)
    result = prepare.quality(
        csr_array(values), symbols, replace(EXPERIMENTS["FM01"], max_genes=202)
    )
    assert not result.any()
    values[4, 0] = 1
    assert prepare.quality(csr_array(values), symbols, EXPERIMENTS["FM01"]).tolist() == [
        False,
        True,
        True,
        True,
        True,
    ]
    # 保持 200 个非线粒体基因，将总量调到 300，线粒体恰占 26%。
    values[4, 0] = 78
    values[4, 1] = 23
    assert not prepare.quality(csr_array(values), symbols, EXPERIMENTS["FM01"])[4]


def small_pca(monkeypatch: pytest.MonkeyPatch) -> None:
    """只缩小测试的基因数和主成分数，保留真正的筛选、标准化、投影与聚类。"""
    monkeypatch.setattr(expression, "GENE_COUNT", 40)
    monkeypatch.setattr(expression, "COMPONENTS", 5)


def test_reference_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """任意替换有条码的表达，参考细胞的坐标、分类和名称必须逐位不变，两个样本的参考均值各为零。"""
    small_pca(monkeypatch)
    rng = np.random.default_rng(20)
    samples = np.arange(150) % 2
    reference = np.arange(150) % 3 != 0
    genes = np.asarray([f"g{i}" for i in range(80)])
    matrix = rng.random((150, 80))
    first = states.classify(csc_array(matrix), genes, samples, reference)
    matrix[~reference] = rng.normal(300, 100, (50, 80))
    second = states.classify(csc_array(matrix), genes, samples, reference)
    np.testing.assert_array_equal(first.features[reference], second.features[reference])
    np.testing.assert_array_equal(first.uncentered[reference], second.uncentered[reference])
    np.testing.assert_array_equal(
        first.features, states.center(first.uncentered, samples, reference)
    )
    for i in (0, 1):
        np.testing.assert_allclose(
            first.features[reference & (samples == i)].mean(0), 0, atol=1e-12
        )
    assert not np.array_equal(first.features[~reference], second.features[~reference])
    for name, k in {"type": 6, **states.SENSITIVITY}.items():
        assert len(set(first.labels[name][reference])) == k
        np.testing.assert_array_equal(first.labels[name][reference], second.labels[name][reference])
    with pytest.raises(ValueError, match="均值"):
        states.center(first.features, samples, samples == 1)


def synthetic(folder: Path, monkeypatch: pytest.MonkeyPatch, reverse: bool) -> None:
    """构造含成对、低支持、多命中及无条码细胞的两份 GEO 样本，分别置换矩阵行列和条码行。"""
    small_pca(monkeypatch)
    raw = folder / "raw"
    raw.mkdir(parents=True)
    experiment = replace(EXPERIMENTS["FM01"], overlaps=((50, 0), (0, 50)))
    monkeypatch.setitem(EXPERIMENTS, "FM01", experiment)
    rng = np.random.default_rng(21)
    genes = [*states.MARKERS, *(f"g{i}" for i in range(295))]
    rows = []
    order = slice(None, None, -1 if reverse else 1)
    for i, sample in enumerate(experiment.samples, 1):
        cells = [f"cell{i}_{j:03}" for j in range(120)]
        for j, cell in enumerate(cells[:50]):
            code = f"{j // 2:050d}"
            rows.extend([f"{cell}\t{code}\tx\t{i}\n"] * (3 if j == 48 else 4))
            if j == 49:
                rows.extend([f"{cell}\t{'C' * 50}\tx\t{i}\n"] * 4)
        features = "".join([f"id{j}\t{g}\tGene Expression\n" for j, g in enumerate(genes)][order])
        (raw / f"{sample}_features.tsv.gz").write_bytes(gzip.compress(features.encode()))
        names = "".join(f"{cell}-1\n" for cell in cells[order])
        (raw / f"{sample}_barcodes.tsv.gz").write_bytes(gzip.compress(names.encode()))
        values = rng.poisson(3, (len(genes), len(cells)))
        with gzip.open(raw / f"{sample}_matrix.mtx.gz", "wb") as out:
            mmwrite(out, csc_array(values[order, order]))
    hashes = {p.name: fingerprint(p) for p in raw.iterdir()}
    monkeypatch.setattr(fetch, "geo_hashes", lambda: hashes)
    reads = (ROW_HEADER + "".join(rows[order])).encode()
    (raw / "FM01.tsv.gz").write_bytes(gzip.compress(reads))
    monkeypatch.setitem(fetch.MEMBERS, "FM01", hashlib.sha256(reads).hexdigest())
    prepare.prepare(folder, "FM01")


def test_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """从制表到公开汇总走完主问题、数值题和对照，打乱原始行列仍得到相同的文件。"""
    synthetic(tmp_path / "a", monkeypatch, False)
    synthetic(tmp_path / "b", monkeypatch, True)
    path = tmp_path / "a/wm989"
    for filename in ("cells.csv.gz", "features.npz", "screening.json"):
        assert (path / "data" / filename).read_bytes() == (
            tmp_path / "b/wm989/data" / filename
        ).read_bytes()
    with gzip.open(path / "data/cells.csv.gz", "rt", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert sum(int(r["reference"]) for r in rows) == 142
    assert sum(int(r["strict_reference"]) for r in rows) == 140
    # 第 48 号只有弱读段，第 49 号有两条达标条码。
    assert rows[48]["reference"] == "1" and rows[48]["strict_reference"] == "0"
    assert rows[49]["reference"] == "0" and rows[49]["clone"] == ""
    assert sum(bool(r["clone"]) for r in rows) == 96
    assert not any(r["reference"] == "1" and r["clone"] for r in rows)
    summary = run.summarize(path)
    assert summary["settings"]["coordinates"] == "unbarcoded"
    assert [q["key"] for q in summary["questions"]] == [
        "fate",
        *(m.lower() for m in states.MARKERS),
    ]
    for question in summary["questions"]:
        assert question["result"]["counts"]["pairs"] == 24
        assert not question["result"]["entries"]
        assert question["variants"][0]["rule"] == "min2"
        assert question["variants"][0]["clones"] == 24
        assert question["variants"][0]["ceiling"] == question["result"]["ceiling"]
    assert set(summary["sensitivity"]) == {"no_qualifying_barcode", "no_reads"}
    for rule, prefix in (("no_qualifying_barcode", ""), ("no_reads", "strict_")):
        result = summary["sensitivity"][rule]
        assert result["pairs"] == 24
        assert result["components"] == 5
        assert result["reference_cells"] == (140 if prefix else 142)
        assert set(result["distance"]) == {"uncentered", "centered"}
        assert set(result["alternatives"]) == set(states.SENSITIVITY)
        assert all(item["pairs"] == 24 for item in result["alternatives"].values())
        for label, profile in result["profile"].items():
            members = [row for row in rows if row[prefix + "type"] == label]
            assert profile["cells"] == len(members)
            assert profile["paired_cells"] == sum(bool(r["clone"]) for r in members)
            for gene in states.MARKERS:
                assert profile["marker_means"][gene] == pytest.approx(
                    np.mean([float(r[gene]) for r in members])
                )
            for culture, share in profile["by_culture"].items():
                assert share == pytest.approx(sum(r["culture"] == culture for r in members) / 120)
            for key, column in (("reference", prefix + "reference"), ("tagged", "clone")):
                count = sum(r[column] not in ("", "0") for r in members)
                total = sum(r[column] not in ("", "0") for r in rows)
                assert profile[key]["cells"] == count
                assert profile[key]["share_of_class"] == pytest.approx(count / len(members))
                assert profile[key]["share_of_group"] == pytest.approx(count / total)
    assert (
        summary["sensitivity"]["no_qualifying_barcode"]["ceiling"]
        == summary["questions"][0]["result"]["ceiling"]
    )
    assert "cell1_" not in json.dumps(summary)
    wrong = next((tmp_path / "b/raw").glob("*matrix*"))
    wrong.write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare.prepare(tmp_path / "b", "FM01")


def test_one_state_in_pairs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """只改成对克隆的两套分类使其退化，不可误报零分，也不能丢掉基因题和其他分类。"""
    synthetic(tmp_path, monkeypatch, False)
    path = tmp_path / "wm989"
    table = path / "data/cells.csv.gz"
    with gzip.open(table, "rt", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if row["clone"]:
            row["type"] = row["strict_type"] = row["k3"] = "only"
    with gzip.open(table, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = run.summarize(path)
    assert summary["questions"][0]["result"] is None
    assert all(q["result"]["ceiling"] for q in summary["questions"][1:])
    for result in summary["sensitivity"].values():
        assert result["ceiling"] is None and result["reason"] == "no_variation"
        assert result["adjusted"] is None and result["total_variation"] == 0
        assert result["seed_range"]["estimates"][0] is None
        assert result["alternatives"]["k4"]["ceiling"] is not None
    assert summary["sensitivity"]["no_qualifying_barcode"]["alternatives"]["k3"]["ceiling"] is None


def test_cross_experiment_overlap(tmp_path: Path) -> None:
    """跨实验核对也数只有一份测到的克隆，不数空条码。"""
    for name, experiment in EXPERIMENTS.items():
        path = tmp_path / experiment.study / "data"
        path.mkdir(parents=True)
        (path / "screening.json").write_text('{"pairs":1}', encoding="utf-8")
        with gzip.open(path / "cells.csv.gz", "wt", encoding="utf-8") as stream:
            stream.write("culture,clone\n")
            for sample in experiment.samples:
                stream.write(f"{sample.split('_')[0]},{name}\n")
            stream.write(f"{experiment.samples[0].split('_')[0]},shared\n")
            stream.write(f"{experiment.samples[1].split('_')[0]},\n")
    summary = run.screening(tmp_path)
    assert len(summary["shared_barcodes"]) == 6
    assert set(summary["shared_barcodes"].values()) == {1}
    assert "FM01_FM06" in summary["shared_barcodes"]
