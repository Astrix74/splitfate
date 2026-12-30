"""用离线虚构索引和压缩计数表核对 Watermelon 资格、技术检查和留出隔离。"""

import csv
import gzip
from pathlib import Path

import pytest

from benches.watermelon import quality


def _tiny(raw: Path, issue: str = "") -> None:
    """构造四个细胞，刻意打乱矩阵与元数据顺序，留空所有分选注释。"""
    raw.mkdir(parents=True, exist_ok=True)
    ids = ["AAA-1", "CCC-1", "AAA-6", "TTT-9"]
    if issue == "duplicate":
        ids[1] = ids[0]
    with gzip.open(raw / quality.METADATA, "wt", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["nGene", "nUMI", "time_point", "sample_id", "lineage_barcode"])
        writer.writerows(
            [
                [ids[0], 2, 3, 0, 1, "A" * 30],
                [ids[1], 1, 1, 0, 1, "NA"],
                [ids[2], 2, 4, 14, 6, "A" * 30],
                [ids[3], 1, 2, 14, 9, "A" * 30],
            ]
        )
    if issue == "wrong":
        ids[1] = "missing-1"
    if issue == "unmatched":
        ids[3] = ids[2]
    invalid = {
        "less": 0,
        "more": 5,
        "negative": -1,
        "decimal": 0.5,
        "nan": "NaN",
        "bad": "1x",
        "trailing": "1,",
        "empty": "",
    }
    with gzip.open(raw / quality.COUNTS, "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["", *ids[::-1]])
        writer.writerow(["A", 0, 1, 1, invalid.get(issue, 1)])
        gene = "A" if issue == "repeat" else "B"
        writer.writerow(
            [gene, 0 if issue == "zero" else 2, 3, 0, 2][: 4 if issue == "short" else 5]
        )


def test_watermelon_quality(tmp_path: Path) -> None:
    """隐含首列行名居于题面，技术检查不需要读取分选层。"""
    _tiny(tmp_path)
    result = quality.assess(tmp_path)
    assert result["genes"] == 2
    assert result["cells"] == 4
    assert result["nUMI"] == result["nGene"] == {"equal": 4, "lower": 0, "higher": 0}
    assert result["status"] == "matched"
    assert len(result["sha256"]) == 2


@pytest.mark.parametrize(
    "issue",
    [
        "duplicate",
        "wrong",
        "unmatched",
        "repeat",
        "negative",
        "decimal",
        "nan",
        "bad",
        "trailing",
        "empty",
        "short",
    ],
)
def test_watermelon_bad_input(tmp_path: Path, issue: str) -> None:
    """重复编号、错行、非整数或解析不完整必须停止。"""
    _tiny(tmp_path, issue)
    with pytest.raises(ValueError):
        quality.assess(tmp_path)


@pytest.mark.parametrize("issue,status", [("less", "review"), ("more", "stop"), ("zero", "stop")])
def test_watermelon_disagreement(tmp_path: Path, issue: str, status: str) -> None:
    """较少、较多或空表达不能冒充与元数据完全一致。"""
    _tiny(tmp_path, issue)
    result = quality.assess(tmp_path)
    assert result["status"] == status
    assert result["nUMI"]["equal"] == 3
    assert result["nUMI"]["higher"] == int(issue == "more")
    assert result["zero_cells"] == int(issue == "zero")


def _tagged() -> list[quality.Record]:
    """包含跨时间共现、同级候选、仅有一端和没有任何标签的样本。"""
    out = []

    def add(tags: str, *libraries: int) -> None:
        """给一批不同文库添加同一组虚构标签。"""
        for lib in libraries:
            out.append(
                quality.Record(f"cell{len(out)}-{lib}", lib, tuple(t * 30 for t in tags), 1, 1)
            )

    add("A", 1, 1, 6, 9)
    add("T", 1, 1, 6, 9)
    add("G", 1, 1, 6)
    add("C", 1, 1, 7, 11)
    add("AG", 2)
    add("GT", 4)
    add("", 1)
    add("", 6)
    return out


def test_watermelon_groups() -> None:
    """同分量中只挑一个可用的单标签，不得拼接多个标签的记录。"""
    import hashlib

    from benches.watermelon.lineages import select

    a, t, c, g = (s * 30 for s in "ATCG")
    records = _tagged()
    strict, counts = select(records, "strict")
    assert strict == {c}
    assert counts["eligible_two_early_paired"] == 1
    picked, counts = select(records, "component")
    winner = min([a, t], key=lambda x: hashlib.sha256(("sf20261229:" + x).encode()).digest())
    assert picked == {winner, c}
    assert counts["eligible_two_early_paired"] == 2
    assert counts["largest_linked_group"] == 3
    assert counts["reference_cells"] == 1
    assert counts["linked_single_tags"] == 4
    assert counts["paired"] == 2
    assert counts["early_cells"] == 4
    assert counts["late_cells"] == 4
    assert g not in picked
    with pytest.raises(ValueError):
        select(records, "signature")


def test_watermelon_order() -> None:
    """打乱记录或换分选层不影响代表。优先级须高于哈希次序。"""
    from dataclasses import replace

    from benches.watermelon.lineages import select

    original = _tagged()
    reference = select(original, "component")
    switched = [
        replace(r, library={6: 7, 7: 8, 9: 10, 11: 9}.get(r.library, r.library)) for r in original
    ]
    assert select(switched[::-1], "component") == reference
    for higher, lower in [
        ((1, 1, 6, 9), (1, 1, 6)),
        ((1, 1, 6), (1, 6, 9)),
        ((1, 6, 9), (1, 6)),
        ((1, 6), (1,)),
        ((1, 6), (6, 9)),
    ]:
        for left, right in [("A", "T"), ("T", "A")]:
            records = [quality.Record("bridge", 2, (left * 30, right * 30), 1, 1)]
            for tag, libs in [(left, higher), (right, lower)]:
                records.extend(
                    quality.Record(str(i), lib, (tag * 30,), 1, 1) for i, lib in enumerate(libs)
                )
            assert select(records, "component")[0] == {left * 30}


def _study_source(raw: Path, change: str = "") -> dict[str, str]:
    """每个虚构时间点保留不同细胞。分选说明、克隆汇总等附加字段故意误导。"""
    import numpy as np

    from benches.downloads import fingerprint

    raw.mkdir(parents=True)
    records = []

    def add(tag: str, *libs: int) -> None:
        """同一克隆在指定文库分别出现，每个早期细胞独立占一列。"""
        for lib in libs:
            if change == "label" and lib == 6:
                lib = 7
            ids = f"s{len(records):02d}-{lib}"
            records.append((ids, lib, ",".join([k * 30 for k in tag]) if tag else "NA"))

    add("", 1, 1, 1, 1)
    add("A", 1, 1, 6, 6, 8, 10)
    add("T", 1, 1, 7, 9, 11)
    add("G", 1, 1, 7, 11)
    add("C", 1, 1, 6, 9)
    add("GC", 3)
    add("GC", 5)
    add("GC", 7)
    add("", 4, 10)
    matrix = np.eye(4, len(records), dtype=int)
    for i, (_, lib, _) in enumerate(records[4:], start=4):
        matrix[(i + 1) % 4, i] = 1
        if (
            (change == "late" and lib >= 6)
            or (change == "other" and 2 <= lib <= 5)
            or (change == "tagged" and i == 4)
        ):
            matrix[:, i] = np.roll(matrix[:, i], 1)
    with gzip.open(raw / quality.METADATA, "wt", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(
            [
                "nGene",
                "nUMI",
                "time_point",
                "sample_id",
                "lineage_barcode",
                "sample_name",
                "sample_type",
                "clone_size",
            ]
        )
        sample_names = [
            "0",
            "3_rep1",
            "3_rep2",
            "7_rep1",
            "7_rep2",
            "14_rep1_high",
            "14_rep1_med",
            "14_rep1_low",
            "14_rep2_high",
            "14_rep2_med",
            "14_rep2_low",
        ]
        if change == "conflict":
            sample_names[5] = "14_rep1_low"
        writer.writerows(
            [ids, 1, 1, quality.DAYS[lib - 1], lib, tag, sample_names[lib - 1], "ignore", "ignore"]
            for ids, lib, tag in records[::-1]
        )
    order = list(range(len(records)))
    if change == "reversed":
        order.reverse()
    with gzip.open(raw / quality.COUNTS, "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["", *(records[i][0] for i in order)])
        writer.writerows([f"gene{j}", *row[order]] for j, row in enumerate(matrix))
    return {name: fingerprint(raw / name) for name in [quality.COUNTS, quality.METADATA]}


def test_watermelon_fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """模拟公开的两个压缩文件，坏指纹必须在任何制表前停止。"""
    import io
    from unittest.mock import patch

    from benches import downloads
    from benches.watermelon import fetch, prepare

    assert set(fetch.SHA256) == {quality.COUNTS, quality.METADATA}
    assert all(len(d) == 64 for d in fetch.SHA256.values())
    source = tmp_path / "public"
    monkeypatch.setattr(fetch, "SHA256", _study_source(source))
    raw = tmp_path / "raw"

    def respond(url: str, timeout: int) -> io.BytesIO:
        """只返回测试创建的本地压缩文件。"""
        return io.BytesIO((source / url.rsplit("/", 1)[1]).read_bytes())

    with patch.object(downloads, "urlopen", side_effect=respond) as calls:
        fetch.fetch(raw)
        fetch.fetch(raw)
        assert calls.call_count == 2
    (raw / quality.COUNTS).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare.prepare(tmp_path)
    assert not (tmp_path / "strict").exists()


def _prepare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str = ""):
    """只缩小合成数据的坐标维度并绑定其输入指纹，实际走标准筛选与投影。"""
    from benches import expression
    from benches.watermelon import fetch, prepare
    from splitfate import load_study

    monkeypatch.setattr(expression, "GENE_COUNT", 4)
    monkeypatch.setattr(expression, "COMPONENTS", 2)
    monkeypatch.setattr(fetch, "SHA256", _study_source(tmp_path / "raw", change))
    monkeypatch.setattr(fetch, "REVIEW", quality.assess(tmp_path / "raw"))
    prepare.prepare(tmp_path)
    return {rule: load_study(tmp_path / rule / "study.toml") for rule in ("strict", "component")}


def test_watermelon_prepare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """实测标准 Study 的读入、体检和出题，不把技术文库误作独立培养。"""
    import json

    from benches.watermelon import fetch, prepare
    from splitfate import inspect_study, make_bench

    studies = _prepare(tmp_path, monkeypatch)
    for rule, study in studies.items():
        cells = study.cells
        expected = 2 if rule == "strict" else 3
        assert len(set(cells.clone) - {""}) == expected
        assert cells.features.shape == (len(cells.cell), 2)
        assert set(cells.day) == {0, 14}
        assert sum(cells.clone == "") == 4
        assert all(cells.day[cells.clone == ""] == 0)
        assert set(cells.columns[study.batch]) == {"PC9"}
        assert len(set(cells.columns[study.library])) == 7
        assert study.questions[0].key == "fate"
        assert study.questions[0].branch == "well"
        assert not study.accepted
        checks = inspect_study(study)
        assert any(check.code == "collisions" and check.status == "skip" for check in checks)
        bench = make_bench(study, study.questions[0])
        assert len(bench.observations["clone"]) == 2 * expected
        assert set(bench.observations) == {"clone", "x1", "x2"}
        assert set(bench.outcomes["branch"]) == {"rep1", "rep2"}
        assert set(bench.outcomes["outcome"]) == {"high", "med", "low"}
        assert list(bench.outcomes["outcome"][bench.outcomes["clone"] == "A" * 30]) == [
            "high",
            "high",
            "low",
            "med",
        ]
        assert json.loads((tmp_path / rule / "quality.json").read_text()) == fetch.REVIEW
        stats = json.loads((tmp_path / rule / "screening.json").read_text())
        assert stats["eligible_two_early_paired"] == expected
    with pytest.raises(FileExistsError):
        prepare.prepare(tmp_path)


@pytest.mark.parametrize("change", ["late", "other", "label", "reversed", "tagged"])
def test_watermelon_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    """改晚期表达、分层或矩阵顺序均不改早期特征，改一个有编号细胞不影响其他早期行。"""
    import numpy as np

    baseline = _prepare(tmp_path / "original", monkeypatch)
    changed = _prepare(tmp_path / "variant", monkeypatch, change)
    for rule in baseline:
        left, right = baseline[rule].cells, changed[rule].cells
        np.testing.assert_array_equal(left.clone, right.clone)
        early = left.day == 0
        if change == "tagged":
            early &= left.cell != "s04-1"
            assert not np.array_equal(
                left.features[left.cell == "s04-1"], right.features[right.cell == "s04-1"]
            )
        np.testing.assert_array_equal(left.features[early], right.features[early])
        if change == "late":
            assert not np.array_equal(left.features[~early], right.features[~early])
        if change == "label":
            assert not np.array_equal(left.type, right.type)


def test_watermelon_library_conflict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """GEO 映射和表内文库层不符时直接停止，不依据结局修正。"""
    with pytest.raises(ValueError, match="分选"):
        _prepare(tmp_path, monkeypatch, "conflict")
    assert not (tmp_path / "strict").exists()


def test_watermelon_review(tmp_path: Path) -> None:
    """手算一次正缺额，保留一个支持度小于三的基因，不得自动归因为过滤。"""
    from benches.watermelon import fetch

    _tiny(tmp_path, "less")
    result = quality.assess(tmp_path)
    audit = result["audit"]
    assert result["status"] == "review"
    assert audit["both"] == 1 and audit["different"] == 0
    assert audit["invalid_count_order"] == 0
    assert audit["nUMI"]["total_deficit"] == 1
    assert audit["nUMI"]["overall_fraction"] == 1 / 10
    assert audit["nGene"]["fraction"]["median"] == 1 / 2
    assert audit["min_omitted_genes"] == audit["max_omitted_genes"] == 1
    assert audit["retained_genes_under_three"] == 1
    assert not audit["compatible"]
    assert fetch.REVIEW["sha256"] == fetch.SHA256
    assert fetch.REVIEW["status"] == "review"


def test_watermelon_review_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """即使指纹相同，也不能自动接受核验摘要的变化。必须在解读晚期分选标签前停止。"""
    from benches.watermelon import fetch, prepare

    raw = tmp_path / "raw"
    monkeypatch.setattr(fetch, "SHA256", _study_source(raw, "conflict"))
    result = quality.assess(raw)
    result["audit"]["retained_genes_under_three"] += 1
    monkeypatch.setattr(fetch, "REVIEW", result)
    with pytest.raises(ValueError, match="技术核验"):
        prepare.prepare(tmp_path)
    assert not (tmp_path / "strict").exists()


def test_watermelon_review_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """技术检查的命令行不把已知差异改写成通过，差异变化也不能继续。"""
    import json
    import sys

    from benches.watermelon import fetch

    raw = tmp_path / "raw"
    _tiny(raw, "less")
    accepted = quality.assess(raw)
    monkeypatch.setattr(fetch, "REVIEW", accepted)
    monkeypatch.setattr(sys, "argv", ["quality.py", "--data", str(tmp_path)])
    with pytest.raises(SystemExit) as original:
        quality.main()
    assert original.value.code == 3
    assert json.loads(capsys.readouterr().out) == accepted
    _tiny(raw)
    with pytest.raises(SystemExit) as modified:
        quality.main()
    assert modified.value.code == 2
    assert "技术核验" in capsys.readouterr().err
