"""用合成的 SOFT 记录、混池表达和珠校准计数检验 SIS-seq 技术核验及单独的制表。"""

import csv
import gzip
from pathlib import Path

import numpy as np
import pytest

MATRIX = "GSE119097_gene_counts.csv.gz"
SOFT = "GSE119097.soft"
REF = "mm10_RefSeq_exon.txt"
GENES = ["42", "20", "921"]
NAMES = ["D9JS27_a", "D9JS27_b", "JS91_c", "JS91_d", "JS96_e", "JS96_f", "ILSGR0260r_g"]


def _files(raw: Path, change: str = "") -> dict[str, str]:
    """含一个空对照、一个 11 细胞池、零表达列、成对和单孔克隆。"""
    from benches.downloads import fingerprint

    raw.mkdir(parents=True)
    early = [0, 1, 2, 10, 11, 2, 3]
    matrix = np.array([[9, 2, 1, 0, 6, 0, 5], [0, 2, 3, 0, 0, 0, 5], [0, 0, 1, 1, 4, 0, 0]])
    if change == "early":
        matrix[1, 1] = 8
    ids = NAMES.copy()
    if change == "duplicate":
        ids[1] = ids[0]
    if change == "prefix":
        ids[1] = "unexpected_a"
    titles = ids[::-1] if change == "order" else ids
    with gzip.open(raw / MATRIX, "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["", *titles])
        for i, (gene, values) in enumerate(zip(GENES, matrix.tolist(), strict=True)):
            if change == "gene" and i == 1:
                gene = GENES[0]
            if change == "spike" and i == 1:
                gene = "ERCC-001"
            if change == "short" and i == 1:
                values.pop()
            if change in ("-1", "1.5", "NaN", "Inf", "oops", "") and i == 1 and change:
                values[1] = change
            writer.writerow([gene, *values])
    good = ("0.5", "1.25", "0")
    other = ("0", "0", "0.5")
    none = ("NA", "NA", "NA")
    partial = ("", "0.5", "0.5")
    zero = ("0", "0", "0")
    late = [
        (good, good),
        (good, other),
        (none, good),
        (partial, zero),
        (other, other),
        (good, good),
        (good, none),
    ]
    if change == "outcome":
        late[1] = (other, other)
    if change == "earlycount":
        early[2] = 12
    if change == "control":
        early[0] = 1
    if change == "bad":
        late[2] = (("mystery", "0", "0"), other)
    with (raw / SOFT).open("w") as f:
        for i, (title, n, (left, right)) in enumerate(zip(ids, early, late, strict=True)):
            accession = f"GSM{100 + i if change != 'accession' else 100}"
            f.write(f"^SAMPLE = {accession}\n")
            f.write(f"!Sample_title = {title}\n!Sample_geo_accession = {accession}\n")
            desc = "no cell sorted" if i == 0 else "progenitor cells at day 2.5"
            parts = {"cells_sorted": str(n), "description": desc}
            for j, branch in enumerate((left, right), 1):
                for name, value in zip(("cdc1", "cdc2", "pdc"), branch, strict=True):
                    parts[f"{name}_sis{j}"] = value
                    parts[f"{name}_fill_sis{j}"] = "bad" if change == "filler" else "1"
            if change == "key":
                del parts["cdc2_sis1"]
            for key, value in parts.items():
                f.write(f"!Sample_characteristics_ch1 = {key}: {value}\n")
    return {key: fingerprint(raw / key) for key in [MATRIX, SOFT]}


@pytest.mark.parametrize(
    "row, expected",
    [
        (("1.1", "0", "2"), "valid"),
        (("0", "0", "0"), "zero"),
        (("NA", "NaN", ""), "missing"),
        (("NA", "0", "0"), "partial"),
        (("N/A", "Null", "-"), "missing"),
        (("-1", "0", "0"), "invalid"),
        (("Inf", "0", "0"), "invalid"),
        (("1e308", "1e308", "0"), "invalid"),
    ],
)
def test_sisseq_wells(row, expected) -> None:
    """三项齐全且总量为正才能归一化，显式零和未测项必须分开。"""
    from benches.sisseq import quality

    status, counts = quality.well(row)
    assert status == expected
    if status == "valid":
        assert counts == (1.1, 0.0, 2.0)
    else:
        assert counts is None


def test_sisseq_reference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """不执行外部包。只按参考表首列去重核对基因和顺序，拒绝遗漏或错序。"""
    from benches.downloads import fingerprint
    from benches.sisseq import fetch, quality

    path = tmp_path / REF
    path.write_text("GeneID\tChr\n42\t1\n42\t1\n20\t2\n921\t3\n")
    monkeypatch.setattr(fetch, "REFERENCE_DIGEST", fingerprint(path))
    quality.reference(path, GENES)
    with pytest.raises(ValueError):
        quality.reference(path, GENES[::-1])
    path.write_text("GeneID\tChr\n42\t1\n")
    with pytest.raises(ValueError, match="SHA-256"):
        quality.reference(path, GENES)


def test_sisseq_quality(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """测试每一步候选损耗、未测与真实零总量的区分，拒绝把 11 个细胞的早期池默默删去。"""
    import json

    from benches.sisseq import fetch, quality

    raw = tmp_path / "raw"
    monkeypatch.setattr(fetch, "SHA256", _files(raw))
    result = quality.assess(raw)
    assert result["columns"] == 7 and result["genes"] == 3
    assert result["controls"] == 1
    assert result["early_nonempty"] == 6 and result["early_usable"] == 5
    assert result["nonempty_zero_expression"] == 1
    assert result["over_ten"] == 1
    assert result["eligible"] == 4 and result["paired"] == 2
    assert result["up_to_ten"] == {"eligible": 3, "paired": 1}
    assert result["eligible_branches"] == {"sis1": 3, "sis2": 3}
    assert result["well_status"]["sis1"]["partial"] == 1
    assert result["well_status"]["sis2"]["zero"] == 1
    assert result["source_groups"]["JS91"]["paired"] == 0
    assert not any(name in json.dumps(result) for name in NAMES)
    assert "cdc1" not in json.dumps(result)
    assert "pdc" not in json.dumps(result)
    (raw / MATRIX).write_bytes(b"broken")
    with pytest.raises(ValueError, match="SHA-256"):
        quality.assess(raw)


@pytest.mark.parametrize(
    "change", ["prefix", "duplicate", "accession", "order", "key", "bad", "control", "earlycount"]
)
def test_sisseq_bad_records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    """标题、克隆、孔位、空白、池大小和未知技术字段错误直接中止。"""
    from benches.sisseq import fetch, quality

    raw = tmp_path / "raw"
    monkeypatch.setattr(fetch, "SHA256", _files(raw, change))
    with pytest.raises(ValueError):
        quality.assess(raw)


@pytest.mark.parametrize("change", ["gene", "spike", "short", "-1", "1.5", "NaN", "Inf", "oops"])
def test_sisseq_bad_matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    """格式异常不自动补零、取整、合并或删除非基因行。"""
    from benches.sisseq import fetch, quality

    raw = tmp_path / "raw"
    monkeypatch.setattr(fetch, "SHA256", _files(raw, change))
    with pytest.raises(ValueError):
        quality.assess(raw)


def test_sisseq_fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """离线模拟 GEO 原始文件，两次下载只发出两次读取。"""
    import io
    from unittest.mock import patch

    from benches import downloads
    from benches.sisseq import fetch

    assert set(fetch.SHA256) == {SOFT, MATRIX}
    assert all(len(h) == 64 for h in fetch.SHA256.values())
    source = tmp_path / "source"
    monkeypatch.setattr(fetch, "SHA256", _files(source))

    def respond(url, timeout):
        """本地模拟 SOFT 和计数文件响应。"""
        return io.BytesIO((source / (SOFT if "targ=gsm" in url else MATRIX)).read_bytes())

    with patch.object(downloads, "urlopen", side_effect=respond) as calls:
        fetch.fetch(tmp_path / "raw")
        fetch.fetch(tmp_path / "raw")
        assert calls.call_count == 2


def _prepare(folder: Path, monkeypatch: pytest.MonkeyPatch, change: str = "") -> Path:
    """用两份合成输入走完整制表，实际尺寸的计数表不参与离线测试。"""
    from benches.sisseq import fetch, prepare

    monkeypatch.setattr(fetch, "SHA256", _files(folder / "raw", change))
    prepare.prepare(folder)
    return folder / "data"


def test_sisseq_prepare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """手算池内万分率、成对比例和单支记录，不把分选数当作独立观测份数。"""
    import json

    from benches.sisseq import prepare

    folder = _prepare(tmp_path, monkeypatch)
    with np.load(folder / "early.npz", allow_pickle=False) as early:
        assert set(early.files) == {"clone", "library", "cells_sorted", "gene", "values"}
        assert early["clone"].tolist() == [NAMES[i] for i in (1, 2, 4, 6)]
        assert early["gene"].tolist() == GENES
        assert early["library"].tolist() == ["D9JS27", "JS91", "JS96", "ILSGR0260r"]
        assert early["cells_sorted"].tolist() == [1, 2, 11, 3]
        assert early["values"].shape == (4, 3)
        expected = np.array([[5000, 5000, 0], [2000, 6000, 2000], [6000, 0, 4000], [5000, 5000, 0]])
        np.testing.assert_allclose(early["values"], np.log1p(expected), atol=1e-14, rtol=0)
    with np.load(folder / "late.npz", allow_pickle=False) as late:
        assert set(late.files) == {"clone", "branch", "outcome", "counts", "proportions"}
        assert late["clone"].tolist() == [NAMES[i] for i in (1, 1, 2, 4, 4, 6)]
        assert late["branch"].tolist() == ["sis1", "sis2", "sis2", "sis1", "sis2", "sis1"]
        assert late["outcome"].tolist() == ["cdc1", "cdc2", "pdc"]
        assert late["counts"].shape == late["proportions"].shape == (6, 3)
        np.testing.assert_array_equal(late["counts"][:2], [[0.5, 1.25, 0], [0, 0, 0.5]])
        np.testing.assert_allclose(late["proportions"][:2], [[2 / 7, 5 / 7, 0], [0, 0, 1]])
        np.testing.assert_allclose(late["proportions"].sum(axis=1), np.ones(6))
    with (folder / "audit.csv").open() as f:
        audit = list(csv.DictReader(f))
    assert [r["role"] for r in audit] == [
        "control",
        "paired",
        "single",
        "no_well",
        "paired",
        "empty_expression",
        "single",
    ]
    assert audit[3]["sis1"] == "partial" and audit[3]["sis2"] == "zero"
    assert audit[1]["total"] == "4" and audit[1]["detected"] == "2"
    assert json.loads((folder / "checks.json").read_text())["paired"] == 2
    with pytest.raises(FileExistsError):
        prepare.prepare(tmp_path)


@pytest.mark.parametrize("change", ["outcome", "early", "filler"])
def test_sisseq_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    """改某克隆的答案或填充对照不能影响早期表，改早期表达只影响自身。"""
    original = _prepare(tmp_path / "original", monkeypatch)
    changed = _prepare(tmp_path / "changed", monkeypatch, change)
    for name in ("early", "late"):
        with np.load(original / f"{name}.npz") as left, np.load(changed / f"{name}.npz") as right:
            for key in left.files:
                if (
                    key == "values"
                    and change == "early"
                    or key in ("counts", "proportions")
                    and change == "outcome"
                ):
                    assert not np.array_equal(left[key][0], right[key][0])
                    np.testing.assert_array_equal(left[key][1:], right[key][1:])
                else:
                    np.testing.assert_array_equal(left[key], right[key])
