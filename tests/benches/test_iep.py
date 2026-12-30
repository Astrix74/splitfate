"""只用人工标记、文库和计数验证 iEP 的盲筛、早期体检和单支制表。"""

import csv
from pathlib import Path

import pytest


def _rows(path: Path, change: str = "") -> None:
    """同一早期克隆跨文库出现，另有仅早期、仅晚期及同号不同重复的克隆。"""
    fields = ["clone_id", "cell.bc", "day", "assay", "cell_type", "most_dominant_fate"]
    rows = []

    def add(clone: str, day: str, lane: int, base: str, label: str = "ignored") -> None:
        """分隔采样日、技术文库和细胞标识，同一个序列可出现在不同文库。"""
        cell = f"B4{day}-RNA-{clone[:2]}-{lane}-{base * 16}-1"
        rows.append([clone, cell, day, "RNA", label, "forbidden"])

    add("r1_1", "D3", 1, "A")
    add("r1_1", "D3", 2, "A")
    add("r1_2", "D3", 1, "C")
    add("r1_2", "D3", 1, "G")
    add("r1_3", "D3", 1, "T")
    add("r1_4", "D3", 2, "C")
    add("r1_1", "D12", 1, "A")
    add("r1_1", "D21", 1, "A", " Reprogrammed ")
    add("r1_1", "D21", 1, "G", "DeaD-end")
    add("r1_2", "D21", 1, "C", "Transition")
    add("r1_3", "D21", 1, "T", "Reprogramming")
    add("r1_5", "D21", 2, "A", "Transition")
    add("r2_1", "D3", 1, "A")
    add("r2_1", "D21", 1, "C", "Transition")
    rows.append(["r1_1", "unused", "D21", "ATAC", "forbidden", "ignored"])
    if change == "duplicate":
        rows.append(rows[0].copy())
    if change == "unknown":
        rows[7][4] = "forbidden"
    if change == "case":
        rows[0][0] = "r2_1"
    if change == "day":
        rows[0][2] = "D21"
    if change == "assay":
        rows[0][3] = "other"
    if change == "column":
        fields.append("clone_id")
    if change == "label":
        rows[7][4] = "Transition"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def test_iep_keys(tmp_path: Path) -> None:
    """既要纳入跨文库姐妹，又不能把同名细胞或重复合并。盲筛不依赖类别。"""
    from benches.iep import keys

    target = tmp_path / "table.csv"
    _rows(target, "unknown")
    records = keys.read(target)
    assert len(records) == 13
    assert not hasattr(records[0], "label")
    r1 = keys.cohort(records, "r1")
    assert r1.linked == {"r1_1", "r1_2", "r1_3"}
    assert r1.eligible == {"r1_1", "r1_2"}
    assert r1.summary() == {
        "early": 6,
        "late": 5,
        "linked": 3,
        "eligible": 2,
        "linked_early_cells": 5,
        "linked_late_cells": 4,
        "lanes": {
            "B4D3-RNA-r1-1": {"cells": 3, "clones": 2, "same_lane_pairs": 1},
            "B4D3-RNA-r1-2": {"cells": 1, "clones": 1, "same_lane_pairs": 0},
        },
    }
    assert keys.cohort(records, "r2").eligible == set()
    _rows(target, "label")
    assert keys.read(target) == records


@pytest.mark.parametrize("change", ["duplicate", "case", "day", "assay", "column"])
def test_iep_key_errors(tmp_path: Path, change: str) -> None:
    """克隆、细胞、日期、测量或表头错误必须拒绝。"""
    from benches.iep import keys

    target = tmp_path / "table.csv"
    _rows(target, change)
    with pytest.raises(ValueError):
        keys.read(target)


def _h5(path: Path, *, error: str = "", change: str = "") -> bytes:
    """四个已分配和四个未分配细胞，带非内源标签。晚期前缀之外附不可用的假矩阵。"""
    import h5py
    import numpy as np

    ids = (
        [base * 16 + "-1" for base in "ACGT"]
        + [base * 15 + "A-1" for base in "CGT"]
        + ["A" * 15 + "T-1"]
    )
    if error == "cell":
        ids[0] = ids[1]
    if error == "absent":
        ids[0] = "C" * 14 + "AA-1"
    genes = [f"ENSMUSG{i:011d}" for i in range(4)] + ["CellTag.UTR", "ENSMUSG10000"]
    types = ["Gene Expression"] * 5 + ["Antibody Capture"]
    if error == "gene":
        genes[1] = genes[0]
    if error == "mismatch":
        genes[:2] = genes[:2][::-1]
    if error == "none":
        genes = [f"noncanonical{i}" for i in range(len(genes))]
    with h5py.File(path, "w") as f:
        mat = f.create_group("matrix")
        mat["barcodes"] = np.asarray(ids, dtype="S")
        if "D21" in path.name:
            mat["unreadable"] = np.arange(900_000, dtype=np.uint8)
        else:
            mat["features/id"] = np.asarray(genes, dtype="S")
            mat["features/feature_type"] = np.asarray(types, dtype="S")
            mat["shape"] = [len(genes), len(ids) + int(error == "shape")]
            idx = np.array([v for i in range(8) for v in [i % 4, 4, 5]], dtype=np.int32)
            if error == "outside":
                idx[2] = 6
            if error == "repeated":
                idx[1] = idx[0]
            if change == "observed":
                idx[0] = 3
            vals = np.ones(len(idx), dtype=np.int32)
            if change == "tag":
                vals[1::3] = 1000
            if error == "negative":
                vals[0] = -1
            if error == "empty":
                vals[0] = 0
            if error == "float":
                vals = vals.astype(float)
            mat["data"] = vals
            mat["indices"] = idx
            ptr = np.arange(0, 25, 3, dtype=np.int32)
            if error == "pointer":
                ptr[-1] += 1
            mat["indptr"] = ptr
    data = path.read_bytes()
    if "D21" in path.name:
        path.write_bytes(data[:524288])
    return data


def _fixtures(raw: Path, monkeypatch: pytest.MonkeyPatch, change: str = "") -> dict[str, str]:
    """把每个重复的不同文库独立写入合成文件，篡改时只影响首个早期文库。"""
    from benches.downloads import fingerprint
    from benches.iep import fetch

    raw.mkdir(parents=True)
    _rows(raw / fetch.TABLE, change)
    names = {
        "GSM6675617": "B4D3-RNA-r1-1",
        "GSM6675618": "B4D3-RNA-r1-2",
        "GSM6675621": "B4D3-RNA-r2-1",
        "GSM6675630": "B4D21-RNA-r1-1",
        "GSM6675631": "B4D21-RNA-r1-2",
        "GSM6675634": "B4D21-RNA-r2-1",
    }
    for sample, lane in names.items():
        name = f"{sample}_{lane}_filtered_feature_bc_matrix.h5"
        if "D21" in lane:
            name += ".prefix"
        first = sample == "GSM6675617"
        _h5(raw / name, error=change if first else "", change=change if first else "")
    hashes = {p.name: fingerprint(p) for p in raw.iterdir()}
    monkeypatch.setattr(fetch, "hashes", lambda: hashes)
    return hashes


def test_iep_prefix(tmp_path: Path) -> None:
    """前缀只读取晚期列名，未知文件版本和超过前缀的请求必须拒绝。"""
    from benches.iep import quality

    path = tmp_path / "D21.h5.prefix"
    data = _h5(path)
    assert len(quality.late_ids(path)) == 8
    with pytest.raises(OSError):
        quality.Prefix(data[:524288]).read(524289)
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError):
        quality.late_ids(path)


def test_iep_matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """扫描只触及早期计数和晚期键，能够在未知类别时完成。"""
    from benches.iep import quality

    raw = tmp_path / "raw"
    hashes = _fixtures(raw, monkeypatch, "unknown")
    out = quality.assess(raw)
    assert out["sha256"] == hashes
    assert out["r1"]["genes"] == out["r2"]["genes"] == 4
    assert out["r1"]["unassigned"] == 10
    assert out["r2"]["unassigned"] == 7
    assert out["r1"]["eligible"] == 2
    assert "forbidden" not in str(out)
    assert "-1-" not in str(out)
    (raw / "iep-zenodo.csv").write_bytes(b"incorrect")
    with pytest.raises(ValueError, match="SHA-256"):
        quality.assess(raw)


@pytest.mark.parametrize(
    "change",
    [
        "cell",
        "absent",
        "gene",
        "mismatch",
        "none",
        "shape",
        "outside",
        "repeated",
        "negative",
        "empty",
        "float",
        "pointer",
    ],
)
def test_iep_bad_matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    """矩阵对齐、稀疏索引与整数范围不能依赖下游算法碰巧报错。"""
    from benches.iep import quality

    raw = tmp_path / "raw"
    _fixtures(raw, monkeypatch, change)
    with pytest.raises(ValueError):
        quality.assess(raw)


def test_iep_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """模拟有范围的响应，排除完整下载、内容范围不实、损坏或短读。"""
    import hashlib
    import io
    from unittest.mock import patch

    from benches.iep import fetch

    name = "GSM6675630_B4D21-RNA-r1-1_filtered_feature_bc_matrix.h5.prefix"
    path = tmp_path / name
    data = _h5(tmp_path / "D21.h5.prefix")
    digest = hashlib.sha256(data[:524288]).hexdigest()
    url = fetch.url(name)
    assert url.endswith(name.removesuffix(".prefix"))
    assert "samples/GSM6675nnn/GSM6675630/suppl/" in url

    class Reply(io.BytesIO):
        """只为测试提供 HTTP 状态和范围。"""

        def __init__(self, body: bytes) -> None:
            """每次请求的内容和响应头互不共享。"""
            super().__init__(body)
            self.status = 206
            self.headers = {"Content-Range": f"bytes 0-524287/{len(data)}"}

    for issue in ["full", "offset", "short", "hash", "length", ""]:
        reply = Reply(data[: 500 if issue == "short" else 524288])
        if issue == "full":
            reply.status = 200
        if issue == "offset":
            reply.headers = {"Content-Range": f"bytes 1-524288/{len(data)}"}
        if issue == "length":
            reply.headers = {"Content-Range": f"bytes 0-524287/{len(data) + 1}"}
        with patch.object(fetch, "urlopen", return_value=reply) as calls:
            if issue:
                with pytest.raises(ValueError):
                    fetch.download_prefix(url, path, "bad" if issue == "hash" else digest)
                assert not path.exists()
            else:
                fetch.download_prefix(url, path, digest)
                fetch.download_prefix(url, path, digest)
                assert calls.call_count == 1
                assert path.read_bytes() == data[:524288]
            assert calls.call_args.args[0].get_header("Range") == "bytes=0-524287"


def test_iep_source_list() -> None:
    """真实登记表只包含九份 D3、八份 D21 前缀和一份作者表。离线检查文件清单。"""
    from benches.iep import fetch

    sources = fetch.hashes()
    assert len(sources) == 18
    assert sum("D3-" in name for name in sources) == 9
    assert sum("D21-" in name and name.endswith(".prefix") for name in sources) == 8
    assert all(fetch.url(name).startswith("https://") for name in sources)
    assert "23442375" in fetch.url(fetch.TABLE)
    prefix = next(name for name in sources if name.endswith(".prefix"))
    with pytest.raises(ValueError):
        fetch.url(prefix.removesuffix(".prefix"))


def test_iep_late(tmp_path: Path) -> None:
    """只取 D21 RNA 的逐细胞注释，不能读克隆大类或第 12 天。"""
    from benches.iep import keys, prepare

    path = tmp_path / "entries.csv"
    _rows(path)
    group = keys.cohort(keys.read(path), "r1")
    targets = prepare.targets(path, group)
    assert [name for _, _, name in targets] == [
        "reprogramming",
        "dead-end",
        "transition",
        "reprogramming",
    ]
    assert all(cell.startswith("B4D21-RNA-r1-") for cell, _, _ in targets)
    assert {clone for _, clone, _ in targets} == group.linked


def test_iep_unknown(tmp_path: Path) -> None:
    """未知晚期状态终止，不能按克隆多数或早期注释回填。"""
    from benches.iep import keys, prepare

    path = tmp_path / "entries.csv"
    _rows(path, "unknown")
    group = keys.cohort(keys.read(path), "r1")
    with pytest.raises(ValueError, match="未知"):
        prepare.targets(path, group)


def test_iep_check() -> None:
    """足够多的同文库真姐妹通过。若差异只来自技术文库则不通过。"""
    import numpy as np

    from benches.iep import keys, prepare

    cells = []
    for i in range(120):
        for j in range(2):
            cells.append(keys.Cell(str(2 * i + j), f"r1_{i}", "D3", f"lane{i % 2}", "r1"))
    values = np.repeat(np.arange(120, dtype=float), 2)[:, None]
    result = prepare.sister_check(cells, values)
    assert result == prepare.sister_check(cells, values)
    assert result["pairs"] == 120 and result["p"] == 0.001
    with pytest.raises(ValueError, match="100"):
        prepare.sister_check(cells[:198], values[:198])
    with pytest.raises(ValueError, match="相似"):
        prepare.sister_check(cells, values % 2)
    with pytest.raises(ValueError, match="100"):
        prepare.sister_check(cells[::2], values[::2])


def _early(folder: Path, monkeypatch: pytest.MonkeyPatch, change: str = ""):
    """只缩减合成样本的主成分和高变基因数，真实执行早期投影。"""
    from benches import expression
    from benches.iep import keys, prepare, quality

    monkeypatch.setattr(expression, "COMPONENTS", 2)
    monkeypatch.setattr(expression, "GENE_COUNT", 4)
    raw = folder / "raw"
    _fixtures(raw, monkeypatch, change)
    sources, records = quality.verify(raw)
    result = {}
    for rep in keys.REPLICATES:
        group = keys.cohort(records, rep)
        lanes = quality.align(raw, sources, group)
        result[rep] = prepare.early(lanes, group)
    return result


def test_iep_early(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """早期处理独立于晚期类别。体检数据含同一重复内全部已分配 D3 细胞。"""
    import numpy as np

    result = _early(tmp_path, monkeypatch, "unknown")
    for rep, n in (("r1", 6), ("r2", 1)):
        cells, values = result[rep]
        assert values.shape == (n, 2)
        assert np.isfinite(values).all()
        assert all(c.day == "D3" and c.replicate == rep for c in cells)


@pytest.mark.parametrize("change", ["tag", "label", "observed", "unknown"])
def test_iep_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    """修改标签表达、晚期状态或单个已分配早期细胞，不改变其他细胞或另一重复。"""
    import numpy as np

    before = _early(tmp_path / "first", monkeypatch)
    after = _early(tmp_path / "second", monkeypatch, change)
    for rep in before:
        cells, values = before[rep]
        assert cells == after[rep][0]
        other = after[rep][1]
        if change == "observed" and rep == "r1":
            assert not np.array_equal(values[0], other[0])
            np.testing.assert_array_equal(values[1:], other[1:])
        else:
            np.testing.assert_array_equal(values, other)


def test_iep_prepare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """小样本须被体检拒绝。只对文件格式测试模拟通过，检查两表对应和拒绝覆盖。"""
    import gzip
    import json

    import numpy as np

    from benches.iep import prepare

    _early(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="100"):
        prepare.prepare(tmp_path)
    assert not (tmp_path / "r1").exists()
    assert not (tmp_path / "r2").exists()
    monkeypatch.setattr(prepare, "sister_check", lambda cells, values: {"pairs": 100, "p": 0.001})
    prepare.prepare(tmp_path)
    for rep, n, late in (("r1", 5, 4), ("r2", 1, 1)):
        folder = tmp_path / rep
        with np.load(folder / "early.npz", allow_pickle=False) as saved:
            assert set(saved.files) == {"cell", "clone", "library", "values"}
            assert saved["values"].shape == (n, 2)
            assert all(s.startswith(f"B4D3-RNA-{rep}-") for s in saved["library"])
            allowed = set(saved["clone"])
        with gzip.open(folder / "late.csv.gz", "rt") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == late
        assert set(rows[0]) == {"cell", "clone", "outcome"}
        assert {row["clone"] for row in rows} == allowed
        assert json.loads((folder / "checks.json").read_text())["sisters"]["pairs"] == 100
    with pytest.raises(FileExistsError):
        prepare.prepare(tmp_path)


def test_iep_failure_before_late(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """无论哪一个重复未通过体检，均不得解读晚期结局或留下不完整的研究。"""
    from benches.iep import prepare

    _early(tmp_path, monkeypatch, "unknown")
    calls = []

    def mixed_check(cells, values):
        """只允许首个重复通过，用于测试解盲顺序。"""
        calls.append(cells[0].replicate)
        if len(calls) == 2:
            raise ValueError("合成体检失败")
        return {"pairs": 100, "p": 0.001}

    monkeypatch.setattr(prepare, "sister_check", mixed_check)
    with pytest.raises(ValueError, match="合成体检失败"):
        prepare.prepare(tmp_path)
    assert calls == ["r1", "r2"]
    assert not (tmp_path / "r1").exists()
    assert not (tmp_path / "r2").exists()
