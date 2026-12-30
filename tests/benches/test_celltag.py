"""离线模拟九个 10x 文库和作者注释，核对 CellTag-multi 制表、筛选与信息隔离。"""

import csv
import hashlib
import io
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request

import h5py
import numpy as np
import pytest
from scipy.sparse import csr_array

from benches import downloads, expression
from benches.celltag import fetch, prepare
from splitfate import load_study, make_bench


def test_fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """按 URL 返回内存文件，不依赖并行请求顺序。再次校验时只重下损坏的文库。"""
    assert (
        set(fetch.SHA256)
        == set(fetch.URLS)
        == {fetch.CLONES, fetch.ANNOTATIONS, *fetch.MATRICES.values()}
    )
    assert len(fetch.SHA256) == 11
    content = {url: name.encode() for name, url in fetch.URLS.items()}
    monkeypatch.setattr(
        fetch, "SHA256", {name: hashlib.sha256(name.encode()).hexdigest() for name in fetch.URLS}
    )

    def response(url: str, timeout: int) -> io.BytesIO:
        """让每个请求获得独立的响应流。"""
        return io.BytesIO(content[url])

    with patch.object(downloads, "urlopen", side_effect=response) as get:
        fetch.fetch(tmp_path)
        assert get.call_count == 11
        bad = fetch.MATRICES["d5_8"]
        (tmp_path / bad).write_bytes(b"broken")
        fetch.fetch(tmp_path)
        assert get.call_count == 12 and get.call_args.args[0] == fetch.URLS[bad]
        assert (tmp_path / bad).read_bytes() == bad.encode()


@pytest.mark.parametrize("status", [200, 206])
def test_resume(tmp_path: Path, status: int) -> None:
    """传输过早结束后，服务器可能从断点续传，也可能返回完整文件。两种都核对全文件指纹。"""
    target = tmp_path / "matrix.h5"
    first = io.BytesIO(b"abc")
    first.length = 3
    second = io.BytesIO(b"def" if status == 206 else b"abcdef")
    second.status = status
    second.headers = {"Content-Range": "bytes 3-5/6"}
    with patch.object(downloads, "urlopen", side_effect=[first, second]) as get:
        downloads.download(
            "https://example.org/data", target, hashlib.sha256(b"abcdef").hexdigest(), attempts=2
        )
        request = get.call_args.args[0]
        assert isinstance(request, Request) and request.headers["Range"] == "bytes=3-"
    assert target.read_bytes() == b"abcdef"


def test_wrong_offset(tmp_path: Path) -> None:
    """续传起点不对时立即停止，不拼接两段响应，也不覆盖已有文件。"""
    target = tmp_path / "matrix.h5"
    target.write_bytes(b"before")
    first, second = io.BytesIO(b"abc"), io.BytesIO(b"ef")
    first.length = 3
    second.status = 206
    second.headers = {"Content-Range": "bytes 4-5/6"}
    with (
        patch.object(downloads, "urlopen", side_effect=[first, second]),
        pytest.raises(ValueError, match="续传位置"),
    ):
        downloads.download(
            "https://example.org/data", target, hashlib.sha256(b"abcdef").hexdigest(), attempts=2
        )
    assert target.read_bytes() == b"before"
    assert (tmp_path / "matrix.h5.part").read_bytes() == b"abc"


def _matrix(path: Path, ids: list[str], *, early: bool) -> None:
    """每库两个有克隆编号的细胞和四个无编号细胞。早晚文库末尾的标记列数不同。"""
    genes = ["a", "b", "c", "d", "CellTag.UTR", "GFP.CDS"]
    if not early:
        genes.append("FoxA1.HNF4a")
    values = np.array([[1, 3, 0, 2], [3, 1, 4, 0], *np.eye(4, dtype=int)])
    matrix = csr_array(np.pad(values, ((0, 0), (0, len(genes) - 4)), constant_values=100))
    with h5py.File(path, "w") as data:
        table = data.create_group("matrix")
        table["barcodes"] = np.asarray([f"{x}-1" for x in ids], dtype="S")
        table.create_group("features")["id"] = np.asarray(genes, dtype="S")
        table["shape"] = matrix.shape[::-1]
        table["data"] = matrix.data
        table["indices"] = matrix.indices
        table["indptr"] = matrix.indptr


@pytest.fixture
def raw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """用同一短条码跨文库重复、错序注释、未分类和未匹配记录检验连接键。"""
    folder = tmp_path / "raw"
    folder.mkdir()
    monkeypatch.setattr(expression, "GENE_COUNT", 3)
    monkeypatch.setattr(expression, "COMPONENTS", 2)
    monkeypatch.setattr(
        prepare,
        "LIBRARIES",
        {lib: (sample, tail, 2) for lib, (sample, tail, _) in prepare.LIBRARIES.items()},
    )
    kinds = [
        "Mono",
        "Neutro",
        "Baso/Eos",
        "Ery/Meg",
        "Lym",
        "pDC",
        "Ccr7_DC",
        "MPP",
        "MPP/GMP",
        "MEP",
        "Mast",
    ]
    annotations = {"d2_5-atac-OTHER-1": 0}
    with (folder / fetch.CLONES).open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "clone.id",
                "cell.bc",
                "day",
                "assay",
                "cell_type2",
                "fate",
                "fate_pct",
                "clone.size (RNA)",
            ]
        )
        writer.writerow(["01", "d2_5-atac-OTHER-1", "d2", "atac", "Mono", "excluded", 1, 100])
        for i, (library, (sample, tail, _)) in enumerate(prepare.LIBRARIES.items()):
            ids = [f"T{i}", f"B{i}", "SAME", "UNTAGGED", "MISSING", "OTHER"]
            _matrix(folder / fetch.MATRICES[library], ids, early=i == 0)
            for j, barcode in enumerate(ids):
                cell = f"{sample}-rna-{barcode}-{tail}"
                if j == 4:
                    continue
                code = 0 if (i, j) == (3, 1) else (i + j) % len(kinds)
                annotations[cell] = -1 if j == 5 else code
                if j < 2:
                    kind = kinds[code] if code != 2 else "Baso/Eos/Mast"
                    if i == 1 and j == 1:
                        kind = "uns"
                    writer.writerow(
                        [f"0{j + 1}", cell, sample[:2], "rna", kind, "excluded", 1, 100]
                    )
        writer.writerow(["03", "d5r1-rna-NO_GEO-1", "d5", "rna", "uns", "excluded", 1, 100])
    with h5py.File(folder / fetch.ANNOTATIONS, "w") as data:
        obs = data.create_group("obs")
        obs["_index"] = np.array(list(annotations)[::-1], dtype="S")
        obs.create_group("__categories")["cell_type2"] = np.array(kinds, dtype="S")
        obs["cell_type2"] = list(annotations.values())[::-1]
    monkeypatch.setattr(
        fetch, "SHA256", {p.name: downloads.fingerprint(p) for p in folder.iterdir()}
    )
    return folder


def test_study(raw: Path) -> None:
    """读回全部字段和实际试卷，核对两份各四库、单批次、两道题的筛法与缺失类型。"""
    prepare.prepare(raw.parent)
    study = load_study(raw.parent / "culture/study.toml")
    cells = study.cells
    assert len(cells.cell) == 54 and cells.features.shape == (54, 2)
    with np.load(raw.parent / "culture/data/features_early.npz") as early:
        np.testing.assert_array_equal(early["cell"], cells.cell)
        assert early["values"].shape == cells.features.shape
    assert set(cells.columns) == {"library", "culture", "batch", "mature_min2", "known_min2"}
    assert set(cells.columns[study.batch]) == {"LSK"}
    assert set(cells.columns[study.library]) == set(prepare.LIBRARIES)
    assert list(cells.columns["culture"]) == [""] * 6 + ["d5r1"] * 24 + ["d5r2"] * 24
    assert list(cells.clone[:6]) == ["01", "02", "", "", "", ""]
    assert list(cells.type[6:12]) == ["Neutro", "uns", "Ery/Meg", "Lym", "", ""]
    assert cells.type[12] == "Baso/Eos/Mast"
    assert cells.type[-4] == "Baso/Eos/Mast"
    assert not cells.columns["known_min2"][:6].any()
    assert set(cells.clone[cells.columns["mature_min2"] == "2+"]) == {"01"}
    assert set(cells.clone[cells.columns["known_min2"] == "2+"]) == {"01", "02"}
    main, expanded = [make_bench(study, q) for q in study.questions]
    assert set(main.outcomes["outcome"]) == {
        "Mono",
        "Neutro",
        "Baso/Eos/Mast",
        "Ery/Meg",
        "Lym",
        "pDC",
        "Ccr7_DC",
    }
    assert set(expanded.outcomes["outcome"]) - set(main.outcomes["outcome"]) == {
        "MPP",
        "MPP/GMP",
        "MEP",
    }
    assert set(main.observations) == {"clone", "x1", "x2"}
    assert list(main.observations["clone"]) == ["01", "02"]


@pytest.mark.parametrize("name", [fetch.CLONES, fetch.ANNOTATIONS, *fetch.MATRICES.values()])
def test_check_before_reading(raw: Path, name: str) -> None:
    """每个原文件都必须通过指纹核验，损坏后不应进入制表。"""
    (raw / name).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare.prepare(raw.parent)
    assert not (raw.parent / "culture").exists()


def test_wrong_library(raw: Path) -> None:
    """只换培养份或只换尾号都应失败，不能按最大重合数自动改配。"""
    clones = prepare.read_clones(raw / fetch.CLONES)
    for library in ["d5_2", "d5_5"]:
        with h5py.File(raw / fetch.MATRICES[library]) as data:
            ids = data["matrix/barcodes"].asstr()[:].tolist()
        with pytest.raises(ValueError, match="重合数"):
            prepare.align("d5_1", ids, clones, {})
    with pytest.raises(ValueError, match="重复"):
        prepare.align("d5_1", ["T1-1", "T1-1"], clones, {})
    with pytest.raises(ValueError, match="类型"):
        prepare.align("d5_1", ["T1-1", "B1-1"], clones, {"d5r1-rna-T1-1": "Lym"})


@pytest.mark.parametrize(("library", "row"), [("d2_5", 0), ("d5_1", 6)])
@pytest.mark.parametrize("early_only", [False, True])
def test_no_leakage(raw: Path, library: str, row: int, early_only: bool) -> None:
    """带条码细胞的表达只能改变自身投影，外源转录本和结局汇总不参与建坐标。"""
    cells, genes = prepare.read_cells(raw)
    assert genes == 4
    before = prepare.coordinates(raw, cells, genes, early_only=early_only)
    first = next(prepare.read_expression(raw, genes))
    np.testing.assert_allclose(first.toarray()[0], np.log1p(np.array([1, 3, 0, 2]) * 10000 / 6))
    with h5py.File(raw / fetch.MATRICES[library], "r+") as data:
        data["matrix/data"][0] = 8000
    changed = prepare.coordinates(raw, cells, genes, early_only=early_only)
    np.testing.assert_array_equal(np.delete(before, row, axis=0), np.delete(changed, row, axis=0))
    assert not np.allclose(before[row], changed[row])
    with h5py.File(raw / fetch.MATRICES["d2_5"], "r+") as data:
        data["matrix/data"][3] = 9000
    np.testing.assert_array_equal(
        changed, prepare.coordinates(raw, cells, genes, early_only=early_only)
    )
    path = raw / fetch.CLONES
    clones = prepare.read_clones(path)
    path.write_text(path.read_text().replace("excluded,1,100", "Mono,89,500"))
    assert prepare.read_clones(path) == clones


def test_early_coordinates(raw: Path) -> None:
    """只改晚期无编号细胞的表达。它应影响正式坐标，但不能改变早期对照中任何早期细胞的特征。"""
    cells, genes = prepare.read_cells(raw)
    both = prepare.coordinates(raw, cells, genes)
    early = prepare.coordinates(raw, cells, genes, early_only=True)
    with h5py.File(raw / fetch.MATRICES["d5_1"], "r+") as data:
        # 每库第三个细胞没有克隆编号，原先只表达第一个基因，改为只表达第二个。
        table = data["matrix"]
        table["indices"][table["indptr"][2]] = 1
    changed = prepare.coordinates(raw, cells, genes)
    changed_early = prepare.coordinates(raw, cells, genes, early_only=True)
    assert not np.allclose(both[:6], changed[:6])
    np.testing.assert_array_equal(early[:6], changed_early[:6])


def test_gene_order(raw: Path) -> None:
    """即便文件本身通过指纹验证，基因列序改变也不能把不同基因的表达拼在一起。"""
    name = fetch.MATRICES["d5_8"]
    with h5py.File(raw / name, "r+") as data:
        data["matrix/features/id"][:2] = [b"b", b"a"]
    fetch.SHA256[name] = downloads.fingerprint(raw / name)
    with pytest.raises(ValueError, match="列序"):
        prepare.read_cells(raw)


def test_ambiguous_tail(raw: Path) -> None:
    """两份培养的同尾号恰好都与一批条码吻合时，按重合数无法辨认来源，必须停止。"""
    clones = prepare.read_clones(raw / fetch.CLONES)
    clones["d5r2", "1"] = clones["d5r1", "1"]
    with pytest.raises(ValueError, match="其他文库最多 2"):
        prepare.align("d5_1", ["T1-1", "B1-1"], clones, {})


def test_matching_annotations_cannot_fill_tagged_uns(raw: Path) -> None:
    """给带条码的未分类细胞换上明确注释，克隆表的 uns 和带条码身份仍需保留。"""
    annotations = prepare.read_annotations(raw / fetch.ANNOTATIONS)
    annotations["d5r1-rna-B1-1"] = "Mono"
    cells = prepare.align(
        "d5_1", ["T1-1", "B1-1"], prepare.read_clones(raw / fetch.CLONES), annotations
    )
    assert (cells[1].kind, cells[1].clone) == ("uns", "02")
