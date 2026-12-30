"""用手工 RDS 字节和四个微型表达矩阵核对 STRACK 读表、筛选、坐标与信息隔离。"""

import gzip
import hashlib
import io
import struct
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy.io import mmwrite
from scipy.sparse import coo_array

from benches import downloads, expression
from benches.strack import annotations, fetch, prepare
from splitfate import load_study


def test_strack_fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """只下载指定的四库和一份注释，损坏的输入在读表之前被拦截。"""
    expected = {
        f"GSE266232_{library}_{kind}.gz"
        for library in ("D7-rep1", "D7-rep2", "D14-W1", "D14-W2")
        for kind in ("features.tsv", "matrix.mtx", "barcodes.tsv")
    } | {"GSE266232_D7-D14-D27-timecourse-annot.rds.gz"}
    assert set(fetch.SHA256) == expected
    assert all(len(digest) == 64 for digest in fetch.SHA256.values())
    monkeypatch.setattr(
        fetch, "SHA256", {k: hashlib.sha256(k.encode()).hexdigest() for k in expected}
    )

    def respond(url: str, timeout: int) -> io.BytesIO:
        """模拟一次 GEO 文件响应。"""
        return io.BytesIO(url.split("/")[-1].encode())

    raw = tmp_path / "raw"
    with patch.object(downloads, "urlopen", side_effect=respond) as get:
        fetch.fetch(raw)
        fetch.fetch(raw)
        assert get.call_count == 13
    (raw / fetch.ANNOTATIONS).write_bytes(b"broken")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare.prepare(tmp_path)


def _word(*ints: int) -> bytes:
    """按 R XDR 规则写出 32 位大端整数。"""
    return struct.pack(f">{len(ints)}i", *ints)


def _text(s: str) -> bytes:
    """生成一个 CHARSXP 字符串。"""
    return _word(9, len(s)) + s.encode()


def _strings(*values: str) -> bytes:
    """生成字符串向量。"""
    return _word(16, len(values)) + b"".join(map(_text, values))


def _attributes(**fields: bytes) -> bytes:
    """为因子和数据框写带名称的属性链。"""
    return b"".join(_word(2 | 1024, 1) + _text(k) + v for k, v in fields.items()) + _word(254)


def _rds(path: Path, factor: int = 2, *, names: tuple[str, str] = ("a", "b")) -> None:
    """表前放无关数值列，表后放未知类型，检验跳过数值和及时停止。"""
    header = b"X\n" + _word(3, 0, 0, 5) + b"UTF-8"
    factor_data = _word(13 | 512, 2, factor, -2147483648) + _attributes(
        levels=_strings("rep1", "rep2")
    )
    columns = {"replicate": factor_data, "well": _strings("well1", "well2")}
    table = (
        _word(19 | 512, 2)
        + b"".join(columns.values())
        + _attributes(
            **{
                "class": _strings("data.frame"),
                "names": _strings(*columns),
                "row.names": _strings(*names),
            }
        )
    )
    prior = (
        _word(19 | 512, 1)
        + _strings("skip")
        + _attributes(
            **{
                "class": _strings("data.frame"),
                "names": _strings("other"),
                "row.names": _word(13, 1, 1),
            }
        )
    )
    payload = _word(19, 4, 14, 4) + bytes(32) + prior + table + _word(128)
    path.write_bytes(gzip.compress(gzip.compress(header + payload)))


def test_strack_rds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """因子按 R 的 1 起始编号取值，缺失条码保持空，行名不变。"""
    monkeypatch.setattr(annotations, "SHAPE", (2, 2))
    monkeypatch.setattr(annotations, "FIELDS", ("well", "replicate"))
    path = tmp_path / "data.gz"
    _rds(path)
    assert annotations.read(path) == {
        "cell": ["a", "b"],
        "replicate": ["rep2", ""],
        "well": ["well1", "well2"],
    }


def test_bad_strack_rds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """损坏的因子、重复行名、非目标表和截断记录都不能进入后续步骤。"""
    monkeypatch.setattr(annotations, "SHAPE", (2, 2))
    monkeypatch.setattr(annotations, "FIELDS", ("well", "replicate"))
    path = tmp_path / "data.gz"
    for factor in (0, -1, 3):
        _rds(path, factor)
        with pytest.raises(ValueError, match="因子"):
            annotations.read(path)
    _rds(path, names=("a", "a"))
    with pytest.raises(ValueError, match="重复"):
        annotations.read(path)
    _rds(path)
    monkeypatch.setattr(annotations, "SHAPE", (3, 2))
    with pytest.raises(ValueError, match="128"):
        annotations.read(path)
    path.write_bytes(gzip.compress(gzip.compress(b"X\n" + _word(3, 0))))
    with pytest.raises(ValueError, match="截断"):
        annotations.read(path)


def _sample(
    folder: Path, patcher: pytest.MonkeyPatch, *, reverse: bool = False, change: str = ""
) -> Path:
    """每库两个一轮条码、四个无条码和一个未注释细胞。晚期另有突变和二轮单阳性。"""
    raw = folder / "raw"
    raw.mkdir(parents=True)
    patcher.setattr(expression, "GENE_COUNT", 3)
    patcher.setattr(expression, "COMPONENTS", 2)
    patcher.setattr(prepare, "COUNTS", (4, 8, 4, 2, 8, 2, 2, 2, 2))
    rows = []
    for lib in ("D7-rep1", "D7-rep2", "D14-W1", "D14-W2"):
        early = lib.startswith("D7")
        ids = ["x", "y", "a", "b", "c", "d", "missing", "candidate"]
        if not early:
            ids += ["second", "mutant"]
        for i, code in enumerate(ids):
            if code == "missing":
                continue
            day = lib.split("-")[0]
            row = {
                "cell": lib + "_" + code,
                "orig.ident": lib,
                "larry_sapphire_merged": "X_rep1" if i == 0 else "Y_rep2" if i == 1 else "",
                "larry": "X" if code == "candidate" and change != "channel" else "",
                "larry_sapphire1": "X" if code == "candidate" and change == "channel" else "",
                "larry_sapphire2": "",
                "larry_gfp": "GFP" if code == "second" else "",
                "larry_Cre": "",
                "larry_Flp": "",
                "larry_scarlet": "",
                "timepoint": day,
                "demultiplexing": day + ("-mut" if code == "mutant" else "-WT"),
                "well": "noSplit" if early else "well" + lib[-1],
                "replicate": "rep1" if i == 0 else "rep2",
                "cluster_integrated2": {
                    "x": "Ery",
                    "y": "GMP",
                    "a": "Monocyte",
                    "b": "Neutrophil",
                    "c": "HSC" if early else "Basophil",
                    "d": "MPP" if early else "Mk",
                }.get(code, "GMP"),
            }
            if change == "clone" and code == "y":
                row["larry_sapphire_merged"] = "Y_rep1"
            if change == "absent" and code == "a":
                row["cell"] = lib + "_not-in-matrix"
            rows.append(row)
        matrix = np.zeros((5, len(ids)), dtype=int)
        matrix[:4, :2] = [[2, 0], [2, 3], [0, 2], [1, 1]]
        matrix[:4, 2:6] = np.eye(4, dtype=int)
        matrix[4] = 200
        if change == "tagged" and not early:
            matrix[:4, :2] = matrix[3::-1, :2]
        if change == "untagged" and not early:
            matrix[:4, 2] = [0, 0, 5, 0]
        if change == "ignored":
            matrix[4, :] *= 20
            matrix[:4, 6:] = 43
        if reverse:
            ids.reverse()
            matrix = matrix[:, ::-1]
        if change == "duplicate":
            ids[-1] = ids[0]
        if change == "size":
            matrix = matrix[:, :-1]
        prefix = f"GSE266232_{lib}_"
        with gzip.open(raw / (prefix + "barcodes.tsv.gz"), "wt") as f:
            f.write("\n".join(ids) + "\n")
        with gzip.open(raw / (prefix + "features.tsv.gz"), "wt") as f:
            for gene in ("a", "b", "c", "d"):
                if change == "genes" and lib == "D14-W2" and gene == "a":
                    gene = "other"
                f.write(f"{gene}\t{gene}\tGene Expression\n")
            f.write("tag\ttag\tCustom\n")
        with gzip.open(raw / (prefix + "matrix.mtx.gz"), "wb") as f:
            mmwrite(f, coo_array(matrix))
    if not reverse:
        rows.reverse()
    patcher.setattr(annotations, "read", lambda path: {k: [r[k] for r in rows] for k in rows[0]})
    (raw / fetch.ANNOTATIONS).write_bytes(b"Synthetic annotations")
    patcher.setattr(fetch, "SHA256", {p.name: downloads.fingerprint(p) for p in raw.iterdir()})
    prepare.prepare(folder)
    return folder / "culture"


def test_strack_candidates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """仅留下原始记录或单通道的未指派细胞不能进入坐标和游走图。"""
    for mode in ("raw", "channel"):
        folder = _sample(tmp_path / mode, monkeypatch, change=mode)
        study = load_study(folder / "study.toml")
        assert not any("candidate" in name for name in study.cells.cell)


def test_strack_alignment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """矩阵换列、注释换行和修改排除项后逐文件一致，条码、类型和供体逐行可查。"""
    base = _sample(tmp_path / "base", monkeypatch)
    study = load_study(base / "study.toml")
    cells = study.cells
    assert cells.features.shape == (24, 2)
    assert [q.key for q in study.questions] == ["fate", "fate_all"]
    assert "HSC" not in study.questions[0].keep and "HSC" in study.questions[1].keep
    assert set(cells.columns) == {"batch", "library", "well"}
    for i, name in enumerate(cells.cell):
        lib, code = name.split("_")
        assert code in {"x", "y", "a", "b", "c", "d"}
        assert cells.columns["library"][i] == lib
        assert cells.clone[i] == {"x": "X_rep1", "y": "Y_rep2"}.get(code, "")
        assert cells.columns["batch"][i] == ("rep1" if code == "x" else "rep2")
        if code in "xy":
            assert cells.type[i] == ("GMP" if code == "y" else "Ery")
        assert cells.day[i] == (7 if lib.startswith("D7") else 14)
    for changed in (
        _sample(tmp_path / "shuffled", monkeypatch, reverse=True),
        _sample(tmp_path / "excluded", monkeypatch, change="ignored"),
    ):
        for name in (
            "data/cells.csv.gz",
            "data/features.npz",
            "data/features_early.npz",
            "study.toml",
        ):
            assert (base / name).read_bytes() == (changed / name).read_bytes()


@pytest.mark.parametrize("change", ["absent", "duplicate", "genes", "clone", "size"])
def test_strack_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    """编号缺失、重复、基因错行、矩阵少列或条码与供体不符都应停止。"""
    with pytest.raises(ValueError):
        _sample(tmp_path / "bad", monkeypatch, change=change)


def test_strack_counts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """人数与登记值不符时停止，不能继续写出坐标。"""
    assert prepare.COUNTS == (21753, 4969, 8732, 1612, 898, 1136, 188, 1648, 206)
    folder = _sample(tmp_path / "counts", monkeypatch)
    monkeypatch.setattr(prepare, "COUNTS", (4, 8, 4, 2, 8, 2, 1, 2, 2))
    with pytest.raises(ValueError, match="登记"):
        prepare.prepare(folder.parent)


def test_strack_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """改带条码晚期表达只影响其本身体检投影。改无条码晚期表达不影响早期对照的早期坐标。"""
    base = _sample(tmp_path / "base", monkeypatch)
    cells = load_study(base / "study.toml").cells
    visible = (cells.day == 7) | (cells.clone == "")
    tagged = _sample(tmp_path / "changed", monkeypatch, change="tagged")
    untagged = _sample(tmp_path / "control", monkeypatch, change="untagged")
    for name in ("features.npz", "features_early.npz"):
        with (
            np.load(base / "data" / name) as original,
            np.load(tagged / "data" / name) as changed,
            np.load(untagged / "data" / name) as other,
        ):
            np.testing.assert_array_equal(original["cell"], cells.cell)
            before = original["values"]
            np.testing.assert_array_equal(before[visible], changed["values"][visible])
            assert np.any(before[~visible] != changed["values"][~visible])
            if name == "features_early.npz":
                np.testing.assert_array_equal(
                    before[cells.day == 7], other["values"][cells.day == 7]
                )
            else:
                assert np.any(before[cells.day == 7] != other["values"][cells.day == 7])
