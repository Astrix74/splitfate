"""用内存中的下载响应和微型压缩文件，离线核对LARRY 三个实验的下载、谱系表和特征。"""

import csv
import gzip
import hashlib
import io
import tomllib
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import numpy as np
import pytest
from scipy.sparse import csc_array  # type: ignore[import-untyped]

from benches import downloads, expression
from benches.larry import fetch, prepare
from benches.larry.prepare import Array


def test_fetch_default_and_full(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """用文件名作为下载内容，检查默认范围、完整下载和复用已经验过的文件。"""
    names = (
        fetch.METADATA,
        fetch.CLONES,
        fetch.GENES,
        fetch.PSEUDOTIME,
        fetch.VIVO_METADATA,
        fetch.VIVO_CLONES,
        fetch.CYTOKINE_METADATA,
        fetch.CYTOKINE_CLONES,
        fetch.EXPRESSION,
    )
    assert set(fetch.SHA256) == set(names)
    monkeypatch.setattr(fetch, "SHA256", {n: hashlib.sha256(n.encode()).hexdigest() for n in names})
    raw = tmp_path / "raw"
    with patch.object(
        downloads,
        "urlopen",
        side_effect=[URLError("offline"), *[io.BytesIO(n.encode()) for n in names]],
    ) as get:
        fetch.fetch(raw)
        assert {file.name for file in raw.iterdir()} == set(names[:-1])
        fetch.fetch(raw, full=True)
        fetch.fetch(raw, full=True)
    assert [call.args[0] for call in get.call_args_list] == [
        fetch.BASE_URL + n for n in (names[0], *names)
    ]
    assert all((raw / n).read_bytes() == n.encode() for n in names)


def test_hash_mismatch_never_replaces_destination(tmp_path: Path) -> None:
    """本地文件有误时应尝试重新下载，收到错误内容时仍保留原文件。"""
    path = tmp_path / fetch.CLONES
    path.write_bytes(b"old")
    expected = hashlib.sha256(b"correct").hexdigest()
    with (
        patch.object(downloads, "urlopen", return_value=io.BytesIO(b"wrong")),
        pytest.raises(ValueError, match=r"clone_matrix.*SHA-256.*重新下载"),
    ):
        downloads.download(fetch.BASE_URL + path.name, path, expected)
    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]
    with patch.object(downloads, "urlopen", return_value=io.BytesIO(b"correct")):
        downloads.download(fetch.BASE_URL + path.name, path, expected)
    assert path.read_bytes() == b"correct"


def test_download_interrupted_then_restarted(tmp_path: Path) -> None:
    """第一块到达后断网，不能留下正式文件。下次运行从断点续传并校验全部块。"""
    path = tmp_path / fetch.EXPRESSION
    expected = hashlib.sha256(b"first-second").hexdigest()
    with patch.object(downloads, "urlopen") as get:
        response = get.return_value.__enter__.return_value
        response.read.side_effect = [b"first-", URLError("offline")]
        with pytest.raises(OSError, match=r"normed_counts.*网络.*重新运行"):
            downloads.download(fetch.BASE_URL + path.name, path, expected)
        partial = tmp_path / (path.name + ".part")
        assert not path.exists() and partial.read_bytes() == b"first-"
        response.status = 206
        response.headers = {"Content-Range": "bytes 6-11/12"}
        response.read.side_effect = [b"second", b""]
        downloads.download(fetch.BASE_URL + path.name, path, expected)
        assert get.call_args.args[0].headers["Range"] == "bytes=6-"
    assert path.read_bytes() == b"first-second" and not partial.exists()


def test_complete_partial_file(tmp_path: Path) -> None:
    """上次已写完、尚未改名的文件可以离线校验后直接使用。"""
    target = tmp_path / "matrix"
    partial = tmp_path / "matrix.part"
    partial.write_bytes(b"complete")
    with patch.object(downloads, "urlopen") as get:
        downloads.download(
            "https://example.org/data", target, hashlib.sha256(b"complete").hexdigest()
        )
        get.assert_not_called()
    assert target.read_bytes() == b"complete" and not partial.exists()


@pytest.mark.parametrize("valid", [True, False])
def test_range_not_satisfiable(tmp_path: Path, valid: bool) -> None:
    """写完最后一块才断网，续传收到 416，仍靠全文件指纹决定保留还是删除。"""
    target = tmp_path / "matrix"
    target.write_bytes(b"original")
    url = "https://example.org/data"
    expected = hashlib.sha256(b"complete").hexdigest()
    with patch.object(downloads, "urlopen") as get:
        response = get.return_value.__enter__.return_value
        response.read.side_effect = [b"complete" if valid else b"bad-data", URLError("offline")]
        get.side_effect = [get.return_value, HTTPError(url, 416, "Range", {}, None)]
        if valid:
            downloads.download(url, target, expected, attempts=2)
        else:
            with pytest.raises(ValueError, match="SHA-256"):
                downloads.download(url, target, expected, attempts=2)
        assert get.call_args.args[0].headers["Range"] == "bytes=8-"
    assert target.read_bytes() == (b"complete" if valid else b"original")
    assert not (tmp_path / "matrix.part").exists()


def _matrix(path: Path, values: list[list[int]], *, by_column: bool = True) -> None:
    """只写非零坐标，沿用 Matrix Market 从 1 开始的编号。可切换排列顺序，检查稀疏矩阵的列边界。"""
    entries = [
        (i, j, value) for i, row in enumerate(values, 1) for j, value in enumerate(row, 1) if value
    ]
    if by_column:
        entries.sort(key=lambda item: item[1])
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        print("%%MatrixMarket matrix coordinate real general", file=stream)
        print(len(values), len(values[0]), len(entries), file=stream)
        for item in entries:
            print(*item, file=stream)


@pytest.fixture
def raw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """模拟三个实验的原始小文件。移植说明表里 IV 的两行要移到末尾，另有三行同文库同细胞条码。"""
    folder = tmp_path / "raw"
    folder.mkdir()

    def table(name: str, header: str, rows: list[tuple[object, ...]]) -> None:
        """按原站的制表符和列名写入压缩文件。"""
        with gzip.open(folder / name, "wt", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(header.split("|"))
            writer.writerows(rows)

    common = "Library|Cell barcode|Time point|Cell type annotation"
    table(
        fetch.VIVO_METADATA,
        common + "|Recipient mouse|SPRING-x|SPRING-y",
        [
            ("d2B_2", "x", 2, "Prog", "NA", 0, 10),
            ("d2A_1", "x", 2, "Prog", "NA", 1, 11),
            ("d2_1_IV5", "x", 2, "Prog", "NA", 2, 12),
            ("d2_5_IV5", "y", 2, "Prog", "NA", 3, 13),
            ("w1A2_1", "x", 9, "Neu", "A2", 4, 14),
            ("d9_2_IV5", "x", 9, "Ery", "IV5", 5, 15),
            ("w2_B5_2", "x", 16, "DC", "B5", 6, 16),
            ("w2_B5_2", "x", 16, "Mono", "B5", 7, 17),
            ("w2_B5_2", "x", 16, "B", "B5", 8, 18),
        ],
    )
    _matrix(
        folder / fetch.VIVO_CLONES,
        [[1, 0, 0, 0, 1, 0, 0, 0, 0], [0, 1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0, 1, 0]],
    )
    for name in (fetch.VIVO_CLONES, fetch.VIVO_METADATA):
        monkeypatch.setitem(
            fetch.SHA256, name, hashlib.sha256((folder / name).read_bytes()).hexdigest()
        )

    table(
        fetch.CYTOKINE_METADATA,
        common + "|Cytokine condition|SPRING-x|SPRING-y",
        [
            ("d4_M_1", "x", 4, "Neu", "M-csf", 0.25, -1),
            ("d4_M_2", "x", 4, "Mo", "M-csf", 1.25, 2),
            ("d6_G_1", "x", 6, "Neu", "G-csf", 2.25, 3),
        ],
    )
    _matrix(folder / fetch.CYTOKINE_CLONES, [[1, 0, 1], [0, 0, 0]])
    table(
        fetch.METADATA,
        common + "|Well|Starting population",
        [
            ("d2", "a", 2, "Undifferentiated", 0, "+"),
            ("d2", "b", 2, "Monocyte", 0, "-"),
            ("d4", "a", 4, "Undifferentiated", 1, "+"),
            ("d6", "a", 6, "Neutrophil", 2, "+"),
            ("d2", "c", 2, "Undifferentiated", 0, "+"),
            ("d2", "d", 2, "Undifferentiated", 0, "-"),
            ("d2", "e", 2, "Undifferentiated", 0, "-"),
            ("d4", "b", 4, "Neutrophil", 2, "-"),
            ("d6", "b", 6, "Monocyte", 1, "-"),
        ],
    )
    _matrix(folder / fetch.CLONES, [[0, 1], [1, 0], [0, 1], [0, 1]] + [[0, 0]] * 5)
    table(fetch.PSEUDOTIME, "Cell index|pseudotime", [(3, 17), (0, 1), (2, 0)])
    (folder / fetch.GENES).write_bytes(gzip.compress(b"A\nB\nC\nD\n"))
    return folder


def _study(folder: Path, name: str) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """沿用各研究正式配置里的路径读回假数据，检查题目引用的列都存在。"""
    config = tomllib.loads((Path(prepare.__file__).parent / name / "study.toml").read_text())
    with gzip.open(folder / name / config["cells"], "rt", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert config["library"] == "library"
    for q in config["questions"]:
        assert q["branch"] in rows[0]
        assert q.get("outcome", "type") in rows[0]
    return config, rows


@pytest.mark.parametrize("name", [fetch.VIVO_METADATA, fetch.VIVO_CLONES])
def test_transplant_checks_both_files_before_reordering(raw: Path, name: str) -> None:
    """只改 gzip 头中时间戳的一个字节，解压内容完全不变，制表也必须停止。"""
    path = raw / name
    changed = bytearray(path.read_bytes())
    changed[4] ^= 1
    assert gzip.decompress(changed) == gzip.decompress(path.read_bytes())
    path.write_bytes(changed)
    with pytest.raises(ValueError, match=rf"{name}.*SHA-256.*不能修正"):
        prepare.prepare(raw.parent)
    assert not (raw.parent / "transplant").exists()


def test_transplant_reorders_metadata_and_coordinates_together(raw: Path) -> None:
    """核对移位方向、首尾行、未测得条码的空位、批次和重复细胞编号。坐标须跟着说明表一起移动。"""
    prepare.prepare_transplant(raw, raw.parent / "transplant/data")
    config, rows = _study(raw.parent, "transplant")
    (q,) = config["questions"]
    assert (q["key"], q["branch"], q["fate_days"]) == ("day9", "mouse", [9])
    assert q["drop"] == ["Undifferentiated", "Prog"] and "start_days" not in q
    assert [r[config["batch"]] for r in rows] == ["B", "A", "A", "IV", "B", "B", "B", "IV", "IV"]
    assert [r["mouse"] for r in rows] == ["", "", "A2", "IV5", "B5", "B5", "B5", "", ""]
    assert [r["clone"] for r in rows] == ["1", "2", "2", "3", "1", "", "", "3", ""]
    ids = [r["cell"] for r in rows]
    assert ids == [
        "d2B_2:x",
        "d2A_1:x",
        "w1A2_1:x",
        "d9_2_IV5:x",
        "w2_B5_2:x",
        "w2_B5_2:x#2",
        "w2_B5_2:x#3",
        "d2_1_IV5:x",
        "d2_5_IV5:y",
    ]
    with np.load(raw.parent / "transplant" / config["features"], allow_pickle=False) as features:
        np.testing.assert_array_equal(features["cell"], ids)
        x = np.array([0, 1, 4, 5, 6, 7, 8, 2, 3])
        np.testing.assert_array_equal(features["values"], np.column_stack((x, x + 10)))


def test_small_files_cover_all_studies(raw: Path) -> None:
    """只用小文件也应保留三张完整谱系表。进度用原始行号关联，0 与缺测分开，条件内按文库区分重复。"""
    prepare.prepare(raw.parent)
    config, rows = _study(raw.parent, "culture")
    assert config["batch"] == "population"
    assert not (raw.parent / "culture" / config["features"]).exists()
    assert [r["clone"] for r in rows] == ["2", "1", "2", "2", "", "", "", "", ""]
    assert [r["maturity"] for r in rows] == ["1", "", "0", "17", "", "", "", "", ""]
    assert [r["well"] for r in rows[:4]] == ["0", "0", "1", "2"]
    assert [r["population"] for r in rows[:4]] == ["+", "-", "+", "+"]
    assert rows[2]["type"] == "Undifferentiated" and rows[2]["day"] == "4"
    assert rows[3]["type"] == "Neutrophil" and rows[3]["day"] == "6"
    config, rows = _study(raw.parent, "cytokines")
    assert [r["condition"] for r in rows] == ["M-csf", "M-csf", "G-csf"]
    assert [r["clone"] for r in rows] == ["1", "", "1"]
    assert [q["fate_days"] for q in config["questions"]] == [[4], [6]]
    for q in config["questions"]:
        assert q["branch"] == "condition" and q["repeat"] == "library"
        assert "start_days" not in q and q["drop"] == ["Undifferentiated"]
    with np.load(raw.parent / "cytokines" / config["features"], allow_pickle=False) as features:
        np.testing.assert_array_equal(features["cell"], ["d4_M_1:x", "d4_M_2:x", "d6_G_1:x"])
        np.testing.assert_array_equal(features["values"], [[0.25, -1], [1.25, 2], [2.25, 3]])


def test_one_cell_cannot_belong_to_two_clones(raw: Path) -> None:
    """同一个细胞命中多个克隆时不能静默保留最后一个。"""
    _matrix(raw / fetch.CLONES, [[1, 1], [0, 0]])
    with pytest.raises(ValueError, match="多个克隆"):
        prepare.prepare_culture(raw, raw.parent / "culture/data")


def test_incomplete_matrix_rejected_before_writing(raw: Path) -> None:
    """克隆表少一列时保留上次的完整谱系表，不能用错位或不完整的内容覆盖它。"""
    data = raw.parent / "cytokines/data"
    prepare.prepare_cytokines(raw, data)
    before = (data / "cells.csv.gz").read_bytes()
    _matrix(raw / fetch.CYTOKINE_CLONES, [[1, 0], [0, 0]])
    with pytest.raises(ValueError, match="cytokines.*3 行.*2 个细胞"):
        prepare.prepare_cytokines(raw, data)
    assert (data / "cells.csv.gz").read_bytes() == before


@pytest.mark.parametrize("by_column", [True, False])
def test_normalization(raw: Path, by_column: bool) -> None:
    """同一比例的表达量经缩放和取对数后相同。还要保留全零基因和全零细胞的位置。"""
    values = [[3, 0, 1, 0], [9, 0, 3, 0], [0, 0, 0, 0]]
    _matrix(raw / fetch.EXPRESSION, values, by_column=by_column)
    actual = prepare.read_expression(raw, 3).toarray()
    expected = np.log1p([[7500, 0, 2500, 0], [7500, 0, 2500, 0], [0, 0, 0, 0]])
    np.testing.assert_allclose(actual, expected)
    with pytest.raises(ValueError, match="行列数"):
        prepare.read_expression(raw, 4)


def test_gene_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """低表达箱的小方差离群值应排在高表达箱的普通大方差之前，范围外的极大值不能入选。"""
    monkeypatch.setattr(expression, "GENE_COUNT", 3)
    means = np.r_[0.019, np.repeat(np.linspace(0.02, 4, 20), 5), 4.001]
    variances = np.r_[1e6, [1, 2, 3, 4, 10], np.ones(90), [100, 200, 300, 400, 600], 1e6]
    np.testing.assert_array_equal(expression.variable_genes(means, variances), [5, 100, 4])


def test_only_untagged_cells_fit_the_features(monkeypatch: pytest.MonkeyPatch) -> None:
    """前两列在参考行完全相同，首个方向应为正对角线。带标签细胞独有的第三列不能入选。"""
    monkeypatch.setattr(expression, "GENE_COUNT", 2)
    monkeypatch.setattr(expression, "COMPONENTS", 1)
    values = np.array(
        [[1, 1, 0]] * 3 + [[1.2, 1.2, 0], [1.1, 1.1, 7], [2, 2, 1], [0, 0, 2], [8, 0, 8]]
    )
    reference = np.arange(len(values)) < 4
    observed = np.isin(np.arange(len(values)), [4, 5, 6])
    actual = expression.project(expression.select_genes(csc_array(values), reference), observed)
    # 参考均值为 1.05，方差为 0.0075。后两行分别在正负 8 处被截断。
    expected = np.sqrt(2) * np.array([1 / np.sqrt(3), 8, -8])
    np.testing.assert_allclose(actual[observed, 0], expected)
    values[5:] = [1.4, 0.1, 99]
    other = expression.project(expression.select_genes(csc_array(values), reference), observed)
    np.testing.assert_array_equal(actual[4], other[4])


def test_clip_before_fitting_pca(monkeypatch: pytest.MonkeyPatch) -> None:
    """一个参考细胞的标准分为 10。截断后参考均值变为 −2/101，投影时应减去这个新均值。"""
    monkeypatch.setattr(expression, "GENE_COUNT", 1)
    monkeypatch.setattr(expression, "COMPONENTS", 1)
    matrix = csc_array([[1.0]] * 100 + [[2.0], [1.0]])
    reference = np.arange(102) < 101
    actual = expression.project(expression.select_genes(matrix, reference), ~reference)
    np.testing.assert_allclose(actual[~reference], [[-0.1 + 2 / 101]])


def test_culture_questions() -> None:
    """独立核对四道历史题以及按天分开的两道数值题。成熟进度不能再按已分化类型过滤。"""
    path = Path(prepare.__file__).parent / "culture/study.toml"
    questions = tomllib.loads(path.read_text())["questions"]
    assert [q["key"] for q in questions] == [
        "fate",
        "fate_day6",
        "myeloid",
        "myeloid_day6",
        "maturity_day4",
        "maturity_day6",
    ]
    assert [q["fate_days"] for q in questions] == [[4, 6], [6], [4, 6], [6], [4], [6]]
    assert questions[0]["strata"] == ["population", "start_cells"]
    for i, q in enumerate(questions):
        assert q["start_days"] == [2] and q["branch"] == "well"
        if i < 2:
            assert q["drop"] == ["Undifferentiated"]
        elif i < 4:
            assert q["keep"] == ["Neutrophil", "Monocyte"]
        else:
            assert q["outcome"] == "maturity" and "keep" not in q and "drop" not in q


def test_both_coordinate_systems(raw: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """带条码的晚期细胞不能改变其他细胞的坐标。无条码的晚期细胞只能影响正式坐标系。"""
    monkeypatch.setattr(expression, "GENE_COUNT", 3)
    monkeypatch.setattr(expression, "COMPONENTS", 2)
    values = (
        [[3, 1, 0, 0], [0, 2, 1, 0], [1, 0, 2, 0], [0, 0, 1, 1]]
        + np.eye(4, dtype=int).tolist()
        + [[1, 1, 1, 0]]
    )
    data = raw.parent / "culture/data"

    def build() -> tuple[Array, Array]:
        """走完整个培养制表流程，按与配置相同的方式读回两套坐标。"""
        _matrix(raw / fetch.EXPRESSION, values)
        prepare.prepare_culture(raw, data)
        config, rows = _study(raw.parent, "culture")
        outputs = []
        for path in (raw.parent / "culture" / config["features"], data / "features_day2.npz"):
            with np.load(path, allow_pickle=False) as features:
                assert set(features.files) == {"cell", "values"}
                np.testing.assert_array_equal(features["cell"], [r["cell"] for r in rows])
                coords = features["values"]
                assert coords.shape == (len(rows), 2) and np.isfinite(coords).all()
                outputs.append(coords)
        return outputs[0], outputs[1]

    full, early = build()
    first = {path: path.read_bytes() for path in data.iterdir()}
    build()
    assert all(path.read_bytes() == content for path, content in first.items())
    values[2] = [0, 0, 0, 3]
    changed_full, changed_early = build()
    other = np.arange(len(values)) != 2
    for before, after in ((full, changed_full), (early, changed_early)):
        np.testing.assert_array_equal(before[other], after[other])
        assert not np.allclose(before[2], after[2])
    values[8] = [0, 0, 1, 0]
    new_full, new_early = build()
    np.testing.assert_array_equal(changed_early[:-1], new_early[:-1])
    assert not np.allclose(changed_full[:2], new_full[:2])
