"""离线核对真实 AnnData 小样例、早期编码，以及文件内各级引用的读取边界。"""

from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import h5py
import numpy as np
import pytest

from splitfate import InputError, load_study
from splitfate.cli.main import main
from splitfate.data.h5ad import open_h5ad
from splitfate.types import InputFile

_DATA = Path(__file__).parents[1] / "data"
_CONFIG = """name = "两孔"
same_start = "同一祖先"
cells = "sample.h5ad"
columns = {clone="clone_id", day="time", type="cell_type"}
features = "X_pca"
coordinates = "early"

[[questions]]
key = "fate"
name = "类型"
question = "会变成哪一类？"
shared = "分孔前一起培养"
start_days = [2]
fate_days = [4]
branch = "well"
"""


def _study(folder: Path, version: str = "0.14.0") -> tuple[Path, Path]:
    """复制真实文件以便隔离地改变单个节点。样例的两对后代分别留在两个孔里。"""
    path = folder / "sample.h5ad"
    config = folder / "study.toml"
    copyfile(_DATA / f"anndata-{version}.h5ad", path)
    config.write_text(_CONFIG, encoding="utf-8")
    return path, config


@pytest.mark.parametrize("version", ["0.10.9", "0.14.0"])
def test_anndata_files(tmp_path: Path, version: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """两版的具名索引、分类缺失、可空整数与布尔值一致。新版另含可空字符串。"""
    path, config = _study(tmp_path, version)
    original = Path.read_bytes
    expected = InputFile(path.name, sha256(path.read_bytes()).hexdigest(), 7)

    def guard(file: Path) -> bytes:
        """计算指纹不能向操作系统一次索取整个文件。"""
        assert file.suffix != ".h5ad"
        return original(file)

    monkeypatch.setattr(Path, "read_bytes", guard)
    study = load_study(config)
    assert study.inputs == (expected,)
    assert study.coordinates == "early"
    cells = study.cells
    assert cells.cell.tolist() == list("abcdefg")
    assert cells.clone.tolist() == ["01", "02", "01", "01", "02", "02", ""]
    assert cells.day.tolist() == [2, 2, 4, 4, 4, 4, 4]
    assert cells.type.tolist() == ["", "", "甲", "甲", "乙", "乙", "乙"]
    assert cells.columns["well"].tolist() == ["", "", "False", "True", "False", "True", "False"]
    np.testing.assert_array_equal(cells.features, np.arange(14).reshape(7, 2))
    with open_h5ad(path) as obs:
        assert obs.index == "barcode"
        assert obs.column("extra").tolist() == [1, None, 3, 4, 5, 6, 7]
        if version == "0.14.0":
            assert obs.column("notes").tolist() == ["a", None, "c", "d", "e", "f", "g"]


@pytest.mark.parametrize("compound", [False, True])
def test_old_layout(tmp_path: Path, compound: bool) -> None:
    """早期表的分类标签单独存在 __categories 或 uns，复合表按字段提取，保留首列行名。"""
    path, config = _study(tmp_path)
    table = np.array(
        [(b"01", 0, 2, b"", b""), (b"02", 0, 4, b"A", b"a"), (b"03", -1, 4, b"B", b"b")],
        dtype=[
            ("index", "S2"),
            ("clone_id", "i1"),
            ("time", "i4"),
            ("cell_type", "S1"),
            ("well", "S1"),
        ],
    )
    with h5py.File(path, "w") as file:
        if compound:
            file["obs"] = table
            file["uns/clone_id_categories"] = [b"007"]
        else:
            for key in table.dtype.names:
                file[f"obs/{key}"] = table[key]
            file["obs/__categories/clone_id"] = [b"007"]
        file["obsm/X_pca"] = np.ones((3, 2))
    cells = load_study(config).cells
    assert cells.cell.tolist() == ["01", "02", "03"]
    assert cells.clone.tolist() == ["007", "007", ""]
    assert cells.type.tolist() == ["", "A", "B"]


def test_unused_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """判卷不读未引用列，也不打开表达矩阵。列清单只看坐标维度，不能拉取矩阵。"""
    path, config = _study(tmp_path)
    with h5py.File(path, "r+") as file:
        file["X"] = np.eye(7)
        file["obs/unused"] = np.eye(7)
        file["obsm/unused"] = np.ones((7, 3))
    read = h5py.Dataset.__getitem__

    def guard(dataset: h5py.Dataset, *args: object, **kwargs: object) -> object:
        """在读取数组时检查实际发出的请求。"""
        assert dataset.name not in ("/X", "/obs/unused", "/obsm/unused")
        return read(dataset, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", guard)
    assert load_study(config).cells.columns.keys() == {"well"}
    with open_h5ad(path) as obs:
        assert obs.embeddings()["unused"] == (7, 3)


@pytest.mark.parametrize(
    "node",
    [
        "obs",
        "obs/barcode",
        "obs/clone_id",
        "obs/clone_id/codes",
        "obs/time/mask",
        "obsm",
        "obsm/X_pca",
    ],
)
def test_external_link(tmp_path: Path, node: str) -> None:
    """即便链接出现在索引、掩码或中间一级，也要在打开所指文件之前报错。"""
    path, config = _study(tmp_path)
    with h5py.File(path, "r+") as file:
        del file[node]
        file[node] = h5py.ExternalLink(str(tmp_path / "outside.h5"), "/data")
    with pytest.raises(InputError) as error:
        load_study(config)
    assert "外部链接" in error.value.zh and "external links" in error.value.en
    assert node in str(error.value) and str(tmp_path) not in str(error.value)
    assert main(["init", str(path)]) == 2


@pytest.mark.parametrize("kind", ["external", "virtual", "soft"])
def test_indirect_storage(tmp_path: Path, kind: str) -> None:
    """外部存储、虚拟数据集和能绕到外部文件的软链接都不能当作本地数组读。"""
    path, config = _study(tmp_path)
    outside = str(tmp_path / "elsewhere")
    with h5py.File(path, "r+") as file:
        del file["obsm/X_pca"]
        if kind == "external":
            file.create_dataset("obsm/X_pca", (7, 2), "f", external=[(outside, 0, 56)])
        elif kind == "virtual":
            layout = h5py.VirtualLayout((7, 2), dtype="f")
            layout[:] = h5py.VirtualSource(outside, "/data", shape=(7, 2))
            file.create_virtual_dataset("obsm/X_pca", layout)
        else:
            file["other"] = h5py.ExternalLink(outside, "/data")
            file["obsm/X_pca"] = h5py.SoftLink("/other/values")
    with pytest.raises(InputError) as error:
        load_study(config)
    assert "外部存储" in error.value.zh and "virtual datasets" in error.value.en
    assert "X_pca" in str(error.value) and outside not in str(error.value)


@pytest.mark.parametrize("encoding", ["csr_matrix", "csc_matrix", "dataframe", "vector", "tensor"])
def test_reject_non_matrix(tmp_path: Path, encoding: str) -> None:
    """只列出也只接收二维稠密坐标。显式选择其他编码时给出需要的格式。"""
    path, config = _study(tmp_path)
    with h5py.File(path, "r+") as file:
        if encoding in ("vector", "tensor"):
            file["obsm/bad"] = np.zeros(7 if encoding == "vector" else (7, 2, 1))
        else:
            file.create_group("obsm/bad").attrs["encoding-type"] = encoding
    with open_h5ad(path) as obs:
        assert obs.embeddings() == {"X_pca": (7, 2)}
    config.write_text(_CONFIG.replace("X_pca", "bad"))
    with pytest.raises(InputError) as error:
        load_study(config)
    assert "稠密" in error.value.zh and "dense" in error.value.en and "obsm/bad" in str(error.value)


@pytest.mark.parametrize(
    "problem",
    [
        "non-hdf5",
        "truncated",
        "index",
        "invalid-code",
        "negative-code",
        "length",
        "mask",
        "missing",
        "nonfinite",
        "shape",
    ],
)
def test_damaged(tmp_path: Path, problem: str, capsys: pytest.CaptureFixture[str]) -> None:
    """结构或内容损坏时，命令行只打印带文件名的双语诊断之一，不能泄露目录或堆栈。"""
    path, config = _study(tmp_path)
    if problem in ("non-hdf5", "truncated"):
        path.write_bytes(b"bad" if problem == "non-hdf5" else path.read_bytes()[:128])
    elif problem == "missing":
        config.write_text(_CONFIG.replace("X_pca", "unknown"))
    else:
        with h5py.File(path, "r+") as file:
            if problem == "index":
                file["obs"].attrs["_index"] = "not_found"
            elif problem.endswith("code"):
                file["obs/clone_id/codes"][0] = 2 if problem == "invalid-code" else -2
            elif problem in ("length", "mask"):
                key = "obs/barcode" if problem == "length" else "obs/time/mask"
                del file[key]
                file[key] = np.ones(3, dtype=bool)
            elif problem == "nonfinite":
                file["obsm/X_pca"][1, 0] = np.inf
            else:
                del file["obsm/X_pca"]
                file["obsm/X_pca"] = np.zeros((3, 2))
    for lang in ("zh", "en"):
        assert main(["check", str(config), "--lang", lang]) == 2
        error = capsys.readouterr().err
        assert path.name in error and str(tmp_path) not in error and "Traceback" not in error
        assert ("请" in error) == (lang == "zh")
        if problem == "missing":
            assert "unknown" in error and "X_pca" in error
        if problem.endswith("code"):
            assert "obs/clone_id" in error
        if problem == "mask":
            assert "obs/time" in error
