"""从命令行导出标准谱系研究，对照原始配置的成绩、逐组预测和失败时的目录内容。"""

import csv
import gzip
import json
import tomllib
from pathlib import Path
from shutil import copyfile
from typing import BinaryIO
from zipfile import ZipFile

import h5py
import numpy as np
import pytest

from methods.common import read_study
from splitfate import load_study, run_study, save
from splitfate.cli.main import main

_DATA = Path(__file__).parent / "data"
_QUICK = Path(__file__).parents[1] / "benches" / "quickstart"
_CONFIG = r"""name = "两孔 \"样例\""
same_start = "同一祖先"
cells = "sample.h5ad"
columns = {clone="clone_id", day="time", type="cell_type"}
features = "X_pca"
coordinates = "early"
folds = 2
seed = 7
repeats = 1
source = "研究\n来源"
license = "CC0"
accepted = {similarity="已核对原表"}

[[questions]]
key = "fate"
name = "类型"
question = "会变成哪一类？"
shared = "分孔前一起培养"
start_days = [2]
fate_days = [4]
branch = "well"
keep = ["甲", "乙"]
strata = ["extra", "start_cells"]
"""


def _scores(config: Path, folder: Path) -> dict[str, bytes]:
    """只排除必然改变的输入文件指纹，按字节比较全部汇总数字和每道题逐组答卷。"""
    report = run_study(load_study(config), learning_curve=False)
    assert report.questions
    save(report, folder)
    data = json.loads((folder / "study.json").read_bytes())
    del data["inputs"]
    scores = {path.name: path.read_bytes() for path in folder.glob("groups-*.csv")}
    scores["study.json"] = json.dumps(data, allow_nan=False).encode()
    return scores


def _export(config: Path, target: Path) -> Path:
    """读回标准文件，核对所有用户设置和未参与体检或判卷的列是否按约定处理。"""
    assert main(["export", str(config), "--out", str(target)]) == 0
    output = target / "study.toml"
    expected = tomllib.loads(config.read_text(encoding="utf-8"))
    for key in ("columns", "days", "missing"):
        expected.pop(key, None)
    expected["cells"] = "cells.csv.gz"
    if "features" in expected:
        expected["features"] = "features.npz"
    assert tomllib.loads(output.read_text(encoding="utf-8")) == expected
    original = load_study(config).cells
    restored = load_study(output).cells
    for key in ("cell", "clone", "day", "type", "features"):
        np.testing.assert_array_equal(getattr(restored, key), getattr(original, key))
    with gzip.open(target / "cells.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        names = dict.fromkeys(("cell", "clone", "day", "type", *original.columns))
        assert next(csv.reader(stream)) == list(names)
    for key, data in original.columns.items():
        np.testing.assert_array_equal(restored.columns[key], data)
    return output


@pytest.mark.parametrize("version", ["0.10.9", "0.14.0", "mapped"])
def test_anndata(tmp_path: Path, version: str) -> None:
    """两份真实 AnnData 样例和额外的文字日期、缺失标记都走同一个导出和打分入口。"""
    source = "0.14.0" if version == "mapped" else version
    path = tmp_path / "sample.h5ad"
    copyfile(_DATA / f"anndata-{source}.h5ad", path)
    config = tmp_path / "study.toml"
    text = _CONFIG
    if version == "mapped":
        with h5py.File(path, "r+") as file:
            del file["obs/time"], file["obs/clone_id"], file["obs/cell_type"]
            file["obs/time"] = [b"day 2"] * 2 + [b"late"] * 5
            file["obs/clone_id"] = [b"01", b"02", b"01", b"01", b"02", b"02", b"NA"]
            file["obs/cell_type"] = ["?", "?", "甲", "甲", "乙", "乙", "乙"]
        text = 'days = {"day 2"=2, late=4}\nmissing = ["NA", "?"]\n' + text
    config.write_text(text, encoding="utf-8")
    target = tmp_path / "nested" / "standard"
    output = _export(config, target)
    states, ids, names, _ = read_study(output, "fate")
    assert states.n_start == 2 and ids == ["a", "b"] and names == ["乙", "甲"]
    assert _scores(config, tmp_path / "before") == _scores(output, tmp_path / "after")
    copied = tmp_path / "second"
    copied.mkdir()
    _export(config, copied)
    assert {p.name for p in target.iterdir()} == {"study.toml", "cells.csv.gz", "features.npz"}
    for file in target.iterdir():
        assert file.read_bytes() == (copied / file.name).read_bytes()
    # 连续两次导出可能发生在同一秒，单独检查两种压缩头都没写入当前时间。
    assert (target / "cells.csv.gz").read_bytes()[4:8] == bytes(4)
    with ZipFile(target / "features.npz") as archive:
        assert all(item.date_time == (1980, 1, 1, 0, 0, 0) for item in archive.infolist())


def test_csv(tmp_path: Path) -> None:
    """同一份 CSV 包含文库、批次、筛选、分层和条件对照。只写引用列，已有目录保留其他内容。"""
    for name in ("cells.csv.gz", "features.npz"):
        copyfile(_QUICK / name, tmp_path / name)
    config = tmp_path / "custom.toml"
    text = (_QUICK / "study.toml").read_text(encoding="utf-8")
    config.write_text(
        "folds = 2\nrepeats = 1\n"
        + text.replace('["start_cells"]', '["day", "type", "start_cells"]')
        + """
[[questions]]
key = "pair"
name = "两孔"
question = "条件有差异吗？"
shared = "同一祖先"
branch = "well"
repeat = "library"
fate_days = [6]
""",
        encoding="utf-8",
    )
    target = tmp_path / "existing"
    target.mkdir()
    (target / "keep").write_text("untouched")
    output = _export(config, target)
    assert (target / "keep").read_text() == "untouched"
    assert _scores(config, tmp_path / "before") == _scores(output, tmp_path / "after")


def test_conflicting_column(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """原始 day 同时用作分层且与换算后的日期不同时，拒绝把不同列写成同一列。"""
    path = tmp_path / "sample.h5ad"
    copyfile(_DATA / "anndata-0.14.0.h5ad", path)
    with h5py.File(path, "r+") as file:
        file["obs/day"] = [b"D2"] * 2 + [b"D4"] * 5
    config = tmp_path / "study.toml"
    config.write_text(_CONFIG.replace('"extra"', '"day"'), encoding="utf-8")
    target = tmp_path / "standard"
    assert main(["export", str(config), "--out", str(target)]) == 2
    assert "附加列 day" in capsys.readouterr().err
    assert not target.exists() or not list(target.iterdir())


def test_without_features(tmp_path: Path) -> None:
    """无特征的普通 CSV 也能换算列、日期和缺失值。只算上限的类型题和数值题都能读回。"""
    config = tmp_path / "study.toml"
    config.write_text(
        """name = "两孔"
same_start = "同一祖先"
cells = "plain.csv"
columns = {clone="id", day="time", type="kind"}
days = {late=4.125}
missing = ["?"]
[[questions]]
key = "type"
name = "类型"
question = "哪一类？"
shared = "一起培养"
branch = "well"
fate_days = [4.125]
[[questions]]
key = "num"
name = "时间"
question = "多久？"
shared = "一起培养"
branch = "well"
fate_days = [4.125]
outcome = "time_taken"
unit = "h"
""",
        encoding="utf-8",
    )
    (tmp_path / "plain.csv").write_text(
        'cell,id,time,kind,well,time_taken,ignored\n"a,1",01,late,A,a,1.20001,x\n'
        "b,01,late,B,b,2,x\nc,02,late,B,a,3,x\nd,02,late,B,b,4,x\ne,?,late,?,,,x\n"
    )
    target = tmp_path / "standard"
    output = _export(config, target)
    assert {p.name for p in target.iterdir()} == {"study.toml", "cells.csv.gz"}
    assert _scores(config, tmp_path / "before") == _scores(output, tmp_path / "after")


@pytest.mark.parametrize("name", ["study.toml", "cells.csv.gz", "features.npz"])
def test_no_overwrite(tmp_path: Path, name: str, capsys: pytest.CaptureFixture[str]) -> None:
    """每个目标名都是独占的，任一个已存在就不能留下另外两个文件。"""
    target = tmp_path / name
    target.write_bytes(b"original")
    for lang in ("zh", "en"):
        assert (
            main(["export", str(_QUICK / "study.toml"), "--out", str(tmp_path), "--lang", lang])
            == 2
        )
        error = capsys.readouterr().err
        assert name in error and "--out" in error
        assert list(tmp_path.iterdir()) == [target] and target.read_bytes() == b"original"


@pytest.mark.parametrize("publish", [False, True])
def test_failed_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, publish: bool) -> None:
    """模拟特征写了一半磁盘满，以及提交最后一份文件时遇到其他进程抢先写入。"""
    original = Path.open

    def create(target: Path, mode: str = "r", *args: object, **kwargs: object):
        """在数据已经就位后，让新配置恰好与另一个进程的输出重名。"""
        if target.name == "study.toml" and mode == "xb":
            assert (tmp_path / "cells.csv.gz").exists()
            assert (tmp_path / "features.npz").exists()
            target.write_bytes(b"other")
        return original(target, mode, *args, **kwargs)

    def fail(stream: BinaryIO, **kwargs: object) -> None:
        """写入不完整的压缩文件，迫使导出撤回之前的输出。"""
        stream.write(b"partial")
        raise OSError("disk full")

    if publish:
        monkeypatch.setattr(Path, "open", create)
    else:
        monkeypatch.setattr(np, "savez_compressed", fail)
    assert main(["export", str(_QUICK / "study.toml"), "--out", str(tmp_path)]) == 2
    expected = {"study.toml": b"other"} if publish else {}
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == expected
