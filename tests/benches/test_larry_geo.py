"""GEO 备用入口的合成验证，只允许复原不依赖成熟进度的类别题。"""

import csv
import gzip
import tomllib
from pathlib import Path

import numpy as np
import pytest

from benches.downloads import fingerprint
from benches.larry import fetch, geo, prepare


def test_geo_categories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """四个原件都核过后，以浮点日期取正确的第 2 天，禁造拟时序列。"""
    raw = tmp_path / "geo"
    raw.mkdir()
    for name in geo.SHA256:
        (raw / name).write_bytes(b"test")
    rows = [
        {
            "Library": "a",
            "Cell barcode": str(i),
            "Time point": day,
            "Starting population": "H",
            "Well": str(i),
            "Cell type annotation": "A",
        }
        for i, day in enumerate(["2.0", "2", "4"])
    ]
    clones = ["", "one", "one"]
    monkeypatch.setattr(geo, "SHA256", {k: fingerprint(raw / k) for k in geo.SHA256})
    monkeypatch.setattr(prepare, "read_metadata", lambda _: rows)
    monkeypatch.setattr(prepare, "clone_ids", lambda *args, **kwargs: clones)

    def build(
        raw_path: Path, data: Path, ids: np.ndarray, early: np.ndarray, untagged: np.ndarray
    ) -> None:
        """小样只核对输入权限，全矩阵运算沿用另一组测试。"""
        assert early.tolist() == [True, True, False] and untagged.tolist() == [True, False, False]
        assert raw_path == raw and ids.tolist() == ["a:0", "a:1", "a:2"]
        for name in ("features", "features_day2"):
            np.savez(data / (name + ".npz"), cell=ids, values=np.eye(3))

    monkeypatch.setattr(prepare, "culture_coordinates", build)
    mini = tmp_path / "mini"
    ids = prepare.write_cells(mini, rows, clones, population=["H"] * 3, well=["0", "1", "2"])
    build(raw, mini, ids, np.array([True, True, False]), np.array([True, False, False]))
    monkeypatch.setattr(geo, "CELL_SHA", fingerprint(mini / "cells.csv.gz"))
    monkeypatch.setattr(geo, "features", {f.name: fingerprint(f) for f in mini.glob("*.npz")})
    output = tmp_path / "new"
    geo.prepare_geo(raw, output)
    with gzip.open(output / "culture/data/cells.csv.gz", "rt") as file:
        header = next(csv.reader(file))
    assert "maturity" not in header
    assert header[-2:] == ["population", "well"]
    cfg = tomllib.loads((output / "culture/study.toml").read_text())
    assert [q["key"] for q in cfg["questions"]] == ["fate", "fate_day6", "myeloid", "myeloid_day6"]
    monkeypatch.setattr(geo, "CELL_SHA", "0" * 64)
    with pytest.raises(ValueError, match="细胞"):
        geo.prepare_geo(raw, tmp_path / "bad")


def test_geo_seal(tmp_path: Path) -> None:
    """四个压缩包各自绑定 GEO 指纹，缺失或不同须在读入前停止。"""
    assert set(geo.SHA256) == {fetch.METADATA, fetch.EXPRESSION, fetch.CLONES, fetch.GENES}
    for name in geo.SHA256:
        (tmp_path / name).write_text("changed")
    with pytest.raises(ValueError, match="指纹"):
        geo.prepare_geo(tmp_path, tmp_path / "data")
    assert not (tmp_path / "data").exists()
