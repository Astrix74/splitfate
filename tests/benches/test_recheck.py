"""用可手算的比例和单点改动验证独立复算的对齐、误差与退出状态。"""

import gzip

import numpy as np
import pytest

from benches import recheck


def test_compare(tmp_path, capsys):
    """两孔各提供一个不同类别，不论孔内细胞数多少，等权概率都是一半。"""
    folder = tmp_path / "data"
    folder.mkdir()
    ids = np.array([f"k{i:02}" for i in range(15)])
    with gzip.open(folder / "cells.csv.gz", "wt") as stream:
        stream.write("cell,day,clone,well,type\n")
        for k in ids[::-1]:
            stream.write(f"{k},2.0,{k},,\n")
            stream.write(f"a{k},4.0,{k},left,A\nb{k},4.0,{k},left,A\nc{k},6.0,{k},right,B\n")
    np.savez(folder / "features_day2.npz", cell=ids, values=np.arange(30).reshape(15, 2))
    z = np.full((len(ids), 2), 0.5)
    pred = np.stack([z] * 5)
    path = tmp_path / "predictions.npz"
    args = ["larry", str(tmp_path), str(path), "--splits", "0", "--methods", "A"]
    np.savez(path, ids=ids, Z=z, A=pred)
    assert recheck.main(args) == 0
    assert "A" in capsys.readouterr().out
    pred[0, 7, 1] += 0.01
    np.savez(path, ids=ids, Z=z, A=pred)
    assert recheck.main(args) == 1
    assert "0.01" in capsys.readouterr().out


def test_iep(tmp_path):
    """iEP 从作者表合并重编程状态，拒绝制表中缺失的无结局姐妹。"""
    table = tmp_path / "raw.csv"
    table.write_text(
        "assay,clone_id,day,cell.bc,cell_type\n"
        "RNA,r1_x,D3,a,\nRNA,r1_y,D3,b,\nRNA,r1_y,D3,c,\n"
        "RNA,r1_x,D21,d,reprogrammed\nRNA,r1_x,D21,e,reprogramming\n"
        "RNA,r1_x,D21,f,transition\nATAC,r1_x,D21,g,dead-end\n"
    )
    rep = tmp_path / "r1"
    rep.mkdir()
    np.savez(rep / "early.npz", cell=["a"], clone=["r1_x"], values=[[1, 2]])
    path = rep / "sisters.npz"
    np.savez(path, cell=["b", "c"], clone=["r1_y"] * 2, values=[[1, 2], [2, 3]])
    ids, _, z, extra = recheck.iep(rep, table)
    assert ids == ["r1_x"] and len(extra) == 1
    np.testing.assert_allclose(z, [[0, 2 / 3, 1 / 3]])
    np.savez(path, cell=["b"], clone=["r1_y"], values=[[1, 2]])
    with pytest.raises(ValueError, match="早期"):
        recheck.iep(rep, table)
