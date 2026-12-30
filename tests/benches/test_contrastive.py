"""检查 LARRY 抽样顺序、对比学习的训练边界和按折恢复。默认 CI 没有 torch，跳过网络实训。"""

import gzip

import numpy as np
import pytest

from benches import contrastive as model


def test_order(tmp_path):
    """已知结局按克隆名排列，无结局和同一克隆的细胞按表中出现顺序排列。"""
    table = tmp_path / "cells.csv.gz"
    with gzip.open(table, "wt") as stream:
        stream.write(
            "clone,cell,day\nz,c,2.0\na,q,2.0\ny,b,2.0\nz,b,2.0\na,p,2.0\ny,d,2.0\na,r,4.0\n"
        )
    xs, extra = model.order(
        table, ["a"], [np.array([[1], [2]])], [np.array([[3], [4]]), np.array([[5], [6]])]
    )
    np.testing.assert_array_equal(xs, [[[2], [1]]])
    np.testing.assert_array_equal(extra, [[[6], [5]], [[3], [4]]])


def test_fold(monkeypatch, tmp_path):
    """替身按克隆编号核对每次训练的标签与细胞，并使最后一个候选胜出。"""
    xs = [np.array([[i]]) for i in range(30)]
    z = np.eye(30)
    extra = [np.array([[31], [32]])]
    calls = []
    held = np.flatnonzero(np.random.default_rng(0).permutation(30) % 5 == 0)

    def train(rows, labels, sisters, test, param, seed):
        """只在指定候选下返回零误差，记录内外层抽样。"""
        fit = [row.item() for row in rows]
        check = [row.item() for row in test]
        assert not set(fit).intersection(held)
        assert not set(fit).intersection(check)
        np.testing.assert_array_equal(labels, z[fit])
        np.testing.assert_array_equal(sisters, extra)
        calls.append((len(rows), param, seed))
        return z[check] if param == (1.0, 40) else 1 - z[check]

    monkeypatch.setattr(model, "train", train)
    result = model.fold(xs, z, extra, tmp_path, 0, 0)
    np.testing.assert_array_equal(result, z[held])
    assert calls[:18] == [(16, p, 0) for p in model.GRID for _ in range(3)]
    assert calls[18:] == [(24, (1.0, 40), seed) for seed in range(3)]
    np.testing.assert_array_equal(model.fold(xs, z, extra, tmp_path, 0, 0), result)
    assert len(calls) == 21
    # 只有一行的旧文件能被 NumPy 广播到整折，续跑时必须拒绝。
    np.save(tmp_path / "fold-0-0.npy", result[:1])
    with pytest.raises(ValueError, match="外层折"):
        model.fold(xs, z, extra, tmp_path, 0, 0)


def test_reference(tmp_path):
    """即使缓存的损失没有改动，也应从预测本身查出分差不一致。"""
    ids = np.arange(10)
    z = np.eye(2)[ids % 2]
    f = np.stack([z] * 5)
    path = tmp_path / "predictions.npz"
    np.savez(path, ids=ids, Z=z, A=f, B=f, C=f, E=f, A_loss=np.zeros(10))
    ref = {k: {"estimate": 0, "low": 0, "high": 0} for k in "ABC"}
    model.reference(path, ids, z, ref)
    np.savez(path, ids=ids, Z=z, A=1 - f, B=f, C=f, E=f, A_loss=np.zeros(10))
    with pytest.raises(ValueError, match="E - A"):
        model.reference(path, ids, z, ref)


def test_network():
    """有 torch 时用一个批次在 CPU 训练，检查变长输入和种子复现。"""
    pytest.importorskip("torch")
    rng = np.random.default_rng(17)
    xs = [rng.normal(size=(1 + i % 2, 3)) for i in range(128)]
    z = np.eye(2)[np.arange(128) % 2]
    args = (xs, z, [], xs[:3], (0.1, 2), 0)
    f = model.train(*args)
    np.testing.assert_array_equal(f, model.train(*args))
    np.testing.assert_allclose(f.sum(1), 1, atol=1e-6)
