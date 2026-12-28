"""用不等大的成对克隆手算培养差异，核对位置对照、分类比例和不同种子的上限。"""

import numpy as np
import pytest

from benches.fatemap import diagnostics, states
from splitfate import Array


def example() -> diagnostics.Pairs:
    """两克隆分别在两份培养中有 3 和 1、1 和 2 个细胞，另有单侧和无编号细胞。"""
    clones = np.array(list("xxxxyyyz") + [""])
    cultures = np.array(list("AAABABBAA"))
    return diagnostics.pairs(clones, cultures)


def test_proportions() -> None:
    """同一克隆先求本培养的频率，再按克隆平均。另报按细胞计算的频率，两者不能混淆。"""
    paired = example()
    result = diagnostics.composition(paired, np.array(list("aabbbaacc")))
    assert result["pairs"] == 2
    assert result["classes"] == ["a", "b"]
    assert result["total_variation"] == pytest.approx(1 / 6)
    assert result["composition"]["a"]["clone_shares"] == pytest.approx([1 / 3, 1 / 2])
    assert result["composition"]["a"]["cell_shares"] == pytest.approx([1 / 2, 2 / 3])
    assert result["composition"]["a"]["clones_any"] == 2
    assert result["composition"]["a"]["clones_both"] == 0
    assert result["composition"]["b"]["clones_both"] == 1


def test_positions() -> None:
    """两个克隆在同一方向分别相差 2 和 4。对调培养后，均值距离等概率取 1 和 3。"""
    paired = example()
    x = np.array([3, 3, 3, 1, 6, 2, 2, -900, 700])
    values = np.column_stack([0.6 * x, 0.8 * x])
    result = diagnostics.distance(paired, values)
    assert result["observed"] == pytest.approx(3)
    assert result["swap_mean"] == pytest.approx(2, abs=0.04)
    assert result["swap_p95"] == pytest.approx(3)
    assert diagnostics.distance(paired, values) == result
    # 对调所有克隆的培养名不影响距离或随机对照。
    mirrored = diagnostics.pairs(np.array(list("xxxxyyyz") + [""]), np.array(list("BBBABAABB")))
    assert diagnostics.distance(mirrored, values) == result


def test_seeds(monkeypatch: pytest.MonkeyPatch) -> None:
    """额外种子只改变拟合的初始中心。退化为一类的种子没有上限，不用零替代。"""
    called: list[int] = []

    def assigned(features: Array, reference: Array, k: int, seed: int) -> tuple[Array, Array]:
        """种子 1 两份相同，2 和 3 完全错开，4 的成对克隆全落在一类。"""
        called.append(seed)
        labels = {1: "000011101", 2: "000110001", 3: "000110001", 4: "000000001"}
        return np.array([0, 1]), np.array(list(labels[seed]))

    monkeypatch.setattr(states, "assign", assigned)
    result = diagnostics.seed_range(example(), np.zeros((9, 2)), np.arange(9) > 6, 2, 0.25)
    assert called == [1, 2, 3, 4]
    assert result["estimates"] == [0.25, 1.0, -1.0, -1.0, None]
    assert result["min"] == -1 and result["max"] == 1
