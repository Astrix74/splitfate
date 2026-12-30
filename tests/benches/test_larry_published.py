"""用合成数组核对论文复算的行序、指标、文件保护与全部参照。"""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from benches.larry import published


def _synthetic() -> dict[str, np.ndarray]:
    """在四重筛选的不同位置放入干扰行，供检查错误的掩码交接。"""
    # 全表的第 2 天行是 0、2、3、4、5、7、8、9，路线内去掉 2。
    # 4 不在早期，7 属于对半留出区，5 没有两类后代，最后留下 0、3、8、9。
    cells = {
        "timepoints": np.array([2, 4, 2, 2, 2, 2, 6, 2, 2, 2]),
        "neutrophil_monocyte_trajectory_mask": np.arange(10) != 2,
        "early_cells": np.arange(8) != 3,
        "heldout_mask": np.arange(7) == 4,
    }
    matrix = np.zeros((8, 10))
    matrix[:, 5:7] = [[0, 2], [3, 0], [1, 1], [5, 0], [0, 0], [0, 9], [2, 1], [3, 0]]
    cells["clonal_fate_matrix"] = matrix
    for i, key in enumerate(published.PREDICTIONS.values()):
        cells[key] = np.array([0.1, 0.5, 0.3, 0.8, 0.0, 0.5, 0.9]) - 0.01 * i
    return cells


def test_published_alignment() -> None:
    """验证每次筛选的独立计数、分母与四份答卷的对齐方式。"""
    data = _synthetic()
    counts, target, scores = published.align(data, 4)
    assert counts == {
        "all_cells": 10,
        "day2": 8,
        "trajectory_day2": 7,
        "early": 6,
        "outside_heldout": 5,
        "test": 4,
        "positive": 2,
        "exactly_half": 1,
    }
    np.testing.assert_allclose(target, [0, 0.5, 2 / 3, 1])
    assert set(scores) == {"FateID", "WOT", "PBA", "Smoothed"}
    for i, key in enumerate(published.PREDICTIONS):
        np.testing.assert_allclose(scores[key], np.array([0.1, 0.5, 0.5, 0.9]) - 0.01 * i)


def test_published_threshold_and_ties() -> None:
    """一正类与两个负类比较，其中一次打平，AUROC 应为四分之三。"""
    result = published.metrics(np.array([0.0, 0.5, 1.0]), np.array([0.0, 1.0, 1.0]))
    assert result["pearson"] == pytest.approx(np.sqrt(3) / 2)
    assert result["auroc"] == 0.75
    assert result["tied_pairs"] == 1 and result["pairs"] == 2
    assert result["max_algorithm_delta"] < 1e-12
    with pytest.raises(ValueError):
        published.metrics(np.array([0.0, 0.5]), np.array([1.0, 0.0]))


def test_published_invalid() -> None:
    """损坏输入、单方掉行、无变异与样本错配均应在报告指标前停止。"""
    for field in _synthetic():
        data = _synthetic()
        data[field] = data[field][1:]
        with pytest.raises(ValueError):
            published.align(data, 4)
    data = _synthetic()
    with pytest.raises(ValueError):
        published.align(data, 3)
    data["heldout_mask"] = data["heldout_mask"].astype(int)
    with pytest.raises(ValueError):
        published.align(data, 4)
    for key, value in (("FateID_predictions", np.nan), ("clonal_fate_matrix", -1)):
        data = _synthetic()
        data[key][0] = value
        with pytest.raises(ValueError):
            published.align(data, 4)
    data = _synthetic()
    data["PBA_predictions"][:] = 0.5
    with pytest.raises(ValueError):
        published.align(data, 4)


def test_published_integrity(tmp_path: Path) -> None:
    """缺失或损坏文件不自动下载或替换，合成标签和预测须按指纹读取。"""
    data = _synthetic()
    config = {"sha256": {}}
    for key, array in data.items():
        path = tmp_path / f"{key}.npy"
        np.save(path, array)
        config["sha256"][path.name] = sha256(path.read_bytes()).hexdigest()
    names = tmp_path / "FINAL_fate_names.txt"
    names.write_text("A B C D E Neutrophil Monocyte F G H")
    config["sha256"][names.name] = sha256(names.read_bytes()).hexdigest()
    checked = published.read_inputs(tmp_path, config)
    for key, array in data.items():
        np.testing.assert_array_equal(checked[key], array)
    names.write_text("A B C D E Monocyte Neutrophil F G H")
    with pytest.raises(ValueError, match="SHA-256"):
        published.read_inputs(tmp_path, config)
    config["sha256"][names.name] = sha256(names.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Neutrophil"):
        published.read_inputs(tmp_path, config)
    with pytest.raises(FileNotFoundError):
        published.read_inputs(tmp_path / "missing", config)


def test_published_references() -> None:
    """论文舍入误差和笔记本全精度差异独立记录，缺失的文献值不能补零。"""
    config = published.config()
    assert len(config["sha256"]) == 10
    assert config["expected_cells"] == 335
    scores = {
        name: {"pearson": pair[0], "auroc": pair[1]} for name, pair in config["notebook"].items()
    }
    check = published.compare(scores, config)
    assert check["notebook"]["Smoothed"]["pearson"]["within_tolerance"]
    assert not check["article"]["Smoothed"]["pearson"]["within_tolerance"]
    assert check["article"]["Smoothed"]["auroc"]["within_tolerance"]
    assert check["article"]["FateID"]["pearson"]["within_tolerance"]
    assert "PBA" not in check["article"]
    assert all(check["weinreb"].values())
    scores["PBA"]["pearson"] = 0.27
    check = published.compare(scores, config)
    assert not check["weinreb"]["methods_below_0.26"]
    assert not check["notebook"]["PBA"]["pearson"]["within_tolerance"]
