"""从公开固定预测复算两篇 LARRY 论文的指标，不训练模型或修改项目成绩。"""

import argparse
import io
import json
import subprocess
import tomllib
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score

# 论文中的参照来自留出克隆平滑，不是独立分孔的上限。
PREDICTIONS = {
    "FateID": "FateID_predictions",
    "PBA": "PBA_predictions",
    "WOT": "WOT_predictions",
    "Smoothed": "smoothed_groundtruth_from_heldout",
}
_ARCHIVE = "https://raw.githubusercontent.com/scDiffEq/LARRY-dataset"
_TOLERANCE = 1e-12


def config() -> dict[str, Any]:
    """读取版本、预期样本数、摘要参照与文件指纹，复算时不执行配置文本。"""
    with Path(__file__).with_suffix(".toml").open("rb") as stream:
        return tomllib.load(stream)


def _verify(name: str, raw: bytes, expected: str) -> None:
    """拒绝未经核对的文件，防止错用其他版本的掩码或答案。"""
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"{name} 的 SHA-256 与公开快照不符")


def fetch(directory: Path, settings: dict[str, Any]) -> None:
    """只在用户显式下载时访问公开存档。已有文件只读核对，不自动覆盖。"""
    directory.mkdir(exist_ok=True, parents=True)
    for key, expected in settings["sha256"].items():
        target = directory / Path(key).name
        if target.exists():
            _verify(key, target.read_bytes(), expected)
            continue
        raw = subprocess.check_output(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--max-time",
                "45",
                "--max-filesize",
                "5000000",
                "--retry",
                "1",
                f"{_ARCHIVE}/{settings['revision']}/{key}",
            ]
        )
        _verify(key, raw, expected)
        with target.open("xb") as stream:
            stream.write(raw)


def read_inputs(directory: Path, settings: dict[str, Any]) -> dict[str, np.ndarray]:
    """先验校验每份本地输入，确认分母所需的两列身份后才允许使用。"""
    data = {}
    names = []
    for key, expected in settings["sha256"].items():
        source = directory / Path(key).name
        raw = source.read_bytes()
        _verify(key, raw, expected)
        if source.name == "FINAL_fate_names.txt":
            names = raw.decode("utf-8").split()
        else:
            data[source.stem] = np.load(io.BytesIO(raw), allow_pickle=False)
    if len(names) != 10 or names[5:7] != ["Neutrophil", "Monocyte"]:
        raise ValueError("Neutrophil 和 Monocyte 列未按原文排列")
    return data


def align(
    data: dict[str, np.ndarray], expected_cells: int
) -> tuple[dict[str, int], np.ndarray, dict[str, np.ndarray]]:
    """按全表、第 2 天、路线内三个索引范围筛选，并让四份预测共用同一批测试细胞。"""
    days = data["timepoints"]
    trajectory = data["neutrophil_monocyte_trajectory_mask"]
    early = data["early_cells"]
    reserved = data["heldout_mask"]
    matrix = data["clonal_fate_matrix"]
    if days.ndim != 1 or not np.isfinite(days).all():
        raise ValueError("时间表应为有限数值向量")
    if any(mask.ndim != 1 or mask.dtype != bool for mask in (trajectory, early, reserved)):
        raise ValueError("论文掩码应为布尔向量")
    if trajectory.shape != days.shape:
        raise ValueError("路线掩码必须覆盖全表")
    day2 = days == 2
    if len(early) != day2.sum() or matrix.shape != (len(early), 10):
        raise ValueError("早期标记和结局矩阵必须按第 2 天细胞排列")
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("结局矩阵必须有限且非负")
    # route 把路线内的行号映回第 2 天行号。预测按路线内顺序，后代数按第 2 天顺序。
    route = np.flatnonzero(trajectory[day2])
    if len(reserved) != len(route):
        raise ValueError("留出掩码必须按第 2 天的路线内细胞排列")
    pair = matrix[route, 5:7]
    total = pair.sum(axis=1)
    before_fate = early[route] & ~reserved
    keep = before_fate & (total > 0)
    if keep.sum() != expected_cells:
        raise ValueError(f"论文测试集应有 {expected_cells} 个细胞，实际为 {keep.sum()}")
    share = pair[keep, 0] / total[keep]
    scores = {}
    for method, field in PREDICTIONS.items():
        values = data[field]
        if values.shape != keep.shape:
            raise ValueError(f"{method} 预测与路线内细胞未对齐")
        selected = values[keep]
        if not np.isfinite(selected).all() or np.ptp(selected) == 0:
            raise ValueError(f"{method} 测试预测缺失或无变异")
        scores[method] = selected
    counts = {
        "all_cells": len(days),
        "day2": len(early),
        "trajectory_day2": len(route),
        "early": int(early[route].sum()),
        "outside_heldout": int(before_fate.sum()),
        "test": len(share),
        "positive": int((share > 0.5).sum()),
        "exactly_half": int((share == 0.5).sum()),
    }
    return counts, share, scores


def metrics(share: np.ndarray, values: np.ndarray) -> dict[str, float | int]:
    """枚举正负对并直接计算中心化相关系数，再与两套通用统计函数交叉核对。"""
    positive = share > 0.5
    if positive.all() or not positive.any():
        raise ValueError("AUROC 需要正负两类")
    x = share - np.mean(share)
    y = values - np.mean(values)
    r = float((x @ y) / np.sqrt((x @ x) * (y @ y)))
    differences = values[positive, None] - values[None, ~positive]
    tied = int((differences == 0).sum())
    auc = (int((differences > 0).sum()) + tied / 2) / differences.size
    delta = max(
        abs(r - float(pearsonr(share, values)[0])), abs(auc - roc_auc_score(positive, values))
    )
    if not np.isfinite([r, auc, delta]).all() or delta > _TOLERANCE:
        raise ValueError("独立复算与统计函数结果不一致")
    return {
        "pearson": r,
        "auroc": auc,
        "pairs": differences.size,
        "tied_pairs": tied,
        "max_algorithm_delta": delta,
    }


def compare(scores: dict[str, dict[str, float]], settings: dict[str, Any]) -> dict[str, Any]:
    """保留每条原文和作者笔记本数值、复算差及各自判定，不以某一来源掩盖另一来源。"""
    check = {}
    for source, limit in (("article", 0.0005), ("notebook", _TOLERANCE)):
        check[source] = {}
        for method, pair in settings[source].items():
            result = {}
            for key, reference in zip(("pearson", "auroc"), pair, strict=True):
                difference = scores[method][key] - reference
                result[key] = {
                    "reference": reference,
                    "difference": difference,
                    "within_tolerance": abs(difference) <= limit,
                }
            check[source][method] = result
    check["weinreb"] = {
        "methods_below_0.26": all(
            scores[key]["pearson"] < 0.26 for key in ("PBA", "WOT", "FateID")
        ),
        "reference_0.5": round(scores["Smoothed"]["pearson"], 1) == 0.5,
    }
    return check


def main() -> None:
    """将下载和离线复核分开，标准输出仅保留来源、计数和汇总结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "score"])
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    settings = config()
    if args.action == "fetch":
        fetch(args.data, settings)
        return
    counts, target, predictions = align(
        read_inputs(args.data, settings), settings["expected_cells"]
    )
    scores = {key: metrics(target, values) for key, values in predictions.items()}
    result = {
        "protocol": "P335-1",
        "unit": "day-2 cell",
        "revision": settings["revision"],
        "sha256": settings["sha256"],
        "counts": counts,
        "scores": scores,
        "checks": compare(scores, settings),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
