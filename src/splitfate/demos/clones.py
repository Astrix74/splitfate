"""模拟两孔的克隆谱系，写出两份最优答卷，再用高斯求积计算不依赖抽样的标准答案。"""

import csv
import gzip
from collections.abc import Mapping
from io import StringIO
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.special import roots_hermitenorm, softmax  # type: ignore[import-untyped]

from ..types import Array, Language

_TYPES = ("A", "B", "C")
_CENTERS = np.array([(4, 4), (-4, 4), (0, 7)])
# 每个孔用这个浓度从祖先的三类概率抽一次比例，浓度越低，两孔的差异越大。
_CONCENTRATION = 8
# 注入环境差异时，第一孔偏向 A，第二孔偏向 B，其余概率仍由祖先决定。
_PREFERENCE = 0.25
_PREFERRED = np.array([[1, 0, 0], [0, 1, 0]])
# 直接对标准正态分布求积，权重除以正态密度的归一化因子。
_NODES, _WEIGHTS = roots_hermitenorm(512)
_WEIGHTS /= _WEIGHTS.sum()


def _probabilities(x: Array, h: Array) -> Array:
    """根据祖先的表达和隐藏状态计算三类概率，抽样和求积共用这一条命运规则。"""
    a, b = 2.5 * x + 2 * h, -2.5 * x + 2 * h
    return np.asarray(softmax(np.stack((a, b, np.zeros_like(a)), axis=-1), axis=-1))


def _seen_only(x: Array) -> Array:
    """给定早期表达，对看不到的隐藏状态取平均，得到只看表达时的最优预测。"""
    probabilities = _probabilities(x[:, None], _NODES)
    return np.asarray(np.einsum("ijk,j->ik", probabilities, _WEIGHTS))


def exact_scores() -> Mapping[str, float]:
    """对两种独立的正态量积分，返回总体比例、起点上限、只看表达的得分及两项拆分。"""
    full = _probabilities(_NODES[:, None], _NODES)
    seen = np.einsum("ijk,j->ik", full, _WEIGHTS)
    marginal = np.einsum("ij,i->j", seen, _WEIGHTS)
    total = 1 - (marginal**2).sum()
    # 最优预测能解释的变异，是条件概率在总体中的方差之和。
    ceiling = np.einsum("ijk,i,j->", (full - marginal) ** 2, _WEIGHTS, _WEIGHTS) / total
    score = np.einsum("ij,i->", (seen - marginal) ** 2, _WEIGHTS) / total
    # 同孔的两次抽样共享一次狄利克雷抽签，孔间变异占未决定部分的 1/(浓度+1)。
    between = (1 - ceiling) / (_CONCENTRATION + 1)
    return {
        **dict(zip(_TYPES, map(float, marginal), strict=True)),
        "ceiling": float(ceiling),
        "seen_only": float(score),
        "within": float(_CONCENTRATION * between),
        "between": float(between),
    }


def _late_cells(
    rng: np.random.Generator, probabilities: Array, groups: int, environment: bool
) -> tuple[Array, Array, Array]:
    """带条码的祖先各进两个孔，无条码的各进一个孔。先按孔抽比例，再逐细胞抽命运。"""
    parents = np.r_[np.arange(groups), np.arange(len(probabilities))]
    wells = np.r_[np.repeat([1, 2], groups), rng.integers(1, 3, size=2 * groups)]
    p = probabilities[parents]
    if environment:
        p = (1 - _PREFERENCE) * p + _PREFERENCE * _PREFERRED[wells - 1]

    # 每行的三份独立伽马变量归一化后服从该行的狄利克雷分布。
    gamma = rng.standard_gamma(_CONCENTRATION * p)
    portions = gamma / gamma.sum(axis=1, keepdims=True)
    rows = np.repeat(np.arange(len(parents)), 1 + rng.poisson(3, size=len(parents)))
    cutoffs = portions.cumsum(axis=1)[rows, :2]
    fates = (rng.random((len(rows), 1)) >= cutoffs).sum(axis=1)
    return parents[rows], wells[rows], fates


def _write_forecast(path: Path, clones: Array, predictions: Array) -> None:
    """每个条码写一行概率。注入撞车时，同名祖先的预测等权合并，不看它们的结局。"""
    names, index, counts = np.unique(clones, return_inverse=True, return_counts=True)
    sums = np.zeros((len(names), len(_TYPES)))
    np.add.at(sums, index, predictions)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["group", *_TYPES])
        for name, row in zip(names, sums / counts[:, None], strict=True):
            writer.writerow([name, *row])


def _configuration(seed: int, lang: Language, immature: str) -> str:
    """用所选语言说明研究和题目。真正的祖先只留在谱系表里供核对，不交给判卷程序。"""
    if lang == "zh":
        name = "模拟克隆"
        same = "同一个条码标记同一个祖先，它的后代分到两个孔里。"
        title = "第 6 天的成熟类型"
        question = "只看第 2 天的基因表达，能预测后代会变成 A、B、C 中的哪一类吗？"
        shared = "两孔共享祖先的表达和隐藏状态，分孔后各自独立生长。"
    else:
        name = "Simulated clones"
        same = "A barcode identifies one ancestor whose descendants are split between two wells."
        title = "Mature cell type on day 6"
        question = "Can day 2 gene expression predict whether descendants become A, B or C?"
        shared = (
            "Both wells share the starting expression and hidden state, then grow independently."
        )
    return f'''name = "{name}"
same_start = "{same}"
cells = "cells.csv.gz"
features = "features.npz"
coordinates = "fixed"
library = "library"
batch = "batch"
seed = {seed}

[[questions]]
key = "fate"
name = "{title}"
question = "{question}"
shared = "{shared}"
start_days = [2]
fate_days = [6]
branch = "well"
drop = ["{immature}"]
strata = ["start_cells"]
'''


def _write_cells(
    path: Path,
    cells: Array,
    order: Array,
    parent: Array,
    early: Array,
    types: Array,
    wells: Array,
    barcode: Array,
) -> None:
    """按抽取的行序写出细胞编号、谱系和批次，保留真实祖先供核对模拟故障。"""
    table = StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["cell", "clone", "day", "type", "well", "batch", "library", "ancestor"])
    for cell, row in zip(cells, order, strict=True):
        ancestor = int(parent[row]) + 1
        batch = 1 + (ancestor - 1) % 2
        offset = row - len(early)
        day = 2 if offset < 0 else 6
        label = "" if offset < 0 else types[offset]
        well = "" if offset < 0 else wells[offset]
        library = f"b{batch}d2" if offset < 0 else f"b{batch}d6w{well}"
        writer.writerow([cell, barcode[row], day, label, well, batch, library, ancestor])
    # 固定压缩头时间戳，同一种子在不同目录也能生成相同指纹。
    (path / "cells.csv.gz").write_bytes(gzip.compress(table.getvalue().encode(), mtime=0))


def write_study(
    folder: str | Path,
    seed: int,
    lang: Language = "zh",
    groups: int = 1500,
    fault: Literal["shift", "collisions", "environment"] | None = None,
) -> Path:
    """生成一项能直接读入的模拟研究和两份参考答卷。可单独注入晚期错行、条码撞车或孔间偏好。"""
    if groups < 1:
        raise ValueError("请至少生成一个克隆。Generate at least one clone.")
    if fault not in (None, "shift", "collisions", "environment"):
        raise ValueError("未知的模拟故障。Unknown simulation fault.")
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    # 特征用单精度保存以缩小样例。两份答卷使用文件里能读到的同一个 x。
    x = rng.standard_normal(3 * groups).astype(np.float32).astype(float)
    hidden = rng.standard_normal(len(x))
    probabilities = _probabilities(x, hidden)
    early = np.repeat(np.arange(groups), 1 + rng.poisson(1, size=groups))
    early = np.r_[early, np.arange(groups, len(x))]
    environment = fault == "environment"
    late, wells, fates = _late_cells(rng, probabilities, groups, environment)
    parent = np.r_[early, late]

    # 晚期细胞沿直线走向各自的中心，走过的比例独立于命运，未成熟者只参加建图。
    progress = rng.uniform(0.3, 1, size=len(late))
    immature = "未分化" if lang == "zh" else "Undifferentiated"
    types = np.where(progress < 0.7, immature, np.array(_TYPES)[fates])
    values = rng.normal(0, 0.3, size=(len(parent), 10))
    values[: len(early), 0] = x[early]
    values[len(early) :, 0] += x[late] * (1 - progress)
    values[len(early) :, :2] += progress[:, None] * _CENTERS[fates]

    # 条码另用一条随机数流，使撞车只改变条码，祖先、后代、特征和行序都能与原样本对照。
    codes: Array = np.arange(groups)
    if fault == "collisions":
        codes = rng.spawn(1)[0].integers(3 * groups, size=groups)
    clones = np.array([f"g{i + 1:04d}" for i in codes])
    barcode = np.r_[clones, np.full(2 * groups, "")][parent]
    order = rng.permutation(len(parent))
    if fault == "shift":
        rows = order[order >= len(early)]
        barcode[rows] = np.roll(barcode[rows], 1)

    cells = np.arange(1, len(parent) + 1).astype(str)
    _write_cells(path, cells, order, parent, early, types, wells, barcode)
    np.savez_compressed(path / "features.npz", cell=cells, values=values[order].astype(np.float32))

    full, seen = probabilities[:groups], _seen_only(x[:groups])
    if environment:
        # 两孔在计分时等权。答卷只能提前知道两种偏好，不能看实际抽出的比例。
        bias = _PREFERENCE * _PREFERRED.mean(axis=0)
        full = (1 - _PREFERENCE) * full + bias
        seen = (1 - _PREFERENCE) * seen + bias
    _write_forecast(path / "full_start.csv", clones, full)
    _write_forecast(path / "seen_only.csv", clones, seen)
    config = path / "study.toml"
    config.write_text(_configuration(seed, lang, immature), encoding="utf-8")
    return config
