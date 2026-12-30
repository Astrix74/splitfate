"""在克隆和采样日固定边际下分解异孔不一致率，并用条件随机分配检验额外差异。"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from benches.cohort import Cohort
from benches.contrasts import band
from benches.frozen import study_pair
from benches.reliability import disagreement, draw_weights, total_variation_scale
from splitfate import Study


def day_counts(study: Study, c: Cohort) -> np.ndarray:
    """按原克隆顺序恢复每日两孔的计数，必须和正式入选记录逐个相符。"""
    q = next(v for v in study.questions if v.key == "fate")
    cells = study.cells
    x = np.zeros((len(c.ids), len(q.fate_days), 2, len(c.classes)), dtype=int)
    lookup = {v: i for i, v in enumerate(c.ids)}
    for i in np.flatnonzero(np.isin(cells.day, q.fate_days) & np.isin(cells.type, c.classes)):
        if cells.clone[i] in lookup:
            g = lookup[cells.clone[i]]
            day = q.fate_days.index(cells.day[i])
            b = c.branches.index(cells.columns[q.branch][i])
            x[g, day, b, c.classes.index(cells.type[i])] += 1
    if not c.paired.all() or not np.array_equal(x.sum(1), c.counts):
        raise ValueError("分日计数和评估名单或原始记录不符。")
    return x


def conditional(x: np.ndarray) -> np.ndarray:
    """按跨日独立与同日无放回的区别，算出重新分孔的不一致率期望。"""
    if (
        x.ndim != 4
        or x.dtype.kind not in "iu"
        or x.shape[2] != 2
        or (x < 0).any()
        or not x.any(axis=(1, 3)).all()
    ):
        raise ValueError("每个克隆须有两孔非负整数记录。")
    n = x.sum(3)
    total = n.sum(2)
    p = x.sum(2) / np.maximum(total, 1)[:, :, None]
    weight = n / n.sum(1, keepdims=True)
    result = np.zeros(len(x))
    for a in range(x.shape[1]):
        for b in range(x.shape[1]):
            delta = disagreement(p[:, a], p[:, b])
            if a == b:
                delta *= total[:, a] / np.maximum(total[:, a] - 1, 1)
            result += weight[:, a, 0] * weight[:, b, 1] * delta
    return result


def _rates(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """取观测组成、孔规模、实际异孔不一致率和标准化数量后所需的孔内项。"""
    counts = x.sum(1)
    sizes = counts.sum(2)
    p = counts / sizes[:, :, None]
    cross = disagreement(p[:, 0], p[:, 1])
    flat = p.reshape(-1, p.shape[-1])
    within = disagreement(flat, flat).reshape(-1, 2) * sizes / np.maximum(1, sizes - 1)
    return p.mean(1), sizes, cross, cross - within.mean(1)


def randomize(x: np.ndarray, draws: int = 19999, comparisons: int = 3) -> dict[str, Any]:
    """对每个克隆每天从合并记录取定数到第一孔，第二孔取余，按模拟次序累加。"""
    expect = conditional(x)
    _, sizes, cross, _ = _rates(x)
    rng = np.random.default_rng(20261230)
    simulated = np.zeros(draws)
    for i, row in enumerate(x):
        colors = row.sum(1)
        left = np.zeros((draws, x.shape[-1]), dtype=int)
        for counts, k in zip(colors, row[:, 0].sum(1), strict=True):
            if k == counts.sum():
                left += counts
            elif k > 0:
                left += rng.multivariate_hypergeometric(counts, k, size=draws)
        right = colors.sum(0) - left
        simulated += (1 - (left * right).sum(1) / sizes[i].prod() - expect[i]) / len(x)
    observed = float((cross - expect).mean())
    exceed = int((abs(simulated) >= abs(observed) - 1e-12).sum())
    p = (exceed + 1) / (draws + 1)
    return {
        "draws": draws,
        "exceed": exceed,
        "p": p,
        "adjusted": min(1.0, p * comparisons),
        "mcse": float(np.sqrt(p * (1 - p) / draws)),
        "observed": observed,
        "null_mean": float(simulated.mean()),
        "null_sd": float(simulated.std(ddof=1)),
    }


def decompose(x: np.ndarray, draws: int = 19999, comparisons: int = 3) -> dict[str, Any]:
    """将同孔配对效应拆成日期组成项和额外部分，再比较孔等量的反事实。"""
    expect = conditional(x)
    z, sizes, d, inner = _rates(x)
    pooled = conditional(x.sum(1, keepdims=True))
    w = draw_weights(len(x), 0)
    t = total_variation_scale(z, w)
    keep = t > 0
    t = np.where(keep, t, 1)
    small = sizes.min(1)
    stats = {"n": len(x), "T": float(t[0]), "randomization": randomize(x, draws, comparisons)}
    terms = {
        "pool": d - pooled,
        "leftover": d - expect,
        "day": expect - pooled,
        "small_arm": (small - 1) / (2 * small - 1) * inner,
    }
    results = {}
    for key, term in terms.items():
        delta = w @ term / t
        results[key] = delta
        stats[key] = {
            **band(delta, keep, comparisons),
            "above": int((term > 1e-12).sum()),
            "below": int((term < -1e-12).sum()),
            "ties": int((abs(term) <= 1e-12).sum()),
        }
    error = float(np.max(abs(results["leftover"] + results["day"] - results["pool"])))
    if error > 1e-10:
        raise ValueError("日期分解不符。")
    eligible = small >= 2
    count = int(eligible.sum())
    stats["max_error"] = error
    stats["balanced_two"] = {"n": count}
    if count >= 20 and (z[eligible].sum(0) > 0).sum() >= 2:
        wb = draw_weights(count, 0)
        tb = total_variation_scale(z[eligible], wb)
        stats["balanced_two"].update(
            band(wb @ inner[eligible] / 3 / np.where(tb > 0, tb, 1), tb > 0, comparisons)
        )
    return stats


def main() -> None:
    """只打开发研究已计分的两支结局，核对原分差再留存探索性结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["larry", "celltag", "strack"])
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    study, c, _ = study_pair(args.name, args.folder)
    result = decompose(day_counts(study, c.take(c.paired)))
    ref = json.loads(args.original.read_text())["pooling"]["pairing"]
    for key in ("estimate", "low", "high", "family_low", "family_high"):
        if abs(result["pool"][key] - ref[key]) > 1e-10:
            raise ValueError("按日复原的差值与原估计不符。")
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "exchange.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
