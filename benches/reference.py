"""只从两支比例和已锁定预测重建经验孔参照，检验两种参照是否改变相对位置。"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from benches.contrasts import band
from benches.frozen import study_pair
from benches.reliability import disagreement, draw_weights, residuals, total_variation_scale


def empirical(p: np.ndarray, f: np.ndarray, comparisons: int = 6) -> dict[str, Any]:
    """以平方误差枚举各类，独立核对交叉乘积和异孔预测之间的差值。"""
    n, loss = residuals(p, f)
    x, y = p[:, 0], p[:, 1]
    eye = np.eye(x.shape[1])
    forward = ((eye[None, :, :] - x[:, None, :]) ** 2).sum(2)
    reverse = ((eye[None, :, :] - y[:, None, :]) ** 2).sum(2)
    direct = (forward * y + reverse * x).sum(1) / 2
    d = disagreement(x, y)
    extra = 0.5 * ((x - y) ** 2).sum(1)
    check = float(np.max(abs(d + extra - direct)))
    if check > 1e-10:
        raise ValueError("经验孔参照不能从标签分解还原。")
    z = p.mean(1)
    w = draw_weights(len(p), 0)
    t = total_variation_scale(z, w)
    valid = t > 0
    t = np.where(valid, t, 1)
    result = {
        "n": len(p),
        "max_discrepancy": check,
        "loss": band(w @ direct, valid, comparisons),
        "Q": band(1 - w @ direct / t, valid, comparisons),
    }
    for name, value in {"R_minus_Q": extra, "F_minus_Q": direct - loss, "R_minus_F": n}.items():
        result[name] = band(w @ value / t, valid, comparisons)
    return result


def main() -> None:
    """先核对持久化概率表的克隆顺序，再计算只含汇总的结果，绝不重新训练。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["larry", "celltag", "strack"])
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    _, _, data = study_pair(args.name, args.folder)
    selected = data.take(data.paired)
    with np.load(args.answers / "private/strict.npz", allow_pickle=False) as store:
        if not np.array_equal(selected.ids, store["clone"]):
            raise ValueError("留出表顺序不符。")
        result = empirical(selected.proportions(), store["logistic"])
    ref = json.loads((args.answers / "heldout.json").read_text())["strict"]
    for key, old, factor in (
        ("R_minus_F", ref["models"]["logistic"]["gap"], 1),
        ("R_minus_Q", ref["U_minus_R"], 2),
    ):
        for metric in ("estimate", "low", "high", "se"):
            if abs(result[key][metric] - factor * old[metric]) > 1e-10:
                raise ValueError("与原分解的重抽结果不一致。")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "reference.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
