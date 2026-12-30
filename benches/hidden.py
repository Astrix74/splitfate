"""按姐妹细胞量出的协方差模拟命运，检验不同隐藏份额能否重现既有观测。"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.special import softmax

from benches.cohort import Cohort, cohort
from benches.dose import draws, predict
from benches.frozen import study_pair
from benches.reliability import disagreement, total_variation_scale
from benches.research import checked_config, write_report
from splitfate import load_study


def covariance(xs):
    """克隆等权。均值间的协方差扣掉各自均值的测量方差，等价于只用不同姐妹的乘积。"""
    sizes = np.array([len(x) for x in xs])
    within = np.array([np.cov(x.T) for x in xs])
    between = np.cov(np.array([x.mean(0) for x in xs]).T)
    return between - (within / sizes[:, None, None]).mean(0), within.mean(0)


def directions(s, e, width=10):
    """广义特征值从小到大，只保留正信号子空间并使每个方向的状态方差为一。"""
    values, vectors = eigh(s, e)
    keep = values > np.finfo(float).eps * len(s) * values.max()
    basis = vectors[:, keep] / np.sqrt(values[keep])
    if not 1 <= width <= basis.shape[1]:
        raise ValueError("宽度必须为正且不超过正信号方向数。")
    return {"high": basis[:, -width:], "low": basis[:, :width], "all": basis}


def scale(z):
    """克隆等权的异克隆不一致率，计分与校准各自在对应人群计算。"""
    return total_variation_scale(z, np.full((1, len(z)), 1 / len(z)))[0]


def ceiling(a, b):
    """用两孔比例估计上限。输入同一真实概率两次时得到模拟世界的真实上限。"""
    return 100 * (1 - disagreement(a, b).mean() / scale((a + b) / 2))


@dataclass
class Experiment:
    """仅保留模拟所需的总体参数和样本量，双早在前，补充训练用的单早在后。"""

    sizes: np.ndarray
    counts: np.ndarray
    paired: np.ndarray  # 仅双早子集，标明哪些克隆有两孔
    base: np.ndarray
    state: np.ndarray  # 状态和噪声的矩阵平方根，用于变换独立标准正态
    noise: np.ndarray
    axes: dict
    observed: dict


def experiment(c: Cohort, dose: dict, width=10) -> Experiment:
    """从已体检的真实队列估计协方差和规模。Watermelon 只另算原汇总未列的双孔上限。"""
    double = c.sizes >= 2
    d = c.take(double)
    if len(d.ids) != dose["n"] or d.xs[0].shape[1] != 50:
        raise ValueError("双早队列或坐标维度不符。")
    std = np.concatenate(d.xs).std(0)
    s, e = covariance([x / std for x in d.xs])
    values, vectors = eigh(s)
    root = vectors * np.sqrt(np.maximum(values, 0))
    scores = dose["scores"]
    observed = {"one": scores["one"]["estimate"], "gain": dose["primary"]["estimate"]}
    order = np.flatnonzero(double)
    if "paired" in dose:
        observed["ceiling"] = dose["paired"]["ceiling"]["estimate"]
        observed.update(
            one_extra=scores["one_extra"]["estimate"], gain_extra=dose["extra"]["estimate"]
        )
        order = np.r_[order, np.flatnonzero(~double)]
    else:
        observed["ceiling"] = ceiling(*d.take(d.paired).proportions().transpose(1, 0, 2))
    base = np.log(d.targets.mean(0))
    axes = directions(root @ root.T, e, width)
    sizes, counts = c.sizes[order], c.counts[order].sum(2)
    return Experiment(sizes, counts, d.paired, base, root, np.linalg.cholesky(e), axes, observed)


def signal(u, v, h):
    """按方差份额混合表达信号和克隆共享的独立量。"""
    return np.sqrt(1 - h) * u + np.sqrt(h) * v


def calibrate(base, x, paired, target):
    """只用双早双孔克隆二分校准。上界为单位方差信号的 1024 倍，失败保留上界实测值。"""
    low, high = 0.0, 1024.0
    subset = x[: len(paired)][paired]
    for step in range(46):
        strength = high if step == 0 else (low + high) / 2
        p = softmax(base + strength * subset, axis=1)
        actual = ceiling(p, p)
        if step == 0 and actual < target:
            return None, None, actual
        if actual < target:
            low = strength
        else:
            high = strength
    if abs(actual - target) > 0.1:
        return None, None, actual
    return strength, softmax(base + strength * x, axis=1), actual


def simulate(m, direction, h, rng):
    """一次生成所有克隆，两孔独立取样，两个训练规模共用相同细胞和留出折。"""
    n = len(m.paired)
    s = rng.standard_normal((len(m.sizes), len(m.state))) @ m.state.T
    axis = m.axes[direction]
    weights = rng.standard_normal((axis.shape[1], len(m.base)))
    u = s @ axis @ (weights / np.linalg.norm(weights, axis=0))
    x = signal(u, rng.standard_normal(u.shape), h)
    strength, p, truth = calibrate(m.base, x, m.paired, m.observed["ceiling"])
    row = {"strength": strength, "truth": truth}
    if strength is None:
        return row
    counts = rng.multinomial(m.counts, p[:, None, :])
    prop = counts / np.maximum(m.counts[:, :, None], 1)
    z = prop.sum(1) / (m.counts > 0).sum(1, keepdims=True)
    row["ceiling"] = ceiling(*prop[:n][m.paired].transpose(1, 0, 2))
    cells = np.repeat(s, m.sizes, axis=0)
    cells += rng.standard_normal(cells.shape) @ m.noise.T
    settings = {"": None}
    if n < len(s):
        settings["_extra"] = (cells[m.sizes[:n].sum() :], z[n:])
    z = z[:n]
    baseline = disagreement(z, z)
    t = scale(z)
    for suffix, extra in settings.items():
        losses = []
        for seed in range(2):
            for folds, indices in draws(m.sizes[:n], seed, 2):
                a, b = cells[indices]
                f = np.stack([predict(v, z, folds, extra=extra) for v in (a, (a + b) / 2)])
                losses.append(((f - z) ** 2).sum(2) + baseline)
        one, two = np.mean(losses, axis=0).mean(1)
        row["one" + suffix] = 100 * (1 - one / t)
        row["gain" + suffix] = 100 * (one - two) / t
    return row


def summarize(rows, observed):
    """仅汇总校准成功的模拟。失败超过五次时不让这个世界参与判断。"""
    valid = [row for row in rows if row["strength"] is not None]
    failed = len(rows) - len(valid)
    metrics = {}
    for key, value in observed.items():
        x = np.array([row[key] for row in valid])
        lo, hi = np.quantile(x, [0.005, 0.995]) if valid else (None, None)
        metrics[key] = {
            "observed": value,
            "mean": x.mean() if valid else None,
            "low": lo,
            "high": hi,
            "se": x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else None,
            "inside": bool(lo <= value <= hi) if valid else None,
        }
    calibrated = failed <= 5 and bool(valid)
    return {
        "uncalibrated": failed,
        "calibrated": calibrated,
        "metrics": metrics,
        "truth": np.mean([r["truth"] for r in valid]) if valid else None,
        "compatible": all(v["inside"] for v in metrics.values()) if calibrated else None,
    }


def interpret(values):
    """按规格判断表返回行号，输入仅含校准通过且相容的隐藏份额。"""
    if not values:
        return 4
    if 0 not in values:
        return 2
    return 1 if max(values) >= 0.5 else 3


def load(name, folder, width=10):
    """以原始研究配置读入既有队列和已提交的观测值，不在真实数据上训练。"""
    src = Path(__file__).parent / name
    if name == "watermelon":
        study = load_study(checked_config(src, folder, "study.toml"))
        c = cohort(study, tuple(sorted(study.questions[0].keep)))
    else:
        _, _, c = study_pair(name, folder)
    return experiment(c, json.loads((src / "results/dose.json").read_text()), width)


# 用完整设计的下标定位随机流，选子集和改变执行顺序都不重新编号。
WORLDS = {
    f"{direction}:{h}": (i, j, direction, h)
    for i, direction in enumerate(("high", "low", "all"))
    for j, h in enumerate((0, 0.25, 0.5, 0.75))
}


def run_world(model, private, width, repeats, key):
    """一个进程独立模拟一个世界。宽度十延续原序列，其余宽度用独立种子。"""
    i, j, direction, h = WORLDS[key]
    rows = []
    for k in range(repeats):
        seed = [i, j, k] if width == 10 else [i, j, k, width]
        rows.append(simulate(model, direction, h, np.random.default_rng(seed)))
    write_report({"repeats": rows}, private / f"{direction}-{h}.json")
    return dict(direction=direction, h=h, **summarize(rows, model.observed))


def main():
    """按原顺序汇总各世界。事后改变方向宽度、次数或选取子集时停用判断表。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["larry", "celltag", "strack", "watermelon"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--width", type=int, default=10, help="最强和最弱方向各取几个")
    parser.add_argument("--repeats", type=int, default=100, help="每个世界的模拟次数")
    parser.add_argument("--worlds", nargs="+", choices=WORLDS, help="只运行指定的方向和隐藏份额")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1, help="并行进程数")
    args = parser.parse_args()
    if args.width < 1 or args.repeats < 1:
        parser.error("方向数和模拟次数必须为正。")
    keys = [k for k in WORLDS if args.worlds is None or k in args.worlds]
    post = args.width != 10 or args.repeats != 100 or len(keys) != len(WORLDS)
    model = load(args.name, args.folder, args.width)
    private = args.out / "private"
    private.mkdir(mode=0o700)
    run = partial(run_world, model, private, args.width, args.repeats)
    if args.jobs == 1:
        worlds = list(map(run, keys))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            worlds = list(pool.map(run, keys))
    source = "component 双早双孔计数" if args.name == "watermelon" else "dose.json"
    report = {"ceiling_source": source, "worlds": worlds, "decision": None}
    if post:
        report.update(post_hoc=True, width=args.width, repeats=args.repeats)
    else:
        report["decision"] = interpret([w["h"] for w in worlds if w["compatible"]])
    write_report(report, args.out / "summary.json")


if __name__ == "__main__":
    main()
