"""事后比较逐细胞逻辑回归的两种缩放，并与已锁定的姐妹网络损失配对。"""

import argparse
from pathlib import Path

import numpy as np

from benches import sister
from benches.contrasts import clone_fit, shared
from benches.reliability import disagreement, interval
from benches.research import write_report


def fit(x, z, sizes, held, alpha, standardize):
    """按克隆等权逐细胞拟合，按连续的细胞行合并留出预测。两种做法仅缩放不同。"""
    test = np.repeat(held, sizes)
    train, check = x[~test], x[test]
    counts = sizes[~held]
    weights = np.repeat(1 / counts, counts)
    y = np.repeat(z[~held], counts, axis=0)
    if not standardize:
        train, check = shared(train, check, weights)
    f = clone_fit(train, y, check, weights, alpha=alpha, standardize=standardize)
    lengths = sizes[held]
    return np.add.reduceat(f, np.cumsum(lengths) - lengths, axis=0) / lengths[:, None]


def choose_alpha(x, z, sizes, standardize):
    """按打乱后的位置轮流划分三折，累计各克隆平方误差，同分取较强的正则。"""
    candidates = (1000, 100, 10, 1)
    n = len(sizes)
    if n == 1 or np.count_nonzero(z.any(axis=0)) == 1:
        return candidates[0]
    folds = np.empty(n, dtype=int)
    folds[np.random.default_rng(0).permutation(n)] = np.arange(n) % 3
    losses = np.zeros(len(candidates))
    for g in np.unique(folds):
        held = folds == g
        for i, alpha in enumerate(candidates):
            f = fit(x, z, sizes, held, alpha, standardize)
            losses[i] += np.square(f - z[held]).sum()
    return candidates[losses.argmin()]


def split(c, seed, standardize):
    """沿用姐妹网络的外层分折，只在训练克隆上选参，再预测整折。"""
    sizes, z = c.sizes, c.targets
    folds = np.random.default_rng(seed).permutation(len(z)) % 5
    x = np.concatenate(c.xs)
    answer = np.empty_like(z)
    for g in range(5):
        held = folds == g
        train = x[np.repeat(~held, sizes)]
        alpha = choose_alpha(train, z[~held], sizes[~held], standardize)
        answer[held] = fit(x, z, sizes, held, alpha, standardize)
    return answer


def summarize(targets, losses):
    """在指定群体内重抽并重估尺度，各个分差均使用同一批克隆的配对损失。"""
    w, t = sister.resample(targets)
    valid = t > 0
    unit = 100 / np.where(valid, t, 1)
    scores = {k: 100 - unit * (w @ loss) for k, loss in losses.items()}
    pairs = (("shared", "builtin"), ("B", "A"), ("E", "builtin"), ("B", "builtin"))
    return {
        "n": w.shape[1],
        "scores": {k: interval(scores[k], valid) for k in ("builtin", "shared")},
        "differences": {a + "-" + b: interval(scores[a] - scores[b], valid) for a, b in pairs},
    }


def run(data, reference, out):
    """按编号和结局核对历史损失。各重复独立训练，合并后逐克隆平均五种分折的损失。"""
    targets = [c.targets for c in data]
    z = np.vstack(targets)
    ids = np.concatenate([c.ids for c in data])
    with np.load(reference) as old:
        if not np.array_equal(old["ids"], ids) or not np.array_equal(old["Z"], z):
            raise ValueError("姐妹网络损失与当前队列未对齐。")
        losses = {k: old[k + "_loss"] for k in "ABE"}
    saved = {"ids": ids, "Z": z}
    for k, standardize in (("builtin", True), ("shared", False)):
        f = np.stack([np.vstack([split(c, s, standardize) for c in data]) for s in range(5)])
        saved[k] = f
        losses[k] = saved[k + "_loss"] = np.square(f - z).sum(2).mean(0) + disagreement(z, z)
    private = out / "private"
    private.mkdir(mode=0o700, parents=True)
    np.savez(private / "predictions.npz", **saved)
    report = {"post_hoc": True, **summarize(targets, losses)}
    if len(data) == 1 and data[0].paired.any():
        keep = data[0].paired
        report["paired"] = summarize([z[keep]], {k: v[keep] for k, v in losses.items()})
    return report


def main():
    """读入制表目录与姐妹网络的逐克隆文件，公开汇总不含编号。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("larry", "celltag", "strack", "iep"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = [c for c, _ in sister.load(args.name, args.folder)]
    write_report(run(data, args.reference, args.out), args.out / "summary.json")


if __name__ == "__main__":
    main()
