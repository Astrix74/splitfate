"""在 LARRY 开发集上按克隆留出，比较对比学习网络 F 与已核对的姐妹预测。"""

import argparse
import csv
import gzip
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from benches.reliability import disagreement, interval
from benches.research import write_report
from benches.sister import culture, resample

# 先按姐妹损失权重、再按训练轮数排列。同分时取首项。
GRID = tuple((weight, epochs) for weight in (0.1, 0.3, 1.0) for epochs in (20, 40))


def order(table, ids, xs, extra):
    """将按名称整理的早期细胞还原到抽样顺序。无结局克隆也按首次出现排列。"""
    cells = defaultdict(list)
    with gzip.open(table, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["clone"] and row["day"] == "2.0":
                cells[row["clone"]].append(row["cell"])
    known = set(ids)
    names = [k for k in cells if k not in known and len(cells[k]) >= 2]
    groups = dict(zip(sorted(names), extra, strict=True))
    groups.update(zip(ids, xs, strict=True))

    def restore(k):
        """用原行号在名称排序中的名次索引坐标。"""
        return groups[k][np.argsort(np.argsort(cells[k]))]

    return [restore(k) for k in ids], [restore(k) for k in names]


def pad(rows):
    """对变长克隆补零，掩码使池化只计真实细胞。"""
    import torch

    size = max(map(len, rows))
    data = np.zeros((len(rows), size, rows[0].shape[1]), dtype=np.float32)
    mask = np.zeros((len(rows), size), dtype=np.float32)
    for i, group in enumerate(rows):
        data[i, : len(group)] = group
        mask[i, : len(group)] = 1
    return torch.tensor(data), torch.tensor(mask)


def contrast(encoder, sisters, rng):
    """先抽克隆再各抽一对不同细胞，在批内双向辨认姐妹，温度为 0.2。"""
    import torch
    from torch.nn import functional as nnf

    keys = rng.choice(len(sisters), min(256, len(sisters)), replace=False)
    pairs = [rng.choice(len(sisters[k]), 2, replace=False) for k in keys]

    def embed(side):
        """两侧分开编码，保持丢弃层的抽样次序。"""
        rows = [sisters[k][pair[side]] for k, pair in zip(keys, pairs, strict=True)]
        return nnf.normalize(encoder(torch.tensor(np.array(rows))), dim=1)

    logits = embed(0) @ embed(1).T / 0.2
    labels = torch.arange(len(keys))
    return (nnf.cross_entropy(logits, labels) + nnf.cross_entropy(logits.T, labels)) / 2


def train(rows, labels, extra, test, param, seed):
    """只用有结局的训练细胞估计尺度，联合训练克隆分类与姐妹识别，在留出组预测比例。"""
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cells = np.vstack(rows)
    center = cells.mean(0)
    scale = np.sqrt(np.square(cells - center).mean())

    def transform(groups):
        """所有组沿用同一训练尺度，进入网络前转为单精度。"""
        return [((x - center) / scale).astype(np.float32) for x in groups]

    rows = transform(rows)
    sisters = [x for x in rows if len(x) > 1] + transform(extra)
    x, mask = pad(rows)
    y = torch.tensor(labels, dtype=torch.float32)
    query, valid = pad(transform(test))
    encoder = nn.Sequential(
        nn.Linear(x.shape[2], 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 64)
    )
    head = nn.Linear(64, y.shape[1])

    def classify(batch, present):
        """先编码每个细胞，再以克隆内平均表示预测类别。"""
        weights = present[..., None]
        return head((encoder(batch) * weights).sum(1) / weights.sum(1))

    weight, epochs = param
    steps = epochs * int(np.ceil(len(rows) / 128))
    optimizer = torch.optim.AdamW(
        [*encoder.parameters(), *head.parameters()], lr=0.001, weight_decay=0.5
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 0.001, total_steps=steps)
    for _ in range(steps):
        index = torch.tensor(rng.choice(len(rows), 128, replace=False))
        loss = nn.functional.cross_entropy(classify(x[index], mask[index]), y[index])
        loss = loss + weight * contrast(encoder, sisters, rng)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    encoder.eval()
    head.eval()
    with torch.no_grad():
        return torch.softmax(classify(query, valid), 1).numpy()


def fold(xs, z, extra, private, split, number):
    """三折选参后用三个种子重训。每个外层折独立落盘，相同输出目录可续跑。"""
    path = private / f"fold-{split}-{number}.npy"
    held = np.random.default_rng(split).permutation(len(z)) % 5 == number
    if path.exists():
        cached = np.load(path)
        if cached.shape != (held.sum(), z.shape[1]) or not np.isfinite(cached).all():
            raise ValueError(f"分折 {split} 外层折 {number} 的预测文件不完整。")
        return cached
    fit = np.flatnonzero(~held)
    inner = np.random.default_rng([split, number]).permutation(len(fit)) % 3

    def predict(indices, check, param, seed):
        """只把当前训练克隆的结局交给拟合函数。"""
        rows = [xs[i] for i in indices]
        test = [xs[i] for i in check]
        return train(rows, z[indices], extra, test, param, seed)

    errors = []
    for param in GRID:
        total = 0.0
        for j in range(3):
            check = fit[inner == j]
            pred = predict(fit[inner != j], check, param, 0)
            total += np.square(pred - z[check]).sum()
        errors.append(total)
    choice = GRID[np.argmin(errors)]
    pred = np.mean([predict(fit, np.flatnonzero(held), choice, i) for i in range(3)], axis=0)
    temp = path.with_suffix(".tmp.npy")
    np.save(temp, pred)
    temp.replace(path)
    print(f"分折 {split}，外层折 {number}，权重与轮数 {choice}", flush=True)
    return pred


def loss(f, z):
    """先在各分折间平均逐克隆平方误差，再加结局自身的不一致率。"""
    return np.square(f - z).sum(2).mean(0) + disagreement(z, z)


def reference(path, ids, z, expected):
    """从姐妹预测重算已公布的三项分差与区间，任一不符都在训练前停止。"""
    weights, scale = resample([z])
    valid = scale > 0
    unit = 100 / np.where(valid, scale, 1)
    scores = {}
    with np.load(path) as saved:
        if not np.array_equal(ids, saved["ids"]) or not np.array_equal(z, saved["Z"]):
            raise ValueError("姐妹预测与制表目录的克隆或结局不匹配。")
        for key in "ABCE":
            f = saved[key]
            if f.shape != (5, *z.shape) or not np.isfinite(f).all():
                raise ValueError(f"{key} 的预测缺失或形状不对。")
            scores[key] = 100 - unit * (weights @ loss(f, z))
    for key in "ABC":
        got = interval(scores["E"] - scores[key], valid)
        if got is None or any(
            abs(got[k] - expected[key][k]) >= 1e-9 for k in ("estimate", "low", "high")
        ):
            raise ValueError(f"E - {key} 与已公布的分差或区间不符。")
    return weights, unit, valid, scores


def run(folder, predictions, out, jobs):
    """只接受 LARRY 的锁定输入。拼回五次预测，按同一组克隆配对重抽。"""
    c, extra = culture("larry", folder)
    z = c.targets
    report = Path(__file__).parent / "larry/results/sister.json"
    ref = json.loads(report.read_text())["E_minus"]
    weights, unit, valid, scores = reference(predictions, c.ids, z, ref)
    xs, extra = order(folder / "data/cells.csv.gz", c.ids, c.xs, extra)
    private = out / "private"
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    task = partial(fold, xs, z, extra, private)
    f = np.empty((5, *z.shape))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        work = {(s, g): pool.submit(task, s, g) for s in range(5) for g in range(5)}
        for s in range(5):
            folds = np.random.default_rng(s).permutation(len(z)) % 5
            for g in range(5):
                f[s, folds == g] = work[s, g].result()
    losses = loss(f, z)
    score = 100 - unit * (weights @ losses)
    np.savez(private / "predictions.npz", ids=c.ids, Z=z, F=f, F_loss=losses)
    return {
        "development": True,
        "n": len(z),
        "score": interval(score, valid),
        "F_minus": {k: interval(score - v, valid) for k, v in scores.items()},
    }


def main():
    """用 uv run --with torch==2.16.0 python -m benches.contrastive 制表目录 姐妹预测文件 输出目录 启动。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[name] = "1"
    write_report(run(args.folder, args.predictions, args.out, args.jobs), args.out / "summary.json")


if __name__ == "__main__":
    main()
