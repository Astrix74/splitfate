"""独立从培养表和 iEP 作者表重建结局，复算 A 至 E，逐克隆对照正式预测。"""

import argparse
import csv
import gzip
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

# 早期日、培养孔字段与计入结局的类型。LARRY 仅排除未分化类型。
CULTURES = {
    "larry": ("2.0", "well", None),
    "celltag": (
        "2.5",
        "culture",
        {"Mono", "Neutro", "Baso/Eos/Mast", "Ery/Meg", "Lym", "pDC", "Ccr7_DC"},
    ),
    "strack": ("7", "well", {"GMP", "Mk", "Ery", "Basophil", "Monocyte", "Neutrophil"}),
}
LINEAR = (300, 100, 30, 10, 3, 1)
NETWORK = [(a, epochs) for a in (30, 10, 3) for epochs in (40, 80)]


def blood(name, folder):
    """逐行收集早期坐标与晚期孔内计数，按克隆名对齐，缺孔时只用实际观测孔。"""
    day, branch, keep = CULTURES[name]
    data = folder / "data"
    filename = "features_day2.npz" if name == "larry" else "features_early.npz"
    with np.load(data / filename) as features:
        coords = dict(zip(features["cell"], features["values"], strict=True))
    early = defaultdict(list)
    late = defaultdict(lambda: defaultdict(Counter))
    types = set()
    with gzip.open(data / "cells.csv.gz", "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            clone = row["clone"]
            if not clone:
                continue
            if row["day"] == day:
                early[clone].append(coords[row["cell"]])
                continue
            label = row["type"]
            if label and (label in keep if keep is not None else label != "Undifferentiated"):
                late[clone][row[branch]][label] += 1
                types.add(label)
    ids = sorted(early.keys() & late.keys())
    classes = sorted(types)
    targets = []
    for k in ids:
        counts = np.array([[well[t] for t in classes] for well in late[k].values()])
        targets.append((counts / counts.sum(axis=1, keepdims=True)).mean(axis=0))
    extra = [np.array(early[k]) for k in sorted(early.keys() - late.keys()) if len(early[k]) > 1]
    return ids, [np.array(early[k]) for k in ids], np.array(targets), extra


def coordinates(path, clones, early):
    """按作者表核对每个 iEP 克隆的早期细胞集合，只取制表文件里的坐标。"""
    cells = defaultdict(list)
    groups = defaultdict(list)
    with np.load(path) as data:
        for k, cell, x in zip(data["clone"], data["cell"], data["values"], strict=True):
            cells[k].append(cell)
            groups[k].append(x)
    if set(cells) != set(clones) or any(sorted(cells[k]) != sorted(early[k]) for k in clones):
        raise ValueError("iEP 早期细胞与作者表不符。")
    return [np.array(groups[k]) for k in clones]


def iep(folder, table):
    """每个重复单独从 RNA 原表重建 D3 克隆名单与 D21 三类命运比例。"""
    labels = {"dead-end": 0, "reprogramming": 1, "reprogrammed": 1, "transition": 2}
    early = defaultdict(set)
    late = defaultdict(lambda: np.zeros(3))
    with table.open(newline="") as stream:
        for row in csv.DictReader(stream):
            k = row["clone_id"]
            if row["assay"] != "RNA" or not k.startswith(folder.name):
                continue
            if row["day"] == "D3":
                early[k].add(row["cell.bc"])
            elif row["day"] == "D21":
                late[k][labels[row["cell_type"].strip().lower()]] += 1
    ids = sorted(early.keys() & late.keys())
    sisters = sorted(k for k in early if k not in late and len(early[k]) > 1)
    xs = coordinates(folder / "early.npz", ids, early)
    extra = coordinates(folder / "sisters.npz", sisters, early)
    counts = np.stack([late[k] for k in ids])
    return ids, xs, counts / counts.sum(axis=1, keepdims=True), extra


def sister(groups):
    """用双早克隆估计克隆内噪声，从均值间协方差扣除测量误差后求姐妹方向。"""
    sd = np.vstack(groups).std(0)
    sd[sd == 0] = 1
    cov = [np.cov((group / sd).T) for group in groups]
    noise = np.mean(cov, axis=0)
    means = np.array([group.mean(0) for group in groups]) / sd
    correction = [v / len(group) for v, group in zip(cov, groups, strict=True)]
    signal = np.cov(means.T) - np.mean(correction, axis=0)
    values, basis = eigh(signal, 0.9 * noise + 0.1 * np.eye(len(sd)))
    positive = np.maximum(values, 0)
    return basis * np.sqrt(positive / (1 + positive)) / sd[:, None]


def fit(x, y, query, param, seeds):
    """按命运比例赋权，逻辑回归拟合一次，小网络用指定数目的初始种子平均。"""
    rows, labels = np.nonzero(y)
    probabilities = np.zeros((len(query), y.shape[1]))
    if len(np.unique(labels)) == 1:
        probabilities[:, labels[0]] = 1
        return probabilities
    if isinstance(param, int):
        models = [LogisticRegression(alpha=param, max_iter=2000)]
    else:
        strength, epochs = param
        models = [
            MLPClassifier(
                (32,),
                activation="tanh",
                alpha=strength,
                max_iter=epochs,
                n_iter_no_change=epochs,
                batch_size=len(rows),
                learning_rate_init=0.03,
                shuffle=False,
                random_state=seed,
            )
            for seed in range(seeds)
        ]
    for model in models:
        with warnings.catch_warnings():
            # 网络按预定轮数结束，不要求提前收敛。
            warnings.filterwarnings(
                "ignore", "Stochastic Optimizer: Maximum iterations", ConvergenceWarning
            )
            model.fit(x[rows], labels, sample_weight=y[rows, labels])
        probabilities[:, model.classes_] += model.predict_proba(query) / len(models)
    return probabilities


def inputs(xs, means, extra, train, test, methods):
    """同一训练集的六组参数共享投影和尺度，换折后重新估计。"""
    projection = None
    if set(methods) & {"C", "E"}:
        groups = [xs[i] for i in train if len(xs[i]) > 1]
        projection = sister(groups + extra)
    for key in methods:
        x, query = means[train], means[test]
        if key in "CE":
            x, query = x @ projection, query @ projection
        center = x.mean(0)
        if key == "A":
            scale = x.std(0)
        else:
            scale = np.full(x.shape[1], np.sqrt(np.square(x - center).mean()))
        scale[scale == 0] = 1
        yield key, (x - center) / scale, (query - center) / scale


def predict(data, split, methods):
    """按克隆划出五个外层折，每折在剩余克隆上三折选参，再重训一次。"""
    ids, xs, z, extra = data
    means = np.array([x.mean(0) for x in xs])
    outer = np.random.default_rng(split).permutation(len(ids)) % 5
    predictions = {k: np.empty_like(z) for k in methods}
    grids = {k: LINEAR if k in "ABC" else NETWORK for k in methods}
    for g in range(5):
        train = np.where(outer != g)[0]
        test = np.where(outer == g)[0]
        inner = np.random.default_rng([split, g]).permutation(len(train)) % 3
        errors = {k: np.zeros(len(grids[k])) for k in methods}
        for j in range(3):
            learn = train[inner != j]
            check = train[inner == j]
            for k, x, query in inputs(xs, means, extra, learn, check, methods):
                for i, param in enumerate(grids[k]):
                    p = fit(x, z[learn], query, param, 1)
                    errors[k][i] += np.square(p - z[check]).sum()
        for k, x, query in inputs(xs, means, extra, train, test, methods):
            best = grids[k][np.argmin(errors[k])]
            predictions[k][test] = fit(x, z[train], query, best, 3)
    return predictions


def compare(data, path, splits, methods):
    """先核对克隆顺序与比例，再按分折和方法报告所有克隆、类别中的最大绝对差。"""
    ids = np.concatenate([rep[0] for rep in data])
    z = np.vstack([rep[2] for rep in data])
    with np.load(path) as saved:
        if not np.array_equal(ids, saved["ids"]) or not np.array_equal(z, saved["Z"]):
            raise ValueError("重建的克隆或结局与正式预测不符。")
        expected = {k: saved[k] for k in methods}
    failed = False
    for split in splits:
        results = [predict(rep, split, methods) for rep in data]
        for k in methods:
            p = np.vstack([r[k] for r in results])
            ref = expected[k][split]
            if p.shape != ref.shape:
                raise ValueError(f"{k} 的预测形状不符。")
            diff = np.max(np.abs(p - ref))
            print(f"分折 {split} 方法 {k} 最大绝对差 {diff:.12g}", flush=True)
            if not np.isfinite(diff) or diff > 1e-6:
                failed = True
    return int(failed)


def main(argv=None):
    """按指定分折与方法核对预测。iEP 须以 --iep-table 提供作者原始 CSV。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=(*CULTURES, "iep"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--iep-table", type=Path)
    parser.add_argument("--splits", default="0,1,2,3,4")
    parser.add_argument("--methods", default="ABCDE")
    args = parser.parse_args(argv)
    splits = args.splits.split(",")
    if any(s not in ("0", "1", "2", "3", "4") for s in splits):
        parser.error("分折种子为 0 至 4，用逗号分隔。")
    if not args.methods or set(args.methods) - set("ABCDE"):
        parser.error("请选择 A 至 E 中的至少一种方法。")
    if args.name == "iep":
        if args.iep_table is None:
            parser.error("iEP 需要 --iep-table 作者原表。")
        data = [iep(args.folder / rep, args.iep_table) for rep in ("r1", "r2")]
    else:
        data = [blood(args.name, args.folder)]
    return compare(data, args.predictions, map(int, splits), args.methods)


if __name__ == "__main__":
    raise SystemExit(main())
