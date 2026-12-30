"""在内外两层克隆留出中，比较缩放、姐妹方向和小网络对命运比例预测的影响。"""

import argparse
import csv
import gzip
import json
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

from benches.cohort import Cohort, aligned
from benches.contrasts import band, clone_fit
from benches.frozen import study_pair
from benches.hidden import covariance
from benches.iep import keys, prepare
from benches.reliability import disagreement, draw_weights, interval, total_variation_scale
from benches.research import write_report

# 同分时保留第一个候选。E_only 仅从有结局的训练克隆学习方向。
LOGISTIC = (300, 100, 30, 10, 3, 1)
NETWORK = tuple((a, t) for a in (30, 10, 3) for t in (40, 80))
METHODS = ("A", "B", "C", "D", "E", "E_only")


def groups(cell, clone, values):
    """按克隆名、细胞名排序，确保同组细胞的求和顺序与输入文件行序无关。"""
    if len(set(cell)) != len(cell) or len(values) != len(cell) or len(clone) != len(cell):
        raise ValueError("早期细胞重复或未对齐。")
    rows = defaultdict(list)
    for i in np.lexsort((cell, clone)):
        rows[clone[i]].append(i)
    return {name: values[idx] for name, idx in rows.items()}


def iep(folder):
    """核对本重复的早期体检，按克隆汇总单支结局，隔离仅能用于学习方向的姐妹。"""
    check = json.loads((folder / "checks.json").read_text())["sisters"]
    if check["pairs"] < 100 or not 0 <= check["p"] <= 0.01:
        raise ValueError("iEP 姐妹体检未通过。")
    blocks = []
    for filename in ("early.npz", "sisters.npz"):
        with np.load(folder / filename) as data:
            blocks.append(groups(data["cell"], data["clone"], data["values"]))
    early, extra = blocks
    if early.keys() & extra.keys() or any(len(x) < 2 for x in extra.values()):
        raise ValueError("补充姐妹须无链接且至少有两个细胞。")
    classes = tuple(sorted(set(prepare.STATES.values())))
    labels = defaultdict(Counter)
    with gzip.open(folder / "late.csv.gz", "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            labels[row["clone"]][classes.index(row["outcome"])] += 1
    if labels.keys() != early.keys():
        raise ValueError("iEP 早晚克隆不一致。")
    counts = np.array([[labels[k][j] for j in range(len(classes))] for k in early])
    xs = tuple(early.values())
    batches = tuple(np.full(len(x), folder.name) for x in xs)
    c = Cohort(np.array(list(early)), xs, batches, counts[:, None], classes, ("D21",))
    return c, tuple(extra.values())


def culture(name, folder):
    """核过指纹和体检后，从同一套早期坐标取出常规队列以外的带条码姐妹。"""
    study, _, c = study_pair(name, folder)
    filename = "features_day2.npz" if name == "larry" else "features_early.npz"
    cells = aligned(study, folder / "data" / filename).cells
    days = next(q.start_days for q in study.questions if q.key == "fate")
    use = np.isin(cells.day, days) & (cells.clone != "") & ~np.isin(cells.clone, c.ids)
    extra = groups(cells.cell[use], cells.clone[use], cells.features[use])
    return c, tuple(x for x in extra.values() if len(x) >= 2)


def direction(rows):
    """仅双早克隆参与定尺度和协方差估计。保留各广义特征向量，按姐妹一致程度缩短。"""
    xs = [x for x in rows if len(x) >= 2]
    if len(xs) < 2:
        raise ValueError("估计克隆间协方差至少需要两个有姐妹的训练克隆。")
    sd = np.concatenate(xs).std(0)
    sd[sd == 0] = 1
    s, e = covariance([x / sd for x in xs])
    g, v = eigh(s, 0.9 * e + 0.1 * np.eye(len(sd)))
    g = np.maximum(g, 0)
    return (v * np.sqrt(g / (1 + g))) / sd[:, None]


def shared(train, test):
    """各列分别减训练均值，再除以整个训练矩阵的均方根。常数输入只做中心化。"""
    mean = train.mean(0)
    scale = np.sqrt(np.mean((train - mean) ** 2)) or 1.0
    return (train - mean) / scale, (test - mean) / scale


def predict(train, y, test, param, seeds, standardize=False):
    """逻辑回归复用克隆等权拟合。网络按正质量展开软标签，在完整类别顺序上平均概率。"""
    if isinstance(param, int):
        return clone_fit(train, y, test, alpha=param, standardize=standardize)
    alpha, epochs = param
    i, j = y.nonzero()
    out = np.zeros((len(test), y.shape[1]))
    if len(np.unique(j)) == 1:
        out[:, j[0]] = 1
        return out
    for seed in range(seeds):
        model = MLPClassifier(
            hidden_layer_sizes=(32,),
            activation="tanh",
            solver="adam",
            learning_rate_init=0.03,
            batch_size=len(i),
            shuffle=False,
            alpha=alpha,
            max_iter=epochs,
            n_iter_no_change=epochs,
            random_state=seed,
        )
        with warnings.catch_warnings():
            # 候选规定完整训练轮数，达到上限是正常结束。
            warnings.filterwarnings(
                "ignore", "Stochastic Optimizer: Maximum iterations", ConvergenceWarning
            )
            model.fit(train[i], j, sample_weight=y[i, j])
        out[:, model.classes_] += model.predict_proba(test)
    return out / seeds


def features(c, x, train, test, extra):
    """只用本层训练克隆拟合两套投影，A 的逐列标准化交给 clone_fit。"""
    a, b = x[train], x[test]
    common = shared(a, b)
    xs = tuple(c.xs[i] for i in train)
    views = {"A": (a, b), "B": common, "D": common}
    for method, rows in (("E", xs + extra), ("E_only", xs)):
        v = direction(rows)
        views[method] = shared(a @ v, b @ v)
    views["C"] = views["E"]
    return views


def fold(c, extra, seed, g):
    """内层累计各克隆平方误差选参，再用全部外层训练克隆重学方向和模型。"""
    mask = np.random.default_rng(seed).permutation(len(c.ids)) % 5 == g
    train, test = np.flatnonzero(~mask), np.flatnonzero(mask)
    inner = np.random.default_rng([seed, g]).permutation(len(train)) % 3
    x, y = np.array([v.mean(0) for v in c.xs]), c.targets
    grid = {k: LOGISTIC if k in ("A", "B", "C") else NETWORK for k in METHODS}
    errors = {k: np.zeros(len(params)) for k, params in grid.items()}
    for j in range(3):
        fit, check = train[inner != j], train[inner == j]
        views = features(c, x, fit, check, extra)
        for k, params in grid.items():
            a, b = views[k]
            for i, param in enumerate(params):
                f = predict(a, y[fit], b, param, 1, k == "A")
                errors[k][i] += np.square(f - y[check]).sum()
    selected = {k: grid[k][v.argmin()] for k, v in errors.items()}
    views = features(c, x, train, test, extra)
    answers = {}
    for k, param in selected.items():
        a, b = views[k]
        answers[k] = predict(a, y[train], b, param, 3, k == "A")
    return answers, selected


def split(c, extra, seed):
    """把五折预测放回固定的队列顺序，记录每种方法的五次选参。"""
    folds = np.random.default_rng(seed).permutation(len(c.ids)) % 5
    answers = {k: np.empty_like(c.targets) for k in METHODS}
    params = {k: Counter() for k in METHODS}
    for g in range(5):
        f, choices = fold(c, extra, seed, g)
        for k in METHODS:
            answers[k][folds == g] = f[k]
            params[k][str(choices[k])] += 1
    return answers, params


def resample(targets, draws=10000):
    """每个重复内独立配对重抽并重算尺度，再按原克隆数合并损失权重和尺度。"""
    if len(targets) == 1:
        w = draw_weights(len(targets[0]), 0, draws)
        return w, total_variation_scale(targets[0], w)
    n = sum(map(len, targets))
    weights = []
    total = 0
    for seed, z in enumerate(targets):
        w = draw_weights(len(z), seed, draws)
        total = total + len(z) * total_variation_scale(z, w)
        weights.append(len(z) * w)
    return np.hstack(weights) / n, total / n


def gate(lowers):
    """按顺序检验，首次下界非正之后的项目只列分差，未检验记为空。"""
    result = []
    for lower in lowers:
        result.append(bool(lower > 0) if not result or result[-1] else None)
    return result


def run(data, out, jobs):
    """按重复独立训练，先在每个克隆内平均五次损失与命中，再做配对重抽。"""
    results = []
    for c, extra in data:
        task = partial(split, c, extra)
        if jobs == 1:
            results.append(list(map(task, range(5))))
        else:
            with ProcessPoolExecutor(max_workers=jobs) as pool:
                results.append(list(pool.map(task, range(5))))
    targets = [c.targets for c, _ in data]
    z = np.vstack(targets)
    unique = np.diff(np.sort(z)[:, -2:], axis=1).ravel() > 1e-12
    w, t = resample(targets)
    valid = t > 0
    unit = 100 / np.where(valid, t, 1)
    scores, methods = {}, {}
    saved = {"ids": np.concatenate([c.ids for c, _ in data]), "Z": z}
    for k in METHODS:
        f = np.concatenate([np.stack([a[k] for a, _ in rep]) for rep in results], axis=1)
        loss = np.square(f - z).sum(2).mean(0) + disagreement(z, z)
        saved[k], saved[k + "_loss"] = f, loss
        scores[k] = 100 - unit * (w @ loss)
        hit = f[:, unique].argmax(2) == z[unique].argmax(1)
        params = sum((p[k] for rep in results for _, p in rep), Counter())
        methods[k] = {
            "score": interval(scores[k], valid),
            "hit": float(hit.mean()) if hit.size else None,
            "parameters": params,
            "uses_unlinked": k in ("C", "E") and any(extra for _, extra in data),
        }
    private = out / "private"
    private.mkdir(parents=True, mode=0o700)
    np.savez(private / "predictions.npz", **saved)
    primary = {k: band(scores["E"] - scores[k], valid, 3) for k in "ABC"}
    for key, passed in zip("ABC", gate([v["family_low"] for v in primary.values()]), strict=True):
        primary[key]["passed"] = passed
    secondary = {
        a + "-" + b: interval(scores[a] - scores[b], valid)
        for a, b in (("C", "A"), ("C", "B"), ("D", "B"), ("E", "E_only"))
    }
    report = {
        "n": len(z),
        "ties": int((~unique).sum()),
        "unlinked": [len(extra) for _, extra in data],
        "T": float(t[0]),
        "methods": methods,
        "E_minus": primary,
        "secondary": secondary,
    }
    if len(data) == 1 and data[0][0].paired.any():
        c = data[0][0]
        p = c.take(c.paired).proportions()
        w, t = resample([p.mean(1)])
        valid = t > 0
        unit = 100 / np.where(valid, t, 1)
        ceiling = 100 - unit * (w @ disagreement(p[:, 0], p[:, 1]))
        paired = {}
        for k in METHODS:
            score = 100 - unit * (w @ saved[k + "_loss"][c.paired])
            paired[k] = {"score": interval(score, valid), "gap": interval(ceiling - score, valid)}
        report["paired"] = {"n": len(p), "ceiling": interval(ceiling, valid), "methods": paired}
    return report


def main():
    """读入指定研究的培养目录或两个独立重复，仅将不含编号的结果写入汇总。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("larry", "celltag", "strack", "iep"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    data = (
        [iep(args.folder / rep) for rep in keys.REPLICATES]
        if args.name == "iep"
        else [culture(args.name, args.folder)]
    )
    write_report(run(data, args.out, args.jobs), args.out / "summary.json")


if __name__ == "__main__":
    main()
