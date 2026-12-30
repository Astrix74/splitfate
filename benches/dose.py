"""在同一批留出克隆上，比较不同早期姐妹细胞数和测序深度的预测损失。"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from scipy.io import mminfo, mmread
from scipy.sparse import csr_array, vstack
from sklearn.decomposition import PCA
from sklearn.utils.sparsefuncs import incr_mean_variance_axis, mean_variance_axis
from threadpoolctl import threadpool_limits

from benches import expression
from benches.celltag import prepare as celltag
from benches.cohort import Cohort, aligned, cohort
from benches.contrasts import band, clone_fit
from benches.contrasts import shared as shared_scale
from benches.frozen import study_pair
from benches.reliability import disagreement, draw_weights, interval, total_variation_scale
from benches.research import checked_config, write_report
from benches.strack import prepare as strack
from splitfate import Study, load_study


def donors(b, owner, batches, folds, rng):
    """逐细胞等概率抽无关细胞，限定与 b 同折同批，排除自己的全部姐妹。"""
    pools = defaultdict(list)
    groups = list(zip(folds[owner], batches, strict=True))
    for i, group in enumerate(groups):
        pools[group].append(i)
    result = []
    for i in b:
        pool = np.asarray(pools[groups[i]])
        other = pool[owner[pool] != owner[i]]
        if not len(other):
            raise ValueError("同折同批次没有其他克隆。")
        result.append(rng.choice(other))
    return np.array(result)


def predict(x, y, folds, *, alpha=100, extra=None, sister=None, shared=False):
    """每折只见其余折和可选的单早训练克隆，同一模型可同时预测两姐妹。"""
    tests = x[None] if sister is None else np.stack((x, sister))
    result = np.empty((*tests.shape[:2], y.shape[1]))
    for k in range(5):
        mask = folds == k
        train, labels = x[~mask], y[~mask]
        if extra is not None:
            train, labels = np.vstack((train, extra[0])), np.vstack((labels, extra[1]))
        test = np.vstack(tests[:, mask])
        if shared:
            train, test = shared_scale(train, test)
        f = clone_fit(train, labels, test, alpha=alpha, standardize=not shared)
        result[:, mask] = f.reshape(len(tests), -1, y.shape[1])
    return result[0] if sister is None else result


def variance(a, b):
    """同一模型对随机两姐妹的预测分歧给出平均预测的极限收益分子。"""
    return ((a - b) ** 2).sum(1) / 2


def draws(sizes, seed, repeats, width=2):
    """固定克隆五折，逐次在克隆内打乱细胞，同一有序前缀供各剂量和模拟共用。"""
    folds = np.random.default_rng(seed).permutation(len(sizes)) % 5
    rng = np.random.default_rng([seed, 1])
    owner = np.repeat(np.arange(len(sizes)), sizes)
    starts = np.cumsum(sizes) - sizes
    for _ in range(repeats):
        order = np.lexsort((rng.random(len(owner)), owner))
        yield folds, order[starts + np.arange(width)[:, None]]


def compare(
    c: Cohort,
    out: Path,
    *,
    singles=None,
    depth=None,
    curve=0,
    repeats=20,
    primary_only=False,
    shared=False,
):
    """各设置共享分折和有序抽样。逐克隆先在每个种子内平均，再在五个种子间平均。"""
    x, z, sizes = np.concatenate(c.xs), c.targets, c.sizes
    n = len(z)
    owner = np.repeat(np.arange(n), sizes)
    batches = np.concatenate(c.batches)
    if shared and (curve or depth or singles is not None):
        raise ValueError("共用尺度只比较一个和两个细胞。")
    mode = "shared" if shared else "curve" if curve else "depth" if depth else "main"
    losses = defaultdict(lambda: np.zeros((5, n)))
    base = disagreement(z, z)
    for seed in range(5):
        unrelated, thinning = (np.random.default_rng([seed, i]) for i in (2, 3))
        for folds, rows in draws(sizes, seed, repeats, curve or 2):
            a, b = x[rows[:2]]
            answers = {}
            if not shared and (primary_only or depth or curve):
                answers["one"] = predict(a, z, folds)
            if shared:
                for strength in (30, 100):
                    for key, values in (("one", a), ("two", (a + b) / 2)):
                        answers[f"{key}_{strength}"] = predict(
                            values, z, folds, alpha=strength, shared=True
                        )
            elif primary_only:
                answers["two"] = predict((a + b) / 2, z, folds)
            elif depth:
                u, v = depth(rows, thinning)
                answers["half"] = predict(u, z, folds)
                answers["two_half"] = predict((u + v) / 2, z, folds)
            elif curve:
                for m in range(2, curve + 1):
                    answers[str(m)] = predict(x[rows[:m]].mean(0), z, folds)
            else:
                both = (a + b) / 2
                d = x[donors(rows[1], owner, batches, folds, unrelated)]
                answers["two"] = predict(both, z, folds)
                answers["unrelated"] = predict((a + d) / 2, z, folds)
                answers["one"], second = predict(a, z, folds, sister=b)
                losses["V"][seed] += variance(answers["one"], second)
                for key, values in (("one", a), ("two", both)):
                    for alpha in (10, 1000):
                        answers[f"{key}_{alpha}"] = predict(values, z, folds, alpha=alpha)
                    if singles is not None:
                        answers[key + "_extra"] = predict(values, z, folds, extra=singles)
            for key, pred in answers.items():
                losses[key][seed] += ((pred - z) ** 2).sum(1) + base
    means = {k: v.mean(0) / repeats for k, v in losses.items()}
    (out / "private").mkdir(parents=True, exist_ok=True, mode=0o700)
    np.savez(out / "private" / f"{mode}.npz", ids=c.ids, Z=z, **means)
    w = draw_weights(n, 0, 10_000)
    t = total_variation_scale(z, w)
    valid = t > 0
    points = 100 / np.where(valid, t, 1)
    scores = {k: 100 - points * (w @ v) for k, v in means.items() if k != "V"}
    result = {"n": n, "scores": {k: interval(v, valid) for k, v in scores.items()}}
    if shared:
        gains, by_seed = {}, {}
        for strength in ("30", "100"):
            a, b = "one_" + strength, "two_" + strength
            gain = scores[b] - scores[a]
            gains[strength] = interval(gain, valid) if primary_only else band(gain, valid, 3)
            by_seed[strength] = ((losses[a] - losses[b]).mean(1) * points[0] / repeats).tolist()
        return dict(result, post_hoc=True, gains=gains, by_seed=by_seed)
    one = scores["one"]
    if curve or depth:
        for k in sorted(scores.keys() - {"one"}):
            result[k + "_minus_one"] = interval(scores[k] - one, valid)
        if depth:
            result["two_half_minus_half"] = interval(scores["two_half"] - scores["half"], valid)
        return result
    gain = scores["two"] - one
    result["primary"] = interval(gain, valid) if primary_only else band(gain, valid, 3)
    result["by_seed"] = ((losses["one"] - losses["two"]).mean(1) * points[0] / repeats).tolist()
    if primary_only:
        return result
    result["unrelated_minus_one"] = interval(scores["unrelated"] - one, valid)
    result["limit"] = interval(points * (w @ means["V"]), valid)
    for suffix in ("10", "1000", "extra"):
        if "two_" + suffix in scores:
            result[suffix] = interval(scores["two_" + suffix] - scores["one_" + suffix], valid)
    # 双孔子集沿用原留出预测，只在该子集上重新估计尺度和上限。
    p = c.take(c.paired).proportions()
    w = draw_weights(len(p), 0, 10_000)
    t = total_variation_scale(z[c.paired], w)
    points = 100 / np.where(t > 0, t, 1)
    ceiling = 100 - points * (w @ disagreement(p[:, 0], p[:, 1]))
    one, two = (100 - points * (w @ means[k][c.paired]) for k in ("one", "two"))
    gap, recovered = ceiling - one, two - one
    result["paired"] = {
        "n": len(p),
        "ceiling": interval(ceiling, t > 0),
        "one": interval(one, t > 0),
        "two": interval(two, t > 0),
        "gap": interval(gap, t > 0),
        "recovered": interval(recovered, t > 0),
        "fraction": interval(recovered / np.where(gap != 0, gap, 1), (t > 0) & (gap != 0)),
    }
    return result


def thin(counts, rng):
    """在归一化之前将每个基因的分子数独立二项抽稀，保留全深度原件。"""
    half = counts.copy()
    half.data = rng.binomial(half.data, 0.5)
    return half


def early_counts(name, raw, ids):
    """按原适配器的基因和细胞顺序读取早期整数计数，保留参考统计所需的分块。"""
    if name == "celltag":
        cells, genes = celltag.read_cells(raw)
        if not np.array_equal(ids, [c.name for c in cells if not c.culture]):
            raise ValueError("早期文库顺序不符。")
        with h5py.File(raw / celltag.fetch.MATRICES["d2_5"]) as data:
            m = data["matrix"]
            arrays = tuple(m[k][:] for k in ("data", "indices", "indptr"))
            x = csr_array(arrays, shape=tuple(m["shape"][:][::-1]))[:, :genes]
            return [x[i : i + 2048] for i in range(0, len(ids), 2048)]
    table = strack.annotations.read(raw / strack.fetch.ANNOTATIONS)
    cells = sorted((c for c in strack.select(table) if c.day == 7), key=lambda c: c.cell)
    if not np.array_equal(ids, [c.cell for c in cells]):
        raise ValueError("早期文库顺序不符。")
    blocks = []
    for lib, (day, _) in strack.LIBRARIES.items():
        if day == 7:
            idx = strack.library_index(raw, lib, table, cells)
            mminfo(idx.path)  # 先加载矩阵读取库，线程限制才会覆盖它。
            with threadpool_limits(limits=1):
                x = mmread(idx.path, spmatrix=False).tocsc()[:, idx.columns]
            blocks.append(x[idx.rows, :].T)
    return blocks


def projection(name: str, raw: Path, study: Study, c: Cohort):
    """仅在无条码早期细胞拟合原坐标，核对全深度投影后固定基因、尺度和主成分。"""
    cells = study.cells
    early = np.isin(cells.day, study.questions[0].start_days)
    ids, clones = cells.cell[early], cells.clone[early]
    blocks = early_counts(name, raw, ids)
    ref = clones == ""
    x = [expression.normalize(b.tocsc()) for b in blocks]
    masks = np.split(ref, np.cumsum([b.shape[0] for b in blocks])[:-1])
    refs = [b[m] for b, m in zip(x, masks, strict=True)]
    if name == "celltag":
        mean, var, n = np.zeros((3, x[0].shape[1]))
        for block in refs:
            mean, var, n = incr_mean_variance_axis(
                block, axis=0, last_mean=mean, last_var=var, last_n=n
            )
    else:
        mean, var = mean_variance_axis(vstack(refs, format="csc"), axis=0)
    genes = expression.variable_genes(mean, var)
    selected = expression.SelectedGenes(
        vstack([b[:, genes] for b in x], format="csc"), ref, mean[genes], np.sqrt(var[genes])
    )
    pca = PCA(n_components=expression.COMPONENTS, svd_solver="covariance_eigh")
    pca.fit(selected.standardized(ref))
    expected = cells.features[early]
    for mask in (ref, ~ref):
        if not np.array_equal(pca.transform(selected.standardized(mask)), expected[mask]):
            raise ValueError("全深度未能重现早期坐标。")
    # 与 cohort 的克隆顺序和克隆内细胞编号顺序一致。
    pos = np.lexsort((ids, clones))
    rows = pos[np.isin(clones[pos], c.ids)]
    np.testing.assert_array_equal(expected[rows], np.concatenate(c.xs))
    counts = vstack(blocks, format="csr")[rows]

    def project(indices, rng):
        """只抽稀本次抽中的两行，归一化仍使用该细胞的所有内源基因。"""
        half = thin(counts[indices.ravel()], rng)
        values = expression.normalize(half.tocsc())[:, genes].toarray()
        values = np.clip((values - selected.mean) / selected.std, -8, 8)
        return pca.transform(values).reshape(2, len(c.ids), -1)

    return project


def watermelon(folder: Path, out: Path, *, shared=False) -> None:
    """用制表时的早期坐标，标准体检通过后只比较一个和两个细胞。候选数只作记录。"""
    config = checked_config(Path(__file__).with_name("watermelon"), folder, "study.toml")
    study = load_study(config)
    full = cohort(study, tuple(sorted(study.questions[0].keep)))
    c = full.take(full.sizes >= 2)
    if c.xs[0].shape[1] != 50:
        raise ValueError("需要 50 维早期坐标。")
    candidates = json.loads((folder / "screening.json").read_text())["eligible_two_early"]
    print(
        f"早晚均观测 {len(full.ids)}，其中至少两早 {len(c.ids)}，较候选减少 {candidates - len(c.ids)}。"
    )
    write_report(compare(c, out, primary_only=True, shared=shared), out / "summary.json")


def main() -> None:
    """按登记人数核对早期队列，再分别锁定常规比较和等测序量对照。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["larry", "celltag", "strack", "watermelon"])
    parser.add_argument("culture", type=Path)
    parser.add_argument("out", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--shared", action="store_true", help="事后比较共用尺度下的一个和两个细胞")
    modes.add_argument("--raw", type=Path, help="仅运行等测序量对照")
    args = parser.parse_args()
    if args.name == "watermelon":
        if args.raw:
            parser.error("Watermelon 只做独立验证。")
        watermelon(args.culture, args.out, shared=args.shared)
        return
    study, _, full = study_pair(args.name, args.culture)
    c = full.take(full.sizes >= 2)
    expected = {"larry": (445, 114), "celltag": (295, 113), "strack": (618, 128)}
    if (len(c.ids), c.paired.sum()) != expected[args.name] or c.xs[0].shape[1] != 50:
        raise ValueError("主比较人数或坐标维数与登记不符。")
    if args.shared:
        write_report(compare(c, args.out, shared=True), args.out / "summary.json")
        return
    if args.raw:
        if args.name == "larry":
            parser.error("LARRY 无原始计数。")
        early = aligned(study, args.culture / "data/features_early.npz")
        depth = projection(args.name, args.raw, early, c)
        report = compare(c, args.out, depth=depth)
        report["full_depth_verified"] = True
    else:
        s = full.take(full.sizes == 1)
        report = compare(c, args.out, singles=(np.concatenate(s.xs), s.targets))
        if args.name != "celltag":
            m, n = (3, 155) if args.name == "larry" else (4, 206)
            sub = c.take(c.sizes >= m)
            if len(sub.ids) != n:
                raise ValueError("剂量曲线人数与登记不符。")
            report["curve"] = compare(sub, args.out, curve=m)
    report["intervals"] = "次要比较的 95% 区间仅作描述。主要比较另报三组校正区间。"
    write_report(report, args.out / "summary.json")


if __name__ == "__main__":
    main()
