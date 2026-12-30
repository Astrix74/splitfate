"""对照枚举真值，测量分孔重复性、留出概率分差及有限样本检验的失效范围。"""

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binom

from benches.reliability import directional, draw_weights, e_value, total_variation_scale
from splitfate import split_shares


@dataclass(frozen=True)
class Scenario:
    """一项合成试验的固定参数。每孔 m 个细胞，s 和 a 分别控制起点和观测信号。"""

    name: str
    n: int = 300
    m: int = 4
    pi: float = 0.5
    s: float = 0.6
    a: float = 0.65
    shared: float = 0.0
    shift: float = 0.0
    mismatch: float = 0.0
    opposed: float = 0.0
    select: bool = False
    local: float = 0.0


def cases() -> list[Scenario]:
    """沿方案的顺序指定独立随机流，保留所有压力测试和新增的孔内相关对照。"""
    return [
        Scenario("base"),
        *(Scenario(f"n{n}", n=n) for n in [30, 100, 1000]),
        *(Scenario(f"m{m}", m=m) for m in [1, 12]),
        *(Scenario(f"pi{p}", pi=p) for p in [0.1, 0.02, 0.005]),
        *(Scenario(f"s{s}", s=s) for s in [0, 0.3, 0.9]),
        *(Scenario(f"a{a}", a=a) for a in [0, 1]),
        Scenario("rare_single", m=1, pi=0.02),
        *(Scenario(f"shared{h}", shared=h) for h in [0.3, 0.6]),
        Scenario("shift", shift=0.15),
        *(Scenario(f"mismatch{e}", mismatch=e) for e in [0.1, 0.4, 1]),
        Scenario("opposed", opposed=0.15),
        Scenario("selection", s=0, m=1, select=True),
        Scenario("local4", local=0.6),
        Scenario("local12", local=0.6, m=12),
    ]


def _mixture(sc: Scenario, p: float) -> list[tuple[float, float, float]]:
    """枚举给定起点下各潜在分支概率对及权重，不生成试验样本。"""
    latent = [(1 - p, 0.0), (p, 1.0)]
    if sc.shared:
        return [(w, p + sc.shared * (u - p), p + sc.shared * (u - p)) for w, u in latent]
    if sc.local:
        return [
            (w * v, p + sc.local * (u - p), p + sc.local * (z - p))
            for w, u in latent
            for v, z in latent
        ]
    if sc.opposed:
        return [(0.5, p + d, p - d) for d in [sc.opposed, -sc.opposed]]
    if sc.mismatch:
        return [
            (1 - sc.mismatch, p, p),
            (sc.mismatch * (1 - sc.pi), p, sc.pi * (1 - sc.s)),
            (sc.mismatch * sc.pi, p, sc.pi * (1 - sc.s) + sc.s),
        ]
    return [(1.0, p + sc.shift, p - sc.shift)]


def _enumerate(sc: Scenario) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """独立枚举起点、观测、孔内计数四维联合律，并在筛选之后重新归一化。"""
    counts = np.arange(sc.m + 1)
    mass = np.zeros((2, 2, sc.m + 1, sc.m + 1))
    for z, prior in enumerate((1 - sc.pi, sc.pi)):
        for w, l, r in _mixture(sc, sc.pi * (1 - sc.s) + sc.s * z):
            assert 0 <= l <= 1 and 0 <= r <= 1
            joint = np.outer(binom.pmf(counts, sc.m, l), binom.pmf(counts, sc.m, r))
            for x, prob in enumerate((1 - sc.pi, sc.pi)):
                mass[z, x] += prior * (sc.a * int(z == x) + (1 - sc.a) * prob) * w * joint
    if sc.select:
        mass *= np.where(counts[:, None] == counts[None, :], 1.0, 0.25)
    ix = np.nonzero(mass > 0)
    return mass[ix] / mass.sum(), ix[0], ix[1], ix[2] / sc.m, ix[3] / sc.m


def _truth(sc: Scenario) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """只用离散总体和单后代的平方误差计算各项真值，另给两种最优预测查表。"""
    prob, z, x, left, right = _enumerate(sc)
    mean = (left + right) / 2
    mu = prob @ mean
    t = 2 * mu * (1 - mu)
    oracle = np.bincount(z, prob * mean) / np.bincount(z, prob)
    observed = np.bincount(x, prob * mean) / np.bincount(x, prob)
    f = sc.pi + sc.a * sc.s * (x - sc.pi)
    d = prob @ (left * (1 - right) + (1 - left) * right)
    # 直接数 2m 条记录中，第一条阴性另一条阳性及反向的概率。
    positive = np.rint(mean * 2 * sc.m)
    pool = prob @ (2 * positive * (2 * sc.m - positive) / (2 * sc.m * (2 * sc.m - 1)))
    loss = {}
    for name, pred in (
        ("oracle", oracle[z]),
        ("observed", observed[x]),
        ("F", f),
        ("shrink", sc.pi + 0.5 * (f - sc.pi)),
        ("constant", mu),
    ):
        loss[name] = prob @ (2 * mean * (1 - pred) ** 2 + 2 * (1 - mean) * pred**2)
    out = {name: float(1 - value / t) for name, value in loss.items()}
    out.update(
        T=float(t),
        R=float(1 - d / t),
        U=float(1 - prob @ (2 * mean * (1 - mean)) / t),
        H=out["oracle"],
        G=float((loss["F"] - d) / t),
        threshold=float(1 - d / loss["F"]),
        pool=float((d - pool) / t),
        mu=float(mu),
    )
    return out, oracle, observed


def truth(sc: Scenario) -> dict[str, float]:
    """提供不依赖主计分实现的总体参照，供单元测试与复算使用。"""
    return _truth(sc)[0]


def generate(sc: Scenario, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """逐克隆独立生成状态、测量和两个分支；被选择机制淘汰的克隆另行补足。"""
    chunks = []
    left = sc.n
    while left:
        n = 2 * left if sc.select else left
        z = rng.binomial(1, sc.pi, n)
        x = np.where(rng.random(n) < sc.a, z, rng.binomial(1, sc.pi, n))
        p = sc.pi + sc.s * (z - sc.pi)
        branches = np.repeat(p[:, None], 2, axis=1)
        if sc.shared:
            branches += sc.shared * (rng.binomial(1, p) - p)[:, None]
        if sc.local:
            branches += sc.local * (rng.binomial(1, branches) - branches)
        if sc.mismatch:
            other = sc.pi + sc.s * (rng.binomial(1, sc.pi, n) - sc.pi)
            branches[:, 1] = np.where(rng.random(n) < sc.mismatch, other, p)
        if sc.shift or sc.opposed:
            offset = sc.shift + sc.opposed * rng.choice([-1.0, 1.0], n)
            branches[:, 0] += offset
            branches[:, 1] -= offset
        b = rng.binomial(sc.m, branches) / sc.m
        keep = np.ones(n, dtype=bool)
        if sc.select:
            keep = (b[:, 0] == b[:, 1]) | (rng.random(n) < 0.25)
        ids = np.flatnonzero(keep)[:left]
        chunks.append((z[ids], x[ids], b[ids]))
        left -= len(ids)
    return tuple(np.concatenate(v) for v in zip(*chunks, strict=True))


def _rate(values: list[bool]) -> dict[str, Any]:
    """每项决策的记数、比例和二项模拟标准误，空集合不作零处理。"""
    n = len(values)
    p = float(np.mean(values)) if n else None
    return {
        "trials": n,
        "count": int(sum(values)),
        "rate": p,
        "mcse": float(np.sqrt(p * (1 - p) / n)) if n else None,
    }


def _summarize(rows: list[tuple[float, bool, int]], target: float) -> dict[str, Any]:
    """按有限真值分开报告未定义试验、偏差、均方根误差和覆盖率的模拟误差。"""
    if not rows:
        return {"valid": 0, "target": target}
    x, covered, counts = map(np.asarray, zip(*rows, strict=True))
    err = x - target
    rmse = float(np.sqrt(np.mean(err**2)))
    rate = _rate(covered.tolist())
    return {
        "valid": len(x),
        "target": target,
        "mean": float(np.mean(x)),
        "bias": float(err.mean()),
        "rmse": rmse,
        "bias_mcse": float(err.std(ddof=1) / np.sqrt(len(x))),
        "rmse_mcse": float((err**2).std(ddof=1) / np.sqrt(len(x)) / (2 * rmse)) if rmse else 0.0,
        "coverage": rate["rate"],
        "coverage_mcse": rate["mcse"],
        "min_draws": int(counts.min()),
        "mean_draws": float(counts.mean()),
    }


def _reject(values: np.ndarray) -> bool:
    """对同次重抽的损失分差判断双侧百分位区间是否排除零。"""
    lo, hi = np.quantile(values, [0.025, 0.975])
    return bool(lo > 0 or hi < 0)


def _measure(
    b: np.ndarray, forecasts: dict[str, np.ndarray], rng: np.random.Generator, m: int, draws: int
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """由两孔比例估计每批预测的得分与分差，先算逐克隆量再同步抽克隆。"""
    y = b.mean(1)
    z = np.column_stack((1 - y, y))
    w = draw_weights(len(b), int(rng.integers(2**32)), draws)
    total = total_variation_scale(z, w)
    valid = total > 0
    t = np.where(valid, total, np.nan)
    d = b.sum(1) - 2 * b.prod(1)
    f = forecasts["F"]
    loss = 2 * ((f - y) ** 2 + y * (1 - y))
    n = 2 * (b[:, 0] - f) * (b[:, 1] - f)
    sign = rng.choice([-1.0, 1.0], len(b))
    equal = sign * (2 * y - 1)
    rows = {
        "R": d,
        "U": 2 * y * (1 - y),
        "G": n,
        "pool": d - 2 * y * (1 - y) * 2 * m / (2 * m - 1),
        "null": equal,
    }
    for name, pred in forecasts.items():
        rows[name] = 2 * ((pred - y) ** 2 + y * (1 - y))
    values = w @ np.column_stack(list(rows.values()))
    res = {k: v for k, v in zip(rows, values.T, strict=True)}
    # 这一列由等概率符号和整数计数定义，精确分子在 1/(nm) 的格点上。
    units = len(b) * m
    exact = res["null"] * units
    if np.max(abs(exact - np.rint(exact))) > 1e-6:
        raise ValueError("离散对照的分子不在整数格点上。")
    res["null"] = np.rint(exact) / units
    res["threshold"] = np.divide(
        res["G"], res["F"], out=np.full(len(t), np.nan), where=(res["F"] > 0) & valid
    )
    for k in ("R", "U", *forecasts):
        res[k] = 1 - res[k] / t
    for k in ("G", "pool", "null"):
        res[k] /= t
    return res, valid, n, loss


def experiment(
    sc: Scenario, index: int, *, repeats: int = 1000, draws: int = 2000
) -> dict[str, Any]:
    """一次运行一个预定场景，对照独立真值和公开公式，完整保留失败计数。"""
    target, optimal, observed = _truth(sc)
    results = {
        k: []
        for k in (
            "R",
            "F",
            "G",
            "U",
            "threshold",
            "pool",
            "oracle",
            "observed",
            "shrink",
            "constant",
        )
    }
    errors = []
    e_null = []
    directions = []
    shuffled = []
    checks = 0
    for trial in range(repeats):
        rng = np.random.default_rng([261229, index, trial])
        z, x, b = generate(sc, rng)
        y = b.mean(1)
        f = sc.pi + sc.a * sc.s * (x - sc.pi)
        forecasts = {
            "F": f,
            "oracle": optimal[z],
            "observed": observed[x],
            "shrink": sc.pi + 0.5 * (f - sc.pi),
            "constant": np.full(sc.n, target["mu"]),
        }
        n = 2 * (b[:, 0] - f) * (b[:, 1] - f)
        loss = 2 * ((f - y) ** 2 + y * (1 - y))
        p = np.stack([1 - b, b], axis=2)
        prediction = np.column_stack([1 - f, f])
        if -1e-12 <= target["threshold"] <= 1:
            e_null.append(bool(e_value(n, loss, max(0.0, target["threshold"])) >= 20))
        directions.append(bool(directional(p, prediction, index * repeats + trial)["e"] >= 20))
        if b.max() == b.min() and b.max() in (0, 1):
            errors.append(False)
            continue
        values, valid, n2, l2 = _measure(b, forecasts, rng, sc.m, draws)
        main = split_shares(list(p), prediction)
        if max(
            abs(values["F"][0] - main[0]),
            abs(values["G"][0] - main[1]),
            abs(values["R"][0] - (1 - main[2])),
        ) > 1e-10 or not (np.array_equal(n, n2) and np.array_equal(loss, l2)):
            raise ValueError("实测与公开公式不符，停止。")
        checks += 1
        errors.append(_reject(values["null"][1:][valid[1:]]) if valid[1:].any() else False)
        ordinary = [name for name in results if name != "threshold"]
        block = np.column_stack([values[k][1:] for k in ordinary])[valid[1:]]
        if len(block):
            limits = np.quantile(block, [0.025, 0.975], axis=0)
            for j, key in enumerate(ordinary):
                lo, hi = limits[:, j]
                results[key].append(
                    (values[key][0], lo - 1e-12 <= target[key] <= hi + 1e-12, len(block))
                )
        q = values["threshold"]
        good = q[1:][np.isfinite(q[1:])]
        if np.isfinite(q[0]) and len(good):
            lo, hi = np.quantile(good, [0.025, 0.975])
            results["threshold"].append(
                (q[0], lo - 1e-12 <= target["threshold"] <= hi + 1e-12, len(good))
            )
        order = rng.permutation(len(b))
        a, c = b[:, 0], b[order, 1]
        u = (a + c) / 2
        t = 2 * u.mean() * (1 - u.mean()) + 2 * u.var() / (len(u) - 1)
        shuffled.append(1 - (a + c - 2 * a * c).mean() / t)
    metrics = {key: _summarize(rows, target[key]) for key, rows in results.items()}
    limits = []
    if sc.name in {"base", "n1000", "m1", "m12", "pi0.1", "s0.3", "s0.9", "a0", "a1"}:
        for key in ("R", "F", "G"):
            item = metrics[key]
            if not item["valid"] or abs(item["bias"]) > max(0.01, 3 * item["bias_mcse"]):
                limits.append(key + " bias")
            if not item["valid"] or item["rmse"] > 0.12:
                limits.append(key + " rmse")
            if not item["valid"] or not 0.92 <= item["coverage"] <= 0.98:
                limits.append(key + " coverage")
        if (
            np.mean(errors) > 0.075
            or (e_null and np.mean(e_null) > 0.075)
            or np.mean(directions) > 0.075
        ):
            limits.append("false decisions")
    if sc.local or sc.name == "m1":
        pool = metrics["pool"]
        if not pool["valid"] or abs(pool["bias"]) > max(0.01, 3 * pool["bias_mcse"]):
            limits.append("pool bias")
    return {
        "case": asdict(sc),
        "index": index,
        "replicates": repeats,
        "draws": draws,
        "truth": target,
        "checks": checks,
        "metrics": metrics,
        "failed_limits": limits,
        "wrong_winner": _rate(errors),
        "threshold_test": _rate(e_null),
        "direction": _rate(directions),
        "shuffle_mean": float(np.mean(shuffled)) if shuffled else None,
        "shuffle_mcse": float(np.std(shuffled, ddof=1) / np.sqrt(len(shuffled)))
        if len(shuffled) > 1
        else None,
    }


def product_forecasts(y: np.ndarray) -> np.ndarray:
    """用其他四折同位置的答案乘积预测，确保任意一个预测从未读取自身标签。"""
    return np.stack([np.prod(np.delete(y, j, axis=0), axis=0) for j in range(len(y))])


def calibration(repeats: int = 1000, draws: int = 2000) -> dict[str, Any]:
    """真风险相等时分别重抽克隆、五元组，再用独立预测对照错误判优率。"""
    decisions = {key: [] for key in ("naive", "grouped", "independent")}
    for j in range(repeats):
        rng = np.random.default_rng([261229, 100, j])
        y = rng.choice([-1, 1], size=(5, 60))
        matched = product_forecasts(y) * y
        other = rng.choice([-1, 1], size=y.shape) * y
        for name, signs in (
            ("naive", matched.ravel()),
            ("grouped", matched[0]),
            ("independent", other.ravel()),
        ):
            # 两个纯标签预测相反，分母同号，重抽的正分差个数精确服从二项分布。
            size = len(signs)
            differences = 2 * rng.binomial(size, np.mean(signs > 0), draws) - size
            decisions[name].append(_reject(differences))
    return {k: _rate(v) for k, v in decisions.items()}


def main() -> None:
    """按场景单独保存可验证汇总；小规模计时不输出用于决策的指标。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--case", type=int, action="append")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    targets = cases()
    for index in args.case or range(len(targets) + 1):
        sc = targets[index] if index < len(targets) else None
        name = sc.name if sc else "fold_product"
        t = time.perf_counter()
        reps = 4 if args.pilot else 1000
        result = experiment(sc, index, repeats=reps) if sc else calibration(reps)
        print(name, reps, round(time.perf_counter() - t, 3), flush=True)
        if not args.pilot:
            with (args.out / f"{name}.json").open("x") as out:
                json.dump(result, out, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
