"""在打分前核对姐妹相似度、个别文库、跨批次条码和早晚细胞的邻近程度，只报告发现。"""

import math
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]

from .types import Array, Cells, Check, CheckStatus, Question, Study

# 每个文库最多取这么多对姐妹，随机参照也抽同样的固定对数。
_PAIRS = 2000
_SHUFFLES = 200
# 与随机游走的建图参数独立，见设计稿第 4.4 节。
_MIXING_LIMIT = 2000
_NEIGHBORS = 15


def _sisters(clones: Array, rng: np.random.Generator) -> Array:
    """在文库里先随机排列，再按克隆稳定分组。每个细胞至多入选一对，奇数个时随机剩下一个。"""
    order = rng.permutation(len(clones))
    order = order[np.argsort(clones[order], kind="stable")]
    names = clones[order]
    starts = np.r_[0, np.flatnonzero(names[1:] != names[:-1]) + 1]
    counts = np.diff(np.r_[starts, len(order)])
    offsets = np.arange(len(order)) - np.repeat(starts, counts)
    left = np.flatnonzero(offsets % 2 == 1) - 1
    if len(left) > _PAIRS:
        left = rng.choice(left, _PAIRS, replace=False)
    return order[np.column_stack((left, left + 1))]


def _distance(data: Array, pairs: Array) -> Array:
    """一维数组是类型编号，二维数组是特征。距离只用于排序，欧氏距离可以省去开方。"""
    left = data[pairs[..., 0]]
    right = data[pairs[..., 1]]
    if data.ndim == 1:
        return np.asarray(left != right, dtype=int)
    delta = left - right
    return np.asarray(np.einsum("...i,...i->...", delta, delta))


def _wins(reference: Array, distances: Array) -> Array:
    """在排好序的参照距离里找出每对姐妹能赢几次。胜算两次、平算一次，合并文库时保留整数。"""
    lower = np.searchsorted(reference, distances, side="left")
    upper = np.searchsorted(reference, distances, side="right")
    return np.asarray((2 * len(reference) - lower - upper).sum(axis=-1))


def _library(cells: Cells, indices: Array, rng: np.random.Generator) -> tuple[int, Array, int]:
    """返回姐妹对数、原始和打乱后的胜数、同类型参照对数。每轮共用同一批参照，只有克隆归属改变。"""
    pairs = _sisters(cells.clone[indices], rng)
    wins = np.zeros(_SHUFFLES + 1, dtype=np.int64)
    if not len(pairs):
        return 0, wins, 0
    n = len(indices)
    data: Array
    if cells.features is None:
        _, data = np.unique(cells.type[indices], return_inverse=True)
    else:
        data = np.asarray(cells.features[indices], dtype=float)
        # 按 2 的整次幂缩放，避免极端值平方后溢出，也不让除法的舍入误差打破等距平局。
        _, exponent = np.frexp(np.abs(data).max())
        np.ldexp(data, -exponent, out=data)
    # 参照可以包含真姐妹，但同一对里不能抽到同一个细胞两次。
    first = rng.integers(n, size=_PAIRS)
    second = rng.integers(n - 1, size=_PAIRS)
    second += second >= first
    reference = np.sort(_distance(data, np.column_stack((first, second))))
    wins[0] = _wins(reference, _distance(data, pairs))
    # 先固定各对的位置，再随机填入细胞，等价于保留每个克隆的大小并打乱编号。
    # 分块限制同时取出的细胞特征数，避免为 200 轮都复制整个文库。
    step = max(1, min(32000 // len(pairs), 2000000 // n))
    for start in range(1, len(wins), step):
        part = wins[start : start + step]
        shuffled = rng.permuted(np.broadcast_to(np.arange(n), (len(part), n)), axis=1)
        part[:] = _wins(
            reference, _distance(data, shuffled[:, : 2 * len(pairs)].reshape(len(part), -1, 2))
        )
    return len(pairs), wins, int(np.count_nonzero(reference == 0))


def _similarity(day: float, pairs: int, wins: Array, same_type: float | None) -> Check:
    """把各文库的胜数相加，相当于按姐妹对数加权。打乱后的胜数追平原值也要计入 p 值。"""
    values: dict[str, float] = {"pairs": pairs}
    if pairs:
        values["probability"] = float(wins[0] / (2 * _PAIRS * pairs))
    if same_type is not None:
        values["same_type"] = same_type
    status: CheckStatus = "skip"
    if pairs >= 100 and (same_type is None or same_type < 0.95):
        ties_or_better = int(np.count_nonzero(wins[1:] >= wins[0]))
        values["p"] = (1 + ties_or_better) / (1 + _SHUFFLES)
        status = "stop" if values["p"] >= 0.01 else "pass"
    return Check("similarity", status, day=day, values=values)


def _by_day(study: Study) -> list[Check]:
    """逐日、逐文库配对。个别文库的提醒独立计算，即使全日不足 100 对或类型太单一也保留。"""
    cells = study.cells
    rng = np.random.default_rng(study.seed)
    library = cells.columns[study.library] if study.library else np.full(len(cells.cell), "")
    eligible = cells.clone != ""
    if cells.features is None:
        eligible &= cells.type != ""
    checked: set[str] = set()
    suspect: set[str] = set()
    checks = []
    # 先固定输入顺序，再用种子抽样，换行序不会改变配对。
    order = np.lexsort((cells.cell, library, cells.day))
    days, starts = np.unique(cells.day[order], return_index=True)
    for day, group in zip(days, np.split(order, starts[1:]), strict=True):
        rows = group[eligible[group]]
        names, offsets = np.unique(library[rows], return_index=True)
        total = same = 0
        wins = np.zeros(_SHUFFLES + 1, dtype=np.int64)
        for name, indices in zip(names, np.split(rows, offsets[1:])):
            count, draws, matches = _library(cells, indices, rng)
            total += count
            wins += draws
            same += count * matches
            if study.library and count >= 40:
                checked.add(str(name))
                if draws[0] / (2 * _PAIRS * count) < 0.55:
                    suspect.add(str(name))
        fraction = same / (_PAIRS * total) if cells.features is None and total else None
        checks.append(_similarity(float(day), total, wins, fraction))
    status: CheckStatus = "warn" if suspect else "pass" if checked else "skip"
    checks.append(
        Check("libraries", status, values={"checked": len(checked)}, names=tuple(sorted(suspect)))
    )
    return checks


def _collisions(study: Study, question: Question) -> Check:
    """在全部带条码的结局日细胞里估计同名率。先按批次区分克隆，最后按判卷时不分批次的名字数求假姐妹占比。"""
    values: dict[str, float] = {}
    if study.batch is None:
        return Check("collisions", "skip", question.key)
    cells = study.cells
    rows = (cells.clone != "") & np.isin(cells.day, question.fate_days)
    branches: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for branch, batch, clone in zip(
        cells.columns[question.branch][rows],
        cells.columns[study.batch][rows],
        cells.clone[rows],
        strict=True,
    ):
        branches[branch].add((batch, clone))
    # 只记每个克隆是否出现。按批次和名字分别计数，就不必枚举所有克隆对。
    counts = [
        (keys, Counter(b for b, _ in keys), Counter(c for _, c in keys))
        for keys in branches.values()
    ]
    across = matches = overlap = weight = 0
    for (left, batches, names), (right, other_batches, other_names) in combinations(counts, 2):
        shared = len(left & right)
        across += len(left) * len(right) - sum(n * other_batches[b] for b, n in batches.items())
        matches += sum(n * other_names[c] for c, n in names.items()) - shared
        overlap += len(names.keys() & other_names.keys())
        # 先乘四以便用整数精确求和，最后再除回去，式子见设计稿第 4.3 节。
        weight += (2 * len(left) - shared) * (2 * len(right) - shared)
    values["overlap"] = overlap
    status: CheckStatus = "skip"
    if across:
        values["rate"] = matches / across
        if overlap:
            phi = matches * weight / (4 * across * overlap)
            values["phi"] = phi
            status = "stop" if phi >= 0.30 else "warn" if phi >= 0.05 else "pass"
    return Check("collisions", status, question.key, values=values)


def _late_fraction(points: Array) -> float:
    """前半是早期、后半是晚期。逐块找第 15 个邻居，只保留每个早期细胞分到的晚期邻居数。"""
    n = len(points) // 2
    # 统一按 2 的整次幂换单位。直接算坐标差的平方和，避免大内积相减丢掉近邻间的差异。
    points = np.ldexp(points, -np.frexp(np.abs(points).max())[1])
    hits = np.empty(n)
    for first in range(0, n, 128):
        rows = slice(first, min(first + 128, n))
        distances = cdist(points[rows], points, metric="sqeuclidean")
        np.fill_diagonal(distances[:, first:], np.inf)
        cutoff = np.partition(distances, _NEIGHBORS - 1, axis=1)[:, _NEIGHBORS - 1, None]
        closer = distances < cutoff
        tied = distances == cutoff
        # 并列者平分剩余名额，等价于随机打破平局的平均结果，避免按行序偏向早期。
        left = _NEIGHBORS - closer.sum(axis=1)
        hits[rows] = closer[:, n:].sum(axis=1) + left * tied[:, n:].sum(axis=1) / tied.sum(axis=1)
    return math.fsum(hits) / (_NEIGHBORS * n)


def _mixing(study: Study, question: Question) -> Check:
    """只按日期取无条码细胞，未注释或被类型筛选排除的细胞也参加。每道题独立从研究种子抽样。"""
    cells = study.cells
    assert cells.features is not None
    unbarcoded = cells.clone == ""
    early = np.flatnonzero(unbarcoded & np.isin(cells.day, question.start_days))
    late = np.flatnonzero(unbarcoded & np.isin(cells.day, question.fate_days))
    values: dict[str, float] = {"early": len(early), "late": len(late)}
    n = min(len(early), len(late), _MIXING_LIMIT)
    if n < 100:
        return Check("mixing", "skip", question.key, values=values)
    rng = np.random.default_rng(study.seed)
    samples = []
    for rows in (early, late):
        ordered = rows[np.argsort(cells.cell[rows])]
        samples.append(rng.choice(ordered, n, replace=False))
    fraction = _late_fraction(cells.features[np.concatenate(samples)].astype(float, copy=False))
    values.update(sample=n, late_fraction=fraction)
    return Check("mixing", "warn" if fraction < 0.05 else "pass", question.key, values=values)


def inspect(study: Study) -> tuple[Check, ...]:
    """报告每天的相似度、异常文库和逐题检查，无法估计的数值不写。

    similarity 的 pairs 是姐妹对数，probability 是姐妹更近的概率，p 是置换检验的概率，
    只用类型时 same_type 是参照对的同类型比例。libraries 的 checked 是可检查的文库数，
    异常文库列在 names。collisions 的 rate 是跨批次同名率，overlap 是各分支对的同名数之和，
    phi 是假姐妹占比。mixing 的 early 和 late 是两边无条码细胞数，sample 是每边抽样数，
    late_fraction 是早期细胞近邻中晚期细胞的平均占比。所有比例均以 1 表示百分之百。
    """
    checks = _by_day(study)
    checks.extend(_collisions(study, question) for question in study.questions)
    if study.cells.features is not None:
        checks.extend(
            _mixing(study, q) for q in study.questions if q.start_days and q.outcome == "type"
        )
    return tuple(checks)
