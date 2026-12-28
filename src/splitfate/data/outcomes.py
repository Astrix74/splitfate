"""按时间、组和分支整理结局，计算数值题的量纲和分支统计量。"""

import math
from dataclasses import dataclass, field

from ..errors import InputError, Location
from .sheets import Sheet, check_spelling

# 分支按类别或数值归集权重，保留每条记录供稳定求和和拆分使用。
type _Branch = dict[str | float, list[float]]


@dataclass
class Outcomes:
    """保存结局表名和一个时间点的各组分支，等全表读完后再计算分支统计量。"""

    where: Location
    groups: dict[str, dict[str, _Branch]] = field(default_factory=dict)
    # 只有读完观测表后才知道哪些组参加计算。先为每组保留绝对值最大的一行。
    peaks: dict[str, tuple[float, Location]] = field(default_factory=dict)


def read_outcomes(table: Sheet) -> tuple[dict[float | None, Outcomes], tuple[str, ...], bool]:
    """按时间、组和分支归集结局。是否能拆分由整张表的权重决定。"""
    numeric = "value" in table.columns
    if numeric == ("outcome" in table.columns):
        check_spelling(table.header, table.columns, ("outcome", "value"))
        reason = "同时包含" if numeric else "缺少"
        raise InputError(
            f"{table.header.zh}，{reason} outcome 和 value 列。请只保留一列，类别用 outcome，数值用 value。",
            f"Use exactly one outcome column in {table.header.en}, outcome for classes or value for numbers.",
        )
    check_spelling(table.header, table.columns, ("weight", "time"))
    times: dict[float | None, Outcomes] = {}
    classes: set[str] = set()
    weighted = False
    # 同一分支的记录可以交错出现。逐行维护极值，报错时可以指出刚刚越界的行。
    bounds: dict[tuple[float | None, str, str], tuple[float, float]] = {}
    for row in table.rows:
        group = row.label("group")
        name = row.label("branch")
        outcome: str | float
        if numeric:
            outcome = row.value()
        else:
            outcome = row.label("outcome")
            classes.add(outcome)
        weight = row.number("weight") if "weight" in row.values else 1.0
        if not 1e-100 <= weight <= 1e100:
            raise InputError(
                f"{row.where.zh}，weight 列超出范围，请填写 1e-100 到 1e100 之间的正数。",
                f"Enter a positive weight from 1e-100 to 1e100 in {row.where.en}.",
            )
        weighted |= weight != 1.0
        time = row.time() if "time" in row.values else None
        if "weight" in row.values:
            key = time, group, name
            low, high = bounds.get(key, (weight, weight))
            low, high = min(low, weight), max(high, weight)
            if high / low > 1e12 * (1 + 1e-9):
                raise InputError(
                    f"{row.where.zh}，weight 列在组 {group} 的分支 {name} 中最大与最小权重之比超过 1e12，请核对权重。",
                    f"Check weight in {row.where.en} because the ratio of largest to smallest weight exceeds 1e12 in group {group}, branch {name}.",
                )
            bounds[key] = low, high
        if time not in times:
            times[time] = Outcomes(table.name)
        if isinstance(outcome, float):
            peaks = times[time].peaks
            if group not in peaks or abs(outcome) > peaks[group][0]:
                peaks[group] = abs(outcome), row.where
        branches = times[time].groups.setdefault(group, {})
        branches.setdefault(name, {}).setdefault(outcome, []).append(weight)
    return times, tuple(sorted(classes)), weighted


def class_proportions(branch: _Branch, classes: tuple[str, ...]) -> list[float]:
    """按全表类序补零。先按最大权重缩放，避免有限正数累加时溢出。"""
    scale = max(max(values) for values in branch.values())
    totals = [math.fsum(w / scale for w in branch.get(c, ())) for c in classes]
    total = math.fsum(totals)
    return [v / total for v in totals]


def check_magnitude(value: float, limit: float, where: Location, when: Location) -> None:
    """结局和预测共用评估组的尺度，指出越界记录在原表中的位置。"""
    if abs(value) > limit:
        raise InputError(
            f"{where.zh}，{when.zh}的 value 列绝对值超过评估组变化幅度的 10 亿倍，差别太小，算不准。"
            "请先从所有结局和预测中减去同一个数。",
            f"In {where.en} at {when.en}, the magnitude in value exceeds a billion times the "
            "variation of the scored groups. Please subtract the same number from all outcomes and predictions.",
        )


def numeric_limit(
    outcomes: Outcomes, eligible: set[str], when: Location, low: float, high: float
) -> float:
    """在汇总分支之前按原始记录算出 docs/specs/scoring.md 的 √M，返回结局和预测共用的绝对值上限。"""
    # 全部相同的结局已单独报错。先把结局缩放到 [0, 1]，避免极小的差别平方后变成零。
    scale = high - low
    records = []
    for group in eligible:
        branches = outcomes.groups[group]
        for branch in branches.values():
            # 每组等权，组内每个分支等权，只有分支内的记录按表中权重分配。
            total = math.fsum(w for weights in branch.values() for w in weights)
            for value, weights in branch.items():
                weight = math.fsum(weights) / total / len(branches)
                records.append(((float(value) - low) / scale, weight))
    mean = math.fsum(x * w for x, w in records) / len(eligible)
    variance = math.fsum((x - mean) ** 2 * w for x, w in records) / len(eligible)
    deviation = math.sqrt(variance) * scale

    # 有效重抽样的总变异可能只有原来的 1e-12 倍。这个下限让最大预测损失除以它后仍是有限数。
    if deviation < 1e-46:
        raise InputError(
            f"{outcomes.where.zh}，value 列在{when.zh}的变化幅度太小，算不准。"
            "请给结局和预测换个单位，让数值的差别变大。",
            f"In {outcomes.where.en} at {when.en}, the variation in value is too small to score "
            "reliably. Use a smaller unit for both outcomes and predictions.",
        )
    return 1e9 * deviation


def branch_moments(branch: _Branch) -> tuple[float, float, int]:
    """按记录权重求分支平均和方差。在分支内先减去一个固定值，保留大数之间的小差别。"""
    count = sum(map(len, branch.values()))
    if len(branch) == 1:
        return float(next(iter(branch))), 0.0, count
    weights = [(float(x), math.fsum(w)) for x, w in branch.items()]
    total = math.fsum(w for _, w in weights)
    # 选取值范围内最靠近零的点。异号的大数可直接精确求和，不引入额外平移。
    low, high = min(weights)[0], max(weights)[0]
    origin = 0.0 if low <= 0 <= high else min((low, high), key=abs)
    offset = math.fsum((x - origin) * w for x, w in weights) / total
    variance = math.fsum(((x - origin) - offset) ** 2 * (w / total) for x, w in weights)
    return origin + offset, variance, count
