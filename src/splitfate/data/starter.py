"""从列清单和采样日生成研究配置。"""

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from itertools import islice
from operator import ne
from pathlib import Path

from ..errors import InputError
from ..types import time_label
from .cells import missing_label

# 只认完整的常用列名。比如细胞条码 barcode 不能直接当成克隆条码。
_ALIASES = {
    "clone": {"clone", "cloneid", "clonalid", "clonebarcode", "lineage", "lineageid"},
    "day": {"day", "days", "time", "timepoint", "samplingday"},
    "type": {"type", "celltype", "cellannotation", "fate"},
    "branch": {"branch", "well", "mouse", "replicate"},
}
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?")


def _quote(text: str) -> str:
    """用 TOML 基本字符串转义列名、路径和样例中的控制字符。"""
    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\u007f")


@dataclass
class _Inventory:
    """逐列统计后只留下清单、候选列名、日期写法和缺失标记，避免常驻整张 obs。"""

    names: tuple[str, ...]
    chosen: dict[str, str]
    days: set[str] = field(default_factory=set)
    missing: set[str] = field(default_factory=set)
    rows: list[tuple[str, str, str, str]] = field(default_factory=list)
    largest: tuple[str, int, int] | None = None  # 克隆编号、这个克隆的细胞数和全部带条码细胞数

    def summarize(self, key: str, values: Iterable[object], *, title: str | None = None) -> None:
        """空白和真正的缺失不算不同取值，编号里的前导零按原样显示。"""
        counts: Counter[str] = Counter()
        missing = 0
        for value in values:
            if value is None or ne(value, value) or not str(value).strip():
                missing += 1
                continue
            label = str(value)
            if key in (self.chosen.get("type"), self.chosen.get("clone")) and missing_label(label):
                self.missing.add(label)
                missing += 1
                continue
            counts[label] += 1
        if key == self.chosen.get("day"):
            self.days.update(counts)
        if key == self.chosen.get("clone") and counts:
            name, size = counts.most_common(1)[0]
            self.largest = name, size, counts.total()
        sample = ", ".join(_quote(v) for v in islice(counts, 3))
        self.rows.append((title or key, str(len(counts)), str(missing), sample))


def _day_in_label(label: str) -> float:
    """数据列换算和报错示例都只认唯一的数字，含义不明时交给调用者处理。"""
    numbers = _NUMBER.findall(label)
    return float(numbers[0]) if len(numbers) == 1 else math.nan


def day_numbers(option: str, labels: Sequence[str]) -> list[float]:
    """生成配置前逐个核对日期参数。标签含唯一数字时给出改写示例，不替用户更改输入。"""
    days = []
    for label in labels:
        try:
            value = float(label)
        except ValueError:
            value = math.nan
        if not math.isfinite(value):
            day = _day_in_label(label)
            example = time_label(day) if math.isfinite(day) else "2"
            raise InputError(
                f"{option} 只接受数字，收到的是 {label!r}。可以写成 {option} {example}。",
                f"{option} requires numbers. Received {label!r}. For example, use {option} {example}.",
            )
        days.append(value)
    return days


def _days(labels: set[str], path: Path, column: str) -> str | None:
    """只为带文字的采样日建表。出现多个数字或没有数字时，不替用户决定日期。"""
    mapped = {}
    numeric = True
    for label in sorted(labels):
        try:
            value = float(label)
        except ValueError:
            numeric = False
            value = _day_in_label(label)
        if not math.isfinite(value):
            raise InputError(
                f"{path.name} 的 {column} 列无法从 {label!r} 确定唯一采样日，请在 study.toml 的 days 表中手动指定日期。",
                f"Cannot identify a single day in {label!r} in column {column} of {path.name}. Specify the dates manually in the days table in study.toml.",
            )
        mapped[label] = value
    if numeric:
        return None
    return (
        "days = { " + ", ".join(f"{_quote(k)} = {time_label(v)}" for k, v in mapped.items()) + " }"
    )


def _configuration(
    path: Path,
    data: _Inventory,
    features: str | None,
    start: Sequence[float],
    fate: Sequence[float],
    drop: Sequence[str],
    zh: bool,
    emit: Callable[[str], None],
) -> str:
    """把已确认的字段写成一道题。坐标来源、同一起点和分支共享条件由实验者核实。"""
    names = data.chosen
    days = _days(data.days, path, names["day"])
    lines = [
        f"name = {_quote(path.stem)}",
        "# 请按实验核对 same_start 和 shared，并在使用特征时补充 coordinates。"
        if zh
        else "# Check same_start and shared against your experiment. Set coordinates if using features.",
        'same_start = "同一克隆编号的细胞算作同一个起点。"'
        if zh
        else 'same_start = "Cells with the same clone ID are treated as one starting group."',
        f"cells = {_quote(path.name)}",
    ]
    aliases = [f"{k} = {_quote(names[k])}" for k in ("clone", "day", "type") if names[k] != k]
    if aliases:
        lines.append("columns = { " + ", ".join(aliases) + " }")
    if features is not None:
        lines.append(f"features = {_quote(features)}")
    if days:
        emit(("采样日换算  " if zh else "Day mapping  ") + days)
        lines.append(days)
    if data.missing:
        missing = "missing = " + json.dumps(sorted(data.missing), ensure_ascii=False)
        emit(("克隆编号和类型中的缺失写法  " if zh else "Missing clone or type labels  ") + missing)
        lines.append(missing)
    lines += [
        "",
        "[[questions]]",
        'key = "fate"',
        'name = "后代的细胞类型"' if zh else 'name = "Descendant cell types"',
        'question = "起点能决定多少后代的细胞类型差异？"'
        if zh
        else 'question = "How much variation in descendant cell types is determined at the start?"',
        'shared = "同一克隆的各分支共享分开前的条件。"'
        if zh
        else 'shared = "Branches of one clone share the conditions before the split."',
        f"branch = {_quote(names['branch'])}",
        "fate_days = [" + ", ".join(map(time_label, fate)) + "]",
    ]
    if start:
        lines.append("start_days = [" + ", ".join(map(time_label, start)) + "]")
    if drop:
        lines.append("drop = [" + ", ".join(map(_quote, drop)) + "]")
    return "\n".join(lines) + "\n"
