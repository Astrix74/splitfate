"""从列清单和采样日生成研究配置。"""

import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import islice
from operator import ne
from pathlib import Path

from ..errors import InputError
from ..types import Study, time_label
from .cells import load_study
from .lineage import missing_label

# 只认完整的常用列名。比如细胞条码 barcode 不能直接当成克隆条码。
ALIASES = {
    "clone": {"clone", "cloneid", "clonalid", "clonebarcode", "lineage", "lineageid"},
    "day": {"day", "days", "time", "timepoint", "samplingday"},
    "type": {"type", "celltype", "cellannotation", "fate"},
    "branch": {"branch", "well", "mouse", "replicate"},
}
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?")


def quote(text: str) -> str:
    """用 TOML 基本字符串转义列名、路径和样例中的控制字符。"""
    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\u007f")


@dataclass
class Inventory:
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
        sample = ", ".join(quote(v) for v in islice(counts, 3))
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
        "days = { " + ", ".join(f"{quote(k)} = {time_label(v)}" for k, v in mapped.items()) + " }"
    )


@dataclass(frozen=True)
class Options:
    """把初始化时选定的列、日期和路径传给命令建议和配置生成两个步骤。"""

    path: Path
    columns: Mapping[str, str | None]
    features: str | None
    start_days: Sequence[float]
    fate_days: Sequence[float]
    drop: Sequence[str]
    out: Path | None


@dataclass(frozen=True)
class Draft:
    """配置正文和其中需要使用者确认的两项换算，写入前先展示换算。"""

    target: Path
    text: str
    days: str | None
    missing: str | None


def configuration(options: Options, data: Inventory, folder: Path, zh: bool) -> Draft:
    """把已确认的字段写成一道题，保留采样日和缺失标记的转换。"""
    path = options.path
    features, start, fate, drop = (
        options.features,
        options.start_days,
        options.fate_days,
        options.drop,
    )
    target = options.out or Path("study.toml")
    if target.parent == Path("."):
        target = path.parent / target
    if target.parent.resolve() != folder:
        raise InputError(
            "配置要和数据放在一起，请用 --out 指定同目录下的新文件名。",
            "Use --out to name a new configuration in the data file's folder.",
        )
    names = data.chosen
    days = _days(data.days, path, names["day"])
    lines = [
        f"name = {quote(path.stem)}",
        "# 请按实验核对 same_start 和 shared，并在使用特征时补充 coordinates。"
        if zh
        else "# Check same_start and shared against your experiment. Set coordinates if using features.",
        'same_start = "同一克隆编号的细胞算作同一个起点。"'
        if zh
        else 'same_start = "Cells with the same clone ID are treated as one starting group."',
        f"cells = {quote(path.name)}",
    ]
    aliases = [f"{k} = {quote(names[k])}" for k in ("clone", "day", "type") if names[k] != k]
    if aliases:
        lines.append("columns = { " + ", ".join(aliases) + " }")
    if features is not None:
        lines.append(f"features = {quote(features)}")
    if days:
        lines.append(days)
    missing = None
    if data.missing:
        missing = "missing = " + json.dumps(sorted(data.missing), ensure_ascii=False)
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
        f"branch = {quote(names['branch'])}",
        "fate_days = [" + ", ".join(map(time_label, fate)) + "]",
    ]
    if start:
        lines.append("start_days = [" + ", ".join(map(time_label, start)) + "]")
    if drop:
        lines.append("drop = [" + ", ".join(map(quote, drop)) + "]")
    return Draft(target, "\n".join(lines) + "\n", days, missing)


def select_columns(names: tuple[str, ...], options: Mapping[str, str | None]) -> Inventory:
    """显式填写的列优先，自动选择只在一个候选列时生效。"""
    chosen = {}
    for role, aliases in ALIASES.items():
        requested = options.get(role)
        if requested is not None:
            chosen[role] = requested
        else:
            matches = [name for name in names if re.sub(r"[ _-]", "", name.casefold()) in aliases]
            if len(matches) == 1:
                chosen[role] = matches[0]
    return Inventory(names, chosen)


def write_config(draft: Draft) -> Study:
    """独占创建配置并重新读入验证，读不通时只撤回本次创建的文件。"""
    target = draft.target
    try:
        stream = target.open("x", encoding="utf-8")
    except FileExistsError:
        raise InputError(
            f"{target.name} 已存在，请用 --out 换一个文件名。",
            f"{target.name} already exists. Choose another filename with --out.",
        ) from None
    try:
        with stream:
            stream.write(draft.text)
        study = load_study(target)
    except (InputError, OSError):
        target.unlink(missing_ok=True)
        raise

    return study
