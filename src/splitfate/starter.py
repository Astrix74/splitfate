"""先让实验者核对注释和日期，再在数据旁边生成一份能通过体检的研究配置。"""

import json
import math
import re
import shlex
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import islice
from operator import ne
from pathlib import Path

from .cells import load_study, missing_label
from .h5ad import open_h5ad
from .tables import InputError, Location, path_inside, read_sheet
from .types import Study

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

    def summarize(self, key: str, values: Iterable[object], zh: bool) -> str:
        """空白和真正的缺失不算不同取值，编号里的前导零按原样显示。"""
        distinct: dict[str, None] = {}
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
            distinct[label] = None
        if key == self.chosen.get("day"):
            self.days.update(distinct)
        sample = ", ".join(_quote(v) for v in islice(distinct, 3))
        return (
            f"{key}  {len(distinct)} 种取值，缺失 {missing} 个  {sample}"
            if zh
            else f"{key}  {len(distinct)} distinct, {missing} missing  {sample}"
        ).rstrip()


def _select(names: tuple[str, ...], options: Mapping[str, str | None]) -> _Inventory:
    """显式填写的列优先，自动选择只在一个候选列时生效。"""
    chosen = {}
    for role, aliases in _ALIASES.items():
        requested = options.get(role)
        if requested is not None:
            chosen[role] = requested
        else:
            matches = [name for name in names if re.sub(r"[ _-]", "", name.casefold()) in aliases]
            if len(matches) == 1:
                chosen[role] = matches[0]
    return _Inventory(names, chosen)


def _survey(
    path: Path, options: Mapping[str, str | None], zh: bool, emit: Callable[[str], None]
) -> _Inventory:
    """先列出所有列和可用的坐标。h5ad 每次只保留一列，CSV 沿用通用读表的行号检查。"""
    if path.suffix.lower() == ".h5ad":
        with open_h5ad(path) as obs:
            inventory = _select(obs.columns, options)
            emit("obs 列清单" if zh else "Columns in obs")
            for key in (obs.index, *obs.columns):
                label = inventory.summarize(key, obs.column(key), zh)
                emit(
                    label + (("（细胞编号）" if zh else " (cell IDs)") if key == obs.index else "")
                )
            choices = ", ".join(f"{key} ({n} x {d})" for key, (n, d) in obs.embeddings().items())
            emit(
                f"可用坐标 obsm  {choices or '无'}"
                if zh
                else f"Coordinates in obsm  {choices or 'none'}"
            )
    else:
        sheet = read_sheet(path, Location(path.name, path.name), [], identifier="cell")
        inventory = _select(sheet.columns, options)
        emit("CSV 列清单" if zh else "CSV columns")
        for key in sheet.columns:
            emit(inventory.summarize(key, (row.values[key] for row in sheet.rows), zh))
        emit(
            "可用 --features 指定 .npz 特征文件。"
            if zh
            else "Use --features to select an .npz file."
        )
    return inventory


def _days(labels: set[str], path: Path, column: str) -> str | None:
    """只为带文字的采样日建表。出现多个数字或没有数字时，不替用户决定日期。"""
    mapped = {}
    numeric = True
    for label in sorted(labels):
        try:
            value = float(label)
        except ValueError:
            numeric = False
            numbers = _NUMBER.findall(label)
            value = float(numbers[0]) if len(numbers) == 1 else math.nan
        if not math.isfinite(value):
            raise InputError(
                f"{path.name} 的 {column} 列无法从 {label!r} 确定唯一采样日，请在 study.toml 的 days 表中手动指定日期。",
                f"Cannot identify a single day in {label!r} in column {column} of {path.name}. Specify the dates manually in the days table in study.toml.",
            )
        mapped[label] = value
    if numeric:
        return None
    return "days = { " + ", ".join(f"{_quote(k)} = {v}" for k, v in mapped.items()) + " }"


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
        f"fate_days = {list(fate)}",
    ]
    if start:
        lines.append(f"start_days = {list(start)}")
    if drop:
        lines.append("drop = [" + ", ".join(map(_quote, drop)) + "]")
    return "\n".join(lines) + "\n"


def initialize(
    path: Path,
    *,
    columns: Mapping[str, str | None],
    features: str | None,
    start_days: Sequence[float],
    fate_days: Sequence[float],
    drop: Sequence[str],
    out: Path | None,
    zh: bool,
    emit: Callable[[str], None],
    check: Callable[[Study], int],
) -> int:
    """列出能确认的设置，缺信息时给补全命令。只在同一份配置通过 check 后保留文件。"""
    folder = path.parent.resolve()
    source = path_inside(folder, path.name, Location(path.name, path.name), "study")
    data = _survey(source, columns, zh, emit)
    args = ["splitfate", "init", str(path)]
    needs = []
    for role in _ALIASES:
        key = data.chosen.get(role)
        if key is None:
            needs.append("--" + role)
        elif key not in data.names:
            available = ", ".join(data.names)
            raise InputError(
                f"{source.name} 找不到 {key}，请用 --{role} 指定可用列：{available}。",
                f"No column {key} in {source.name}. Set --{role} to an available column: {available}.",
            )
        elif columns.get(role) is None:
            emit(
                f"{role} 选用 {key}，只有这一列匹配常见写法。"
                if zh
                else f"Selected {key} for {role}. Only this column matches a common name."
            )
        args += ["--" + role, key if key is not None else ("列名" if zh else "COLUMN")]
    for flag, values in (
        ("--start-days", start_days),
        ("--fate-days", fate_days),
        ("--drop", drop),
    ):
        if values:
            args += [flag, *map(str, values)]
    if not fate_days:
        needs.append("--fate-days")
        args += ["--fate-days", "结局日" if zh else "DAY"]
    if features is not None or start_days:
        if features is None:
            needs.append("--features")
        args += ["--features", features or ("坐标名或文件" if zh else "FEATURES")]
    if out is not None:
        args += ["--out", str(out)]
    if not zh:
        args += ["--lang", "en"]
    if needs:
        emit(
            f"请补上 {'、'.join(needs)}，替换下方占位文字后运行。"
            if zh
            else f"Supply {', '.join(needs)}. Replace the placeholders below and run the command."
        )
        emit(shlex.join(args))
        return 2

    target = out or Path("study.toml")
    if target.parent == Path("."):
        target = path.parent / target
    if target.parent.resolve() != folder:
        raise InputError(
            "配置要和数据放在一起，请用 --out 指定同目录下的新文件名。",
            "Use --out to name a new configuration in the data file's folder.",
        )
    text = _configuration(path, data, features, start_days, fate_days, drop, zh, emit)
    try:
        stream = target.open("x", encoding="utf-8")
    except FileExistsError:
        raise InputError(
            f"{target.name} 已存在，请用 --out 换一个文件名。",
            f"{target.name} already exists. Choose another filename with --out.",
        ) from None
    success = False
    try:
        with stream:
            stream.write(text)
        status = check(load_study(target))
        if status:
            return status
        success = True
    finally:
        if not success:
            target.unlink(missing_ok=True)
    emit(
        f"已写出 {target.name}。核对实验说明后运行下面的命令。"
        if zh
        else f"Wrote {target.name}. Review the experimental assumptions, then run the command below."
    )
    emit(
        shlex.join(
            ["splitfate", "run", str(target), "--out", "out", *([] if zh else ["--lang", "en"])]
        )
    )
    return 0
