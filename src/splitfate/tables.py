"""先检查试题配置与输入表，再按时间对齐分支、观测和答卷，供判卷和分组共用。"""

import csv
import gzip
import io
import math
import re
import tomllib
import zlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields
from decimal import Decimal, InvalidOperation
from hashlib import file_digest
from itertools import zip_longest
from operator import ne
from pathlib import Path, PureWindowsPath
from typing import Any, NamedTuple, SupportsFloat

import numpy as np

from .types import Array, Bench, Columns, Exam, InputFile, Table


class InputError(ValueError):
    """输入有误时同时保留两种说法。Python 调用者看到两句，命令行自行选用其一。"""

    def __init__(self, zh: str, en: str) -> None:
        """把两条原文作为异常参数保留，方便调用者按语言取用。"""
        super().__init__(zh, en)
        self.zh = zh
        self.en = en

    def __str__(self) -> str:
        """调试时两种说法各占一行。"""
        return f"{self.zh}\n{self.en}"


class Location(NamedTuple):
    """保留实际读到的位置。构造中英文错误时都可以引用同一行、同一张表。"""

    zh: str
    en: str


def fingerprint(path: Path, rows: int) -> InputFile:
    """按原始字节分块计算文件指纹，避免在内存中另存一份大文件。"""
    try:
        with path.open("rb") as stream:
            return InputFile(path.name, file_digest(stream, "sha256").hexdigest(), rows)
    except OSError as exc:
        raise InputError(
            f"{path.name} 无法计算指纹，请检查文件和读取权限。",
            f"Check the file and read permissions for {path.name}. Its fingerprint could not be computed.",
        ) from exc


def _text_lines(path: Path) -> Iterator[str]:
    """逐行解压和解码。保留解码失败的字节到分行后再报错，避免预读缓冲区造成行号偏差。"""
    try:
        if not path.is_file():
            raise FileNotFoundError
        with (
            gzip.open(path, "rb") if path.suffix.lower() == ".gz" else path.open("rb") as binary,
            io.TextIOWrapper(
                binary, encoding="utf-8-sig", errors="surrogateescape", newline=""
            ) as stream,
        ):
            for number, line in enumerate(stream, 1):
                if re.search(r"[\udc80-\udcff]", line):
                    raise InputError(
                        f"{path.name} 第 {number} 行编码错误，请另存为 UTF-8。",
                        f"Fix the encoding error on line {number} of {path.name} by saving the file as UTF-8.",
                    )
                yield line
    except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
        raise InputError(
            f"{path.name} 无法解压，请检查 gzip 文件是否完整。",
            f"Check that {path.name} is a complete gzip file. It could not be decompressed.",
        ) from exc
    except OSError as exc:
        raise InputError(
            f"{path.name} 文件不存在或无法读取，请检查路径和读取权限。",
            f"Check the path and permissions for {path.name}, which could not be read.",
        ) from exc


def path_inside(folder: Path, value: str, where: Location, kind: str = "bench") -> Path:
    """只允许相对路径，逐级解析符号链接后再次检查目标是否在配置目录中。"""
    windows = PureWindowsPath(value)
    if not windows.anchor and ".." not in windows.parts and "\0" not in value:
        try:
            target = (folder / value).resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise InputError(
                f"{where.zh}：路径无法解析，请检查文件名和符号链接。",
                f"Check the filename and symbolic links for the unresolved path in {where.en}.",
            ) from exc
        if target.is_relative_to(folder):
            return target
    raise InputError(
        f"{where.zh}：路径不安全，请使用配置文件夹内的相对路径，不能包含 .. 或链接到外部。",
        f"Replace the unsafe path in {where.en} with a relative path inside the {kind} folder without .. or external links.",
    )


def config_line(lines: list[str], key: str) -> int | None:
    """TOML 解析后不保留行号。按字段名定位赋值行，不能确定时不标行号。"""
    pattern = re.compile(rf"""^\s*\[?\s*["']?{re.escape(key)}["']?\s*[=.\]]""")
    return next((i for i, line in enumerate(lines, 1) if pattern.match(line)), None)


def check_setting(key: str, value: object, where: Location) -> None:
    """配置文件和 Python 入口共用文字与分组设置的检查，布尔值不能作为整数。"""
    minimum = {"seed": 0, "folds": 2, "repeats": 1}
    if key in minimum:
        if type(value) is not int or value < minimum[key]:
            raise InputError(
                f"{where.zh}：分组设置无效，请填写不小于 {minimum[key]} 的整数。",
                f"Enter an integer of at least {minimum[key]} for the split setting in {where.en}.",
            )
        if key != "seed" and value > 1000:
            raise InputError(
                f"{where.zh}：分组设置过大，请填写不超过 1000 的整数。",
                f"Reduce the split setting in {where.en} to at most 1000.",
            )
    elif not isinstance(value, str) or not value.strip():
        raise InputError(
            f"{where.zh}：内容为空或类型不对，请填写非空字符串。",
            f"Replace the invalid value in {where.en} with a non-empty string.",
        )


def _check_bench(bench: Bench) -> None:
    """直接创建的试题可以省略可选字段，表格还可以传路径对象或列映射。"""
    for item in fields(bench):
        key = item.name
        value = getattr(bench, key)
        if key in ("observations", "source", "license", "unit") and value is None:
            continue
        if key in ("observations", "outcomes") and (
            isinstance(value, Path) or hasattr(value, "keys")
        ):
            continue
        check_setting(key, value, Location(f"Bench 的 {key}", f"Bench.{key}"))


@dataclass
class Config:
    """记录配置文件或其中一段的位置，让不同配置的字段检查共用行号和报错。"""

    name: str
    lines: list[str]
    offset: int = 0  # 当前段之前的行数

    def where(self, key: str) -> Location:
        """在当前段内找到字段对应的赋值行。"""
        index = config_line(self.lines, key)
        position = f" 第 {index + self.offset} 行" if index else ""
        location = f" on line {index + self.offset}" if index else ""
        return Location(f"{self.name}{position}，{key}", f"{self.name}{location}, {key}")

    def check_fields(
        self, data: Mapping[str, object], known: set[str], required: tuple[str, ...]
    ) -> None:
        """拒绝未知或缺少的字段，避免拼写错误让某项设置悄悄失效。"""
        for key in data:
            if key in known:
                continue
            where = self.where(key)
            raise InputError(
                f"{where.zh}：未知字段，请检查拼写或删除该字段。",
                f"Correct or remove the unknown field in {where.en}.",
            )
        for key in required:
            if key not in data:
                raise InputError(
                    f"{self.name}，{key}：缺少必填字段，请补上 {key}。",
                    f"Add the missing required field {key} to {self.name}.",
                )


def read_config(path: str | Path, kind: str) -> tuple[Path, Config, dict[str, Any]]:
    """先核对配置文件所在目录，再按 TOML 读取声明，保留原文用于定位字段。"""
    config = Path(path)
    try:
        folder = config.parent.resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise InputError(
            f"{config.name}，配置目录无法解析，请检查路径。",
            f"Check the path to {config.name} because its folder cannot be resolved.",
        ) from exc
    file = path_inside(folder, config.name, Location(f"{config.name}，配置文件", config.name), kind)
    text = "".join(_text_lines(file))
    lines = text.splitlines()
    try:
        data = tomllib.loads(text)
    except (ValueError, RecursionError) as exc:
        # Python 3.12 的 TOML 错误只在文字中给出行号，超长整数和过深嵌套另抛异常。
        match = re.search(r"at line (\d+)", str(exc))
        if not match and "end of document" not in str(exc):
            raise InputError(
                f"{config.name} TOML 格式有误，请检查赋值和引号。",
                f"Check assignments and quotes to fix the TOML syntax in {config.name}.",
            ) from exc
        line = int(match[1]) if match else len(lines)
        key = lines[line - 1].partition("=")[0].strip() if line <= len(lines) else ""
        raise InputError(
            f"{config.name} 第 {line} 行，{key or '配置'}：TOML 格式有误，请检查赋值和引号。",
            f"Check assignments and quotes to fix the TOML syntax in {config.name} on line {line} near {key or 'the assignment'}.",
        ) from exc

    return folder, Config(config.name, lines), data


def load_bench(path: str | Path) -> Bench:
    """读取声明式 TOML，检查字段和设置，将表格路径固定在配置文件所在目录内。"""
    folder, config, data = read_config(path, "bench")
    config.check_fields(
        data,
        {item.name for item in fields(Bench)},
        ("name", "question", "same_start", "shared", "outcomes"),
    )
    for key, value in data.items():
        where = config.where(key)
        check_setting(key, value, where)
        if key in ("outcomes", "observations"):
            data[key] = path_inside(folder, value, where)
    return Bench(**data)


@dataclass
class Row:
    """为一行保留文件行号或内存中的数据序号，在读取具体字段时给出可定位的错误。"""

    where: Location
    values: dict[str, object]

    def label(self, column: str, *, optional: bool = False) -> str:
        """编号和类别保留原有写法，避免把 01 和 1 合并，也避免空格造成错配。"""
        value = self.values[column]
        text = str(value)
        # 缺失值可能是浮点 NaN，或数据框中不能直接转换成布尔值的缺失标记。
        try:
            missing = value is None or bool(ne(value, value))
        except (TypeError, ValueError):
            missing = True
        if missing or not text.strip():
            if optional:
                return ""
            raise InputError(
                f"{self.where.zh}，{column} 列为空，请补上该值。",
                f"Fill in the blank value in column {column} of {self.where.en}.",
            )
        if text != text.strip():
            raise InputError(
                f"{self.where.zh}，{column} 列首尾有空格，请删除多余空白。",
                f"Remove leading or trailing spaces from column {column} of {self.where.en}.",
            )
        return text

    def number(self, column: str) -> float:
        """统一检查时间、权重、特征与概率，避免缺失值和无穷大传给计算模块。"""
        cell = self.values[column]
        # NumPy 允许强制转成浮点并丢掉虚部，必须在转换之前拦下。
        if isinstance(cell, (complex, np.complexfloating)):
            raise InputError(
                f"{self.where.zh}，{column} 列含复数，请填写有限实数。",
                f"Replace the complex value in column {column} of {self.where.en} with a finite real number.",
            )
        try:
            value = float(cell) if isinstance(cell, (str, SupportsFloat)) else math.nan
        except (TypeError, ValueError, OverflowError):
            value = math.nan
        if not math.isfinite(value):
            raise InputError(
                f"{self.where.zh}，{column} 列不是有限数值，请填写有限数字。",
                f"Enter a finite number in column {column} of {self.where.en}.",
            )
        return value or 0.0  # 统一正负零，时间点的写法不随首行变化。

    def value(self, column: str = "value") -> float:
        """结局和预测共用数值范围，为平方与求和留下足够的浮点空间。"""
        value = self.number(column)
        if abs(value) > 1e100:
            raise InputError(
                f"{self.where.zh}，{column} 列的绝对值超过 1e100，请换用合适的单位。",
                f"Rescale the {column} column in {self.where.en} to keep its magnitude at or below 1e100.",
            )
        return value

    def time(self) -> float:
        """逐项核对分组表将写出的数字，避免时间在导出和交回时改变。"""
        value = self.number("time")
        raw = self.values["time"]
        if not isinstance(raw, (str, int, np.integer)):
            return value
        try:
            if Decimal(str(raw)) == Decimal(str(value)):
                return value
        except InvalidOperation:
            pass
        raise InputError(
            f"{self.where.zh}，time 列的 {raw} 转成浮点数再写出时变成了 {value}，请改用相对时间。",
            f"Use relative times in {self.where.en} because time {raw} would be written as {value} after floating-point conversion.",
        )


@dataclass
class Sheet:
    """把文件和内存表整理为同一种形式，保留列顺序和表头位置供各表检查。"""

    name: Location
    header: Location
    columns: tuple[str, ...]
    rows: list[Row]


def _one_edit(left: str, right: str) -> bool:
    """从首个不同的位置检查增删或相邻字母颠倒，允许 height 和 weight 这样的不同单词。"""
    if abs(len(left) - len(right)) > 1:
        return False
    i = 0
    while i < min(len(left), len(right)) and left[i] == right[i]:
        i += 1
    if len(left) != len(right):
        return left[i + 1 :] == right[i:] or left[i:] == right[i + 1 :]
    return left[i : i + 2] == right[i : i + 2][::-1] and left[i + 2 :] == right[i + 2 :]


def check_spelling(
    header: Location,
    columns: tuple[str, ...],
    reserved: tuple[str, ...],
    *,
    features: bool = False,
) -> None:
    """只为缺失的保留列提示拼写。自由命名的特征只检查大小写和空格，避免误伤 height 等名称。"""
    for key in reserved:
        if key in columns:
            continue
        for name in columns:
            clean = "".join(name.split()).lower()
            if clean == key or (not features and _one_edit(clean, key)):
                raise InputError(
                    f"{header.zh}，{name} 列疑似拼写错误，请核对是否应为 {key}。",
                    f"Check the spelling of column {name} in {header.en}. Did you mean {key}?",
                )


def _check_header(header: Location, columns: tuple[str, ...], required: tuple[str, ...]) -> None:
    """在按列名取值前拦下重复列和缺列，防止同名列互相覆盖。"""
    if not columns:
        raise InputError(
            f"{header.zh}为空，缺少 {required[0]} 列，请填写表头和数据。",
            f"Add a header with a {required[0]} column and at least one data row to the empty table {header.en}.",
        )
    seen: set[str] = set()
    for i, name in enumerate(columns, 1):
        if not isinstance(name, str) or not name or name != name.strip():
            raise InputError(
                f"{header.zh}，第 {i} 列的列名无效，请填入首尾无空白的非空字符串。",
                f"Give column {i} in {header.en} a non-empty name without surrounding spaces.",
            )
        if name in seen:
            raise InputError(
                f"{header.zh}，{name} 列重复，请保留唯一的列名。",
                f"Rename the duplicate column {name} in {header.en} so all column names are unique.",
            )
        seen.add(name)
    check_spelling(header, columns, required)
    for name in required:
        if name not in seen:
            raise InputError(
                f"{header.zh}，缺少 {name} 列，请补上该列。",
                f"Add the missing column {name} to {header.en}.",
            )


def _csv_table(path: Path, required: tuple[str, ...], inputs: list[InputFile]) -> Sheet:
    """表头算第 1 行。空行保留行号，引号内的换行和表格软件一样算同一行。"""
    reader = csv.reader(_text_lines(path), strict=True)
    name = Location(path.name, path.name)
    rows = []
    line = 0
    columns: tuple[str, ...] = ()
    try:
        columns = tuple(next(reader, ()))
        header = (
            Location(f"{path.name} 第 1 行", f"{path.name}, line 1") if reader.line_num else name
        )
        line = 1
        _check_header(header, columns, required)
        for cells in reader:
            line += 1
            if not cells:
                continue
            where = Location(f"{path.name} 第 {line} 行", f"{path.name}, line {line}")
            if len(cells) != len(columns):
                raise InputError(
                    f"{where.zh}，列数与表头不符，请检查分隔符和单元格数量。",
                    f"Check separators and missing cells in {where.en} because the column count differs from the header.",
                )
            rows.append(Row(where, dict(zip(columns, cells, strict=True))))
    except csv.Error as exc:
        raise InputError(
            f"{path.name} 第 {line + 1} 行，CSV 格式错误，请检查引号和分隔符。",
            f"Check quotes and separators to fix invalid CSV in {path.name} on line {line + 1}.",
        ) from exc
    inputs.append(fingerprint(path, len(rows)))
    return Sheet(name, header, columns, rows)


def _memory_table(source: Columns, role: Location, required: tuple[str, ...]) -> Sheet:
    """只通过列名取值，逐列迭代而不依赖数据框的行索引，列长不等时指出缺值位置。"""
    header = Location(f"{role.zh}表头", f"the header of {role.en}")
    try:
        columns = tuple(source.keys())
    except (AttributeError, TypeError) as exc:
        raise InputError(
            f"{header.zh}无法读取，请提供含 {required[0]} 列的列名到数组的映射。",
            f"Supply a mapping from column names to arrays including {required[0]} to fix the unreadable header in {role.en}.",
        ) from exc
    _check_header(header, columns, required)
    arrays = []
    for name in columns:
        try:
            values = source[name]
            if isinstance(values, (str, bytes)):
                raise TypeError
            arrays.append(iter(values))
        except (KeyError, TypeError) as exc:
            raise InputError(
                f"{header.zh}，{name} 列无法读取，请提供一列数据。",
                f"Supply a sequence of values for the unreadable column {name} in {header.en}.",
            ) from exc
    missing = object()
    rows = []
    for i, cells in enumerate(zip_longest(*arrays, fillvalue=missing), 1):
        where = Location(f"{role.zh} 第 {i} 条数据", f"{role.en}, row {i}")
        row = dict(zip(columns, cells, strict=True))
        for name, cell in row.items():
            if cell is missing:
                raise InputError(
                    f"{where.zh}，{name} 列缺值，请确保各列长度相同。",
                    f"Fill in column {name} of {where.en} so all columns have the same length.",
                )
        rows.append(Row(where, row))
    return Sheet(role, header, columns, rows)


def read_sheet(
    source: Table, role: Location, inputs: list[InputFile], *extra: str, identifier: str = "group"
) -> Sheet:
    """每张表都必须有指定的编号列和数据。内存表没有文件指纹，报错时以用途区分。"""
    required = (identifier, *extra)
    if isinstance(source, (str, Path)):
        table = _csv_table(Path(source), required, inputs)
    else:
        table = _memory_table(source, role, required)
    if not table.rows:
        raise InputError(
            f"{table.name.zh}，{identifier} 列没有数据，请至少填写一行。",
            f"Add at least one row to {table.name.en}, which has no {identifier} data.",
        )
    return table


# 分支按类别或数值归集权重，保留每条记录供稳定求和和拆分使用。
type _Branch = dict[str | float, list[float]]


@dataclass
class _Outcomes:
    """保存结局表名和一个时间点的各组分支，等全表读完后再计算分支统计量。"""

    where: Location
    groups: dict[str, dict[str, _Branch]] = field(default_factory=dict)
    # 只有读完观测表后才知道哪些组参加计算。先为每组保留绝对值最大的一行。
    peaks: dict[str, tuple[float, Location]] = field(default_factory=dict)


def _outcomes(table: Sheet) -> tuple[dict[float | None, _Outcomes], tuple[str, ...], bool]:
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
    times: dict[float | None, _Outcomes] = {}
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
            times[time] = _Outcomes(table.name)
        if isinstance(outcome, float):
            peaks = times[time].peaks
            if group not in peaks or abs(outcome) > peaks[group][0]:
                peaks[group] = abs(outcome), row.where
        branches = times[time].groups.setdefault(group, {})
        branches.setdefault(name, {}).setdefault(outcome, []).append(weight)
    return times, tuple(sorted(classes)), weighted


def _proportions(branch: _Branch, classes: tuple[str, ...]) -> list[float]:
    """按全表类序补零。先按最大权重缩放，避免有限正数累加时溢出。"""
    scale = max(max(values) for values in branch.values())
    totals = [math.fsum(w / scale for w in branch.get(c, ())) for c in classes]
    total = math.fsum(totals)
    return [v / total for v in totals]


def _check_magnitude(value: float, limit: float, where: Location, when: Location) -> None:
    """结局和预测共用评估组的尺度，指出越界记录在原表中的位置。"""
    if abs(value) > limit:
        raise InputError(
            f"{where.zh}，{when.zh}的 value 列绝对值超过评估组变化幅度的 10 亿倍，差别太小，算不准。"
            "请先从所有结局和预测中减去同一个数。",
            f"In {where.en} at {when.en}, the magnitude in value exceeds a billion times the "
            "variation of the scored groups. Please subtract the same number from all outcomes and predictions.",
        )


def _numeric_limit(
    outcomes: _Outcomes, eligible: set[str], when: Location, low: float, high: float
) -> float:
    """在汇总分支之前按原始记录算出第 2.7 节的 √M，返回结局和预测共用的绝对值上限。"""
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


def _moments(branch: _Branch) -> tuple[float, float, int]:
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


@dataclass
class _Observations:
    """保留观测表名，某个时刻缺少成对组的观测时提示核对该表。"""

    name: Location
    groups: dict[str, list[tuple[float, ...]]]


def _observations(table: Sheet, numeric: bool) -> _Observations:
    """按原列序读取数值特征，每组内按特征值排序，所有时刻共用这份观测。"""
    forbidden = ("branch", "outcome", "weight") + (("value",) if numeric else ())
    check_spelling(table.header, table.columns, (*forbidden, "time"), features=True)
    features = [name for name in table.columns if name != "group"]
    for column in features:
        if column in forbidden:
            raise InputError(
                f"{table.header.zh}，观测表含结局表的 {column} 列，模型会看到答案，请删除这列。",
                f"Remove the outcome field {column} from the observations in {table.header.en} so the model cannot see answers.",
            )
    if not features:
        raise InputError(
            f"{table.header.zh}，只有 group 列，请添加至少一列数值特征。",
            f"Add at least one numeric feature to {table.header.en}, which contains only group.",
        )
    if "time" in features:
        raise InputError(
            f"{table.header.zh}，观测表各时刻共用，请删除 time 列。",
            f"Remove the time column from {table.header.en} because observations apply at every time.",
        )
    observations: dict[str, list[tuple[float, ...]]] = {}
    for row in table.rows:
        group = row.label("group")
        observations.setdefault(group, []).append(tuple(row.number(c) for c in features))
    for values in observations.values():
        values.sort()
    return _Observations(table.name, observations)


@dataclass
class _Predictions:
    """保存一份答卷中各时间点的逐组预测，缺组时用表名提示需要补交的内容。"""

    name: Location
    by_time: dict[float | None, dict[str, list[float] | float]]
    locations: dict[tuple[float | None, str], Location] = field(default_factory=dict)


def _predictions(
    table: Sheet,
    times: tuple[float | None, ...],
    classes: tuple[str, ...],
) -> _Predictions:
    """校验答卷的时间和数值，类别题按结局表的类序重排概率。"""
    check_spelling(table.header, tuple(c for c in table.columns if c not in classes), ("time",))
    if len(times) > 1 and "time" not in table.columns:
        raise InputError(
            f"{table.header.zh}，有多个时间点，请补上 time 列。",
            f"Add a time column to {table.header.en} for the multiple time points.",
        )
    if "group" in classes or (len(times) > 1 and "time" in classes):
        raise InputError(
            f"{table.header.zh}，类别与 group 或 time 列重名，请在结局表和预测表中同时更改类别名。",
            f"Rename the class that conflicts with group or time in {table.header.en} in both the outcome and prediction tables.",
        )
    has_time = "time" in table.columns and "time" not in classes
    columns = set(table.columns) - ({"group", "time"} if has_time else {"group"})
    if not classes and columns != {"value"}:
        check_spelling(table.header, table.columns, ("value",))
        different = sorted(columns.symmetric_difference({"value"}))
        raise InputError(
            f"{table.header.zh}，请核对 {'、'.join(different)} 列。数值预测表须含 group、value，只能另加 time。",
            f"Check {', '.join(different)} in {table.header.en}. Use group, value and optionally time for numeric predictions.",
        )
    if classes and columns != set(classes):
        different = sorted(columns.symmetric_difference(classes))
        raise InputError(
            f"{table.header.zh}，{'、'.join(different)} 列与结局类别不符，请按结局表中的全部类别各填一列概率。",
            f"Correct the mismatched columns {', '.join(different)} in {table.header.en} to supply one probability column per outcome class.",
        )

    result = _Predictions(table.name, {t: {} for t in times})
    for row in table.rows:
        group = row.label("group")
        time = row.time() if has_time else times[0]
        if time not in result.by_time:
            raise InputError(
                f"{row.where.zh}，time 列的时间点 {time} 不存在，请与结局表保持一致。",
                f"Replace the unknown time {time} in the time column of {row.where.en} with a time from the outcome table.",
            )
        answers = result.by_time[time]
        if group in answers:
            raise InputError(
                f"{row.where.zh}，group 列的 {group} 重复，请为同一组在每个时间点只保留一行。",
                f"Remove the duplicate prediction for group {group} in {row.where.en} to keep one row per group and time.",
            )
        if not classes:
            answers[group] = row.value()
            result.locations[time, group] = row.where
            continue
        probabilities = []
        for c in classes:
            p = row.number(c)
            if p < 0:
                raise InputError(
                    f"{row.where.zh}，{c} 列的概率为负，请填写非负数。",
                    f"Replace the negative probability in column {c} of {row.where.en} with a nonnegative value.",
                )
            probabilities.append(p)
        # 直接比较两个端点，避免 1 - 0.999999 的浮点误差把下界误判为越界。
        if max(probabilities) > 1 + 1e-6 or not 1 - 1e-6 <= math.fsum(probabilities) <= 1 + 1e-6:
            raise InputError(
                f"{row.where.zh}，{'、'.join(classes)} 列的概率和与 1 相差超过 1e-6，"
                "请将各类概率之和调整为 1。",
                f"Adjust the probabilities in columns {', '.join(classes)} of {row.where.en} to sum to 1 within 1e-6.",
            )
        answers[group] = probabilities
    return result


def _group_examples(groups: set[str]) -> tuple[str, ...]:
    """检查观测或预测时只列出前五个组号，按编号排序，便于在原表里查找。"""
    return tuple(sorted(groups)[:5])


def _exam(
    time: float | None,
    outcomes: _Outcomes,
    classes: tuple[str, ...],
    weighted: bool,
    observations: _Observations | None,
    predictions: Mapping[str, _Predictions],
) -> Exam:
    """先用试题确定评估范围，再按同一组序排列各份答卷，保留其余组供训练和计算全部成对组上限。"""
    groups = tuple(sorted(outcomes.groups))
    names = tuple(tuple(sorted(outcomes.groups[g])) for g in groups)
    when = (
        Location(f"时间点 {time}", f"time {time}")
        if time is not None
        else Location("当前时间点", "this time point")
    )
    pairs = {g for g in groups if len(outcomes.groups[g]) >= 2}
    if len(pairs) < 2:
        raise InputError(
            f"{outcomes.where.zh}，group、branch 列在{when.zh}的成对组少于 2 个，"
            "没有重复就算不出起点上限，请提供至少两组，每组至少两个分支。",
            f"To estimate the ceiling at {when.en}, provide at least two groups with two or more branches each in {outcomes.where.en}.",
        )
    observed = observations.groups if observations else {}
    eligible = pairs
    if observations is not None:
        eligible = pairs.intersection(observed)
        if len(eligible) < 2:
            raise InputError(
                f"{observations.name.zh}，group 列在{when.zh}的评估组少于 2 个，成对组里有观测的太少，"
                "请为至少两个成对组补齐观测。",
                f"Add observations in {observations.name.en} for at least two repeated groups at {when.en} using their group IDs.",
            )
    labels = {c for g in eligible for b in outcomes.groups[g].values() for c in b}
    if len(labels) < 2:
        if not classes:
            raise InputError(
                f"{outcomes.where.zh}，value 列在{when.zh}的评估组数值全部相同，没有变异可以计分，请检查数值或补充评估组。",
                f"Check value in {outcomes.where.en} or add scored groups. All values at {when.en} are identical, leaving no variation to score.",
            )
        raise InputError(
            f"{outcomes.where.zh}，outcome 列在{when.zh}的评估组只有一类结局，"
            "没有变异可以计分，请检查结局或补充其他类别的评估组。",
            f"Check the outcome column in {outcomes.where.en} or add scored groups with other classes because only one class is present at {when.en}.",
        )
    if not classes:
        limit = _numeric_limit(outcomes, eligible, when, float(min(labels)), float(max(labels)))
        # 没有观测的成对组也用于全部成对组的上限。单分支组只在有观测时参加训练。
        for group in groups:
            if group in pairs or group in observed:
                peak, where = outcomes.peaks[group]
                _check_magnitude(peak, limit, where, when)
        for forecast in predictions.values():
            for group, answer in forecast.by_time[time].items():
                if group in eligible and isinstance(answer, float):
                    _check_magnitude(answer, limit, forecast.locations[time, group], when)

    branches = []
    spreads = []
    records = []
    rows = []
    features = []
    for i, group in enumerate(groups):
        ordered = [outcomes.groups[group][b] for b in names[i]]
        if classes:
            branches.append(np.array([_proportions(b, classes) for b in ordered]))
            if not weighted:
                records.append(np.array([[len(b.get(c, ())) for c in classes] for b in ordered]))
        else:
            means, variances, counts = zip(*map(_moments, ordered), strict=True)
            branches.append(np.array(means))
            spreads.append(np.array(variances))
            if not weighted:
                records.append(np.array(counts))
        for values in observed.get(group, ()):
            rows.append(i)
            features.append(values)

    aligned: dict[str, Array] = {}
    ignored: dict[str, int] = {}
    graded = np.array([g in eligible for g in groups])
    for name, forecast in predictions.items():
        answers = forecast.by_time[time]
        missing = eligible.difference(answers)
        if missing:
            examples = _group_examples(missing)
            raise InputError(
                f"{forecast.name.zh}，{when.zh}，group 列缺少 {len(missing)} 个评估组"
                f"（{'、'.join(examples)}），请补齐所有评估组的预测。",
                f"Add predictions for all {len(missing)} missing scored groups in {forecast.name.en} at {when.en} (group IDs include {', '.join(examples)}).",
            )
        values_by_group = np.full((len(groups), *branches[0].shape[1:]), np.nan)
        values_by_group[graded] = [answers[g] for g in groups if g in eligible]
        aligned[name] = values_by_group
        ignored[name] = len(answers) - len(eligible)

    unmatched = observed.keys() - outcomes.groups.keys()
    return Exam(
        time=time,
        classes=classes,
        groups=groups,
        branches=tuple(branches),
        records=None if weighted else tuple(records),
        spreads=tuple(spreads) if spreads else None,
        branch_names=names,
        rows=np.array(rows, dtype=int),
        features=np.array(features) if features else np.empty((0, 0)),
        predictions=aligned,
        graded=graded,
        unmatched_observations=len(unmatched),
        unobserved_pair_examples=_group_examples(pairs - eligible),
        unmatched_observation_examples=_group_examples(unmatched),
        ignored_predictions=ignored,
    )


def _check_separate_tables(outcomes: Table, observations: Table) -> None:
    """读数据前比较文件实际路径或内存对象身份，不对数据框做逐元素比较。"""
    same = outcomes is observations
    if isinstance(outcomes, (str, Path)) and isinstance(observations, (str, Path)):
        try:
            same = Path(outcomes).resolve() == Path(observations).resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise InputError(
                "结局表或观测表路径无法解析，请检查路径和符号链接。",
                "Check paths and symbolic links for the unresolved outcome or observation file.",
            ) from exc
    if same:
        name = Path(outcomes).name if isinstance(outcomes, (str, Path)) else ""
        raise InputError(
            f"观测表和结局表是同一份数据（{name or '内存表'}），模型会看到答案，请单独提供观测表。",
            f"Use separate observations because the model would see answers in the shared outcome table ({name or 'in memory'}).",
        )


def read_exams(
    bench: Bench, predictions: Mapping[str, Table]
) -> tuple[tuple[Exam, ...], tuple[InputFile, ...]]:
    """一次读出按时间升序排列的试卷和输入文件的指纹，供检查、分组和判卷使用。只记录实际输入的 CSV，依次为结局、观测和各份答卷。"""
    _check_bench(bench)
    if bench.observations is not None:
        _check_separate_tables(bench.outcomes, bench.observations)
    inputs: list[InputFile] = []
    table = read_sheet(
        bench.outcomes, Location("内存结局表", "the in-memory outcome table"), inputs, "branch"
    )
    outcomes, classes, weighted = _outcomes(table)
    if classes and bench.unit is not None:
        raise InputError(
            f"{table.header.zh} 的 outcome 是类别，请删除 unit 或改用 value 列。",
            f"Remove unit for categorical outcomes in {table.header.en} or use the value column for numbers.",
        )
    # 没有 time 列时只有一个键 None，排序用的零不会写回试卷。
    times = tuple(sorted(outcomes, key=lambda t: t or 0.0))
    observations = None
    if bench.observations is not None:
        observations = _observations(
            read_sheet(
                bench.observations,
                Location("内存观测表", "the in-memory observation table"),
                inputs,
            ),
            numeric=not classes,
        )
    forecasts = {
        name: _predictions(
            read_sheet(
                source,
                Location(f"内存预测表「{name}」", f"the in-memory prediction table for {name}"),
                inputs,
            ),
            times,
            classes,
        )
        for name, source in predictions.items()
    }
    exams = tuple(_exam(t, outcomes[t], classes, weighted, observations, forecasts) for t in times)
    return exams, tuple(inputs)
