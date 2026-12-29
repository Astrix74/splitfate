"""读取文本文件和内存表，按原位置检查列名、行号与数值。"""

import csv
import gzip
import io
import math
import re
import zlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from hashlib import file_digest
from itertools import zip_longest
from operator import ne
from pathlib import Path
from typing import SupportsFloat

import numpy as np

from ..errors import InputError, Location
from ..types import Columns, InputFile, Table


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


def text_lines(path: Path) -> Iterator[str]:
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
        """统一检查权重、特征与概率，避免缺失值和无穷大传给计算模块。"""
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
        return value or 0.0  # 统一正负零。

    def value(self, column: str = "value") -> float:
        """结局和预测共用数值范围，为平方与求和留下足够的浮点空间。"""
        value = self.number(column)
        if abs(value) > 1e100:
            raise InputError(
                f"{self.where.zh}，{column} 列的绝对值超过 1e100，请换用合适的单位。",
                f"Rescale the {column} column in {self.where.en} to keep its magnitude at or below 1e100.",
            )
        return value

    def probabilities(self, classes: Sequence[str], *, cell: bool) -> list[float]:
        """逐克隆答卷和逐细胞命运表使用相同的非负性和求和检查，按各自的表头提示改法。"""
        values = []
        for name in classes:
            value = self.number(name)
            if value < 0:
                if cell:
                    raise InputError(
                        f"{self.where.zh}：{name} 列的概率为负，请填写非负数。",
                        f"{self.where.en}: Use a nonnegative probability in column {name}.",
                    )
                raise InputError(
                    f"{self.where.zh}，{name} 列的概率为负，请填写非负数。",
                    f"Replace the negative probability in column {name} of {self.where.en} with a nonnegative value.",
                )
            values.append(value)
        # 直接比较两个端点，避免 1 - 0.999999 的浮点误差把下界误判为越界。
        if not values or max(values) > 1 + 1e-6 or not 1 - 1e-6 <= math.fsum(values) <= 1 + 1e-6:
            if cell:
                raise InputError(
                    f"{self.where.zh}：{'、'.join(classes)} 列的概率之和与 1 相差超过 1e-6，请调整概率。",
                    f"{self.where.en}: Adjust the probabilities in columns {', '.join(classes)} to sum to 1 within 1e-6.",
                )
            raise InputError(
                f"{self.where.zh}，{'、'.join(classes)} 列的概率和与 1 相差超过 1e-6，"
                "请将各类概率之和调整为 1。",
                f"Adjust the probabilities in columns {', '.join(classes)} of {self.where.en} to sum to 1 within 1e-6.",
            )
        return values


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
                if key == "time":
                    raise InputError(
                        f"{header.zh}，{name} 列疑似 time 的拼写错误。请每天各出一道题并去掉该列。",
                        f"Column {name} in {header.en} may be a misspelling of time. Make a separate question for each day and remove that column.",
                    )
                raise InputError(
                    f"{header.zh}，{name} 列疑似拼写错误，请核对是否应为 {key}。",
                    f"Check the spelling of column {name} in {header.en}. Did you mean {key}?",
                )


def _check_header(header: Location, columns: tuple[str, ...], required: tuple[str, ...]) -> None:
    """在按列名取值前拦下重复列和缺列，防止同名列互相覆盖。"""
    # 预测表按表头决定编号列。逐克隆表的类别名也可能叫 cell 或 repeat。
    if not required:
        required = (
            ("cell", "repeat") if "cell" in columns and "clone" not in columns else ("clone",)
        )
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
    if (required[0] == "clone" or required == ("cell", "repeat")) and "time" in seen:
        raise InputError(
            f"{header.zh}，不支持 time 列。请每天各出一道题，并从每张表中去掉 time 列。",
            f"The time column in {header.en} is not supported. Make a separate question for each day and remove time from each table.",
        )
    check_spelling(header, columns, required)
    for name in required:
        if name not in seen:
            raise InputError(
                f"{header.zh}，缺少 {name} 列，请补上该列。",
                f"Add the missing column {name} to {header.en}.",
            )


def _csv_table(path: Path, required: tuple[str, ...], inputs: list[InputFile]) -> Sheet:
    """表头算第 1 行。空行保留行号，引号内的换行和表格软件一样算同一行。"""
    reader = csv.reader(text_lines(path), strict=True)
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
        required = required or ("clone",)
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
    source: Table,
    role: Location,
    inputs: list[InputFile],
    *extra: str,
    identifier: str | None = "clone",
) -> Sheet:
    """每张表都必须有指定的编号列和数据。内存表没有文件指纹，报错时以用途区分。"""
    required = (identifier, *extra) if identifier else ()
    if isinstance(source, (str, Path)):
        table = _csv_table(Path(source), required, inputs)
    else:
        table = _memory_table(source, role, required)
    if identifier is None:
        if "clone" not in table.columns:
            # 空的逐细胞表也要按轮次报告缺失总数。
            return table
        identifier = "clone"
    if not table.rows:
        raise InputError(
            f"{table.name.zh}，{identifier} 列没有数据，请至少填写一行。",
            f"Add at least one row to {table.name.en}, which has no {identifier} data.",
        )
    return table
