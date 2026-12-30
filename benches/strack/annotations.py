"""从已核验的 STRACK 双层 gzip RDS 中读取细胞表。仅支持该表之前出现的 R 序列化类型。"""

import gzip
import struct
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

SHAPE = (96_662, 63)
FIELDS = (
    "orig.ident",
    "cluster_integrated2",
    "larry",
    "larry_sapphire1",
    "larry_sapphire2",
    "larry_sapphire_merged",
    "larry_gfp",
    "larry_scarlet",
    "larry_Cre",
    "larry_Flp",
    "well",
    "timepoint",
    "demultiplexing",
    "replicate",
)
type Table = dict[str, list[str]]


class _Found(Exception):
    """读完目标数据框即退出嵌套的 R 对象，不再展开后续的表达矩阵。"""

    def __init__(self, table: Table) -> None:
        """保留按原始行序排列的细胞编号和所需的注释字段。"""
        self.table = table


def _table(columns: list[Any], attributes: dict[str, Any]) -> Table:
    """按字段名取列，检查行名唯一且各列长度相同，将 R 缺值统一转为空字符串。"""
    names, ids = attributes["names"], attributes["row.names"]
    if len(set(names)) != len(columns) or len(names) != len(columns):
        raise ValueError("RDS 注释列名缺失或重复。")
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("RDS 细胞编号缺失或重复。")
    result = {"cell": ids}
    for name in FIELDS:
        values = columns[names.index(name)]
        if not isinstance(values, list) or len(values) != len(ids):
            raise ValueError(f"RDS 注释列 {name} 的类型或长度不符。")
        result[name] = [v or "" for v in values]
    return result


class _Reader:
    """按大端整数读取 R XDR v3。引用表仅存属性名，数值矩阵按块跳过。"""

    def __init__(self, stream: BinaryIO) -> None:
        """每份 RDS 单独维护符号表，引用按出现顺序编号。"""
        self.stream = stream
        self.symbols: list[str] = []

    def take(self, size: int) -> bytes:
        """拒绝截断或负长度的记录，避免错读后续字段。"""
        if size < 0:
            raise ValueError("RDS 记录长度为负。")
        data = self.stream.read(size)
        if len(data) != size:
            raise ValueError("RDS 记录被截断。")
        return data

    def integer(self) -> int:
        """R XDR 的标志、短长度和引用编号都是四字节有符号整数。"""
        return struct.unpack(">i", self.take(4))[0]

    def length(self) -> int:
        """短长度为 -1 时，后八字节给出长向量的元素数。"""
        n = self.integer()
        if n < -1:
            raise ValueError("RDS 向量长度无效。")
        return struct.unpack(">Q", self.take(8))[0] if n == -1 else n

    def numeric(self, kind: int) -> np.ndarray | None:
        """仅保留可能是细胞因子编码的整数向量，其余数值不参与注释读取。"""
        n = self.length()
        if kind == 13 and n == SHAPE[0]:
            return np.frombuffer(self.take(n * 4), dtype=">i4")
        remaining = n * (8 if kind == 14 else 4)
        while remaining:
            remaining -= len(self.take(min(remaining, 4 << 20)))
        return None

    def attributes(self, flags: int) -> dict[str, Any]:
        """属性是一串带名称的二元节点，低八位给出类型，位 9、10 标记属性和名称。"""
        result = {}
        while flags & 255 == 2:
            if flags & 512:
                self.item()
            if not flags & 1024:
                raise ValueError("RDS 属性没有名称。")
            name = self.item()
            result[name] = self.item()
            flags = self.integer()
        if flags & 255 != 254:
            raise ValueError("RDS 属性末尾缺少空节点。")
        return result

    def item(self) -> Any:
        """沿嵌套向量读取对象，识别数据框和因子。数值类型编号沿用 R 的 SEXPTYPE。"""
        flags = self.integer()
        kind = flags & 255
        if kind == 254:  # 空节点
            return None
        if kind == 255:  # 已读入的符号
            index = (flags >> 8) or self.integer()
            if not 1 <= index <= len(self.symbols):
                raise ValueError("RDS 符号引用越界。")
            return self.symbols[index - 1]
        if kind == 1:
            name = self.item()
            self.symbols.append(name)
            return name
        if kind == 2:
            return self.attributes(flags)
        if kind == 9:
            n = self.integer()
            return None if n == -1 else self.take(n).decode("utf-8")
        if kind in (10, 13, 14):  # 逻辑、整数、双精度数
            value = self.numeric(kind)
        elif kind in (16, 19):  # 字符向量、列表
            value = [self.item() for _ in range(self.length())]
        elif kind == 25:  # S4 对象，内容存放在属性中
            value = None
        else:
            raise ValueError(f"不支持的 RDS 对象类型 {kind}。")
        if not flags & 512:
            return value
        attrs = self.item()
        if (
            kind == 19
            and attrs.get("class") == ["data.frame"]
            and isinstance(attrs.get("row.names"), list)
            and (len(attrs["row.names"]), len(value)) == SHAPE
        ):
            raise _Found(_table(value, attrs))
        if kind == 13 and value is not None and "levels" in attrs:
            levels = attrs["levels"]
            # R 的整数缺值是最小的有符号 32 位整数，因子从 1 编号。
            if np.any((value != -2147483648) & ((value < 1) | (value > len(levels)))):
                raise ValueError("RDS 因子编号越界。")
            return [levels[i - 1] if i > 0 else None for i in value.tolist()]
        return value


def read(path: Path) -> Table:
    """逐层解压，核对 RDS 版本、编码及表形状，只返回目标细胞注释。"""
    with gzip.open(path, "rb") as outer, gzip.GzipFile(fileobj=outer, mode="rb") as inner:
        reader = _Reader(inner)
        if reader.take(2) != b"X\n" or reader.integer() != 3:
            raise ValueError("需要 R XDR 第 3 版序列化文件。")
        reader.take(8)  # 写入和最低可读的 R 版本号。
        if reader.take(reader.integer()) != b"UTF-8":
            raise ValueError("RDS 字符编码不是 UTF-8。")
        try:
            reader.item()
        except _Found as found:
            return found.table
    raise ValueError("未找到 STRACK 细胞注释表。")
