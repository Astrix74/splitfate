"""直接读取 h5ad 里的细胞注释和坐标。列清单和判卷共用解码规则，都不打开表达矩阵。"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import h5py  # type: ignore[import-untyped]
import numpy as np

from ..errors import InputError
from ..types import Array


def _text(value: object) -> str:
    """旧文件的列名和类别可能是定长字节串，先按 UTF-8 还原。"""
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _child(group: Any, key: str) -> Any:
    """每次只开一级硬链接。整段路径交给 HDF5 会在检查前跟随中途的链接。"""
    if not key or key in (".", "..") or "/" in key or "\0" in key:
        raise ValueError
    link = group.get(key, getlink=True)
    if link is None:
        raise KeyError(key)
    if isinstance(link, h5py.HardLink):
        item = group[key]
        if isinstance(item, h5py.Group) or (
            isinstance(item, h5py.Dataset) and not item.is_virtual and not item.external
        ):
            return item
    name = Path(group.file.filename).name
    location = f"{name} {group.name.rstrip('/')}/{key}"
    raise InputError(
        f"{location} 不安全，请把数据保存在文件内，去掉外部链接、软链接、外部存储和虚拟数据集。",
        f"Store {location} in the file itself. Remove external links, soft links, external storage and virtual datasets.",
    )


def _plain(values: Array) -> Array:
    """把普通列变成一维数组，保留数值和真正的缺失值，不把浮点 NaN 转成条码。"""
    if values.ndim != 1:
        raise ValueError
    if values.dtype.kind in "SO":
        return np.array([_text(v) for v in values], dtype=object)
    if values.dtype.kind not in "biuf":
        raise ValueError
    return values


def _categories(codes: Array, labels: Array) -> Array:
    """分类列中的 -1 表示缺失。先检查范围，以免负数下标被误认成最后一类。"""
    if codes.dtype.kind not in "iu" or np.any(codes < -1) or np.any(codes >= len(labels)):
        raise ValueError
    valid = codes != -1
    result = np.full(len(codes), None, dtype=object)
    result[valid] = labels[codes[valid]]
    return result


def _array(node: Any) -> Array:
    """读取一列数组或带掩码的可空列。分类表里的类别本身也可能是可空字符串。"""
    if isinstance(node, h5py.Dataset):
        return _plain(node[:])
    if _text(node.attrs.get("encoding-type")) not in (
        "nullable-integer",
        "nullable-boolean",
        "nullable-string-array",
        "nullable-string",
    ):
        raise ValueError
    values = _plain(_child(node, "values")[:]).astype(object)
    mask = _plain(_child(node, "mask")[:])
    if mask.dtype.kind != "b" or mask.shape != values.shape:
        raise ValueError
    values[mask] = None
    return values


class Annotations:
    """在文件打开期间按需访问 obs 和 obsm。只列坐标名时不加载坐标矩阵。"""

    def __init__(self, file: Any) -> None:
        """新版把索引列名放在属性里，早期复合表把行名放在第一个字段。"""
        self._file = file
        self._obs = obs = _child(file, "obs")
        self.name = Path(file.filename).name
        if isinstance(obs, h5py.Dataset):
            names = obs.dtype.names
            if not names or obs.ndim != 1:
                raise ValueError
            default = names[0]
        else:
            names = tuple(key for key in obs if key != "__categories")
            default = "_index" if "_index" in names else "index"
        self.index = _text(obs.attrs.get("_index", default))
        if self.index not in names:
            raise InputError(
                f"{self.name} 的 obs 缺少行名，请检查 _index 属性和对应的细胞编号列。",
                f"Check the _index attribute and cell ID column in obs of {self.name}. The index is missing.",
            )
        self.columns = tuple(key for key in names if key != self.index)

    def column(self, name: str) -> Array:
        """保留损坏列的位置，让实验者只需核对这一列的编码。"""
        try:
            return self._column(name)
        except InputError:
            raise
        except (ValueError, KeyError, TypeError, IndexError, OSError):
            raise InputError(
                f"{self.name} 的 obs/{name} 无法解码，请检查一维数组、分类编号与标签、可空列的缺失掩码。",
                f"Cannot decode obs/{name} in {self.name}. Check the one-dimensional array, category codes and labels, or missing-value mask.",
            ) from None

    def _column(self, name: str) -> Array:
        """按列名取值。旧版把分类标签另存在 __categories 或复合表旁的 uns。"""
        obs = self._obs
        if isinstance(obs, h5py.Dataset):
            values = _plain(obs.fields(name)[:])
            if "uns" in self._file:
                uns = _child(self._file, "uns")
                key = f"{name}_categories"
                if isinstance(uns, h5py.Group) and key in tuple(uns):
                    return _categories(values, _array(_child(uns, key)))
            return values
        node = _child(obs, name)
        if isinstance(node, h5py.Group) and "codes" in node:
            return _categories(_array(_child(node, "codes")), _array(_child(node, "categories")))
        values = _array(node)
        if "__categories" in obs:
            categories = _child(obs, "__categories")
            if name in categories:
                return _categories(values, _array(_child(categories, name)))
        return values

    def _coordinates(self) -> Any:
        """坐标按键名存放，复合表和缺少 obsm 的文件没有可选的稠密坐标。"""
        if "obsm" in self._file:
            obsm = _child(self._file, "obsm")
            if isinstance(obsm, h5py.Group):
                return obsm
        return None

    def embeddings(self) -> dict[str, tuple[int, int]]:
        """只查看稠密数值矩阵的维度，稀疏矩阵和数据框不能直接当特征。"""
        group = self._coordinates()
        if group is None:
            return {}
        return {key: node.shape for key in group if _dense(node := _child(group, key))}

    def features(self, name: str) -> Array:
        """读取一份二维坐标。保留原行序，交给谱系表统一检查行数和有限值。"""
        group = self._coordinates()
        where = f"{self.name} obsm"
        if group is None or name not in tuple(group):
            choices = ", ".join(self.embeddings())
            raise InputError(
                f"{where} 找不到 {name}，请核对可用坐标：{choices or '无'}。",
                f"Unknown key {name} in {where}. Check available coordinates: {choices or 'none'}.",
            )
        node = _child(group, name)
        if not _dense(node):
            raise InputError(
                f"{where}/{name} 不能用作特征，请提供稠密二维数值数组，不能使用稀疏矩阵或数据框。",
                f"Supply {where}/{name} as a dense two-dimensional numeric array. Sparse matrices and data frames are unsupported.",
            )
        return np.asarray(node[:], dtype=float)


def _dense(node: Any) -> bool:
    """只接受有特征列的二维实数数组，避免把整数以外的编码或复数强转成浮点。"""
    return (
        isinstance(node, h5py.Dataset)
        and node.ndim == 2
        and node.shape[1] > 0
        and node.dtype.kind in "iuf"
    )


@contextmanager
def open_h5ad(path: Path) -> Iterator[Annotations]:
    """让文件在最后一列用完时关闭。底层错误可能包含完整路径，统一改用文件名提示。"""
    try:
        if not path.is_file():
            raise FileNotFoundError
        with h5py.File(path, "r") as file:
            yield Annotations(file)
    except InputError:
        raise
    except (
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        OverflowError,
    ):
        raise InputError(
            f"{path.name} 无法读取，请检查文件是否完整、是否为 HDF5 格式的 h5ad，并核对 obs 和 obsm 的编码。",
            f"Cannot read {path.name}. Check that it is a complete HDF5 h5ad file with valid obs and obsm encodings.",
        ) from None
