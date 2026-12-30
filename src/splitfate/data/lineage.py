"""把谱系列和缺失写法统一成 Cells，校验细胞编号并对齐特征。"""

import json
import zlib
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np

from ..errors import InputError, Location
from ..types import Array, Cells, InputFile
from .config import Config, check_setting
from .questions import input_error
from .sheets import Row, Sheet, check_spelling, fingerprint

CORE_COLUMNS = ("cell", "clone", "day", "type")
MEMORY_LOCATION = Location("内存谱系表", "the in-memory lineage table")


def cell_location(index: int, sheet: Sheet | None = None) -> Location:
    """文件保留原始行号，直接提供的数组按第一个细胞从 1 开始计数。"""
    if sheet is not None:
        return sheet.rows[index].where
    return Location(
        f"内存谱系表第 {index + 1} 个细胞", f"cell {index + 1} in the in-memory lineage table"
    )


def check_column_names(where: Location, columns: tuple[str, ...], requested: Sequence[str]) -> None:
    """缺列时沿用通用表的拼写提示，并列出实际可用的列名。"""
    missing = tuple(key for key in requested if key not in columns)
    if missing:
        available = ", ".join(columns)
        try:
            check_spelling(where, columns, missing)
        except InputError as exc:
            raise InputError(
                f"{exc.zh} 可用列为 {available}。", f"{exc.en} Available columns: {available}."
            ) from exc
        raise input_error(
            where,
            f"找不到 {missing[0]} 列，请核对可用列：{available or '无'}。",
            f"Unknown column {missing[0]}. Check the available columns: {available or 'none'}.",
        )


def missing_label(label: str) -> bool:
    """识别常见的文字占位符。只在 init 建议写入，正式读表始终以用户的清单为准。"""
    return label.casefold() in {"nan", "na", "n/a", "<na>", "none", "null", "unassigned", "-1"}


def read_column_mapping(
    data: dict[str, Any], config: Config
) -> tuple[dict[str, str], dict[str, float] | None, list[str]]:
    """先验证原列名、日期字典和缺失写法，取数后 Study 只保留统一的细胞表。"""
    columns = data.pop("columns", {})
    where = config.where("columns")
    if not isinstance(columns, dict):
        raise input_error(
            where, "请用表格指定原列名。", "Map each field to a column name in a table."
        )
    for key, value in columns.items():
        if key not in CORE_COLUMNS[1:]:
            raise input_error(
                where,
                f"不能映射 {key}，请只指定 clone、day 和 type 的原列名。",
                f"Remove {key}. Only clone, day and type may be mapped.",
            )
        check_setting(key, value, where)
    missing = data.pop("missing", [])
    if not isinstance(missing, list):
        raise input_error(
            config.where("missing"),
            "请用数组列出表示缺失的文字。",
            "List missing labels in an array.",
        )
    for item in missing:
        check_setting("missing", item, config.where("missing"))
    days = data.pop("days", None)
    if days is not None:
        where = config.where("days")
        if not isinstance(days, dict):
            raise input_error(
                where, "请用表格把采样日写法对应到数字。", "Map day labels to numbers in a table."
            )
        days = days.copy()
        for label, day in days.items():
            if not label.strip() or type(day) not in (int, float):
                raise input_error(
                    where,
                    f"请把采样日 {label!r} 对应到有限数字，日期名不能为空。",
                    f"Map a non-empty day label to a finite number. Check {label!r}.",
                )
            days[label] = Row(where, {label: day}).number(label)
    return {key: columns.get(key, key) for key in CORE_COLUMNS}, days, missing


def _check_ids(ids: Array, sheet: Sheet | None = None) -> None:
    """在对齐特征之前排除重复编号，报错时指出重复出现的位置。"""
    seen: set[str] = set()
    for index, cell in enumerate(ids.tolist()):
        if cell in seen:
            raise input_error(
                cell_location(index, sheet),
                f"cell 列的 {cell} 重复，请为每个细胞指定唯一编号。",
                f"Duplicate ID {cell} in column cell. Give each cell a unique ID.",
            )
        seen.add(cell)


def _dates(sheet: Sheet, day: str, days: Mapping[str, float] | None) -> Array:
    """取数值日期，或按实验者给出的完整字典换算文字日期。"""
    if days is None:
        try:
            dates = np.array([row.number(day) for row in sheet.rows])
        except InputError as exc:
            raise InputError(
                f"{exc.zh} 若采样日是文字，请在配置顶层用 days 映射到数字。",
                f"{exc.en} For text labels, map them to numbers in days at the top level.",
            ) from exc
    else:
        raw = np.array([row.label(day) for row in sheet.rows])
        unknown = sorted(set(raw.tolist()) - days.keys())
        if unknown:
            first = int(np.isin(raw, unknown).argmax())
            choices = ", ".join(unknown)
            raise input_error(
                sheet.rows[first].where,
                f"{day} 列有未转换的采样日，请在 days 中补上 {choices}。",
                f"Add mappings in days for the following labels in column {day}: {choices}.",
            )
        dates = np.array([days[value] for value in raw], dtype=float)
    return dates


def cells_from_sheet(
    sheet: Sheet,
    columns: Sequence[str],
    *,
    names: Mapping[str, str] | None = None,
    days: Mapping[str, float] | None = None,
    missing: Sequence[str] = (),
) -> Cells:
    """用原列名定位错误。采样日按完整字典转换，只有克隆和类型两列应用缺失清单。"""
    source = names or {key: key for key in CORE_COLUMNS}
    check_column_names(sheet.header, sheet.columns, [*source.values(), *columns])

    def labels(key: str, *, required: bool = False) -> Array:
        """文字列不转成数字，保留编号开头的零。"""
        return np.array([row.label(key, optional=not required) for row in sheet.rows])

    clone = labels(source["clone"])
    kinds = labels(source["type"])
    if missing:
        for values in (clone, kinds):
            values[np.isin(values, missing)] = ""
    undeclared = {v for v in np.unique(clone).tolist() if missing_label(v)}
    if undeclared:
        first = next(i for i, value in enumerate(clone) if value in undeclared)
        example = "missing = " + json.dumps([*missing, *sorted(undeclared)], ensure_ascii=False)
        key = source["clone"]
        raise input_error(
            sheet.rows[first].where,
            f"{key} 列疑似用文字表示缺失，可能把无条码的细胞算成同一个克隆。请核对并在配置顶层填写 {example}。",
            f"Column {key} may clone unbarcoded cells into a single clone. Check the labels and set {example} at the top level.",
        )
    cells = Cells(
        labels(source["cell"], required=True),
        clone,
        _dates(sheet, source["day"], days),
        kinds,
        {key: labels(key) for key in columns},
    )
    _check_ids(cells.cell, sheet)
    return cells


def check_cells(cells: Cells, columns: Sequence[str]) -> None:
    """直接传入数组时只检查实际引用的列，与从 CSV 取数时相同。"""
    if not isinstance(cells, Cells) or not isinstance(cells.columns, Mapping):
        raise input_error(
            MEMORY_LOCATION,
            "请提供 Cells，并在 columns 中按列名列出附加数据。",
            "Supply Cells with additional columns mapped by name in columns.",
        )
    if not isinstance(cells.cell, np.ndarray) or cells.cell.ndim != 1 or not len(cells.cell):
        raise input_error(
            MEMORY_LOCATION,
            "请在 cell 列至少填写一个细胞编号，使用一维数组。",
            "Supply a non-empty one-dimensional array of cell IDs in cell.",
        )
    n = len(cells.cell)
    check_column_names(MEMORY_LOCATION, tuple(cells.columns), columns)
    for key in (*CORE_COLUMNS, *columns):
        values = getattr(cells, key) if key in CORE_COLUMNS else cells.columns[key]
        if not isinstance(values, np.ndarray) or values.shape != (n,):
            raise input_error(
                MEMORY_LOCATION,
                f"请在 {key} 列为每个细胞填写一个值，共 {n} 个。",
                f"Supply one value per cell in column {key}, for {n} cells.",
            )
        if key == "day":
            if values.dtype.kind not in "fiu":
                raise input_error(
                    MEMORY_LOCATION,
                    "请在 day 列使用有限数值数组。",
                    "Use a finite numeric array for day.",
                )
            invalid = ~np.isfinite(values)
        else:
            if values.dtype.kind != "U":
                raise input_error(
                    MEMORY_LOCATION,
                    f"请在 {key} 列使用字符串数组，缺失值用空字符串表示。",
                    f"Use a string array for column {key}, with empty strings for missing values.",
                )
            invalid = (np.char.strip(values) != values) | ((key == "cell") & (values == ""))
        if invalid.any():
            i = int(invalid.argmax())
            row = Row(cell_location(i), {key: values[i]})
            if key == "day":
                row.number(key)
            else:
                row.label(key)
    if any(missing_label(name) for name in np.unique(cells.clone)):
        raise input_error(
            MEMORY_LOCATION,
            "clone 列疑似用文字表示缺失，请核对条码并用空字符串标记未测到的条码。",
            "Check clone labels. Use empty strings for missing barcodes in Cells.",
        )
    _check_ids(cells.cell)


def check_features(values: Array, n: int, source: str) -> Array:
    """检查每个细胞至少有一个浮点特征，任何非有限值都要指出行和特征序号。"""
    if (
        not isinstance(values, np.ndarray)
        or values.ndim != 2
        or values.shape[0] != n
        or values.shape[1] == 0
        or values.dtype.kind != "f"
    ):
        raise InputError(
            f"{source} 的 values 格式错误，请提供 {n} 行、至少一列的二维浮点数组。",
            f"Supply values in {source} as a two-dimensional floating-point array with {n} rows and at least one column.",
        )
    with np.errstate(over="ignore"):
        values = values.astype(float, copy=False)
    invalid = ~np.isfinite(values)
    if invalid.any():
        row, col = np.unravel_index(invalid.argmax(), values.shape)
        raise InputError(
            f"{source} 的 values 第 {row + 1} 个细胞、第 {col + 1} 列不是有限数值，请核对特征。",
            f"Enter a finite feature in values of {source} at cell {row + 1}, column {col + 1}.",
        )
    return values


def sample_ids(ids: set[str]) -> str:
    """按编号排序，只显示前五个，避免大文件的错误淹没其他说明。"""
    return ", ".join(sorted(ids)[:5])


def load_features(path: Path, cells: Cells, inputs: list[InputFile]) -> Array:
    """只允许不依赖 pickle 的 NumPy 压缩包。核对两套编号后，按谱系表的次序取回各行特征。"""
    try:
        archive = np.load(path, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise TypeError
        with archive:
            ids, values = archive["cell"], archive["values"]
    except (KeyError, TypeError, OSError, EOFError, BadZipFile, ValueError, zlib.error) as exc:
        raise InputError(
            f"{path.name} 无法读取，请提供含 cell 和 values 的 .npz 文件，不要使用 pickle。",
            f"Provide {path.name} as an .npz file containing cell and values arrays that can be loaded without pickle.",
        ) from exc
    if not isinstance(ids, np.ndarray) or ids.ndim != 1 or ids.dtype.kind != "U":
        raise InputError(
            f"{path.name} 的 cell 格式错误，请提供一维字符串数组。",
            f"Store cell in {path.name} as a one-dimensional array of string IDs.",
        )
    names = set(cells.cell.tolist())
    counts = Counter(ids.tolist())
    duplicates = {key for key, count in counts.items() if count > 1}
    problems = [
        (duplicates, "重复", "duplicate"),
        (names - counts.keys(), "缺少", "missing"),
        (counts.keys() - names, "多出", "extra"),
    ]
    zh, en = [], []
    for clone, label, english in problems:
        if clone:
            sample = sample_ids(clone)
            zh.append(f"{label} {len(clone)} 个编号（{sample}）")
            en.append(f"{len(clone)} {english} IDs ({sample})")
    if zh:
        raise InputError(
            f"{path.name} 的 cell 列{'，'.join(zh)}，请与谱系表逐一对应。",
            f"Column cell in {path.name} has {', '.join(en)}. Match each lineage cell exactly once.",
        )
    features = check_features(values, len(ids), path.name)
    inputs.append(fingerprint(path, len(ids)))
    index = {key: i for i, key in enumerate(ids.tolist())}
    return features[[index[key] for key in cells.cell]]
