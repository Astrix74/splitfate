"""读入并核对谱系研究，按题目取出观测和结局，再把逐细胞答卷对齐到相同的观测行。"""

import json
import math
import re
import zlib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, get_args
from zipfile import BadZipFile

import numpy as np

from .h5ad import open_h5ad
from .tables import (
    Config,
    InputError,
    Location,
    Row,
    Sheet,
    check_setting,
    check_spelling,
    fingerprint,
    path_inside,
    read_config,
    read_sheet,
)
from .types import Array, Bench, Cells, CheckCode, Coordinates, InputFile, Question, Study, Table

_CORE = ("cell", "clone", "day", "type")
_LISTS = ("start_days", "fate_days", "keep", "drop", "strata")
_MEMORY = Location("内存谱系表", "the in-memory lineage table")
_STUDY_FIELDS = {f.name for f in fields(Study)} - {"inputs"} | {
    "features",
    "columns",
    "days",
    "missing",
}
_QUESTION_FIELDS = {f.name for f in fields(Question)}


def _error(where: Location, zh: str, en: str) -> InputError:
    """在两种说明前加上相同的位置，命令行可直接按语言取用。"""
    return InputError(f"{where.zh}：{zh}", f"{where.en}: {en}")


def _cell_location(index: int, sheet: Sheet | None = None) -> Location:
    """文件保留原始行号，直接提供的数组按第一个细胞从 1 开始计数。"""
    if sheet is not None:
        return sheet.rows[index].where
    return Location(
        f"内存谱系表第 {index + 1} 个细胞", f"cell {index + 1} in the in-memory lineage table"
    )


def _settings(data: Mapping[str, Any], config: Config) -> None:
    """核对研究说明和分组设置，放行理由必须写明体检项目和非空的解释。"""
    for key in (
        "name",
        "same_start",
        "library",
        "batch",
        "source",
        "license",
        "seed",
        "folds",
        "repeats",
    ):
        if key in data and not (
            key in ("library", "batch", "source", "license") and data[key] is None
        ):
            check_setting(key, data[key], config.where(key))
    if data.get("coordinates") not in (None, *get_args(Coordinates.__value__)):
        raise _error(
            config.where("coordinates"),
            "坐标来源不明，请填写 unbarcoded、early、all 或 fixed。",
            "Specify the coordinate source as unbarcoded, early, all or fixed.",
        )
    accepted = data.get("accepted", {})
    where = config.where("accepted")
    if not isinstance(accepted, Mapping):
        raise _error(
            where,
            "请用表格为要放行的体检项目填写理由。",
            "Supply a table mapping each accepted check to a reason.",
        )
    for code, reason in accepted.items():
        if code not in get_args(CheckCode.__value__):
            raise _error(
                where,
                f"未知体检项目 {code}，请使用 similarity、libraries、collisions 或 mixing。",
                f"Unknown check {code}. Use similarity, libraries, collisions or mixing.",
            )
        check_setting(code, reason, Location(f"{where.zh}，{code}", f"{where.en}, {code}"))
    if not isinstance(data["questions"], (list, tuple)) or not data["questions"]:
        raise _error(
            config.where("questions"),
            "请用 [[questions]] 至少填写一道题。",
            "Define at least one question using [[questions]].",
        )


def _question(data: dict[str, Any], config: Config, keys: set[str]) -> Question:
    """把配置和内存题目按同一规则检查，先拦住不能选出合法时间窗或结局的组合。"""
    config.check_fields(
        data,
        _QUESTION_FIELDS,
        ("key", "name", "question", "shared", "fate_days", "branch"),
    )
    for key, value in data.items():
        where = config.where(key)
        if key not in _LISTS:
            if value is not None or key not in ("repeat", "unit"):
                check_setting(key, value, where)
            continue
        if not isinstance(value, (tuple, list)) or (key == "fate_days" and not value):
            raise _error(
                where,
                "请填写数组，fate_days 至少要有一天。",
                "Use an array. Include at least one day in fate_days.",
            )
        if key in ("keep", "drop") and not value:
            raise _error(
                where,
                f"请至少填写一个类型名。不筛选时请删除 {key}。",
                f"List at least one type or remove {key} to keep all types.",
            )
        if key in ("start_days", "fate_days"):
            try:
                valid = all(
                    isinstance(day, (int, float, np.integer, np.floating))
                    and not isinstance(day, bool)
                    and math.isfinite(day)
                    for day in value
                )
            except OverflowError:
                valid = False
            if not valid:
                raise _error(
                    where,
                    "日期必须是有限数值，请核对数组中的每一天。",
                    "Use finite numbers for all days in the array.",
                )
            data[key] = tuple(map(float, value))
        else:
            for item in value:
                check_setting(key, item, where)
            data[key] = tuple(value)
    q = Question(**data)
    if not re.fullmatch("[a-z0-9_]+", q.key):
        raise _error(
            config.where("key"),
            "请只用小写英文字母、数字和下划线填写题目短名。",
            "Use only lowercase English letters, digits and underscores for the question key.",
        )
    if q.key in keys:
        raise _error(
            config.where("key"),
            f"题目短名 {q.key} 重复，请换一个名字。",
            f"Choose a unique question key. The key {q.key} is already in use.",
        )
    keys.add(q.key)
    if q.start_days and max(q.start_days) >= min(q.fate_days):
        raise _error(
            config.where("fate_days"),
            "请让每个结局日都晚于 start_days 的最后一天。",
            "Choose fate days strictly after the last day in start_days.",
        )
    if "keep" in data and "drop" in data:
        raise _error(
            config.where("drop"),
            "keep 和 drop 不能同时填写，请只保留其中一个。",
            "Choose either keep or drop and remove the other field.",
        )
    if "start_cells" in q.strata and not q.start_days:
        raise _error(
            config.where("strata"),
            "按 start_cells 分层需要早期细胞，请填写 start_days。",
            "Set start_days to stratify by start_cells.",
        )
    if q.outcome == "type" and q.unit is not None:
        raise _error(
            config.where("unit"),
            "类型题没有单位，请删除 unit 或指定数值结局。",
            "Remove unit for a type question or specify a numeric outcome.",
        )
    if q.outcome != "type" and q.repeat is not None:
        raise _error(
            config.where("repeat"),
            "比较条件只适用于类型题，请将 outcome 改为 type。",
            "Condition comparisons require categorical outcomes. Set outcome to type.",
        )
    return q


def _question_config(config: Config, count: int) -> list[Config]:
    """把同名字段的定位限制在各自的题目段。内联写法无法确定行号时只列出题号。"""
    starts = [
        i for i, line in enumerate(config.lines) if re.match(r"^\s*\[\[\s*questions\s*\]\]", line)
    ]
    if len(starts) != count:
        starts = [len(config.lines)] * count
    return [
        Config(f"{config.name} (questions[{i + 1}])", config.lines[start:end], start)
        for i, (start, end) in enumerate(zip(starts, [*starts[1:], len(config.lines)], strict=True))
    ]


def _check_placement(data: dict[str, Any], config: Config) -> None:
    """先找写错位置的字段，避免把移到题目里的必填项误报为缺失。示例只展示相关的两行。"""
    examples = {
        "same_start": '"Same clone"',
        "cells": '"cells.csv"',
        "features": '"features.npz"',
        "coordinates": '"unbarcoded"',
        "columns": '{ clone = "clone_id" }',
        "days": '{ "Day 2" = 2 }',
        "missing": '["NA"]',
        "library": '"library"',
        "batch": '"batch"',
        "accepted": "{}",
        "source": '"Study"',
        "license": '"CC0"',
        "seed": "0",
        "folds": "5",
        "repeats": "5",
        "key": '"fate"',
        "question": '"Which type?"',
        "shared": '"Same culture"',
        "start_days": "[2]",
        "fate_days": "[4, 6]",
        "branch": '"well"',
        "outcome": '"type"',
        "keep": '["A"]',
        "drop": '["B"]',
        "unit": '"h"',
        "strata": '["batch"]',
        "repeat": '"library"',
    }
    for key in data:
        if key in _QUESTION_FIELDS and key not in _STUDY_FIELDS:
            example = f"\n[[questions]]\n{key} = {examples[key]}"
            raise _error(
                config.where(key),
                f"请把 {key} 写在对应的 [[questions]] 下方。{example}",
                f"Place {key} under the relevant [[questions]] heading.{example}",
            )
    entries = data.get("questions")
    if not isinstance(entries, list) or not entries:
        return
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        for key in entry:
            if key in _STUDY_FIELDS - _QUESTION_FIELDS - {"questions"}:
                section = _question_config(config, len(entries))[i]
                example = f"\n{key} = {examples[key]}\n[[questions]]"
                raise _error(
                    section.where(key),
                    f"请把 {key} 写在文件顶层，放在第一个 [[questions]] 之前。{example}",
                    f"Place {key} at the top level before the first [[questions]].{example}",
                )


def _references(questions: Sequence[Question], library: str | None, batch: str | None) -> list[str]:
    """列出配置要用的额外列，内置的早期细胞数由判卷流程计算。"""
    names = [name for name in (library, batch) if name]
    for q in questions:
        names.append(q.branch)
        if q.repeat:
            names.append(q.repeat)
        if q.outcome != "type":
            names.append(q.outcome)
        names.extend(name for name in q.strata if name != "start_cells")
    return list(dict.fromkeys(names))


def _check_names(where: Location, columns: tuple[str, ...], requested: Sequence[str]) -> None:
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
        raise _error(
            where,
            f"找不到 {missing[0]} 列，请核对可用列：{available or '无'}。",
            f"Unknown column {missing[0]}. Check the available columns: {available or 'none'}.",
        )


def missing_label(label: str) -> bool:
    """识别常见的文字占位符。只在 init 建议写入，正式读表始终以用户的清单为准。"""
    return label.casefold() in {"nan", "na", "n/a", "<na>", "none", "null", "unassigned", "-1"}


def _mapping(
    data: dict[str, Any], config: Config
) -> tuple[dict[str, str], dict[str, float] | None, list[str]]:
    """先验证原列名、日期字典和缺失写法，取数后 Study 只保留统一的细胞表。"""
    columns = data.pop("columns", {})
    where = config.where("columns")
    if not isinstance(columns, dict):
        raise _error(where, "请用表格指定原列名。", "Map each field to a column name in a table.")
    for key, value in columns.items():
        if key not in _CORE[1:]:
            raise _error(
                where,
                f"不能映射 {key}，请只指定 clone、day 和 type 的原列名。",
                f"Remove {key}. Only clone, day and type may be mapped.",
            )
        check_setting(key, value, where)
    missing = data.pop("missing", [])
    if not isinstance(missing, list):
        raise _error(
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
            raise _error(
                where, "请用表格把采样日写法对应到数字。", "Map day labels to numbers in a table."
            )
        days = days.copy()
        for label, day in days.items():
            if not label.strip() or type(day) not in (int, float):
                raise _error(
                    where,
                    f"请把采样日 {label!r} 对应到有限数字，日期名不能为空。",
                    f"Map a non-empty day label to a finite number. Check {label!r}.",
                )
            days[label] = Row(where, {label: day}).number(label)
    return {key: columns.get(key, key) for key in _CORE}, days, missing


def _from_sheet(
    sheet: Sheet,
    columns: Sequence[str],
    *,
    names: Mapping[str, str] | None = None,
    days: Mapping[str, float] | None = None,
    missing: Sequence[str] = (),
) -> Cells:
    """用原列名定位错误。采样日按完整字典转换，只有克隆和类型两列应用缺失清单。"""
    source = names or {key: key for key in _CORE}
    _check_names(sheet.header, sheet.columns, [*source.values(), *columns])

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
        raise _error(
            sheet.rows[first].where,
            f"{key} 列疑似用文字表示缺失，可能把无条码的细胞算成同一个克隆。请核对并在配置顶层填写 {example}。",
            f"Column {key} may group unbarcoded cells into a single clone. Check the labels and set {example} at the top level.",
        )
    day = source["day"]
    if days is None:
        try:
            dates = np.array([row.number(day) for row in sheet.rows])
        except InputError as exc:
            raise InputError(
                f"{exc.zh} 若采样日是文字，请在配置顶层用 days 映射到数字。",
                f"{exc.en} For text labels, map them to numbers in days at the top level.",
            ) from exc
    else:
        raw = labels(day, required=True)
        unknown = sorted(set(raw.tolist()) - days.keys())
        if unknown:
            first = int(np.isin(raw, unknown).argmax())
            choices = ", ".join(unknown)
            raise _error(
                sheet.rows[first].where,
                f"{day} 列有未转换的采样日，请在 days 中补上 {choices}。",
                f"Add mappings in days for the following labels in column {day}: {choices}.",
            )
        dates = np.array([days[value] for value in raw], dtype=float)
    cells = Cells(
        labels(source["cell"], required=True),
        clone,
        dates,
        kinds,
        {key: labels(key) for key in columns},
    )
    _check_ids(cells.cell, sheet)
    return cells


def _check_ids(ids: Array, sheet: Sheet | None = None) -> None:
    """在对齐特征之前排除重复编号，报错时指出重复出现的位置。"""
    seen: set[str] = set()
    for index, cell in enumerate(ids.tolist()):
        if cell in seen:
            raise _error(
                _cell_location(index, sheet),
                f"cell 列的 {cell} 重复，请为每个细胞指定唯一编号。",
                f"Duplicate ID {cell} in column cell. Give each cell a unique ID.",
            )
        seen.add(cell)


def _check_cells(cells: Cells, columns: Sequence[str]) -> None:
    """直接传入数组时只检查实际引用的列，与从 CSV 取数时相同。"""
    if not isinstance(cells, Cells) or not isinstance(cells.columns, Mapping):
        raise _error(
            _MEMORY,
            "请提供 Cells，并在 columns 中按列名列出附加数据。",
            "Supply Cells with additional columns mapped by name in columns.",
        )
    if not isinstance(cells.cell, np.ndarray) or cells.cell.ndim != 1 or not len(cells.cell):
        raise _error(
            _MEMORY,
            "请在 cell 列至少填写一个细胞编号，使用一维数组。",
            "Supply a non-empty one-dimensional array of cell IDs in cell.",
        )
    n = len(cells.cell)
    _check_names(_MEMORY, tuple(cells.columns), columns)
    for key in (*_CORE, *columns):
        values = getattr(cells, key) if key in _CORE else cells.columns[key]
        if not isinstance(values, np.ndarray) or values.shape != (n,):
            raise _error(
                _MEMORY,
                f"请在 {key} 列为每个细胞填写一个值，共 {n} 个。",
                f"Supply one value per cell in column {key}, for {n} cells.",
            )
        if key == "day":
            if values.dtype.kind not in "fiu":
                raise _error(
                    _MEMORY,
                    "请在 day 列使用有限数值数组。",
                    "Use a finite numeric array for day.",
                )
            invalid = ~np.isfinite(values)
        else:
            if values.dtype.kind != "U":
                raise _error(
                    _MEMORY,
                    f"请在 {key} 列使用字符串数组，缺失值用空字符串表示。",
                    f"Use a string array for column {key}, with empty strings for missing values.",
                )
            invalid = (np.char.strip(values) != values) | ((key == "cell") & (values == ""))
        if invalid.any():
            i = int(invalid.argmax())
            row = Row(_cell_location(i), {key: values[i]})
            if key == "day":
                row.number(key)
            else:
                row.label(key)
    _check_ids(cells.cell)


def _features(values: Array, n: int, source: str) -> Array:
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


def _sample_ids(ids: set[str]) -> str:
    """按编号排序，只显示前五个，避免大文件的错误淹没其他说明。"""
    return ", ".join(sorted(ids)[:5])


def _load_features(path: Path, cells: Cells, inputs: list[InputFile]) -> Array:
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
    for group, label, english in problems:
        if group:
            sample = _sample_ids(group)
            zh.append(f"{label} {len(group)} 个编号（{sample}）")
            en.append(f"{len(group)} {english} IDs ({sample})")
    if zh:
        raise InputError(
            f"{path.name} 的 cell 列{'，'.join(zh)}，请与谱系表逐一对应。",
            f"Column cell in {path.name} has {', '.join(en)}. Match each lineage cell exactly once.",
        )
    features = _features(values, len(ids), path.name)
    inputs.append(fingerprint(path, len(ids)))
    index = {key: i for i, key in enumerate(ids.tolist())}
    return features[[index[key] for key in cells.cell]]


def _required(cells: Cells, key: str, rows: Array, sheet: Sheet | None) -> None:
    """只在实际使用一列的行上要求有值，错行仍指向筛选前的细胞。"""
    missing = rows & (cells.columns[key] == "")
    if missing.any():
        where = _cell_location(int(missing.argmax()), sheet)
        raise _error(
            where,
            f"{key} 列为空，请补上该细胞的取值。",
            f"Fill in the blank value in column {key} for this cell.",
        )


def _fate_rows(study: Study, q: Question, config: Config, sheet: Sheet | None) -> Array:
    """检查日期和类型，筛出判卷用的结局行。体检另用全部带条码的结局日细胞。"""
    cells = study.cells
    if q.start_days and cells.features is None:
        raise _error(
            config.where("start_days"),
            "使用早期观测时请提供 features，或去掉 start_days 只算上限。",
            "Supply features for early observations or remove start_days to estimate only the ceiling.",
        )
    for key, requested, column in (
        ("fate_days", q.fate_days, cells.day),
        ("start_days", q.start_days, cells.day),
        ("keep", q.keep, cells.type),
        ("drop", q.drop, cells.type),
    ):
        if requested and not np.isin(requested, column).all():
            available = np.unique(column)
            choices = ", ".join(str(value) for value in available if str(value))
            unknown = ", ".join(str(value) for value in requested if value not in available)
            raise _error(
                config.where(key),
                f"找不到 {unknown}，请核对可用值：{choices or '无'}。",
                f"Unknown value: {unknown}. Check the available values: {choices or 'none'}.",
            )
    late = (cells.clone != "") & np.isin(cells.day, q.fate_days)
    if study.batch:
        _required(cells, study.batch, late, sheet)
        _required(cells, q.branch, late, sheet)
    selected = late & (cells.type != "")
    if q.keep:
        selected &= np.isin(cells.type, q.keep)
    if q.drop:
        selected &= ~np.isin(cells.type, q.drop)
    if q.outcome != "type":
        values = cells.columns[q.outcome]
        selected &= values != ""
        for i in np.flatnonzero(selected):
            Row(_cell_location(int(i), sheet), {q.outcome: values[i]}).value(q.outcome)
    if not study.batch:
        _required(cells, q.branch, selected, sheet)
    if q.repeat:
        if not selected.any():
            days = [f"{day:g}" for day in q.fate_days]
            raise _error(
                config.where("fate_days"),
                f"第 {'、'.join(days)} 天筛选后没有结局，请核对克隆条码、类型和 keep、drop 的设置。",
                f"No outcomes remain after filtering days {', '.join(days)}. "
                "Check clone barcodes, types, keep and drop.",
            )
        _required(cells, q.repeat, selected, sheet)
    return np.asarray(selected)


def _validate(study: Study, configs: Sequence[Config], sheet: Sheet | None = None) -> list[Array]:
    """核对细胞、列名和各题实际要用的值，文件输入和直接构造的研究共用这一关。"""
    cells = study.cells
    if sheet is None:
        _check_cells(cells, _references(study.questions, study.library, study.batch))
        if cells.features is not None:
            _features(cells.features, len(cells.cell), "Cells.features")
    if study.library:
        usable = cells.clone != ""
        if cells.features is None:
            usable &= cells.type != ""
        _required(cells, study.library, usable, sheet)
    return [
        _fate_rows(study, q, config, sheet)
        for q, config in zip(study.questions, configs, strict=True)
    ]


def load_study(path: str | Path) -> Study:
    """先核对配置，再按需读取谱系表和特征文件，原始文件的指纹只记录一次。"""
    study, _ = load_study_with_config(path)
    return study


def load_study_with_config(path: str | Path) -> tuple[Study, dict[str, Any]]:
    """读取一次研究，留一份原配置给标准格式导出，以便保留实验者填写的选项和题目。"""
    folder, config, original = read_config(path, "study")
    data = original.copy()
    _check_placement(data, config)
    config.check_fields(data, _STUDY_FIELDS, ("name", "same_start", "cells", "questions"))
    _settings(data, config)
    names, days, missing = _mapping(data, config)
    source = data.pop("cells")
    check_setting("cells", source, config.where("cells"))
    path = path_inside(folder, source, config.where("cells"), "study")
    features = data.pop("features", None)
    if features is not None:
        check_setting("features", features, config.where("features"))
    entries = data.pop("questions")
    configs = _question_config(config, len(entries))
    keys: set[str] = set()
    questions = []
    for entry, section in zip(entries, configs, strict=True):
        if not isinstance(entry, dict):
            raise _error(
                section.where("questions"),
                "请用 [[questions]] 填写每道题。",
                "Define each question in a [[questions]] table.",
            )
        questions.append(_question(entry.copy(), section, keys))
    inputs: list[InputFile] = []
    columns = _references(questions, data.get("library"), data.get("batch"))
    if path.suffix.lower() == ".h5ad":
        role = Location(f"{path.name} 的 obs", f"obs in {path.name}")
        with open_h5ad(path) as obs:
            names["cell"] = obs.index
            requested = list(dict.fromkeys([*names.values(), *columns]))
            _check_names(role, (obs.index, *obs.columns), requested)
            sheet = read_sheet(
                {key: obs.column(key) for key in requested}, role, inputs, identifier=obs.index
            )
            matrix = obs.features(features) if features is not None else None
        inputs.append(fingerprint(path, len(sheet.rows)))
    else:
        sheet = read_sheet(path, _MEMORY, inputs, identifier="cell")
        matrix = None
    cells = _from_sheet(sheet, columns, names=names, days=days, missing=missing)
    if matrix is not None:
        cells = replace(
            cells, features=_features(matrix, len(cells.cell), f"{path.name} obsm/{features}")
        )
    elif features is not None:
        feature_path = path_inside(folder, features, config.where("features"), "study")
        cells = replace(cells, features=_load_features(feature_path, cells, inputs))
    study = Study(cells=cells, questions=tuple(questions), inputs=tuple(inputs), **data)
    _validate(study, configs, sheet)
    return study, original


def cells_from_anndata(
    adata: Any,
    *,
    clone: str,
    day: str,
    type: str,
    features: str | None = None,
    columns: Sequence[str] = (),
) -> Cells:
    """只取 AnnData 的细胞编号、指定的注释和可选坐标，完全不读取表达矩阵。"""
    role = Location("AnnData.obs", "AnnData.obs")
    try:
        requested = {"clone": clone, "day": day, "type": type}
        for key in columns:
            if key in _CORE:
                if key != "cell" and requested[key] == key:
                    raise _error(
                        role,
                        f"{key} 已经读取，不必重复列出，请从 columns 删除 {key}。",
                        f"{key} is already included. Remove it from columns instead of listing it again.",
                    )
                source_name = "obs_names" if key == "cell" else f"obs[{requested[key]!r}]"
                raise _error(
                    role,
                    f"{key} 已取自 {source_name}。请把 obs 的附加列 {key} 改名为 {key}_extra，再在 columns 中填写新列名。",
                    f"{key} comes from {source_name}. Rename the extra obs column {key} to {key}_extra and use that name in columns.",
                )
            requested[key] = key
        obs = adata.obs
        names = tuple(obs.keys())
        _check_names(role, names, list(requested.values()))
        source = {"cell": adata.obs_names, **{key: obs[name] for key, name in requested.items()}}
    except (AttributeError, KeyError, TypeError) as exc:
        raise _error(
            role,
            "请提供可读取的 obs_names 和 obs 列。",
            "Supply readable obs_names and obs columns.",
        ) from exc
    sheet = read_sheet(source, role, [], *_CORE[1:], identifier="cell")
    cells = _from_sheet(sheet, columns)
    if features is not None:
        try:
            values = np.asarray(adata.obsm[features])
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise _error(
                Location("AnnData.obsm", "AnnData.obsm"),
                f"无法读取 {features}，请核对特征名称和数组。",
                f"Check the feature name and array for {features}.",
            ) from exc
        cells = replace(
            cells, features=_features(values, len(cells.cell), f"AnnData.obsm[{features}]")
        )
    return cells


def _selected(study: Study, question: Question) -> Array:
    """在 Python 的直接入口重新核对研究，防止构造或修改数组时绕过文件检查。"""
    config = Config("Study", [])
    _settings({f.name: getattr(study, f.name) for f in fields(Study)}, config)
    keys: set[str] = set()
    configs = _question_config(config, len(study.questions))
    for q, section in zip(study.questions, configs, strict=True):
        if not isinstance(q, Question):
            raise _error(
                section.where("questions"),
                "请使用 Question 定义题目。",
                "Supply a Question object for each question.",
            )
        # 内存题目未填写的 keep 和 drop 均默认为空元组。
        data = {f.name: getattr(q, f.name) for f in fields(Question)}
        for key in ("keep", "drop"):
            if isinstance(data[key], tuple) and not data[key]:
                del data[key]
        _question(data, section, keys)
    if question not in study.questions:
        raise _error(
            config.where("questions"),
            "请从这项研究的 questions 中选择题目。",
            "Choose a question listed in this study.",
        )
    masks = _validate(study, configs)
    return masks[study.questions.index(question)]


def _start(cells: Cells, question: Question) -> Array:
    """按谱系表行序取出有条码的观测细胞，保留只有观测而没有结局的组供通用表计数。"""
    return np.flatnonzero((cells.clone != "") & np.isin(cells.day, question.start_days))


def start_cells(study: Study, question: Question) -> Array:
    """返回与观测表逐行对应的细胞下标，供对齐逐细胞预测和校准模型使用。"""
    _selected(study, question)
    return _start(study.cells, question)


def make_bench(study: Study, question: Question) -> Bench:
    """把一道题转成通用试卷，合并结局日期，每个入选的细胞各占一行。"""
    selected = _selected(study, question)
    cells = study.cells
    outcomes = {"group": cells.clone[selected], "branch": cells.columns[question.branch][selected]}
    if question.outcome == "type":
        outcomes["outcome"] = cells.type[selected]
    else:
        outcomes["value"] = cells.columns[question.outcome][selected].astype(float)
    # 附加列与结局逐行同步筛选。判卷忽略它们，研究用它们拆分批次和比较重复。
    if study.batch:
        outcomes["batch"] = cells.columns[study.batch][selected]
    if question.repeat:
        outcomes["repeat"] = cells.columns[question.repeat][selected]
    observations = None
    if question.start_days:
        indices = _start(cells, question)
        assert cells.features is not None
        observations = {"group": cells.clone[indices]}
        for i, values in enumerate(cells.features[indices].T):
            observations[f"x{i + 1}"] = values
    return Bench(
        name=f"{study.name} · {question.name}",
        question=question.question,
        same_start=study.same_start,
        shared=question.shared,
        outcomes=outcomes,
        observations=observations,
        source=study.source,
        license=study.license,
        seed=study.seed,
        folds=study.folds,
        repeats=study.repeats,
        unit=question.unit,
    )


def read_fates(table: Table, study: Study, question: Question, inputs: list[InputFile]) -> Array:
    """逐行检查命运概率，再按观测行和类别名对齐。只有观测而没有结局的组可不交卷，对应行留 NaN。"""
    selected = _selected(study, question)
    cells = study.cells
    if question.outcome != "type" or not question.start_days or question.repeat:
        raise InputError(
            "逐细胞命运表只用于早期细胞的类型预测，请选择有 start_days 的类型预测题。",
            "Use a cell fate table for a type prediction question with start_days.",
        )
    sheet = read_sheet(
        table, Location("内存命运表", "the in-memory fate table"), inputs, identifier="cell"
    )
    classes = sorted(set(cells.type[selected].tolist()))
    if "cell" in classes:
        raise _error(
            sheet.header,
            "类别名 cell 与编号列重名，请在谱系表和命运表中同时更改这个类别名。",
            "The class name cell conflicts with the ID column. Rename it in both the lineage and fate tables.",
        )
    different = sorted((set(sheet.columns) - {"cell"}).symmetric_difference(classes))
    if different:
        raise _error(
            sheet.header,
            f"{'、'.join(different)} 列与结局类别不符，请在 cell 之外为每类填写一列概率。",
            f"Check {', '.join(different)}. Supply cell and one probability column per outcome class.",
        )
    answers = {}
    for row in sheet.rows:
        key = row.label("cell")
        if key in answers:
            raise _error(
                row.where,
                f"cell 列的 {key} 重复，请为每个细胞只保留一行。",
                f"Duplicate ID {key} in column cell. Keep one row per cell.",
            )
        probabilities = []
        for name in classes:
            p = row.number(name)
            if p < 0:
                raise _error(
                    row.where,
                    f"{name} 列的概率为负，请填写非负数。",
                    f"Use a nonnegative probability in column {name}.",
                )
            probabilities.append(p)
        if (
            not probabilities
            or max(probabilities) > 1 + 1e-6
            or not 1 - 1e-6 <= math.fsum(probabilities) <= 1 + 1e-6
        ):
            raise _error(
                row.where,
                f"{'、'.join(classes)} 列的概率之和与 1 相差超过 1e-6，请调整概率。",
                f"Adjust the probabilities in columns {', '.join(classes)} to sum to 1 within 1e-6.",
            )
        answers[key] = probabilities
    start = _start(cells, question)
    required = start[np.isin(cells.clone[start], cells.clone[selected])]
    missing = set(cells.cell[required].tolist()) - answers.keys()
    if missing:
        ids = _sample_ids(missing)
        raise _error(
            sheet.name,
            f"cell 列缺少 {len(missing)} 个早期细胞（{ids}），请补上这些预测。",
            f"Supply predictions for {len(missing)} missing early cells in column cell ({ids}).",
        )
    result = np.full((len(start), len(classes)), np.nan)
    for i, key in enumerate(cells.cell[start]):
        if key in answers:
            result[i] = answers[key]
    return result
