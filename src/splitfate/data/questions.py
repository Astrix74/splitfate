"""核对研究与题目配置，保留每道题的字段位置和所需的附加列。"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import fields
from typing import Any, get_args

import numpy as np

from ..errors import InputError, Location
from ..types import CheckCode, Coordinates, Question, Study
from .config import Config, check_setting

_LISTS = ("start_days", "fate_days", "keep", "drop", "strata")
STUDY_FIELDS = {f.name for f in fields(Study)} - {"inputs"} | {
    "features",
    "columns",
    "days",
    "missing",
}
_QUESTION_FIELDS = {f.name for f in fields(Question)}


def input_error(where: Location, zh: str, en: str) -> InputError:
    """在两种说明前加上相同的位置，命令行可直接按语言取用。"""
    return InputError(f"{where.zh}：{zh}", f"{where.en}: {en}")


def check_study_settings(data: Mapping[str, Any], config: Config) -> None:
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
        raise input_error(
            config.where("coordinates"),
            "坐标来源不明，请填写 unbarcoded、early、all 或 fixed。",
            "Specify the coordinate source as unbarcoded, early, all or fixed.",
        )
    accepted = data.get("accepted", {})
    where = config.where("accepted")
    if not isinstance(accepted, Mapping):
        raise input_error(
            where,
            "请用表格为要放行的体检项目填写理由。",
            "Supply a table mapping each accepted check to a reason.",
        )
    for code, reason in accepted.items():
        if code not in get_args(CheckCode.__value__):
            raise input_error(
                where,
                f"未知体检项目 {code}，请使用 similarity、libraries 或 collisions。",
                f"Unknown check {code}. Use similarity, libraries or collisions.",
            )
        check_setting(code, reason, Location(f"{where.zh}，{code}", f"{where.en}, {code}"))
    if not isinstance(data["questions"], (list, tuple)) or not data["questions"]:
        raise input_error(
            config.where("questions"),
            "请用 [[questions]] 至少填写一道题。",
            "Define at least one question using [[questions]].",
        )


def _question_fields(data: dict[str, Any], config: Config) -> None:
    """逐字段检查必填项与数组元素，把日期和类型列表转换为题目需要的元组。"""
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
            raise input_error(
                where,
                "请填写数组，fate_days 至少要有一天。",
                "Use an array. Include at least one day in fate_days.",
            )
        if key in ("keep", "drop") and not value:
            raise input_error(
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
                raise input_error(
                    where,
                    "日期必须是有限数值，请核对数组中的每一天。",
                    "Use finite numbers for all days in the array.",
                )
            data[key] = tuple(map(float, value))
        else:
            for item in value:
                check_setting(key, item, where)
            data[key] = tuple(value)


def parse_question(data: dict[str, Any], config: Config, keys: set[str]) -> Question:
    """把配置和内存题目按同一规则检查，先拦住不能选出合法时间窗或结局的组合。"""
    _question_fields(data, config)
    q = Question(**data)
    if not re.fullmatch("[a-z0-9_]+", q.key):
        raise input_error(
            config.where("key"),
            "请只用小写英文字母、数字和下划线填写题目短名。",
            "Use only lowercase English letters, digits and underscores for the question key.",
        )
    if q.key in keys:
        raise input_error(
            config.where("key"),
            f"题目短名 {q.key} 重复，请换一个名字。",
            f"Choose a unique question key. The key {q.key} is already in use.",
        )
    keys.add(q.key)
    if q.start_days and max(q.start_days) >= min(q.fate_days):
        raise input_error(
            config.where("fate_days"),
            "请让每个结局日都晚于 start_days 的最后一天。",
            "Choose fate days strictly after the last day in start_days.",
        )
    if "keep" in data and "drop" in data:
        raise input_error(
            config.where("drop"),
            "keep 和 drop 不能同时填写，请只保留其中一个。",
            "Choose either keep or drop and remove the other field.",
        )
    if "start_cells" in q.strata and not q.start_days:
        raise input_error(
            config.where("strata"),
            "按 start_cells 分层需要早期细胞，请填写 start_days。",
            "Set start_days to stratify by start_cells.",
        )
    if q.outcome == "type" and q.unit is not None:
        raise input_error(
            config.where("unit"),
            "类型题没有单位，请删除 unit 或指定数值结局。",
            "Remove unit for a type question or specify a numeric outcome.",
        )
    if q.outcome != "type" and q.repeat is not None:
        raise input_error(
            config.where("repeat"),
            "比较条件只适用于类型题，请将 outcome 改为 type。",
            "Condition comparisons require categorical outcomes. Set outcome to type.",
        )
    return q


def question_sections(config: Config, count: int) -> list[Config]:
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


def check_field_placement(data: dict[str, Any], config: Config) -> None:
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
        if key in _QUESTION_FIELDS and key not in STUDY_FIELDS:
            example = f"\n[[questions]]\n{key} = {examples[key]}"
            raise input_error(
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
            if key in STUDY_FIELDS - _QUESTION_FIELDS - {"questions"}:
                section = question_sections(config, len(entries))[i]
                example = f"\n{key} = {examples[key]}\n[[questions]]"
                raise input_error(
                    section.where(key),
                    f"请把 {key} 写在文件顶层，放在第一个 [[questions]] 之前。{example}",
                    f"Place {key} at the top level before the first [[questions]].{example}",
                )


def referenced_columns(
    questions: Sequence[Question], library: str | None, batch: str | None
) -> list[str]:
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
