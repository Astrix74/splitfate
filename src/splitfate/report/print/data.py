"""从保存的汇总和可选明细中读取插图所需的字段，不重建试卷或重新计分。"""

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...errors import InputError
from ...types import CloneResult, Interval
from ..order import ordered_clones


@dataclass(frozen=True)
class PlotData:
    """一道预测题的绘图数据。后缀与逐克隆表共用，题面只供 PDF 元数据使用。"""

    suffix: str
    title: str
    classes: tuple[str, ...]
    ceiling: Interval
    scores: dict[str, Interval]
    clones: list[CloneResult]
    unit: str | None


def _number(value: object) -> float:
    """只接受有限数，避免绘图库悄悄省略一个点或区间。"""
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError
    return float(value)


def _label(value: object) -> str:
    """保留名称，拒绝会破坏排版的空串和控制字符。"""
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError
    return value


def _interval(data: dict[str, Any]) -> Interval:
    """按字段读取原始区间，不假定点估计一定在两端之间。"""
    interval = Interval(*(_number(data[key]) for key in ("estimate", "low", "high", "se")))
    if interval.low > interval.high:
        raise ValueError
    return interval


def _read_clones(path: Path, classes: tuple[str, ...], graded: int) -> list[CloneResult]:
    """校验每个分支的维数和比例，只将绘图用的结局和一致程度交给网页的排序函数。"""
    if not path.exists():
        return []
    clones = []
    seen = set()
    line = 1
    try:
        with path.open(encoding="utf-8", newline="") as stream:
            for line, row in enumerate(csv.DictReader(stream, strict=True), 2):
                branches = {}
                for name, values in json.loads(row["branches"]).items():
                    if not isinstance(values, list) or len(values) != (len(classes) or 1):
                        raise ValueError
                    numbers = tuple(_number(v) for v in values)
                    if classes and (
                        min(numbers) < 0 or not math.isclose(sum(numbers), 1, abs_tol=1e-7)
                    ):
                        raise ValueError
                    branches[_label(name)] = numbers
                clone = _label(row["clone"])
                if len(branches) < 2 or clone in seen:
                    raise ValueError
                seen.add(clone)
                clones.append(
                    CloneResult(clone, branches, _number(float(row["agreement"])), {}, {})
                )
        if not clones or len(clones) != graded:
            raise ValueError
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError, csv.Error) as exc:
        raise InputError(
            f"{path} 第 {line} 行或克隆数有误，请核对原始明细表。",
            f"Check row {line} and the clone count in {path} against the original table.",
        ) from exc
    return ordered_clones(clones)


def _question(
    path: Path, result: dict[str, Any], suffix: str, title: str, unit: str | None = None
) -> PlotData:
    """按结果文件的顺序保留全部答卷，研究题和单题沿用各自的明细文件名。"""
    if not isinstance(result["classes"], list):
        raise TypeError
    classes = tuple(_label(name) for name in result["classes"])
    scores = {_label(k): _interval(e["score"]) for k, e in result["entries"].items()}
    ceiling = _interval(result["ceiling"])
    clones = _read_clones(
        path.with_name(f"clones{suffix}.csv"), classes, result["counts"]["graded"]
    )
    return PlotData(suffix, title, classes, ceiling, scores, clones, _label(unit) if unit else None)


def read_results(path: Path, key: str | None = None) -> list[PlotData]:
    """检查结果格式和选题范围。只读取版本 3 的绘图字段，允许额外的研究分析。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if type(data["schema_version"]) is not int or data["schema_version"] != 3:
            raise InputError(
                f"{path} 的 schema_version 必须为 3。", f"{path} requires schema_version 3."
            )
        if "bench" in data:
            if key is not None:
                raise InputError(
                    "单题结果请去掉 --question。", "Omit --question for single-question results."
                )
            bench = data["bench"]
            title = f"{bench['name']} / {bench['question']}"
            return [_question(path, data, "", title, bench.get("unit"))]

        study = data["study"]["name"]
        questions = []
        keys = set()
        for q in data["questions"]:
            name = q["key"]
            if not re.fullmatch("[a-z0-9_]+", name) or name in keys:
                raise ValueError
            keys.add(name)
            if (key is None or key == name) and q["result"] is not None:
                questions.append(
                    _question(
                        path, q["result"], f"-{name}", f"{study} / {q['name']}", q.get("unit")
                    )
                )
        if not questions:
            raise InputError(
                f"{path} 中没有符合要求的预测题，请检查文件和 --question。",
                f"No matching prediction question in {path}. Check the file and --question.",
            )
        return questions
    except InputError:
        raise
    except KeyError as exc:
        raise InputError(f"{path} 缺少字段 {exc}。", f"Missing field {exc} in {path}.") from exc
    except (TypeError, ValueError, OverflowError, AttributeError) as exc:
        raise InputError(
            f"{path} 格式有误，请检查结果文件。",
            f"Invalid results in {path}. Check the file format.",
        ) from exc
