"""把同一份成绩打印到终端，或保存为汇总数据、逐组明细和可选的离线网页。"""

import csv
import json
import os
import shutil
import sys
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from pathlib import Path

from .overview import render as render_study
from .report import render as render_html
from .terminal import render as render_text
from .types import Language, QuestionResult, Result, StudyResult, TimeResult


def show(result: Result | StudyResult, lang: Language = "zh") -> None:
    """按照当前终端宽度打印成绩，管道、文件和设置了 NO_COLOR 的终端不用颜色。"""
    color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    width = shutil.get_terminal_size().columns
    if isinstance(result, StudyResult):
        print(render_study(result, lang, width, color))
    else:
        print(render_text(result, lang, width, color))


def save(
    result: Result | StudyResult, folder: str | Path, html: bool = False, lang: Language = "zh"
) -> None:
    """独立试题按时间点保存，研究按题目保存。需要分享时才为有上限的题写网页。"""
    summary = json.dumps(
        result, default=_summary_fields, ensure_ascii=False, allow_nan=False, indent=2
    )
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    if isinstance(result, StudyResult):
        (path / "study.json").write_text(summary + "\n", encoding="utf-8")
        for question in result.questions:
            # 条件对照只有汇总结果，已经写入 study.json。
            if question.result is None:
                continue
            _write_groups(question.result, path / f"groups-{question.key}.csv")
            if html:
                page = render_html(question.result, lang, result, question)
                (path / f"report-{question.key}.html").write_text(page, encoding="utf-8")
        return
    (path / "result.json").write_text(summary + "\n", encoding="utf-8")
    _write_groups(result, path / "groups.csv")
    if html:
        (path / "report.html").write_text(render_html(result, lang), encoding="utf-8")


def _write_groups(result: Result, path: Path) -> None:
    """每个评估组写一行。分支数和答卷数可变，用 JSON 保留各自的名称和数值。"""
    times = result.timepoints
    multiple = len(times) > 1
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        prefix = ["time"] if multiple else []
        writer.writerow([*prefix, "group", "branches", "agreement", "forecasts", "clues"])
        for point in times:
            for row in point.groups:
                writer.writerow(
                    [
                        *([point.time] if multiple else []),
                        row.group,
                        json.dumps(dict(row.branches), ensure_ascii=False, allow_nan=False),
                        row.agreement,
                        json.dumps(dict(row.forecasts), ensure_ascii=False, allow_nan=False),
                        json.dumps(dict(row.clues), ensure_ascii=False, allow_nan=False),
                    ]
                )


def _summary_fields(value: object) -> dict[str, object]:
    """按字段顺序序列化汇总，跳过只属于逐组表的明细，避免复制整份数据。"""
    if isinstance(value, QuestionResult):
        # 研究每题只有一个时间点。共用的版本、参数和输入指纹已在顶层保存。
        return {
            "key": value.key,
            "name": value.name,
            "result": value.result.timepoints[0] if value.result else None,
            "strata": value.strata,
            "variants": value.variants,
            "conditions": value.conditions,
        }
    if isinstance(value, Mapping):
        return dict(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: getattr(value, item.name)
            for item in fields(value)
            if not (isinstance(value, TimeResult) and item.name == "groups")
        }
    raise TypeError(f"无法将 {type(value).__name__} 写入结果文件。")
