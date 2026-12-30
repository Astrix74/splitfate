"""把同一份成绩打印到终端，或保存为汇总数据、逐克隆明细和可选的离线网页。"""

import csv
import json
import os
import shutil
import sys
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from pathlib import Path

from ..types import Language, QuestionResult, Result, ScoreRules, StudyResult
from .text.overview import render as render_study
from .text.terminal import render as render_text
from .web.html import render as render_html


def show(rules: ScoreRules, result: Result | StudyResult, lang: Language = "zh") -> None:
    """按照当前终端宽度打印成绩，管道、文件和设置了 NO_COLOR 的终端不用颜色。"""
    color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    width = shutil.get_terminal_size().columns
    if isinstance(result, StudyResult):
        print(render_study(rules, result, lang, width, color))
    else:
        print(render_text(rules, result, lang, width, color))


def _write_clones(result: Result, path: Path) -> None:
    """每个评估克隆写一行。分支数和答卷数可变，用 JSON 保留各自的名称和数值。"""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["clone", "branches", "agreement", "forecasts", "clues"])
        for row in result.clones:
            writer.writerow(
                [
                    row.clone,
                    json.dumps(dict(row.branches), ensure_ascii=False, allow_nan=False),
                    row.agreement,
                    json.dumps(dict(row.forecasts), ensure_ascii=False, allow_nan=False),
                    json.dumps(dict(row.clues), ensure_ascii=False, allow_nan=False),
                ]
            )


def _summary_fields(value: object) -> dict[str, object]:
    """按字段顺序序列化汇总，跳过只属于逐克隆表的明细，避免复制整份数据。"""
    if isinstance(value, QuestionResult):
        # 同一研究只在顶层写一次复算信息，各题只留计分字段。
        return {
            "key": value.key,
            "name": value.name,
            "branch": value.branch,
            **(
                {
                    "question": value.result.bench.question,
                    "shared": value.result.bench.shared,
                    "unit": value.result.bench.unit,
                }
                if value.result
                else {}
            ),
            "result": {
                key: item
                for key, item in _summary_fields(value.result).items()
                if key not in {"software", "settings", "bench", "inputs", "schema_version"}
            }
            if value.result
            else None,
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
            if not (isinstance(value, Result) and item.name == "clones")
        }
    raise TypeError(f"无法将 {type(value).__name__} 写入结果文件。")


def _json(result: Result | StudyResult) -> str:
    """保存和研究脚本共用同一份不含逐克隆数据的标准 JSON。"""
    return json.dumps(
        result, default=_summary_fields, ensure_ascii=False, allow_nan=False, indent=2
    )


def summarize(result: Result | StudyResult) -> dict[str, object]:
    """在内存里取得可扩展的成绩单副本，不创建任何逐克隆文件。"""
    data: dict[str, object] = json.loads(_json(result))
    return data


def save(
    rules: ScoreRules,
    result: Result | StudyResult,
    folder: str | Path,
    html: bool = False,
    lang: Language = "zh",
) -> None:
    """每题各写一份明细。需要分享时将所有题写进同一份网页。"""
    summary = _json(result)
    path = Path(folder)
    path.mkdir(parents=True, exist_ok=True)
    if isinstance(result, StudyResult):
        (path / "study.json").write_text(summary + "\n", encoding="utf-8")
        for question in result.questions:
            # 条件对照只有汇总结果，已经写入 study.json。
            if question.result is None:
                continue
            _write_clones(question.result, path / f"clones-{question.key}.csv")
        if not result.questions:
            return
    else:
        (path / "result.json").write_text(summary + "\n", encoding="utf-8")
        _write_clones(result, path / "clones.csv")
    if html:
        (path / "report.html").write_text(render_html(rules, result, lang), encoding="utf-8")
