"""公开研究共用的题目选择、体检停止、配置核对和汇总写出。"""

import json
import tomllib
from pathlib import Path
from typing import Any

from splitfate import Result, StudyResult, show, summarize


def checked_config(target: Path, folder: Path, relative: str = "culture/study.toml") -> Path:
    """拒绝把另一研究的结果写入本题目录。比较解析后的配置，忽略排版差异。"""
    path = folder / relative
    if tomllib.loads((target / relative).read_text()) != tomllib.loads(path.read_text()):
        raise ValueError(f"工作目录的研究配置与 {target.name} 不一致。")
    return path


def summary(result: StudyResult) -> dict[str, Any]:
    """体检通过才生成公开汇总，数据留在内存里。"""
    return summarize(_checked(result))


def _checked(result: StudyResult) -> StudyResult:
    """体检要求停止时显示原因，避免用一份空的成绩单覆盖已有结果。"""
    if not result.questions:
        show(result)
        raise SystemExit(3)
    return result


def point(result: StudyResult, key: str = "fate") -> Result:
    """按题目短名取培养实验的预测结果，调整配置里的题序不影响两个对照。"""
    answer = next(q.result for q in _checked(result).questions if q.key == key)
    assert answer is not None
    return answer


def progress(index: int, total: int, name: str) -> None:
    """判卷耗时较久，在每道题开算时说明进度。"""
    print(f"正在计算第 {index}/{total} 题，{name}", flush=True)


def write_report(report: dict[str, Any], destination: Path) -> None:
    """各项对照都成功后才写入汇总，拒绝无法用标准 JSON 表示的数值。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"已保存 results/{destination.name}", flush=True)
