"""把读表时换算好的谱系研究导出为外部方法能直接使用的一套标准文件。"""

import csv
import gzip
import json
from contextlib import ExitStack
from io import TextIOWrapper
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from ..errors import InputError
from ..types import Cells
from .cells import load_study_with_config


def _configuration(config: dict[str, Any]) -> str:
    """只改数据文件名并去掉已应用的映射。原配置中没填的可选项仍然留空。"""

    def setting(key: str, value: object) -> str:
        """已验证的字段值只有字符串、数值和一维列表。TOML 还要求转义删除字符。"""
        encoded = json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
        return f"{key} = {encoded}"

    paths = {"cells": "cells.csv.gz", "features": "features.npz"}
    lines = [
        setting(key, paths.get(key, value))
        for key, value in config.items()
        if key not in {"columns", "days", "missing", "accepted", "questions"}
    ]
    if "accepted" in config:
        lines.extend(("", "[accepted]"))
        lines.extend(setting(key, value) for key, value in config["accepted"].items())
    for question in config["questions"]:
        lines.extend(("", "[[questions]]"))
        lines.extend(setting(key, value) for key, value in question.items())
    return "\n".join(lines) + "\n"


def _write_cells(raw: BinaryIO, cells: Cells) -> None:
    """按细胞原序逐行压缩，只保留读表时取出的列。固定压缩头，避免时间和目标路径进入文件。"""
    columns = {"cell": cells.cell, "clone": cells.clone, "day": cells.day, "type": cells.type}
    for name, values in cells.columns.items():
        # 例如按 type 分层时只写一次。若映射前后的同名列含义不同，不能悄悄改变分层或分支。
        if name in columns:
            try:
                same = np.array_equal(
                    values.astype(float) if name == "day" else values, columns[name]
                )
            except ValueError:
                same = False
            if not same:
                raise InputError(
                    f"附加列 {name} 与标准列同名但取值不同。请先给附加列改名，并更新配置。",
                    f"Extra column {name} conflicts with the standard column. Rename it and update the configuration.",
                )
        columns[name] = values
    with (
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed,
        TextIOWrapper(compressed, encoding="utf-8", newline="") as stream,
    ):
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))


def _conflict(path: Path) -> InputError:
    """预检或提交时发现同名文件，都保留原文件并提示更换目录。"""
    return InputError(
        f"{path.name} 已存在，请用 --out 选择其他文件夹。",
        f"{path.name} already exists. Choose another folder with --out.",
    )


def export_study(path: Path, folder: Path) -> Path:
    """独占创建每个文件，数据写完才创建配置。失败只撤回本次创建的文件。"""
    study, config = load_study_with_config(path)
    cells = study.cells
    targets = [folder / "cells.csv.gz"]
    if cells.features is not None:
        targets.append(folder / "features.npz")
    targets.append(folder / "study.toml")
    for target in targets:
        if target.exists() or target.is_symlink():
            raise _conflict(target)
    folder.mkdir(parents=True, exist_ok=True)
    with ExitStack() as rollback:

        def create(target: Path) -> BinaryIO:
            """预检后若有人抢先创建同名文件，保留对方的文件。写入前就登记回滚，涵盖写到一半的失败。"""
            try:
                stream = target.open("xb")
            except FileExistsError:
                raise _conflict(target) from None
            rollback.callback(target.unlink, missing_ok=True)
            return stream

        with create(folder / "cells.csv.gz") as raw:
            _write_cells(raw, cells)
        if cells.features is not None:
            with create(folder / "features.npz") as raw:
                np.savez_compressed(raw, cell=cells.cell, values=cells.features)
        with create(folder / "study.toml") as raw:
            raw.write(_configuration(config).encode("utf-8"))
        rollback.pop_all()
    return folder / "study.toml"
