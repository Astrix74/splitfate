"""展示列清单并提示补齐命令，生成配置后运行体检。"""

import argparse
import shlex
import sys
from collections.abc import Mapping
from pathlib import Path

from ..data.config import path_inside
from ..data.h5ad import open_h5ad
from ..data.sheets import read_sheet
from ..data.starter import (
    ALIASES,
    Inventory,
    Options,
    configuration,
    day_numbers,
    quote,
    select_columns,
    write_config,
)
from ..errors import InputError, Location
from ..report.text.layout import Page, display_width, pad, take_columns
from ..types import day_label
from .check import check_task
from .paths import printable


def _emit(text: str) -> None:
    """输出初始化提示，路径或列名超出终端字符集时保留可辨认的转义。"""
    print(printable(text, sys.stdout))


def _display(inventory: Inventory, zh: bool) -> None:
    """按显示宽度为列名和计数留足位置，每行的剩余空间给例子。"""
    page = Page("zh" if zh else "en", 80, False)
    headings = (
        ("列名", "不同取值数", "缺失数", "例子")
        if zh
        else ("Column", "Distinct", "Missing", "Examples")
    )
    rows = [headings, *inventory.rows]
    names = page.names((row[0] for row in rows), limit=36)
    width = max(map(display_width, names.values()))
    distinct, missing = (max(display_width(row[i]) for row in rows) for i in (1, 2))
    for key, values, blanks, sample in rows:
        prefix = (
            f"{pad(names[key], width)}  {pad(values, distinct, right=True)}  "
            f"{pad(blanks, missing, right=True)}  "
        )
        available = 80 - display_width(prefix)
        sample = page.clean(sample)
        if display_width(sample) > available:
            sample = take_columns(sample, available - 1) + ("~" if page.ascii else "…")
        _emit((prefix + sample).rstrip())
    if inventory.largest:
        name, count, total = inventory.largest
        label = quote(name)
        unit = "cell" if count == 1 else "cells"
        _emit(
            f"最大克隆 {label} 有 {count} 个细胞，占带条码细胞的 {count / total:.1%}。"
            if zh
            else f"The largest clone, {label}, has {count} {unit} ({count / total:.1%} of barcoded cells)."
        )
        if count * 10 > total:
            _emit(
                "请确认这个编号不是未测到条码时的写法。"
                if zh
                else "Confirm that this ID does not mean the barcode was missing."
            )


def _survey(path: Path, options: Mapping[str, str | None], zh: bool) -> Inventory:
    """按列统计注释。逐列读取 h5ad，CSV 与通用读表共用行号检查。"""
    if path.suffix.lower() == ".h5ad":
        with open_h5ad(path) as obs:
            inventory = select_columns(obs.columns, options)
            _emit("obs 列清单" if zh else "Columns in obs")
            title = "行名（细胞编号）" if zh else "Row names (cell IDs)"
            inventory.summarize(obs.index, obs.column(obs.index), title=title)
            for key in obs.columns:
                inventory.summarize(key, obs.column(key))
            _display(inventory, zh)
            choices = ", ".join(f"{key} ({n} x {d})" for key, (n, d) in obs.embeddings().items())
            _emit(
                f"可用坐标 obsm  {choices or '无'}"
                if zh
                else f"Coordinates in obsm  {choices or 'none'}"
            )
    else:
        sheet = read_sheet(path, Location(path.name, path.name), [], identifier="cell")
        inventory = select_columns(sheet.columns, options)
        _emit("CSV 列清单" if zh else "CSV columns")
        for key in sheet.columns:
            inventory.summarize(key, (row.values[key] for row in sheet.rows))
        _display(inventory, zh)
        _emit(
            "可用 --features 指定 .npz 特征文件。"
            if zh
            else "Use --features to select an .npz file."
        )
    return inventory


def _suggest(data: Inventory, source: Path, options: Options, zh: bool) -> bool:
    """检查已选列，信息不足时给出补齐参数的命令并返回真。"""
    path, columns, features = options.path, options.columns, options.features
    start_days, fate_days, drop, out = (
        options.start_days,
        options.fate_days,
        options.drop,
        options.out,
    )
    args = ["splitfate", "init", str(path)]
    needs = []
    for role in ALIASES:
        key = data.chosen.get(role)
        if key is None:
            needs.append("--" + role)
        elif key not in data.names:
            available = ", ".join(data.names)
            raise InputError(
                f"{source.name} 找不到 {key}，请用 --{role} 指定可用列：{available}。",
                f"No column {key} in {source.name}. Set --{role} to an available column: {available}.",
            )
        elif columns.get(role) is None:
            _emit(
                f"{role} 选用 {key}，只有这一列匹配常见写法。"
                if zh
                else f"Selected {key} for {role}. Only this column matches a common name."
            )
        args += ["--" + role, key if key is not None else ("列名" if zh else "COLUMN")]
    for flag, values in (
        ("--start-days", start_days),
        ("--fate-days", fate_days),
    ):
        if values:
            args += [flag, *map(day_label, values)]
    if drop:
        args += ["--drop", *drop]
    if not fate_days:
        needs.append("--fate-days")
        args += ["--fate-days", "结局日" if zh else "DAY"]
    if features is not None or start_days:
        if features is None:
            needs.append("--features")
        args += ["--features", features or ("坐标名或文件" if zh else "FEATURES")]
    if out is not None:
        args += ["--out", str(out)]
    if not zh:
        args += ["--lang", "en"]
    if needs:
        _emit(
            f"请补上 {'、'.join(needs)}，替换下方占位文字后运行。"
            if zh
            else f"Supply {', '.join(needs)}. Replace the placeholders below and run the command."
        )
        _emit(shlex.join(args))
    return bool(needs)


def initialize(args: argparse.Namespace, zh: bool) -> int:
    """先列出可选列，缺信息时提示补全命令。读入成功的配置交给体检。"""
    options = Options(
        args.data,
        {key: getattr(args, key) for key in ALIASES},
        args.features,
        day_numbers("--start-days", args.start_days),
        day_numbers("--fate-days", args.fate_days),
        args.drop,
        args.out,
    )
    path = options.path
    folder = path.parent.resolve()
    source = path_inside(folder, path.name, Location(path.name, path.name), "study")
    data = _survey(source, options.columns, zh)
    if _suggest(data, source, options, zh):
        return 2
    draft = configuration(options, data, folder, zh)
    if draft.days:
        _emit(("采样日换算  " if zh else "Day mapping  ") + draft.days)
    if draft.missing:
        _emit(
            ("克隆编号和类型中的缺失写法  " if zh else "Missing clone or type labels  ")
            + draft.missing
        )
    target = draft.target
    study = write_config(draft)
    # 配置能读通后，即使体检停止，也要留给实验者核对原始数据和填写放行理由。
    status = check_task(study, args.lang, zh, initializing=True)
    language = [] if zh else ["--lang", "en"]
    if status == 3:
        _emit(
            f"体检停止，已保留 {target}。请先核对数据，确认无误后可在 accepted 中说明理由，再运行下面的命令复查。"
            if zh
            else f"Checks stopped. The configuration is saved in {target}. Review the data. If correct, document the reason in accepted and rerun the check below."
        )
        _emit(shlex.join(["splitfate", "check", str(target), *language]))
    elif status == 0:
        _emit(
            f"已写出 {target.name}。核对实验说明后运行下面的命令。"
            if zh
            else f"Wrote {target.name}. Review the experimental assumptions, then run the command below."
        )
        _emit(shlex.join(["splitfate", "run", str(target), "--out", "out", *language]))
    return status
