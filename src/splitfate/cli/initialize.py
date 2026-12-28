"""展示列清单并提示补齐命令，生成配置后运行体检。"""

import re
import shlex
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from ..data.cells import load_study
from ..data.h5ad import open_h5ad
from ..data.starter import _ALIASES, _configuration, _Inventory, _quote
from ..data.tables import path_inside, read_sheet
from ..errors import InputError, Location
from ..report.terminal import Page, _columns, _take, pad
from ..types import Study, time_label


def display(inventory: _Inventory, zh: bool, emit: Callable[[str], None]) -> None:
    """按显示宽度为列名和计数留足位置，每行的剩余空间给例子。"""
    page = Page("zh" if zh else "en", 80, False)
    headings = (
        ("列名", "不同取值数", "缺失数", "例子")
        if zh
        else ("Column", "Distinct", "Missing", "Examples")
    )
    rows = [headings, *inventory.rows]
    names = page.names((row[0] for row in rows), limit=36)
    width = max(map(_columns, names.values()))
    distinct, missing = (max(_columns(row[i]) for row in rows) for i in (1, 2))
    for key, values, blanks, sample in rows:
        prefix = (
            f"{pad(names[key], width)}  {pad(values, distinct, right=True)}  "
            f"{pad(blanks, missing, right=True)}  "
        )
        available = 80 - _columns(prefix)
        sample = page.clean(sample)
        if _columns(sample) > available:
            sample = _take(sample, available - 1) + ("~" if page.ascii else "…")
        emit((prefix + sample).rstrip())
    if inventory.largest:
        name, count, total = inventory.largest
        label = _quote(name)
        unit = "cell" if count == 1 else "cells"
        emit(
            f"最大克隆 {label} 有 {count} 个细胞，占带条码细胞的 {count / total:.1%}。"
            if zh
            else f"The largest clone, {label}, has {count} {unit} ({count / total:.1%} of barcoded cells)."
        )
        if count * 10 > total:
            emit(
                "请确认这个编号不是未测到条码时的写法。"
                if zh
                else "Confirm that this ID does not mean the barcode was missing."
            )


def _select(names: tuple[str, ...], options: Mapping[str, str | None]) -> _Inventory:
    """显式填写的列优先，自动选择只在一个候选列时生效。"""
    chosen = {}
    for role, aliases in _ALIASES.items():
        requested = options.get(role)
        if requested is not None:
            chosen[role] = requested
        else:
            matches = [name for name in names if re.sub(r"[ _-]", "", name.casefold()) in aliases]
            if len(matches) == 1:
                chosen[role] = matches[0]
    return _Inventory(names, chosen)


def _survey(
    path: Path, options: Mapping[str, str | None], zh: bool, emit: Callable[[str], None]
) -> _Inventory:
    """先列出所有列和可用的坐标。h5ad 每次只保留一列，CSV 沿用通用读表的行号检查。"""
    if path.suffix.lower() == ".h5ad":
        with open_h5ad(path) as obs:
            inventory = _select(obs.columns, options)
            emit("obs 列清单" if zh else "Columns in obs")
            title = "行名（细胞编号）" if zh else "Row names (cell IDs)"
            inventory.summarize(obs.index, obs.column(obs.index), title=title)
            for key in obs.columns:
                inventory.summarize(key, obs.column(key))
            display(inventory, zh, emit)
            choices = ", ".join(f"{key} ({n} x {d})" for key, (n, d) in obs.embeddings().items())
            emit(
                f"可用坐标 obsm  {choices or '无'}"
                if zh
                else f"Coordinates in obsm  {choices or 'none'}"
            )
    else:
        sheet = read_sheet(path, Location(path.name, path.name), [], identifier="cell")
        inventory = _select(sheet.columns, options)
        emit("CSV 列清单" if zh else "CSV columns")
        for key in sheet.columns:
            inventory.summarize(key, (row.values[key] for row in sheet.rows))
        display(inventory, zh, emit)
        emit(
            "可用 --features 指定 .npz 特征文件。"
            if zh
            else "Use --features to select an .npz file."
        )
    return inventory


def initialize(
    path: Path,
    *,
    columns: Mapping[str, str | None],
    features: str | None,
    start_days: Sequence[float],
    fate_days: Sequence[float],
    drop: Sequence[str],
    out: Path | None,
    zh: bool,
    emit: Callable[[str], None],
    check: Callable[[Study], int],
) -> int:
    """列出能确认的设置，缺信息时给补全命令。读入成功的配置留给实验者核对数据。"""
    folder = path.parent.resolve()
    source = path_inside(folder, path.name, Location(path.name, path.name), "study")
    data = _survey(source, columns, zh, emit)
    args = ["splitfate", "init", str(path)]
    needs = []
    for role in _ALIASES:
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
            emit(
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
            args += [flag, *map(time_label, values)]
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
        emit(
            f"请补上 {'、'.join(needs)}，替换下方占位文字后运行。"
            if zh
            else f"Supply {', '.join(needs)}. Replace the placeholders below and run the command."
        )
        emit(shlex.join(args))
        return 2

    target = out or Path("study.toml")
    if target.parent == Path("."):
        target = path.parent / target
    if target.parent.resolve() != folder:
        raise InputError(
            "配置要和数据放在一起，请用 --out 指定同目录下的新文件名。",
            "Use --out to name a new configuration in the data file's folder.",
        )
    text = _configuration(path, data, features, start_days, fate_days, drop, zh, emit)
    try:
        stream = target.open("x", encoding="utf-8")
    except FileExistsError:
        raise InputError(
            f"{target.name} 已存在，请用 --out 换一个文件名。",
            f"{target.name} already exists. Choose another filename with --out.",
        ) from None
    try:
        with stream:
            stream.write(text)
        study = load_study(target)
    except (InputError, OSError):
        target.unlink(missing_ok=True)
        raise

    # 配置能读通后，即使体检停止，也要留给实验者核对原始数据和填写放行理由。
    status = check(study)
    language = [] if zh else ["--lang", "en"]
    if status == 3:
        emit(
            f"体检停止，已保留 {target}。请先核对数据，确认无误后可在 accepted 中说明理由，再运行下面的命令复查。"
            if zh
            else f"Checks stopped. The configuration is saved in {target}. Review the data. If correct, document the reason in accepted and rerun the check below."
        )
        emit(shlex.join(["splitfate", "check", str(target), *language]))
    elif status == 0:
        emit(
            f"已写出 {target.name}。核对实验说明后运行下面的命令。"
            if zh
            else f"Wrote {target.name}. Review the experimental assumptions, then run the command below."
        )
        emit(shlex.join(["splitfate", "run", str(target), "--out", "out", *language]))
    return status
