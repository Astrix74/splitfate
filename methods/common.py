"""独立脚本共用的读写入口。先隔离判卷用的后代，再调用方法，最后补全命运表的列。"""

import argparse
import csv
import gzip
import math
import shlex
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple
from zipfile import BadZipFile

import numpy as np


@dataclass(frozen=True)
class States:
    """方法能看到的细胞按日期和编号排列，所有早期细胞排在最前。"""

    features: np.ndarray
    day: np.ndarray
    n_start: int
    # 只有可用终点才有非负编号，按实际有终点的类型从 0 连续编号。
    outcome: np.ndarray

    @property
    def n_types(self) -> int:
        """确定方法要返回几列概率，不让没有终点的类型参与拟合。"""
        return int(self.outcome.max()) + 1


class _Cell(NamedTuple):
    """读谱系表时只保留允许入选的行。按日期、编号排序，抽样时必须保留带条码的早期细胞。"""

    day: float
    cell: str
    label: str
    required: bool


def _path(folder: Path, name: str) -> Path:
    """读取研究引用的文件前，连同符号链接一起检查路径边界。"""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("cells 和 features 请填写文件名。")
    path = (folder / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(folder):
        raise ValueError(f"{name} 必须是研究目录内的相对路径。")
    return path


def _check_fields(config: dict[str, Any], q: dict[str, Any]) -> None:
    """分别核对研究和所选题目的必填、可选字段，防止外部方法忽略拼错的筛选条件。"""
    for section, required, optional in (
        (
            config,
            {"name", "cells", "questions"},
            {
                "features",
                "coordinates",
                "library",
                "batch",
                "accepted",
                "source",
                "license",
                "seed",
                "folds",
                "repeats",
            },
        ),
        (
            q,
            {"key", "name", "question", "shared", "branch", "fate_days"},
            {"start_days", "outcome", "keep", "drop", "unit", "strata", "repeat"},
        ),
    ):
        if missing := required - section.keys():
            raise ValueError(f"请补上配置字段 {sorted(missing)}。")
        if unknown := section.keys() - required - optional:
            raise ValueError(f"请核对不认识的配置字段 {sorted(unknown)}。")


def _question(config: dict[str, Any], key: str, path: Path) -> dict[str, Any]:
    """只接受能提交命运表的类型题，尤其不能把结局日误作观测日。"""
    questions = config.get("questions")
    if not isinstance(questions, list) or not all(
        isinstance(q, dict) and "key" in q for q in questions
    ):
        raise ValueError("请为每道 [[questions]] 填写 key。")
    keys = [q["key"] for q in questions]
    if keys.count(key) != 1:
        raise ValueError(f"请指定唯一的题目短名，可用题目为 {keys}。")
    q = questions[keys.index(key)]
    # 映射会改变哪些细胞有条码，不能跳过它们后继续筛选。
    cells = config.get("cells")
    if {"columns", "days", "missing"} & config.keys() or (
        isinstance(cells, str) and not cells.lower().endswith((".csv", ".csv.gz"))
    ):
        target = path.parent / "standard"
        command = shlex.join(["uv", "run", "splitfate", "export", str(path), "--out", str(target)])
        raise ValueError(
            "方法脚本只读含 cell、clone、day、type 的 CSV 和 .npz 特征。"
            f"请先运行下方命令，再用 {target / 'study.toml'} 运行方法。\n{command}"
        )
    _check_fields(config, q)
    if q.get("outcome", "type") != "type" or "repeat" in q or "unit" in q:
        raise ValueError("命运表只用于预测细胞类型，请选择不比较条件的类型题。")
    if "features" not in config or not q.get("start_days") or not q.get("fate_days"):
        raise ValueError("预测需要 features、start_days 和 fate_days。")
    for field in ("start_days", "fate_days"):
        days = q[field]
        if not isinstance(days, list) or not all(
            type(day) in (int, float) and math.isfinite(day) for day in days
        ):
            raise ValueError(f"{field} 请填写有限数值组成的数组。")
    if max(q["start_days"]) >= min(q["fate_days"]):
        raise ValueError("fate_days 必须晚于所有 start_days。")
    if "keep" in q and "drop" in q:
        raise ValueError("keep 和 drop 只能填一个。")
    for field in ("keep", "drop"):
        if field not in q:
            continue
        labels = q[field]
        if (
            not isinstance(labels, list)
            or not labels
            or not all(isinstance(x, str) and x for x in labels)
        ):
            raise ValueError(f"{field} 请填写至少一个类型名组成的数组。不筛选时请删除该字段。")
    return q


def _features(path: Path, ids: set[str], selected: list[str]) -> np.ndarray:
    """检查整份特征的编号，再用副本取出允许交给方法的行，切片不能指回原数组。"""
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise TypeError(f"{path.name} 应是含 cell 和 values 的 npz 文件。")
    with archive:
        cell, values = archive["cell"], archive["values"]
    if cell.ndim != 1 or cell.dtype.kind != "U":
        raise ValueError(f"{path.name} 的 cell 应为一维字符串数组。")
    index = {name: i for i, name in enumerate(cell)}
    if len(index) != len(cell) or index.keys() != ids:
        raise ValueError(f"{path.name} 的细胞编号重复或与谱系表不一致，请逐一核对。")
    if (
        values.ndim != 2
        or values.shape[0] != len(cell)
        or not values.shape[1]
        or values.dtype.kind != "f"
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"{path.name} 的 values 应为每个细胞一行的有限浮点数矩阵。")
    return values[[index[name] for name in selected]]


def _read_cells(table: Path, q: dict[str, Any]) -> tuple[list[_Cell], set[str], set[str]]:
    """从带条码的晚期细胞只取类型名单。全表编号用于核对特征文件，不能交给方法。"""
    ids: set[str] = set()
    days: set[float] = set()
    types: set[str] = set()
    classes: set[str] = set()
    rows: list[_Cell] = []
    opener = gzip.open if table.suffix.lower() == ".gz" else open
    with opener(table, "rt", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        header = reader.fieldnames or []
        required_columns = {"cell", "clone", "day", "type", q["branch"]}
        if len(set(header)) != len(header) or not required_columns <= set(header):
            raise ValueError(f"{table.name} 请提供不重名的列，含 {sorted(required_columns)}。")
        for row in reader:
            where = f"{table.name} 第 {reader.line_num} 行"
            if None in row or None in row.values():
                raise ValueError(f"{where} 列数与表头不同。")
            cell, clone, label = row["cell"], row["clone"], row["type"]
            if any(value != value.strip() for value in (cell, clone, label)):
                raise ValueError(f"{where} 请去掉 cell、clone、type 两端的空格。")
            if not cell or cell in ids:
                raise ValueError(f"{where} 的 cell 为空或重复。")
            ids.add(cell)
            try:
                day = float(row["day"])
            except ValueError as error:
                raise ValueError(f"{where} 的 day 必须是数值。") from error
            if not math.isfinite(day):
                raise ValueError(f"{where} 的 day 必须是有限数值。")
            days.add(day)
            types.add(label)
            if day in q["start_days"]:
                rows.append(_Cell(day, cell, "", bool(clone)))
            elif day in q["fate_days"]:
                if not clone:
                    rows.append(_Cell(day, cell, label, False))
                elif label:
                    classes.add(label)

    for field, available in (
        ("start_days", days),
        ("fate_days", days),
        ("keep", types),
        ("drop", types),
    ):
        if set(q.get(field, [])) - available:
            raise ValueError(f"{table.name} 找不到 {field} 中的值，可用值为 {sorted(available)}。")
    if q.get("keep"):
        classes.intersection_update(q["keep"])
    classes.difference_update(q.get("drop", []))
    if "cell" in classes:
        raise ValueError("类别名 cell 与编号列重名，请更改这个类型名。")
    rows.sort()
    return rows, ids, classes


def sample_unbarcoded(
    pool: list[tuple[float, str]], required: int, max_cells: int, seed: int
) -> set[str]:
    """给带条码的早期细胞留足位置，再按日期和编号排序抽样，让各方法和游走拿到同一批细胞。"""
    if required + len(pool) <= max_cells:
        return {cell for _, cell in pool}
    size = max_cells - required
    if size <= 0:
        raise ValueError(f"请增大 --max-cells，带条码的早期细胞已有 {required} 个。")
    ordered = sorted(pool)
    indices = np.random.default_rng(seed).choice(len(pool), size, replace=False)
    print(
        f"从 {required + len(pool)} 个细胞中取 {max_cells} 个，保留全部 {required} 个带条码的早期细胞。",
        file=sys.stderr,
    )
    return {ordered[i][1] for i in indices}


def read_study(
    path: Path, key: str, max_cells: int | None = None, *, sample_seed: int | None = None
) -> tuple[States, list[_Cell], list[str], list[int]]:
    """只把 States 传给方法，早期编号、条码标记、表头和预测列的位置都留给写表端。"""
    resolved = path.resolve()
    with resolved.open("rb") as file:
        config = tomllib.load(file)
    q = _question(config, key, path)
    rows, ids, classes = _read_cells(_path(resolved.parent, config["cells"]), q)
    if max_cells is not None:
        pool = [(r.day, r.cell) for r in rows if not r.required]
        seed = config.get("seed", 0) if sample_seed is None else sample_seed
        selected = sample_unbarcoded(pool, len(rows) - len(pool), max_cells, seed)
        rows = [r for r in rows if r.required or r.cell in selected]

    names = sorted(classes)
    present = sorted(classes.intersection(r.label for r in rows))
    if not present:
        raise ValueError("没有可用的无条码晚期终点，请核对题目筛选条件和抽样数量。")
    columns = {name: i for i, name in enumerate(present)}
    day = np.array([r.day for r in rows])
    cells = [r.cell for r in rows]
    n_start = int(np.count_nonzero(day <= max(q["start_days"])))
    if not n_start:
        raise ValueError("抽样后没有早期细胞，请增大 --max-cells。")
    outcome = np.array([columns.get(r.label, -1) for r in rows])
    features = _features(_path(resolved.parent, config["features"]), ids, cells)
    return (
        States(features, day, n_start, outcome),
        rows[:n_start],
        names,
        [names.index(c) for c in present],
    )


def run(predict: Callable[[States], np.ndarray]) -> None:
    """统一解析命令行，核对方法返回的概率，给没有终点的列补零再写出早期细胞。"""
    parser = argparse.ArgumentParser(description="给早期细胞预测命运，输出逐细胞概率。")
    parser.add_argument("study", type=Path, help="研究配置 study.toml")
    parser.add_argument("--question", required=True, help="题目短名")
    parser.add_argument("--out", type=Path, required=True, help="命运表 CSV")
    parser.add_argument(
        "--max-cells", type=int, help="内存有限时允许抽样，保留全部带条码的早期细胞"
    )
    parser.add_argument("--sample-seed", type=int, help="抽取无条码细胞的种子，默认取研究的 seed")
    args = parser.parse_args()
    try:
        states, cells, names, columns = read_study(
            args.study, args.question, args.max_cells, sample_seed=args.sample_seed
        )
        probabilities = np.asarray(predict(states), dtype=float)
        if probabilities.shape != (len(cells), len(columns)):
            raise ValueError("预测行数应等于早期细胞数，列数应等于有终点的类型数。")
        missing = np.isnan(probabilities).all(axis=1)
        required = [cells[i].cell for i in np.flatnonzero(missing) if cells[i].required]
        if required:
            raise ValueError(f"{len(required)} 个带条码早期细胞没有答案：{'、'.join(required)}。")
        if missing.any():
            cells = [r for i, r in enumerate(cells) if not missing[i]]
            probabilities = probabilities[~missing]
        if (
            not np.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or (np.abs(probabilities.sum(axis=1) - 1) > 1e-6).any()
        ):
            raise ValueError("方法返回的概率必须有限、非负，每行之和为 1。")
        result = np.zeros((len(cells), len(names)))
        result[:, columns] = probabilities
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["cell", *names])
            for cell, row in zip(cells, result, strict=True):
                writer.writerow([cell.cell, *row])
        if missing.any():
            print(f"已跳过 {missing.sum()} 个无条码早期细胞，它们没有答案。", file=sys.stderr)
    except (KeyError, OSError, TypeError, ValueError, csv.Error, BadZipFile) as error:
        parser.error(f"{args.study.name} / {args.question}，请核对输入和方法结果。{error}")
