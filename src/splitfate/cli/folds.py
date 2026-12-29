"""把每次实际调用模型时的输入写成两份独立的数组文件。"""

import sys
from pathlib import Path

import numpy as np

from ..errors import InputError
from ..models.baselines import fold_numbers, iter_folds, training_targets
from ..types import Bench, Exam
from .paths import printable


def export_folds(bench: Bench, exam: Exam, folder: Path, output: Path, zh: bool) -> None:
    """先检查目标目录，再逐折写出训练数据。测试文件只列出编号和特征。"""
    if bench.observations is None:
        raise InputError(
            "导出训练折需要观测，请提供 observations 或 start_days，或去掉 --folds。",
            "Supply observations or start_days to export training folds, or remove --folds.",
        )
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise InputError(
            f"--folds 不能覆盖 {folder}，请指定空目录或新目录。",
            f"Choose an empty or new directory for --folds to avoid overwriting {folder}.",
        )
    target_path, root = output.resolve(), folder.resolve()
    if root.is_relative_to(target_path) or (
        target_path.is_relative_to(root)
        and target_path.relative_to(root).parts[0].lower().startswith("repeat-")
    ):
        raise InputError(
            "请为 --out 指定分组表文件，避免与 --folds 目录或逐折文件冲突。",
            "Choose a split file for --out that does not conflict with --folds or its fold files.",
        )
    folder.mkdir(parents=True, exist_ok=True)
    assignments = fold_numbers(exam.clones, bench.folds, bench.repeats, bench.seed)
    means = training_targets(exam)
    cells = np.asarray(exam.cells)
    clones = np.asarray(exam.clones)[exam.rows]
    labels = {"classes": np.asarray(exam.classes)} if exam.classes else {}
    for fold in iter_folds(exam, assignments, bench.seed):
        path = folder / f"repeat-{fold.repeat}-fold-{fold.number}"
        path.mkdir()
        train, test = fold.train, fold.test
        np.savez(
            path / "train.npz",
            cell=cells[train],
            clone=clones[train],
            X=exam.features[train],
            Y=means[exam.rows[train]],
            weight=fold.weight,
            allow_pickle=False,
            **labels,
        )
        np.savez(path / "test.npz", cell=cells[test], clone=clones[test], X=exam.features[test])
    target = printable(folder, sys.stdout)
    print(f"逐折数据已导出到 {target}" if zh else f"Fold data exported to {target}")
