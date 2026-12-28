"""固定培养主问题的克隆与分折，逐次比较五批细胞上的三种方法和随机游走。"""

import argparse
import csv
import os
import sys
import tomllib
from dataclasses import asdict
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    # 与两套培养实验的 run.py 一致，在载入 NumPy 前固定矩阵运算线程数。
    for variable in (
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        os.environ[variable] = "1"

import numpy as np

from benches.method_comparison import (
    MAX_CELLS,
    METHODS,
    method_study,
    point,
    versus_raw_walk,
    write_report,
)
from splitfate import Study, load_study, run_study

_BENCHES = Path(__file__).resolve().parent
_SEEDS = (0, 1, 2, 3, 4)


def _unanswered(study: Study, tables: dict[str, Path]) -> dict[str, int]:
    """核对早期编号，防止误用其他抽样的表。只有无条码细胞可以缺行。"""
    cells = study.cells
    early = np.isin(cells.day, study.questions[0].start_days)
    allowed = set(cells.cell[early])
    required = set(cells.cell[early & (cells.clone != "")])
    counts = {}
    for name, path in tables.items():
        with path.open(encoding="utf-8-sig", newline="") as file:
            submitted = {row["cell"] for row in csv.DictReader(file, strict=True)}
        if submitted - allowed:
            raise ValueError(f"{path} 含本次抽样以外的细胞，请核对抽样种子。")
        if missing := required - submitted:
            raise ValueError(f"{path} 缺少 {len(missing)} 个带条码早期细胞的答案。")
        counts[name] = len(allowed - submitted)
    return counts


def run(folder: Path, fates: Path, destination: Path) -> None:
    """先检查十五张表是否齐全。按同一研究配置逐次判卷，只保留输入指纹和汇总。"""
    batches = {k: {m: fates / str(k) / f"{m}.csv" for m in METHODS} for k in _SEEDS}
    for tables in batches.values():
        for path in tables.values():
            if not path.is_file():
                raise ValueError(f"缺少命运表 {path}。")
    study = load_study(folder / "culture/study.toml")
    samples = []
    for seed, tables in batches.items():
        print(f"正在比较抽样种子 {seed}，分折种子 {study.seed}", flush=True)
        selected = method_study(study, MAX_CELLS, sample_seed=seed)
        unanswered = _unanswered(selected, tables)
        result = run_study(selected, questions=["fate"], fates=tables, learning_curve=False)
        fate = point(result)
        samples.append(
            {
                "sample_seed": seed,
                "inputs": [asdict(item) for item in result.inputs],
                "unanswered": unanswered,
                "entries": {
                    name: {
                        "score": asdict(entry.score),
                        "versus_baseline": asdict(entry.versus_baseline),
                        "versus_walk": asdict(entry.versus_walk),
                    }
                    for name, entry in fate.entries.items()
                },
                "versus_raw_walk": versus_raw_walk(selected, fate),
            }
        )
    write_report(
        {
            "max_cells": MAX_CELLS,
            "software": result.software,
            "settings": result.settings,
            "samples": samples,
        },
        destination,
    )


def main() -> None:
    """按数据集选择仓库内的汇总路径，防止两份研究的工作目录放反。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("larry", "celltag"))
    parser.add_argument("--data", type=Path, required=True, help="含 culture/study.toml 的工作目录")
    parser.add_argument("--fates", type=Path, required=True, help="含 0 至 4 五个命运表子目录")
    args = parser.parse_args()
    target = _BENCHES / args.dataset
    try:
        config = "culture/study.toml"
        if tomllib.loads((target / config).read_text()) != tomllib.loads(
            (args.data / config).read_text()
        ):
            raise ValueError(f"工作目录的研究配置与 {args.dataset} 不一致。")
        run(args.data, args.fates, target / "results/sampling.json")
    except (KeyError, OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
