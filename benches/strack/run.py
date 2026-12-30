"""体检后评估 STRACK 的主次问题，并单独检查供体条码和仅早期建坐标的结果。"""

import argparse
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    for key in (
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[key] = "1"

import numpy as np

from benches.coordinates import early_models
from benches.research import checked_config, point, progress, summary, write_report
from splitfate import Study, inspect_study, load_study, make_bench, run_study, save

_FOLDER = Path(__file__).parent
# 固定的主问题门槛。模拟样本可以在单元测试中传入更小的值。
_MINIMUM = 100


def preflight(study: Study, minimum: int = _MINIMUM) -> dict[str, Any]:
    """只数同时有早期和两孔记录的克隆。去后缀副本仅用于检查跨供体重名。"""
    q = next(q for q in study.questions if q.key == "fate")
    bench = make_bench(study, q)
    assert isinstance(bench.observations, dict) and isinstance(bench.outcomes, dict)
    outcomes = bench.outcomes
    present = set(bench.observations["clone"])
    for name in np.unique(outcomes["branch"]):
        present.intersection_update(outcomes["clone"][outcomes["branch"] == name])
    if len(present) < minimum or len(np.unique(outcomes["branch"])) != 2:
        raise ValueError(f"主问题须有两孔和至少 {minimum} 个评估克隆，停止判卷。")
    cells = study.cells
    if not study.batch:
        raise ValueError("缺少供体批次。")
    clones = []
    for clone, batch in zip(cells.clone, cells.columns[study.batch], strict=True):
        if clone and (not batch or not clone.endswith("_" + batch)):
            raise ValueError("克隆编号与供体后缀不匹配。")
        clones.append(clone.removesuffix("_" + batch))
    copy = replace(study, cells=replace(cells, clone=np.array(clones)), questions=(q,))
    barcode = next(c for c in inspect_study(copy) if c.code == "collisions")
    if barcode.status in ("stop", "skip") or any(c.status == "stop" for c in inspect_study(study)):
        raise ValueError("条码或正式体检未通过，停止判卷。")
    return asdict(barcode)


def evaluate(
    study: Study, early: Path, minimum: int = _MINIMUM, *, details: Path | None = None
) -> dict[str, Any]:
    """两道题共用原坐标和训练设置，仅主问题对比两种坐标。"""
    barcode = preflight(study, minimum)
    result = run_study(study, progress=progress)
    report = summary(result)
    if details is not None:
        save(result, details)
    report["sensitivity"] = {
        "barcode": barcode,
        "early_only": early_models(study, point(result), early),
    }
    return report


def main() -> None:
    """只接受与登记版本一致的配置，全部对照通过后写无逐克隆记录的汇总。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="制备好的工作目录")
    parser.add_argument("--details", type=Path, help="本机明细目录，保存在仓库外")
    args = parser.parse_args()
    try:
        path = checked_config(_FOLDER, args.data)
        report = evaluate(
            load_study(path), path.parent / "data/features_early.npz", details=args.details
        )
        write_report(report, _FOLDER / "results/culture.json")
    except (ValueError, OSError, KeyError, StopIteration) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
