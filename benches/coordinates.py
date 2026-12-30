"""在原评估克隆上更换坐标，复用原种子与同一套配对计分。"""

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from benches.downloads import fingerprint
from benches.research import point
from splitfate import Array, Result, Study, paired_scores, run_study


def paired(first: Result, second: Result, method: str) -> dict[str, float]:
    """比较相同方法使用两套坐标时的分差，方向为第二套减第一套。"""
    return asdict(paired_scores(first, method, second, [method])[method])


def rescore(study: Study, features: Array, *, walk: bool) -> Result:
    """只替换特征，沿用原来的克隆分组、折数和种子。对照不重复计算学习曲线。"""
    changed = replace(study, cells=replace(study.cells, features=features), inputs=())
    return point(run_study(changed, questions=["fate"], walk=walk, learning_curve=False))


def early_models(study: Study, original: Result, path: Path) -> dict[str, object]:
    """按细胞编号对齐只用早期无条码细胞建立的坐标，比较两种早期模型的得分。"""
    with np.load(path, allow_pickle=False) as data:
        ids, values = data["cell"], data["values"]
    cells = study.cells
    if ids.ndim != 1 or len(ids) != len(cells.cell) or set(ids) != set(cells.cell):
        raise ValueError(f"{path.name} 的细胞编号与谱系表不符，请重新运行 prepare.py。")
    if cells.features is None or values.shape != cells.features.shape:
        raise ValueError(f"{path.name} 的坐标形状与正式坐标不同，请重新运行 prepare.py。")
    index = {cell: i for i, cell in enumerate(ids)}
    early = rescore(study, values[[index[c] for c in cells.cell]], walk=False)
    return {
        "input": {"name": path.name, "sha256": fingerprint(path), "rows": len(ids)},
        **{
            model: {
                "score": asdict(early.entries[model].score),
                "all_days_minus_early": paired(early, original, model),
            }
            for model in ("logistic", "forest")
        },
    }
