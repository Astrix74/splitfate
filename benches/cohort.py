"""把体检通过的类别题拆成只含早期观测的克隆表和按分支计数的答案。"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from splitfate import Study, inspect_study, make_bench


@dataclass(frozen=True)
class Cohort:
    """按克隆对齐训练与评估材料，单支辅助任务没有可估计的分孔重复性。"""

    ids: np.ndarray
    xs: tuple[np.ndarray, ...]  # 每克隆一个变长的早期细胞乘特征矩阵
    batches: tuple[np.ndarray, ...]  # 对齐到每个早期细胞，不能用首个批次代表混合克隆
    counts: np.ndarray  # 克隆乘分支乘类型，缺支以整行零计数表示
    classes: tuple[str, ...]
    branches: tuple[str, ...]
    flow: dict[str, Any] = field(default_factory=dict)  # 仅完整队列有入选前计数

    def __post_init__(self) -> None:
        """拒绝重复克隆、无结局、空观测、错位与缺失批次。"""
        n = len(self.ids)
        if self.ids.ndim != 1 or not n or len(set(self.ids)) != n or "" in self.ids:
            raise ValueError("克隆编号必须完整且唯一。")
        if len(self.branches) not in (1, 2) or len(set(self.branches)) != len(self.branches):
            raise ValueError("需要一个或两个明确分支。")
        if len(self.classes) < 2 or len(set(self.classes)) != len(self.classes):
            raise ValueError("需要不同的类别。")
        if (
            self.counts.shape != (n, len(self.branches), len(self.classes))
            or self.counts.dtype.kind not in "iu"
            or (self.counts < 0).any()
            or not self.counts.any(axis=(1, 2)).all()
        ):
            raise ValueError("克隆需有至少一支非负整数记录。")
        if len(self.xs) != n or len(self.batches) != n:
            raise ValueError("每个克隆都需要相应的早期细胞和批次。")
        for x, b in zip(self.xs, self.batches, strict=True):
            if (
                x.ndim != 2
                or not x.size
                or x.shape[1] != self.xs[0].shape[1]
                or not np.isfinite(x).all()
                or b.shape != (len(x),)
                or "" in b
            ):
                raise ValueError("早期观测或批次缺失、特征数不一或未对齐。")

    @property
    def sizes(self) -> np.ndarray:
        """返回每个克隆有多少个不同早期细胞。"""
        return np.array([len(x) for x in self.xs])

    @property
    def paired(self) -> np.ndarray:
        """两支都有指定结局时才可评估分孔上限。"""
        return self.counts.any(axis=2).sum(1) == 2

    @property
    def targets(self) -> np.ndarray:
        """只在非空分支之间等权平均，不将缺支当作零概率。"""
        n = self.counts.sum(2, keepdims=True)
        return (self.counts / np.maximum(n, 1)).sum(1) / (n > 0).sum(1)

    def proportions(self) -> np.ndarray:
        """仅允许完整成对的子集进入重复性和分差计算。"""
        if not self.paired.all():
            raise ValueError("须先筛出两支都有记录的克隆。")
        return self.counts / self.counts.sum(2, keepdims=True)

    def take(self, keep: np.ndarray) -> "Cohort":
        """所有观测、批次与结局同步筛选，子集不继承完整样本的入选统计。"""
        if keep.dtype.kind != "b" or keep.shape != self.ids.shape:
            raise ValueError("需要与克隆一一对应的选择标志。")
        idx = np.flatnonzero(keep)
        return Cohort(
            self.ids[idx],
            tuple(self.xs[i] for i in idx),
            tuple(self.batches[i] for i in idx),
            self.counts[idx],
            self.classes,
            self.branches,
        )


def aligned(study: Study, path: Path) -> Study:
    """将另一套坐标按原细胞编号重排，文件哈希由调用方核对。"""
    with np.load(path, allow_pickle=False) as alt:
        ids, values = alt["cell"], alt["values"]
    cells = study.cells
    if ids.shape != cells.cell.shape or len(set(ids)) != len(ids) or set(ids) != set(cells.cell):
        raise ValueError("坐标编号不一致或重复。")
    if (
        cells.features is None
        or values.shape != cells.features.shape
        or not np.isfinite(values).all()
    ):
        raise ValueError("特征维数不符或非有限。")
    pos = {s: i for i, s in enumerate(ids)}
    features = values[[pos[c] for c in cells.cell]]
    return replace(study, cells=replace(cells, features=features), inputs=())


def cohort(study: Study, classes: tuple[str, ...]) -> Cohort:
    """按公开试题筛选答案，早期观测另取，禁止将晚期表达交给拟合或预测。"""
    (q,) = tuple(q for q in study.questions if q.key == "fate")
    study = replace(study, questions=(q,))
    checks = inspect_study(study)
    if any(x.status == "stop" for x in checks):
        raise ValueError(f"体检停止，请检查 {[x.code for x in checks if x.status == 'stop']}。")
    if not study.batch or not q.start_days or study.coordinates != "unbarcoded":
        raise ValueError("需要事先核过的无编号坐标、早期观测和批次。")
    rows = make_bench(study, q).outcomes
    if not isinstance(rows, dict) or "outcome" not in rows or q.repeat:
        raise ValueError("只接受分孔类别题。")
    if tuple(sorted(set(rows["outcome"]))) != classes:
        raise ValueError("实际类别与登记顺序不符。")
    branches = tuple(sorted(set(rows["branch"])))
    if len(branches) != 2:
        raise ValueError("主问题须恰有两个分支。")
    cells = study.cells
    assert cells.features is not None
    early = np.flatnonzero((cells.clone != "") & np.isin(cells.day, q.start_days))
    indices = defaultdict(list)
    for i in early[np.argsort(cells.cell[early])]:
        indices[cells.clone[i]].append(i)
    late = sorted(set(rows["clone"]))
    counts = np.zeros((len(late), 2, len(classes)), dtype=np.int64)
    index = {s: i for i, s in enumerate(late)}
    for name, b, y in zip(rows["clone"], rows["branch"], rows["outcome"], strict=True):
        counts[index[name], branches.index(b), classes.index(y)] += 1
    usable = np.array([s in indices for s in late])
    ids = np.asarray(late)[usable]
    xs = tuple(cells.features[indices[s]].copy() for s in ids)
    batches = tuple(cells.columns[study.batch][indices[s]].copy() for s in ids)
    flow = {
        "all_pairs": int(counts.any(2).all(1).sum()),
        "with_outcome": len(late),
        "without_early": int((~usable).sum()),
        "early_only": len(indices) - len(ids),
        "early_clones": len(indices),
        "tagged_early": len(early),
        "late_by_branch": counts.sum((0, 2)).tolist(),
        "checks": {c.code: c.status for c in checks},
        "early_batches": dict(Counter(cells.columns[study.batch][early])),
    }
    return Cohort(ids, xs, batches, counts[usable], classes, branches, flow)


def describe(data: Cohort) -> dict[str, Any]:
    """按可训练、可配对及双早子集统计人数、每支记录数和各类型支持克隆数。"""
    pair = data.paired
    double = data.sizes >= 2
    mixed = np.array([len(set(b)) > 1 for b in data.batches])
    info = {
        **data.flow,
        "classes": data.classes,
        "branches": data.branches,
        "training": len(data.ids),
        "graded": int(pair.sum()),
        "single": int((~pair).sum()),
        "double_training": int(double.sum()),
        "double_graded": int((pair & double).sum()),
        "double_mixed": int((double & mixed).sum()),
        "double_graded_mixed": int((double & pair & mixed).sum()),
    }
    for key, mask in (
        ("training", np.ones_like(pair)),
        ("graded", pair),
        ("double", double & pair),
    ):
        counts = data.counts[mask]
        info[key + "_support"] = counts.any(1).sum(0).tolist()
        info[key + "_observations"] = counts.sum((0, 2)).tolist()
        info[key + "_batches"] = dict(
            Counter("/".join(sorted(set(b))) for b, m in zip(data.batches, mask, strict=True) if m)
        )
        info[key + "_sizes"] = dict(
            Counter(str(len(x)) for x, m in zip(data.xs, mask, strict=True) if m)
        )
    return info
