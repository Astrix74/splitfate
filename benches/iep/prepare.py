"""分别处理两个 iEP 生物重复。先拟合和体检第 3 天，再单独保存第 21 天观测。"""

import argparse
import csv
import gzip
import io
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np
from scipy.sparse import vstack
from sklearn.utils.sparsefuncs import incr_mean_variance_axis

from benches import expression
from benches.iep import fetch, keys, quality

# 只允许预先登记的细胞状态，同义词来自原文和作者代码。
STATES = {
    "reprogramming": "reprogramming",
    "reprogrammed": "reprogramming",
    "dead-end": "dead-end",
    "transition": "transition",
}
SEED = 20261229
PERMUTATIONS = 999


def early(lanes: list[quality.Lane], group: keys.Cohort) -> tuple[list[keys.Cell], np.ndarray]:
    """只用此重复的未分配早期列拟合坐标，返回已分配早期细胞用于体检与预测。"""
    assigned = {c.cell: c for c in group.early}
    ids = [name for lane in lanes for name in lane.cells]
    reference = np.array([name not in assigned for name in ids])
    if reference.sum() < expression.COMPONENTS:
        raise ValueError("未分配早期细胞不足以拟合主成分。")
    mean = np.zeros(int(lanes[0].mouse.sum()))
    variance = np.zeros_like(mean)
    samples = np.zeros_like(mean)
    start = 0
    for lane in lanes:
        for counts in quality.blocks(lane):
            end = start + counts.shape[0]
            mask = reference[start:end]
            if mask.any():
                values = expression.normalize(counts[mask].tocsc())
                mean, variance, samples = incr_mean_variance_axis(
                    values, axis=0, last_mean=mean, last_var=variance, last_n=samples
                )
            start = end
    if start != len(ids) or not np.all(samples == reference.sum()):
        raise ValueError("iEP 早期表达和未分配细胞索引不一致。")
    chosen = expression.variable_genes(mean, variance)
    # 再读一次，归一化分母覆盖全部内源基因。只保留入选基因，避免展开完整矩阵。
    blocks = [
        expression.normalize(counts.tocsc())[:, chosen]
        for lane in lanes
        for counts in quality.blocks(lane)
    ]
    selected = expression.SelectedGenes(
        vstack(blocks, format="csc"), reference, mean[chosen], np.sqrt(variance[chosen])
    )
    del blocks
    values = expression.project(selected, ~reference)[~reference]
    if not np.isfinite(values).all():
        raise ValueError("iEP 早期坐标存在非有限值。")
    return [assigned[name] for name in ids if name in assigned], values


def sister_check(cells: list[keys.Cell], values: np.ndarray) -> dict:
    """每个克隆最多抽一对同文库姐妹，以文库内置换检验早期平均距离是否更短。"""
    rng = np.random.default_rng(SEED)
    pools = defaultdict(list)
    clones = defaultdict(lambda: defaultdict(list))
    for i, c in enumerate(cells):
        pools[c.library].append(i)
        clones[c.clone][c.library].append(i)
    pairs = []
    for clone in sorted(clones):
        lanes = clones[clone]
        choices = sorted(lane for lane in lanes if len(lanes[lane]) >= 2)
        if choices:
            lane = choices[int(rng.integers(len(choices)))]
            pairs.append(rng.choice(lanes[lane], size=2, replace=False))
    if len(pairs) < 100:
        raise ValueError("同文库早期姐妹对不足 100，停止制表。")
    first, second = np.array(pairs).T

    def distance(order: np.ndarray) -> float:
        """对同一套位置计算实际配对及所有置换配对的平均欧氏距离。"""
        delta = values[order[first]] - values[order[second]]
        return float(np.mean(np.linalg.norm(delta, axis=1)))

    order = np.arange(len(cells))
    actual = distance(order)
    bins = [np.array(pools[lane]) for lane in sorted(pools)]
    shorter = 0
    for _ in range(PERMUTATIONS):
        for indices in bins:
            order[indices] = rng.permutation(indices)
        shorter += distance(order) <= actual
    p = (shorter + 1) / (PERMUTATIONS + 1)
    if not np.isfinite(actual) or p > 0.01:
        raise ValueError("未通过同文库早期姐妹相似性体检，停止制表。")
    return {"pairs": len(pairs), "p": p, "permutations": PERMUTATIONS, "seed": SEED}


def targets(path: Path, group: keys.Cohort) -> list[tuple[str, str, str]]:
    """只为当前重复的已链接晚期 RNA 细胞取自身状态。绝不读克隆多数或第 3 天注释。"""
    expected = {c.cell: c.clone for c in group.late if c.clone in group.linked}
    out = []
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        cell, assay, day, state = [
            header.index(k) for k in ("cell.bc", "assay", "day", "cell_type")
        ]
        for row in rows:
            if row[assay] != "RNA" or row[day] != "D21" or row[cell] not in expected:
                continue
            outcome = STATES.get(row[state].strip().casefold())
            if outcome is None:
                raise ValueError("iEP 第 21 天的 RNA 细胞状态未知，停止制表。")
            out.append((row[cell], expected.pop(row[cell]), outcome))
    if expected:
        raise ValueError("iEP 末期状态未覆盖全部链接细胞。")
    return out


def _write(
    folder: Path,
    cells: list[keys.Cell],
    values: np.ndarray,
    late: list[tuple[str, str, str]],
    report: dict,
) -> None:
    """分开存放预测输入和末期判卷表，避免给预测方法接触单细胞晚期答案的机会。"""
    folder.mkdir()
    linked = {clone for _, clone, _ in late}
    sizes = Counter(c.clone for c in cells)
    sisters = {name for name, n in sizes.items() if n >= 2} - linked
    for filename, keep in (("early.npz", linked), ("sisters.npz", sisters)):
        mask = np.array([c.clone in keep for c in cells])
        np.savez_compressed(
            folder / filename,
            cell=np.array([c.cell for c in cells])[mask],
            clone=np.array([c.clone for c in cells])[mask],
            library=np.array([c.library for c in cells])[mask],
            values=values[mask],
        )
    with (
        gzip.GzipFile(folder / "late.csv.gz", "wb", mtime=0) as zipped,
        io.TextIOWrapper(zipped, encoding="utf-8", newline="") as stream,
    ):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["cell", "clone", "outcome"])
        writer.writerows(late)
    (folder / "checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def prepare(folder: Path) -> None:
    """先完成全部重复的索引和早期体检，再解读末期标签。两张表的克隆集合必须相同。"""
    if any((folder / rep).exists() for rep in keys.REPLICATES):
        raise FileExistsError("iEP 工作目录已有研究，请另选目录。")
    raw = folder / "raw"
    sources, records = quality.verify(raw)
    checked = {}
    for rep in keys.REPLICATES:
        group = keys.cohort(records, rep)
        lanes = quality.align(raw, sources, group)
        cells, values = early(lanes, group)
        report = {
            **quality.summary(lanes, group),
            "sha256": sources,
            "sisters": sister_check(cells, values),
        }
        checked[rep] = (group, cells, values, report)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        for rep, (group, cells, values, report) in checked.items():
            late = targets(raw / fetch.TABLE, group)
            _write(Path(temp) / rep, cells, values, late, report)
        for rep in keys.REPLICATES:
            (Path(temp) / rep).rename(folder / rep)


def main() -> None:
    """在已锁定的分析中生成一份单支任务的两个重复，禁止用它估算分支上限。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="含 raw 子目录的工作目录")
    args = parser.parse_args()
    try:
        prepare(args.data)
    except (ValueError, OSError, KeyError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
