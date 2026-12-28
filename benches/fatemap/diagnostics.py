"""在分类规则确定后核对培养差异和种子敏感性，所有比较只用两份培养都检出的克隆。"""

from dataclasses import dataclass

import numpy as np

from benches.fatemap import states
from splitfate import Array, split_shares

SWAPS = 10_000
SWAP_SEED = 0


@dataclass(frozen=True)
class Pairs:
    """把成对细胞映射到克隆和培养，保留每个克隆在各培养中的细胞数。"""

    selected: Array
    cultures: Array
    clone_index: Array
    side: Array
    sizes: Array

    def means(self, values: Array) -> Array:
        """各克隆先在本培养内求均值。返回克隆、培养、特征三个维度，避免大克隆得到额外权重。"""
        totals = np.zeros((*self.sizes.shape, values.shape[1]))
        np.add.at(totals, (self.clone_index, self.side), values[self.selected])
        return np.asarray(totals / self.sizes[:, :, None])


def pairs(clones: Array, cultures: Array) -> Pairs:
    """按克隆编号和培养名排序，让位置对照和所有分类对照都能对齐同一批克隆。"""
    names, sides = np.unique(cultures, return_inverse=True)
    if len(names) != 2:
        raise ValueError("FateMap 需要两份培养。 FateMap requires two cultures.")
    common = np.intersect1d(clones[sides == 0], clones[sides == 1])
    selected = np.isin(clones, common[common != ""])
    clone_ids, clone_index = np.unique(clones[selected], return_inverse=True)
    side = sides[selected]
    sizes = np.zeros((len(clone_ids), 2), dtype=int)
    np.add.at(sizes, (clone_index, side), 1)
    return Pairs(selected, names, clone_index, side, sizes)


def distance(paired: Pairs, values: Array) -> dict[str, float]:
    """求两培养等权平均位置的欧氏距离。每次独立翻转各克隆的差向量，相当于在克隆内对调培养。"""
    positions = paired.means(values)
    delta = positions[:, 0] - positions[:, 1]
    rng = np.random.default_rng(SWAP_SEED)
    shuffled = np.empty(SWAPS)
    # 分批生成符号，避免同时存放全部置换。两种平移方式和参考口径共用同一序列。
    for start in range(0, SWAPS, 128):
        block = shuffled[start : start + 128]
        signs = rng.choice([-1.0, 1.0], size=(len(block), len(delta)))
        block[:] = np.linalg.norm(signs @ delta / len(delta), axis=1)
    return {
        "observed": float(np.linalg.norm(delta.mean(axis=0))),
        "swap_mean": float(shuffled.mean()),
        "swap_p95": float(np.quantile(shuffled, 0.95)),
    }


def counts(paired: Pairs, labels: Array) -> tuple[Array, Array]:
    """按克隆和培养计数，只保留成对细胞中实际出现的类别。"""
    classes, index = np.unique(labels[paired.selected], return_inverse=True)
    result = np.zeros((*paired.sizes.shape, len(classes)), dtype=int)
    np.add.at(result, (paired.clone_index, paired.side, index), 1)
    return classes, result


def composition(paired: Pairs, labels: Array) -> dict[str, object]:
    """用克隆等权的比例计算总变差距离，另列细胞等权比例和每类在两边复现的克隆数。"""
    classes, numbers = counts(paired, labels)
    shares = (numbers / paired.sizes[:, :, None]).mean(axis=0)
    pooled = numbers.sum(axis=0) / paired.sizes.sum(axis=0)[:, None]
    return {
        "pairs": len(paired.sizes),
        "classes": classes.tolist(),
        "total_variation": float(np.abs(shares[0] - shares[1]).sum() / 2),
        "composition": {
            str(label): {
                "clone_shares": shares[:, i].tolist(),
                "cell_shares": pooled[:, i].tolist(),
                "clones_any": int(numbers[:, :, i].any(axis=1).sum()),
                "clones_both": int(numbers[:, :, i].all(axis=1).sum()),
            }
            for i, label in enumerate(classes)
        },
    }


def seed_range(
    paired: Pairs, features: Array, reference: Array, k: int, original: float | None
) -> dict[str, object]:
    """复用种子零的正式估计。其余种子只求上限点估计，无变异的重复记为空并从范围中排除。"""
    estimates = [original]
    for seed in states.SEEDS[1:]:
        _, labels = states.assign(features, reference, k, seed)
        classes, numbers = counts(paired, labels)
        if len(classes) == 1:
            estimates.append(None)
            continue
        # 公开接口的第三项只依赖结局。用固定均匀分布占据预测参数，不给任何模型打分。
        branches = numbers / paired.sizes[:, :, None]
        uniform = np.full((len(branches), len(classes)), 1 / len(classes))
        _, _, undecided = split_shares(list(branches), uniform)
        estimates.append(1 - undecided)
    valid = [estimate for estimate in estimates if estimate is not None]
    return {
        "estimates": estimates,
        "min": min(valid, default=None),
        "max": max(valid, default=None),
    }
