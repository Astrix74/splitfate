"""按原作者的计数顺序从大型条码表追溯克隆，再用 GEO 细胞编号检验两份培养的对应关系。"""

import gzip
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# 两个样本共用细胞编号空间。重合矩阵按 GEO 样本分行，按条码表样本 1、2 分列。
type Overlaps = tuple[tuple[int, int], tuple[int, int]]
type Samples = tuple[set[str], set[str]]


@dataclass(frozen=True)
class Experiment:
    """固定一次独立加条码实验的来源、计数规则和表达质控上界，避免按成绩调整筛法。"""

    study: str
    samples: tuple[str, str]
    overlaps: Overlaps
    minimum: int
    max_genes: int
    max_mito: int  # 线粒体转录本百分比，等于上界也剔除。


EXPERIMENTS = {
    "FM01": Experiment(
        "wm989",
        ("GSM7434407_FM01_A_1uMPLX", "GSM7434408_FM01_B_1uMPLX"),
        ((8028, 15), (15, 7200)),
        4,
        7200,
        26,
    ),
    "FM05": Experiment(
        "wm983b",
        ("GSM7434417_FM05_A1_250nMPLX", "GSM7434418_FM05_A2_250nMPLX"),
        ((13505, 40), (32, 11818)),
        3,
        7200,
        26,
    ),
    # FM06 的汇总脚本只在注释里给出 4。沿用同一 WM989 细胞系 FM01 的表达质控上界。
    "FM06": Experiment(
        "untreated",
        ("GSM7434419_FM06_A_WM989Naive", "GSM7434420_FM06_B_WM989Naive"),
        ((9128, 27), (26, 8717)),
        4,
        7200,
        26,
    ),
    # 以 FM04 专用分析脚本为准。汇总脚本的 4 UMI 另核对入选数。
    "FM04": Experiment(
        "breast",
        ("GSM7434415_FM04_BC18_B1", "GSM7434416_FM04_BC18_B2"),
        ((7100, 32), (28, 9568)),
        6,
        7000,
        18,
    ),
}


@dataclass(frozen=True)
class Barcodes:
    """区分原表有读段、条码计数达标和最终能分配克隆编号三种情况，供两种参考细胞筛法使用。"""

    seen: Samples
    support: dict[tuple[str, int, str], int]

    def qualifying(self, minimum: int) -> set[tuple[int, str]]:
        """按样本和细胞编号列出有达标条码的细胞。包括多条命中和跨样本冲突，不让它们进入拟合。"""
        return {
            (sample, cell)
            for (cell, sample, _), support in self.support.items()
            if support >= minimum
        }

    def clones(self, minimum: int) -> dict[tuple[int, str], str]:
        """先按样本和条码筛计数，再按作者的 group_by(cellID) 跨两份培养排除多重命中。"""
        hits = [key for key, n in self.support.items() if n >= minimum]
        counts = Counter(cell for cell, _, _ in hits)
        return {(sample, cell): code for cell, sample, code in hits if counts[cell] == 1}


def read_barcodes(path: Path, ids: Samples, *, count_rows: bool, minimum: int) -> Barcodes:
    """逐行读压缩表。只索引 GEO 中可能用到的编号，UMI 集合计到门槛就停止增长。"""
    wanted = ids[0] | ids[1]
    seen: Samples = (set(), set())
    support: Counter[tuple[str, int, str]] = Counter()
    molecules: dict[tuple[str, int, str], set[str]] = {}
    with gzip.open(path, "rt", encoding="ascii") as stream:
        header = next(stream).rstrip().split("\t")
        if (
            header[0] != "cellID"
            or header[-1].lower() != "samplenum"
            or ("UMI" in header) == count_rows
        ):
            raise ValueError(f"{path.name} 的样本或 UMI 列与实验不符。")
        index = header.index("BC50StarcodeD8")
        umi = header.index("UMI") if not count_rows else None
        for number, line in enumerate(stream, 2):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != len(header):
                raise ValueError(f"{path.name} 第 {number} 行列数与表头不符。")
            cell, code, sample = fields[0], fields[index], fields[-1]
            if sample not in ("1", "2") or cell not in wanted:
                continue
            branch = int(sample) - 1
            seen[branch].add(cell)
            if len(code) != 50:
                continue
            key = cell, branch, code
            if support[key] >= minimum:
                continue
            if umi is not None:
                if not fields[umi]:
                    raise ValueError(f"{path.name} 第 {number} 行缺少 UMI。")
                unique = molecules.setdefault(key, set())
                unique.add(fields[umi])
                support[key] = len(unique)
                if len(unique) == minimum:
                    del molecules[key]
            else:
                support[key] += 1
    return Barcodes(seen, dict(support))


def check_samples(ids: Samples, seen: Samples, expected: Overlaps) -> None:
    """两份样本各自都须在预定一侧重合更多，且四格计数完全匹配。异常时不自动交换。"""
    actual = tuple(tuple(len(sample & rows) for rows in seen) for sample in ids)
    if actual != expected or any(actual[i][i] <= actual[i][1 - i] for i in range(2)):
        raise ValueError(f"细胞编号重合数为 {actual}，预期为 {expected}，请核对样本对应关系。")
