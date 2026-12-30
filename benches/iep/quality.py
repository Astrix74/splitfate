"""不读取晚期结局或表达，核验 iEP 早期稀疏计数和早晚索引，报告分重复容量。"""

import argparse
import io
import json
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import h5py
import numpy as np
from scipy.sparse import csr_array

from benches.downloads import fingerprint
from benches.iep import fetch, keys


class Prefix(io.BytesIO):
    """只允许访问已取得的 HDF5 前缀，保留按文件尾定位的原始语义。"""

    def __init__(self, data: bytes) -> None:
        """依据文件头确认远程长度，不拼接虚构表达值。"""
        super().__init__(data)
        self.length = fetch.full_size(data)

    def seek(self, offset: int, whence: int = 0) -> int:
        """相对于完整文件尾定位，不能以当前截取位置假冒真实文件尾。"""
        if whence == 2:
            return super().seek(self.length + offset)
        return super().seek(offset, whence)

    def readinto(self, buffer) -> int:
        """阻断 h5py 对前缀以外内容的任何请求。"""
        if self.tell() + len(buffer) > fetch.PREFIX:
            raise OSError("索引超出第 21 天已获准的文件前缀。")
        return super().readinto(buffer)

    def read(self, size: int = -1) -> bytes:
        """同样拒绝没有范围的读取。"""
        if size < 0 or self.tell() + size > fetch.PREFIX:
            raise OSError("不能读取第 21 天索引前缀以外的数据。")
        return super().read(size)


def _ids(handle: h5py.File) -> list[str]:
    """核验单个文库的矩阵列名，不能在跨文库拼接前去掉标识信息。"""
    names = handle["matrix/barcodes"].asstr()[:].tolist()
    if (
        not names
        or len(names) != len(set(names))
        or not all(re.fullmatch(r"[ACGT]{16}-1", name) for name in names)
    ):
        raise ValueError("iEP 细胞条码格式错误、重复或缺失。")
    return names


def late_ids(path: Path) -> list[str]:
    """晚期文库只取列名，不打开表达矩阵的任何数据集。"""
    if path.stat().st_size != fetch.PREFIX:
        raise ValueError("只允许第 21 天指定长度的索引前缀。")
    with Prefix(path.read_bytes()) as stream, h5py.File(stream, "r") as handle:
        return _ids(handle)


@dataclass(frozen=True)
class Lane:
    """一份早期文库的全部真实列名和内源表达特征掩码。"""

    path: Path
    library: str
    cells: list[str]
    mouse: np.ndarray


def _features(handle: h5py.File) -> tuple[list[str], np.ndarray]:
    """只接受唯一特征 ID。排除标签、载体和非表达测量。"""
    genes = handle["matrix/features/id"].asstr()[:].tolist()
    types = handle["matrix/features/feature_type"].asstr()[:].tolist()
    if len(genes) != len(types) or len(genes) != len(set(genes)) or not all(genes):
        raise ValueError("iEP 特征标识、测量类型或数量不符。")
    selected = np.array(
        [
            kind == "Gene Expression" and bool(re.fullmatch(r"ENSMUSG[0-9]+", gene))
            for gene, kind in zip(genes, types, strict=True)
        ]
    )
    if not selected.any():
        raise ValueError("iEP 文库无符合规定的小鼠基因。")
    return genes, selected


def blocks(lane: Lane) -> Iterator[csr_array]:
    """按最多 2,048 个细胞分块核对 10x 的压缩列，转为按细胞排列的稀疏行。"""
    with h5py.File(lane.path, "r") as h5:
        mat = h5["matrix"]
        width, height = len(lane.mouse), len(lane.cells)
        if any(mat[name].dtype.kind not in "iu" for name in ("shape", "indptr", "data", "indices")):
            raise ValueError("iEP 稀疏计数需要整数型数据。")
        ptr = mat["indptr"][:].astype(np.int64)
        if (
            mat["shape"][:].tolist() != [width, height]
            or ptr.shape != (height + 1,)
            or ptr[0] != 0
            or np.any(ptr[1:] < ptr[:-1])
            or mat["indices"].shape != (ptr[-1],)
            or mat["data"].shape != (ptr[-1],)
        ):
            raise ValueError("iEP 矩阵形状、列指针或非零项数量不符。")
        for start in range(0, height, 2048):
            offsets = ptr[start : start + 2049]
            section = slice(offsets[0], offsets[-1])
            idx = mat["indices"][section]
            data = mat["data"][section]
            if np.any(idx < 0) or np.any(idx >= width) or np.any(data < 0):
                raise ValueError("iEP 特征索引越界或计数为负。")
            matrix = csr_array((data, idx, offsets - offsets[0]), shape=(len(offsets) - 1, width))
            if not matrix.has_canonical_format:
                raise ValueError("iEP 稀疏数据索引重复或次序有误。")
            mouse = matrix[:, lane.mouse]
            if np.any(mouse.sum(axis=1, dtype=np.float64) <= 0):
                raise ValueError("iEP 细胞缺少有效的内源表达。")
            yield mouse


def verify(raw: Path) -> tuple[dict[str, str], list[keys.Cell]]:
    """先核验完整登记表中的指纹，再读作者表的四个索引字段。"""
    sources = fetch.hashes()
    for name, digest in sources.items():
        if fingerprint(raw / name) != digest:
            raise ValueError(f"{name} 的 SHA-256 不符，请核查原始文件。")
    return sources, keys.read(raw / fetch.TABLE)


def align(raw: Path, names: dict[str, str], group: keys.Cohort) -> list[Lane]:
    """每个克隆表键都必须在同日、同文库精确匹配。检查重复内所有早期基因及顺序。"""
    if not group.early or not group.late or not group.linked:
        raise ValueError("iEP 缺少早晚都有观测的克隆。")
    lanes = []
    first = None
    replicate = group.early[0].replicate
    expected = {c.cell for c in group.early + group.late}
    observed = set()
    for name in sorted(names):
        if name == fetch.TABLE:
            continue
        match = fetch.FILE.fullmatch(name)
        if not match:
            raise ValueError("iEP 文库文件名不符。")
        if match[4] != replicate:
            continue
        library = match[2]
        path = raw / name
        if match[3] == "D21":
            ids = late_ids(path)
        else:
            with h5py.File(path, "r") as handle:
                ids = _ids(handle)
                features, mask = _features(handle)
            if first is None:
                first = (features, mask)
            if features != first[0] or not np.array_equal(mask, first[1]):
                raise ValueError("iEP 同一重复内早期文库的特征或次序不符。")
        cells = [f"{library}-{bc}" for bc in ids]
        if not observed.isdisjoint(cells):
            raise ValueError("iEP 文库的细胞标识重复。")
        observed.update(cells)
        if match[3] == "D3":
            lanes.append(Lane(path, library, cells, mask))
    if not expected <= observed:
        raise ValueError("iEP 克隆表中有细胞未匹配同名文库。")
    return lanes


def summary(lanes: list[Lane], group: keys.Cohort) -> dict:
    """报告可匹配细胞和未分配的参考细胞数量，不输出克隆、列名或结局。"""
    return {
        **group.summary(),
        "genes": int(lanes[0].mouse.sum()),
        "unassigned": sum(len(lane.cells) for lane in lanes) - len(group.early),
    }


def assess(raw: Path) -> dict:
    """独立扫描全部第 3 天矩阵，严禁在此阶段做投影、聚类或标签查询。"""
    sources, records = verify(raw)
    out = {"sha256": sources}
    for replicate in keys.REPLICATES:
        group = keys.cohort(records, replicate)
        lanes = align(raw, sources, group)
        for lane in lanes:
            if sum(block.shape[0] for block in blocks(lane)) != len(lane.cells):
                raise ValueError("iEP 早期文库列数不符。")
        out[replicate] = summary(lanes, group)
    return out


def main() -> None:
    """仅报告盲态数量、结构和来源指纹。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="含 raw 子目录的工作目录")
    args = parser.parse_args()
    try:
        report = assess(args.data / "raw")
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
