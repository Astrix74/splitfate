"""从 GSM4185642 恢复培养类别题，不填造镜像未提供的拟时序。"""

import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import numpy as np

from benches.downloads import download, fingerprint
from benches.larry import fetch, prepare

ROOT = Path(__file__).resolve().parent
BASE = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4185nnn/GSM4185642/suppl/GSM4185642_"
SHA256 = {
    fetch.METADATA: "d98f67d01aa5d9aa3f8000466d6bf19bdb0596ecdc3eb7ef896b6f6ff49b55a2",
    fetch.CLONES: "3ec9c54e9b1b53697f2a247609014c903e6670cc28a5cf0d8016810a101a7148",
    fetch.GENES: "0e4513b828461b9ea1c48740a14686d417f06ff0137c4ae61a780a2c4ae0303d",
    fetch.EXPRESSION: "f0736087e71f039baaa3d735f6fde87f391eb8df89c6a8223593e37ab48e2564",
}
# 单独的细胞表省掉了拟时序列。特征仍然必须与原始实验一致。
CELL_SHA = "c45b39f35c5feac7b6a0f94c4330de7eb0332b1d84b8a74f01d4ef80030eef1b"


def _expected() -> dict[str, str]:
    """直接取原实验两套坐标的 SHA-256，避免另写两套数字。"""
    prior = json.loads((ROOT / "results/culture.json").read_text())
    return {
        item["name"]: item["sha256"]
        for item in [*prior["inputs"], prior["sensitivity"]["input"]]
        if item["name"].endswith(".npz")
    }


features = _expected()


def prepare_geo(raw: Path, out: Path) -> None:
    """先验四项压缩原件，恢复两套坐标，通过指纹核对后才交付四道类别题。"""
    for k, digest in SHA256.items():
        if fingerprint(raw / k) != digest:
            raise ValueError(f"{k} 与 GEO 登记指纹不同，停止。")
    data = out / "culture/data"
    rows = prepare.read_metadata(raw / fetch.METADATA)
    clones = prepare.clone_ids(raw / fetch.CLONES, cells_in_columns=False)
    ids = prepare.write_cells(
        data,
        rows,
        clones,
        population=[r["Starting population"] for r in rows],
        well=[r["Well"] for r in rows],
    )
    if fingerprint(data / "cells.csv.gz") != CELL_SHA:
        raise ValueError("细胞表与 GEO 筛选记录不同。")
    early = np.array([float(r["Time point"]) == 2 for r in rows])
    untagged = np.array([not clone for clone in clones])
    del rows, clones
    prepare.culture_coordinates(raw, data, ids, early, untagged)
    for k, digest in features.items():
        if fingerprint(data / k) != digest:
            raise ValueError(f"{k} 与历史坐标不符，请核对环境和原始输入。")
    config = (ROOT / "culture/study.toml").read_text().split("[[questions]]")
    (data.parent / "study.toml").write_text("[[questions]]".join(config[:5]).rstrip() + "\n")


def main() -> None:
    """选择校验本地原件或先从公开仓库取数，所有产物写在指定目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.download:
        args.data.mkdir(parents=True, exist_ok=True)
        for name, digest in SHA256.items():
            download(BASE + name, args.data / name, digest, attempts=6)
    prepare_geo(args.data, args.out)


if __name__ == "__main__":
    main()
