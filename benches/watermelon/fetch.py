"""下载 PC9 时间序列的两份 GEO 文件，用原文件指纹区分 pooled 与时间序列。"""

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benches.downloads import download

REMOTE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE150nnn/GSE150949/suppl/"
# 盲态复核后仅接受这个版本，含技术差异的记录不能改成 matched。
REVIEW = json.loads(Path(__file__).with_name("review.json").read_text(encoding="utf-8"))
SHA256 = REVIEW["sha256"]


def fetch(raw: Path) -> None:
    """逐份核对并复用原文件，未完成的下载从上次停止的位置续传。"""
    raw.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        download(REMOTE + name, raw / name, expected, attempts=3)


def main() -> None:
    """在仓库外工作目录的 raw 下保存原始计数与元数据。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="工作目录")
    args = parser.parse_args()
    try:
        fetch(args.data / "raw")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
