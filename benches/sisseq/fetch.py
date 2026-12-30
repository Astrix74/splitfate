"""按已核对的公开记录下载 SIS-seq 的两份原文件。小鼠参考注释只用于复核行名。"""

import argparse
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benches.downloads import download

SOFT = "GSE119097.soft"
MATRIX = "GSE119097_gene_counts.csv.gz"
URLS = {
    SOFT: "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE119097&targ=gsm&form=text&view=brief",
    MATRIX: "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE119nnn/GSE119097/suppl/" + MATRIX,
}
SHA256 = {
    SOFT: "85d8a37aa2e162de13e29413b6bb16e52c8c089d73b57bf79c9b42cf6023242e",
    MATRIX: "ee6a1240163052f052a32645c1bfed0d8ea3c2c19077ac8369a368a588a0e8c4",
}
REFERENCE = "mm10_RefSeq_exon.txt"
REFERENCE_URL = (
    "https://raw.githubusercontent.com/bioc/Rsubread/RELEASE_3_7/inst/annot/" + REFERENCE
)
REFERENCE_DIGEST = "fe5911031dfcda774badb4b029c2c10dd4b2b11a503a43526646a427ec164f91"


def fetch(raw: Path, *, reference: bool = False) -> None:
    """逐个复用已通过指纹核验的文件。显式指定时另取公开基因注释。"""
    raw.mkdir(parents=True, exist_ok=True)
    for name, digest in SHA256.items():
        download(URLS[name], raw / name, digest, attempts=3)
    if reference:
        download(REFERENCE_URL, raw / REFERENCE, REFERENCE_DIGEST, attempts=2)


def main() -> None:
    """在仓库外创建独立的原始文件目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="工作目录")
    parser.add_argument("--reference", action="store_true", help="另取 Rsubread 小鼠 mm10 注释")
    args = parser.parse_args()
    try:
        fetch(args.data / "raw", reference=args.reference)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
