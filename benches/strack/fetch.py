"""下载 STRACK 的四个表达文库及细胞注释，绑定研究所用的 GEO 文件指纹。"""

import argparse
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benches.downloads import download

REMOTE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE266nnn/GSE266232/suppl/"
ANNOTATIONS = "GSE266232_D7-D14-D27-timecourse-annot.rds.gz"
SHA256 = {
    "GSE266232_D14-W1_barcodes.tsv.gz": "1fb16c8d0d2ac99ad18133c6c03d9f1fd095295d932edbbd6e7b765b85630710",
    "GSE266232_D14-W1_features.tsv.gz": "f722819616188a9b38849226e3c854fa48985e98e81a77d2f4586daea4a61801",
    "GSE266232_D14-W1_matrix.mtx.gz": "3c7b2c59b45c03a935099ee428ee7bc2605b17def0ae117386f3d468239c61f3",
    "GSE266232_D14-W2_barcodes.tsv.gz": "8680f8ed12a618c4e53614a3cf2c9128d38f1cfcffd2d22da407e0265e5b1d6a",
    "GSE266232_D14-W2_features.tsv.gz": "71bc7062105e123ecef9dfbf8a8257cfd313db12a91fce4fe92cab707e3fd790",
    "GSE266232_D14-W2_matrix.mtx.gz": "4326ed85cd7a3ae3d5e0f23744eff62056c6c6b19c3a403d5cd40f40b41e0bb3",
    ANNOTATIONS: "5a0b265149f6e45e2051707e73718e99ab61bc8c934ebd00f5436a2e3452d9f5",
    "GSE266232_D7-rep1_barcodes.tsv.gz": "c1336018dd3a6b39c80cc6ad42c5d3fc23c12ab5843660578052fd8f33398b5b",
    "GSE266232_D7-rep1_features.tsv.gz": "67eab13dd951686d66b6eaebf81ef43a26d236eff3db07bcb057e74e4afb527b",
    "GSE266232_D7-rep1_matrix.mtx.gz": "b8a53aa1fa7cedb4c3f0df5f7b12561e3a39e78c6e6a1dcd39cdaf4e1156f505",
    "GSE266232_D7-rep2_barcodes.tsv.gz": "60e56dcc6d20548c1653b2eb4a057d41d4a5bcafda883022327042a2951356b0",
    "GSE266232_D7-rep2_features.tsv.gz": "c10dc8855add26f9c0e961b168c0863b2e18c835183cecafea947a561bc0077a",
    "GSE266232_D7-rep2_matrix.mtx.gz": "4b4cb9a136d8df17c9c9c5850bdb0f9dff1dfd25c8f774374d62023c4f2143e7",
}


def fetch(raw: Path) -> None:
    """逐文件复用已通过校验的下载。断线后从上次停止的位置续传。"""
    raw.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        download(REMOTE + name, raw / name, expected, attempts=6)


def main() -> None:
    """在仓库外的工作目录中建立 raw 子目录，供制表程序读取。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="工作目录")
    args = parser.parse_args()
    try:
        fetch(args.data / "raw")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
