"""下载 CellTag-multi 的克隆表、九个 RNA 文库和作者注释，逐文件核对 SHA-256。"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benches.downloads import download

CLONES = "clones.csv"
ANNOTATIONS = "lsk_mult_coemb.h5ad"
# GEO 顺次登记了一个早期文库和两份培养各四个晚期文库。
MATRICES = {
    name: f"GSM{6681127 + i}_{name}_filtered_feature_bc_matrix.h5"
    for i, name in enumerate(["d2_5", *(f"d5_{n}" for n in range(1, 9))])
}
URLS = {
    CLONES: "https://raw.githubusercontent.com/morris-lab/CellTag-multi-2023/"
    "dc6da79353c59ec4947dea3ddfcda7c53d9cc85e/clone_tables/hsc.rna%26atac.r1%262_master_v2.csv",
    ANNOTATIONS: "https://ndownloader.figshare.com/files/47911384",
    **{
        name: f"https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6681nnn/{name.split('_')[0]}/suppl/{name}"
        for name in MATRICES.values()
    },
}
SHA256 = {
    CLONES: "3e33a75f63c2c55ef4035fd6cb15adbb81aeb8cbc0829319806559625822fc0c",
    ANNOTATIONS: "d64501d5c1d68a2d85bcd9d1f73730fb787795327c781a5b091f95bf874c058d",
    MATRICES["d2_5"]: "291133bbcca79e469f0c36a2ff3203cc193dac1b8ffb4422dd25788058a42086",
    MATRICES["d5_1"]: "4f26614081c925f324171cc01686a284fdb6a21bfa7187f76c5d33ea43ac5e7e",
    MATRICES["d5_2"]: "3eb3aff4b8fd7665c1a2e47ce5fb493cb6d1f946030d5086a2655ff64eb964d6",
    MATRICES["d5_3"]: "72a4e949868351d6bf314149b0c41e4c79f47d4ae98e1e9ae02a2bf2793ead4c",
    MATRICES["d5_4"]: "a790e98f485203a7c5098b1de71cdc4ff98b6e603722061b88f1bc689e5fe59e",
    MATRICES["d5_5"]: "4886334220f39ab27deecf9f32f3d0d7c3804b02bbc8f2055dbdc94959e22780",
    MATRICES["d5_6"]: "493fd0ae0181a6cfaba4509895029ae705b06f66bbcffbe76d5e74e2072f28a5",
    MATRICES["d5_7"]: "96b523eea33b616aefc8ef77e889508328c2d0c9abe5534da58df1867e6887ee",
    MATRICES["d5_8"]: "c280ecf3aaa00d7e684670f452540d16ee7427f98e45fee248d4ce9b7ebb9c34",
}


def fetch(raw: Path) -> None:
    """独立下载各文库，限制同时连接数。已通过校验的文件直接复用。"""
    raw.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [
            pool.submit(download, url, raw / name, SHA256[name], attempts=6)
            for name, url in URLS.items()
        ]
        for task in tasks:
            task.result()


def main() -> None:
    """指定仓库外的工作目录，供下载、制表和判卷三步共用。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", required=True, type=Path, help="工作目录，原文件保存在其 raw 子目录"
    )
    args = parser.parse_args()
    try:
        fetch(args.data / "raw")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        parser.exit(130, "下载已中断，重新运行即可从 .part 文件续传。\n")


if __name__ == "__main__":
    main()
