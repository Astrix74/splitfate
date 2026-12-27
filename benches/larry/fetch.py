"""从论文数据页下载 LARRY 三个实验的小文件。加 --full 同时下载培养实验的表达矩阵。"""

import argparse
import hashlib
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

BASE_URL = "https://kleintools.hms.harvard.edu/paper_websites/state_fate2020/"
METADATA = "stateFate_inVitro_metadata.txt.gz"
CLONES = "stateFate_inVitro_clone_matrix.mtx.gz"
GENES = "stateFate_inVitro_gene_names.txt.gz"
PSEUDOTIME = "stateFate_inVitro_neutrophil_pseudotime.txt.gz"
VIVO_METADATA = "stateFate_inVivo_metadata.txt.gz"
VIVO_CLONES = "stateFate_inVivo_clone_matrix.mtx.gz"
CYTOKINE_METADATA = "stateFate_cytokinePerturbation_metadata.txt.gz"
CYTOKINE_CLONES = "stateFate_cytokinePerturbation_clone_matrix.mtx.gz"
EXPRESSION = "stateFate_inVitro_normed_counts.mtx.gz"
# 指纹对应论文网站上的压缩文件。GEO 的同名小文件解压后内容相同，压缩包指纹不同。
SHA256 = {
    METADATA: "c88e02cc512205e7033e28bf512f5d0dd43b98ba547fdd4a196b4bd9b62d7c07",
    CLONES: "26258702f8ccb7c98884d4f91bdcd1d6f552d7f2dd5125358efe7ade2fdcc50d",
    GENES: "5672e137bcac196851b8dc44311b40fe61c428d6fd726dfae320b3fe5ddfffcd",
    PSEUDOTIME: "9e1445a391aa6a369b6e835e2d64f501d469c0ac9e17c094ec170cf23dbf8684",
    VIVO_METADATA: "a6dbbbd9bc73816d15024b42f3a48aa45cc538793e71df2cb78ee7735e4a89cb",
    VIVO_CLONES: "193733a8205a1d887863949707a33ef9e6c143c20951f7c7df4ae4c57a4c1fad",
    CYTOKINE_METADATA: "4ce19a7ca54061e29cd83a1787a057ea79bdc7fda807dd51d9629624c4a094b1",
    CYTOKINE_CLONES: "2476ec6e2cd7d1900aac158ff9b7daa4149370ffb917d3251691612e4f1ccd9d",
    EXPRESSION: "afb42ce438e271aec07819a02d46cfc1e6157c0527f18f45911c7386c3c8b45e",
}


def fingerprint(path: Path) -> str:
    """分块读取原始压缩文件，供下载前复查和移植数据对齐前核验。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(path: Path, expected: str) -> None:
    """先核对本地文件。下载时逐块计算指纹，只有完整且校验通过的文件才换成正式文件名。"""
    if path.is_file() and fingerprint(path) == expected:
        print(f"已校验，跳过 {path.name}")
        return
    print(f"正在下载 {path.name}", flush=True)
    partial = path.with_suffix(path.suffix + ".part")
    digest = hashlib.sha256()
    try:
        with urlopen(BASE_URL + path.name, timeout=60) as response, partial.open("wb") as output:
            while block := response.read(1024 * 1024):
                output.write(block)
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"{path.name} 的 SHA-256 不符，文件可能不完整，请重新下载。")
        partial.replace(path)
    except (OSError, HTTPException) as exc:
        raise OSError(f"{path.name} 下载中断，请检查网络和磁盘空间后重新运行。{exc}") from exc
    finally:
        partial.unlink(missing_ok=True)


def fetch(folder: Path, full: bool = False) -> None:
    """按需下载到原始数据目录。重新运行只会重下缺失或校验失败的文件。"""
    folder.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        if full or name != EXPRESSION:
            download(folder / name, expected)


def main() -> None:
    """从命令行选择是否同时下载用于计算两套主成分的表达矩阵。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="同时下载 2.07 GB 的表达矩阵")
    args = parser.parse_args()
    try:
        fetch(Path(__file__).parent / "raw", args.full)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        parser.exit(130, "下载已中断，重新运行即可重试。\n")


if __name__ == "__main__":
    main()
