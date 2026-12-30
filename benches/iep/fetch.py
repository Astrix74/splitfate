"""下载 iEP 的公开克隆表、九个早期文库和八个仅用于列名核对的晚期前缀。"""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benches.downloads import download, fingerprint

TABLE = "iep-zenodo.csv"
SOURCE = (
    "https://zenodo.org/records/23442375/files/"
    "b4.rna%26atac.r1%262_master_rev1_annotated.csv?download=1"
)
BASE = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6675nnn/"
PREFIX = 524_288
FILE = re.compile(
    r"(GSM[0-9]+)_(B4(D3|D21)-RNA-(r[12])-[1-9])_filtered_feature_bc_matrix\.h5(\.prefix)?"
)


def url(name: str) -> str:
    """只构造固定公开记录的 URL，禁止把晚期文库当作可下载的完整文件。"""
    if name == TABLE:
        return SOURCE
    match = FILE.fullmatch(name)
    if not match or (match[3] == "D21") != name.endswith(".prefix"):
        raise ValueError("iEP 文库的时间、文件名或前缀类型有误。")
    return BASE + match[1] + "/suppl/" + name.removesuffix(".prefix")


def hashes() -> dict[str, str]:
    """检查随代码发布的原文件指纹登记表，删去任何一个文库都不能继续。"""
    sources = json.loads(Path(__file__).with_name("sources.json").read_text(encoding="utf-8"))
    expected = {TABLE}
    for first, day, replicate, n in (
        (6675617, "D3", "r1", 4),
        (6675621, "D3", "r2", 5),
        (6675630, "D21", "r1", 4),
        (6675634, "D21", "r2", 4),
    ):
        for i in range(n):
            root = f"GSM{first + i}_B4{day}-RNA-{replicate}-{i + 1}_filtered_feature_bc_matrix.h5"
            expected.add(root + (".prefix" if day == "D21" else ""))
    if set(sources) != expected or not all(
        re.fullmatch("[0-9a-f]{64}", value) for value in sources.values()
    ):
        raise ValueError("iEP 文件清单不完整或指纹格式错误。")
    return sources


def full_size(data: bytes) -> int:
    """只接受 v0 超级块中偏移量为 8 字节的 HDF5 前缀，取出完整文件的尾位置。"""
    if len(data) != PREFIX or data[:9] != b"\x89HDF\r\n\x1a\n\x00" or data[13] != 8:
        raise ValueError("iEP 索引前缀的文件头或长度有误。")
    size = int.from_bytes(data[40:48], "little")
    if size <= len(data):
        raise ValueError("iEP 前缀对应的完整文库长度有误。")
    return size


def download_prefix(source: str, target: Path, expected: str) -> None:
    """仅在服务器确认部分响应时读取前缀。长度、来源指纹均一致才保存。"""
    if target.is_file() and fingerprint(target) == expected:
        return
    request = Request(source, headers={"Range": f"bytes=0-{PREFIX - 1}"})
    with urlopen(request, timeout=60) as response:
        span = re.fullmatch(
            rf"bytes 0-{PREFIX - 1}/([0-9]+)", response.headers.get("Content-Range", "")
        )
        if response.status != 206 or not span:
            raise ValueError("服务器未确认第 21 天的索引范围，停止下载。")
        data = response.read(PREFIX)
        if full_size(data) != int(span[1]) or hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("iEP 文库长度或索引 SHA-256 有误。")
    with tempfile.NamedTemporaryFile(dir=target.parent, delete_on_close=False) as temporary:
        temporary.write(data)
        temporary.close()
        os.replace(temporary.name, target)


def fetch(raw: Path) -> None:
    """按登记表单连接依次下载，完整文件可断点续传，前缀不续传。"""
    raw.mkdir(parents=True, exist_ok=True)
    for name, digest in hashes().items():
        if name.endswith(".prefix"):
            download_prefix(url(name), raw / name, digest)
        else:
            download(url(name), raw / name, digest, attempts=3)


def main() -> None:
    """在仓库外准备私有原文件，不自动读取任何结局。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="工作目录")
    args = parser.parse_args()
    try:
        fetch(args.data / "raw")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
