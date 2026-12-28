"""从 Figshare 只取四个条码表，从 GEO 下载各文库的三份文件。写入前核验原始指纹。"""

import argparse
import gzip
import hashlib
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryFile
from typing import BinaryIO
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile, ZipInfo

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benches.downloads import download, fingerprint
from benches.fatemap.barcodes import EXPERIMENTS

ARCHIVE = "https://ndownloader.figshare.com/files/40534928"
SIZE = 651_759_390
# 该版本的 ZIP 中央目录全部落在末尾这段内。先核对目录，再相信成员的偏移和大小。
TAIL = 65_558
TAIL_SHA256 = "bb997ef5ab2fccb44ba90c9319171aa98e67cf8d4ff745fece3ba91c193fb2ff"
FOLDER = "Processed_FM01_FM03_FM04_FM05_FM06_FM08_FM09_FM10"
# 这里校验的是 ZIP 成员解压后的原文。重压成 gzip 只为了节省本地空间。
MEMBERS = {
    "FM01": "3d9ed6e164f5c72f789d6f385e78584dd7ee8ced3f9cd31932043eaa8ed574c1",
    "FM04": "c43d0f31b57fdad1a7249ee05845503803603422cb582857eedd4cc06f8e232f",
    "FM05": "190dc7620586a10847ca7c12688dd73ac2acbf3cc4b1a264eb1e82c33b1e7c09",
    "FM06": "935a94839e004c5b5453b06f76fe65296020ba92c6b103862c327915653763de",
}
SUFFIXES = ("barcodes.tsv.gz", "features.tsv.gz", "matrix.mtx.gz")
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7434nnn"


def geo_hashes() -> dict[str, str]:
    """清单由八份 GEO 文库的原始压缩文件生成。缺任何一项都不能开始制表。"""
    lines = Path(__file__).with_name("geo.sha256").read_text(encoding="ascii").splitlines()
    hashes = {name: digest for digest, name in (line.split() for line in lines)}
    names = {
        f"{s}_{suffix}" for x in EXPERIMENTS.values() for s in x.samples for suffix in SUFFIXES
    }
    if set(hashes) != names or len(lines) != len(names):
        raise ValueError("GEO 指纹清单与文库名单不符。")
    return hashes


def get_range(target: BinaryIO, start: int, stop: int) -> None:
    """从公开入口重新跳转，按左闭右开区间填入稀疏文件。拒绝整包响应，断流从已写位置重试。"""
    for attempt in range(4):
        target.seek(start)
        request = Request(ARCHIVE, headers={"Range": f"bytes={start}-{stop - 1}"})
        try:
            with urlopen(request, timeout=60) as response:
                expected = f"bytes {start}-{stop - 1}/{SIZE}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError("Figshare 没有返回所需区间，已停止下载。")
                while start < stop:
                    block = response.read(min(1 << 20, stop - start))
                    if not block:
                        raise HTTPException("条码表传输中断")
                    target.write(block)
                    start += len(block)
            return
        except (OSError, HTTPException) as exc:
            if attempt == 3:
                raise OSError(f"未能下载 Figshare 的第 {start} 至 {stop - 1} 字节。") from exc


def store_member(archive: ZipFile, info: ZipInfo, path: Path, expected: str) -> None:
    """读到成员末尾时 zipfile 自动核验 CRC。另验原文 SHA-256，两者都通过才替换本地文件。"""
    partial = path.with_suffix(".gz.part")
    digest = hashlib.sha256()
    try:
        with archive.open(info) as source, gzip.open(partial, "wb", compresslevel=1) as out:
            while block := source.read(1 << 20):
                digest.update(block)
                out.write(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"{info.filename} 的 SHA-256 不符，请核对数据版本。")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def verified(path: Path, expected: str) -> bool:
    """重用本机条码表前按解压内容核对指纹，损坏或下载不全时重新取这一份。"""
    try:
        with gzip.open(path, "rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == expected
    except (OSError, EOFError, zlib.error):
        return False


def fetch_barcodes(raw: Path, experiments: list[str]) -> None:
    """按中央目录定位成员，取到下一个文件头为止。稀疏文件只写目录和需要的压缩数据。"""
    pending = [x for x in experiments if not verified(raw / f"{x}.tsv.gz", MEMBERS[x])]
    if not pending:
        return
    with TemporaryFile(dir=raw) as sparse:
        get_range(sparse, SIZE - TAIL, SIZE)
        sparse.seek(SIZE - TAIL)
        if hashlib.sha256(sparse.read()).hexdigest() != TAIL_SHA256:
            raise ValueError("Processed_All.zip 的目录与已核验的版本不符。")
        with ZipFile(sparse) as archive:
            offsets = sorted(info.header_offset for info in archive.infolist())
            for name in pending:
                print(f"正在下载 {name} 的条码表。 Downloading barcodes for {name}.", flush=True)
                step = "Four" if name == "FM01" else "Three"
                info = archive.getinfo(f"{FOLDER}/{name}/step{step}StarcodeShavedReads.txt")
                start = info.header_offset
                get_range(sparse, start, next(offset for offset in offsets if offset > start))
                store_member(archive, info, raw / f"{name}.tsv.gz", MEMBERS[name])


def verify(raw: Path, name: str) -> None:
    """制表时重验本实验的所有输入，避免混入别的批次或损坏的本地文件。"""
    if not verified(raw / f"{name}.tsv.gz", MEMBERS[name]):
        raise ValueError(f"{name} 条码表的 SHA-256 不符，请重新下载。")
    hashes = geo_hashes()
    for sample in EXPERIMENTS[name].samples:
        for suffix in SUFFIXES:
            filename = f"{sample}_{suffix}"
            if fingerprint(raw / filename) != hashes[filename]:
                raise ValueError(f"{filename} 的 SHA-256 不符，请重新下载。")


def main() -> None:
    """允许分实验下载，重跑时跳过已通过核验的文件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="工作目录。 Working directory.")
    parser.add_argument(
        "--experiment", choices=EXPERIMENTS, help="只取一项实验。 Fetch one experiment."
    )
    args = parser.parse_args()
    experiments = [args.experiment] if args.experiment else list(EXPERIMENTS)
    raw = args.data / "raw"
    try:
        raw.mkdir(parents=True, exist_ok=True)
        fetch_barcodes(raw, experiments)
        hashes = geo_hashes()
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = []
            for name in experiments:
                for sample in EXPERIMENTS[name].samples:
                    for suffix in SUFFIXES:
                        filename = f"{sample}_{suffix}"
                        url = f"{GEO}/{sample.split('_')[0]}/suppl/{filename}"
                        jobs.append(
                            pool.submit(download, url, raw / filename, hashes[filename], attempts=4)
                        )
            for job in jobs:
                job.result()
    except (OSError, ValueError, BadZipFile, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
