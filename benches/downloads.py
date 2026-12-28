"""真实数据共用的下载和指纹检查。只有完整且指纹一致的文件才能替换已有文件。"""

import hashlib
import re
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def fingerprint(path: Path) -> str:
    """分块计算原文件的 SHA-256，供下载和制表时独立核验。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _transfer(url: str, partial: Path, offset: int) -> None:
    """从磁盘上的断点读到文件末尾。服务器忽略 Range 时用完整响应重写，返回 416 时由调用方核对指纹。"""
    request = Request(url, headers={"Range": f"bytes={offset}-"}) if offset else url
    try:
        remote = urlopen(request, timeout=60)
    except HTTPError as exc:
        if offset and exc.code == 416:
            # 上次可能写完了最后一块才断线，续传起点已经超出文件。
            exc.close()
            return
        raise
    with remote as response:
        total = None
        if offset and response.status == 206:
            span = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+|\*)", response.headers.get("Content-Range", "")
            )
            if not span or int(span[1]) != offset or int(span[2]) < offset:
                raise ValueError(f"{partial.stem} 续传位置不符，请检查下载地址。")
            if span[3] != "*":
                total = int(span[3])
        else:
            offset = 0
        with partial.open("ab" if offset else "wb") as output:
            while block := response.read(1024 * 1024):
                output.write(block)
                offset += len(block)
        # read(size) 提前读到 EOF 时不会主动报告缺失字节。分段响应本身也可能只覆盖文件的一部分。
        remaining = getattr(response, "length", None)
        if (isinstance(remaining, int) and remaining > 0) or (total is not None and offset < total):
            raise HTTPException("文件未传完")


def download(url: str, path: Path, expected: str, *, attempts: int = 1) -> None:
    """复用已校验的文件，断线时跨次运行续传。只删除传完后指纹不符的临时文件。"""
    if path.is_file() and fingerprint(path) == expected:
        print(f"已校验，跳过 {path.name}")
        return
    partial = path.with_suffix(path.suffix + ".part")
    if partial.is_file() and fingerprint(partial) == expected:
        partial.replace(path)
        return
    for attempt in range(attempts):
        offset = partial.stat().st_size if partial.is_file() else 0
        print(f"正在下载 {path.name}，从第 {offset} 字节开始。", flush=True)
        try:
            _transfer(url, partial, offset)
            break
        except (OSError, HTTPException) as exc:
            if attempt + 1 == attempts:
                raise OSError(
                    f"{path.name} 下载中断，请检查网络和磁盘空间后重新运行以续传。{exc}"
                ) from exc
    if fingerprint(partial) != expected:
        partial.unlink()
        raise ValueError(f"{path.name} 的 SHA-256 不符，文件可能不完整，请重新下载。")
    partial.replace(path)
