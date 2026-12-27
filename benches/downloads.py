"""真实数据共用的下载和指纹检查。只有完整且指纹一致的文件才能替换已有文件。"""

import hashlib
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen


def fingerprint(path: Path) -> str:
    """分块计算原文件的 SHA-256，供下载和制表时独立核验。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _transfer(url: str, partial: Path, attempts: int) -> None:
    """大文件中途断流时从已写入的位置重试。服务器忽略 Range 时从头写，最终仍核验整个文件。"""
    offset = 0
    for attempt in range(attempts):
        request = Request(url, headers={"Range": f"bytes={offset}-"}) if offset else url
        try:
            with urlopen(request, timeout=60) as response:
                if offset and response.status == 206:
                    if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError(f"{partial.stem} 续传位置不符，请重新下载。")
                else:
                    offset = 0
                with partial.open("ab" if offset else "wb") as output:
                    while block := response.read(1024 * 1024):
                        output.write(block)
                        offset += len(block)
                # read(size) 提前读到 EOF 时不会主动报告缺失字节。
                remaining = getattr(response, "length", None)
                if isinstance(remaining, int) and remaining > 0:
                    raise HTTPException("文件未传完")
                return
        except (OSError, HTTPException):
            if attempt + 1 == attempts:
                raise
            print(f"{partial.stem} 下载中断，从第 {offset} 字节重试。", flush=True)


def download(url: str, path: Path, expected: str, *, attempts: int = 1) -> None:
    """先核对已有文件。下载后校验整个临时文件，指纹一致才换成正式文件名。"""
    if path.is_file() and fingerprint(path) == expected:
        print(f"已校验，跳过 {path.name}")
        return
    print(f"正在下载 {path.name}", flush=True)
    partial = path.with_suffix(path.suffix + ".part")
    try:
        _transfer(url, partial, attempts)
        if fingerprint(partial) != expected:
            raise ValueError(f"{path.name} 的 SHA-256 不符，文件可能不完整，请重新下载。")
        partial.replace(path)
    except (OSError, HTTPException) as exc:
        raise OSError(f"{path.name} 下载中断，请检查网络和磁盘空间后重新运行。{exc}") from exc
    finally:
        partial.unlink(missing_ok=True)
