"""真实数据共用的下载和指纹检查。只有完整且指纹一致的文件才能替换已有文件。"""

import hashlib
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen


def fingerprint(path: Path) -> str:
    """分块计算原文件的 SHA-256，供下载和制表时独立核验。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url: str, path: Path, expected: str) -> None:
    """先核对本地文件。下载时逐块计算指纹，只有完整且校验通过的文件才换成正式文件名。"""
    if path.is_file() and fingerprint(path) == expected:
        print(f"已校验，跳过 {path.name}")
        return
    print(f"正在下载 {path.name}", flush=True)
    partial = path.with_suffix(path.suffix + ".part")
    digest = hashlib.sha256()
    try:
        with urlopen(url, timeout=60) as response, partial.open("wb") as output:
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
