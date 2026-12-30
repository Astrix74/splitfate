"""模拟 ZIP 分段传输和内容损坏，确认不接受整包、错位或未经校验的条码数据。"""

import gzip
import hashlib
import io
from pathlib import Path
from urllib.request import Request
from zipfile import BadZipFile, ZipFile

import pytest

from benches.fatemap import fetch


class Response(io.BytesIO):
    """只返回测试请求的区间，保留响应状态码和服务端声明的范围。"""

    def __init__(self, data: bytes, bounds: str, status: int = 206):
        """构造一段可能不完整的网络响应。"""
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Range": bounds}


def test_range(monkeypatch: pytest.MonkeyPatch) -> None:
    """第一次传输中途结束时，以公开链接重新请求剩余区间，不复用签名地址。"""
    requests = []

    def partial(request: Request, timeout: int) -> Response:
        """第一段只给两个字节，第二段补齐。"""
        assert request.full_url == fetch.ARCHIVE
        requests.append(request.get_header("Range"))
        if len(requests) == 1:
            return Response(b"ab", f"bytes 2-5/{fetch.SIZE}")
        return Response(b"cd", f"bytes 4-5/{fetch.SIZE}")

    monkeypatch.setattr(fetch, "urlopen", partial)
    target = io.BytesIO()
    fetch.get_range(target, 2, 6)
    assert requests == ["bytes=2-5", "bytes=4-5"]
    assert target.getvalue() == b"\x00\x00abcd"


@pytest.mark.parametrize("status", [200, 206])
def test_wrong_range(monkeypatch: pytest.MonkeyPatch, status: int) -> None:
    """拒绝整包响应或起止位置错误的部分响应，输出文件不得写入任何字节。"""
    response = Response(b"ignored", f"bytes 3-6/{fetch.SIZE}", status)
    monkeypatch.setattr(fetch, "urlopen", lambda *args, **kwargs: response)
    target = io.BytesIO()
    with pytest.raises(ValueError, match="区间"):
        fetch.get_range(target, 2, 6)
    assert not target.getvalue()


@pytest.mark.parametrize("fault", ["none", "crc", "hash", "directory"])
def test_zip_integrity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str) -> None:
    """只取所选成员及目录。正文、指纹或目录损坏时都保留旧文件且不留下临时副本。"""
    name = f"{fetch.FOLDER}/FM01/stepFourStarcodeShavedReads.txt"
    content = b"test barcode content"
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr("unused", b"0" * 1000)
        archive.writestr(name, content)
        archive.writestr("unrelated", b"1" * 1000)
    with ZipFile(stream) as archive:
        start = archive.getinfo(name).header_offset
        end = archive.getinfo("unrelated").header_offset
    blob = stream.getvalue()
    tail = blob.index(b"PK\x01\x02")
    monkeypatch.setattr(fetch, "SIZE", len(blob))
    monkeypatch.setattr(fetch, "TAIL", len(blob) - tail)
    monkeypatch.setattr(fetch, "TAIL_SHA256", hashlib.sha256(blob[tail:]).hexdigest())
    digest = hashlib.sha256(content).hexdigest()
    monkeypatch.setitem(fetch.MEMBERS, "FM01", "wrong" if fault == "hash" else digest)
    if fault == "crc":
        blob = blob.replace(b"test barcode", b"lost barcode")
    if fault == "directory":
        blob = blob[:-1] + b"!"
    ranges = []

    def copy(target: io.BytesIO, first: int, stop: int) -> None:
        """记录脚本实际访问的字节范围。"""
        ranges.append((first, stop))
        target.seek(first)
        target.write(blob[first:stop])

    monkeypatch.setattr(fetch, "get_range", copy)
    path = tmp_path / "FM01.tsv.gz"
    path.write_bytes(b"old")
    if fault == "none":
        fetch.fetch_barcodes(tmp_path, ["FM01"])
        assert gzip.decompress(path.read_bytes()) == content
        fetch.fetch_barcodes(tmp_path, ["FM01"])
        assert ranges == [(tail, len(blob)), (start, end)]
    else:
        with pytest.raises(BadZipFile if fault == "crc" else ValueError):
            fetch.fetch_barcodes(tmp_path, ["FM01"])
        assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]
