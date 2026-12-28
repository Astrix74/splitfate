"""按输出编码和列宽显示路径、错误与结果文件清单。"""

import os
import shutil
import sys
import webbrowser
from contextlib import suppress
from pathlib import Path

from ..report.layout import Page, diagnostic
from ..types import Result, StudyResult


def printable(value: object, stream: object) -> str:
    """输出编码不支持用户路径或错误原文时，转义无法显示的字符，保留可复核的文件名。"""
    encoding = getattr(stream, "encoding", None) or "utf-8"
    text = str(value).encode(encoding, "backslashreplace").decode(encoding)
    return diagnostic(text) if stream is sys.stderr else text


def display_folder(folder: Path) -> Path:
    """优先从当前目录写起，其他位置只缩写主目录，避免在清单里逐层回退。"""
    path = Path(os.path.abspath(folder))
    if path.is_relative_to(Path.cwd()):
        return path.relative_to(Path.cwd())
    home = Path.home()
    return Path("~") / path.relative_to(home) if path.is_relative_to(home) else path


def list_files(
    result: Result | StudyResult, folder: Path, html: bool, demo: bool, zh: bool
) -> None:
    """只列出本次写出的文件，旧网页保留在原处并单独提示。"""
    display = display_folder(folder)
    page = Page("zh" if zh else "en", shutil.get_terminal_size().columns, sys.stdout.isatty())

    def listing(title: str, files: list[str]) -> None:
        """标题和路径分开缩进，长目录在交互终端只列一次。"""
        print()
        print("  " + page.paint(title, "1"))
        paths = [printable(display / name, sys.stdout) for name in files]
        if sys.stdout.isatty() and not all(page.fits(path, indent=2) for path in paths):
            page.add(printable(display, sys.stdout) + os.sep, indent=2)
            for name in files:
                page.add(printable(name, sys.stdout), indent=4)
            print("\n".join(page.lines))
            page.lines.clear()
        else:
            for path in paths:
                print("    " + path)

    if demo:
        config = "study.toml" if isinstance(result, StudyResult) else "bench.toml"
        listing(
            "演示数据和参考答卷" if zh else "Demo data and reference predictions",
            [config, *(item.name for item in result.inputs)],
        )
    if isinstance(result, StudyResult):
        files = ["study.json", *(f"groups-{q.key}.csv" for q in result.questions if q.result)]
    else:
        files = ["result.json", "groups.csv"]
    if html:
        files.append("report.html")
    listing("结果文件" if zh else "Results", files)
    if not html and (folder / "report.html").is_file():
        print(
            "  已有的 report.html 未更新，加 --view both 可重新生成。"
            if zh
            else "  report.html was not updated. Add --view both to refresh it."
        )


def open_report(folder: Path) -> None:
    """路径已打印，浏览器不可用时仍可手动打开文件。重定向标准输出时不启动浏览器。"""
    if sys.stdout.isatty():
        with suppress(webbrowser.Error, OSError):
            webbrowser.open((folder / "report.html").resolve().as_uri())
