"""按终端列宽清洗和排版文字、表格、进度与得分条。"""

import codecs
import os
import re
import shutil
import sys
from collections.abc import Iterable
from itertools import zip_longest
from threading import Event, Lock, Thread
from time import monotonic
from unicodedata import category, east_asian_width

from ...types import Interval, Language
from ..wording import entry_name

# 先清除成串的颜色、光标和窗口标题指令，余下的单个控制字符再按 Unicode 类别过滤。
_ESCAPE = re.compile(
    r"(?:\x1b\]|\x9d)[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c|$)"
    r"|(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]"
)


def display_width(text: str) -> int:
    """按终端的显示列宽计算，中文和全角字符占两列，组合附标不单占一列。"""
    return sum(
        2 if east_asian_width(c) in "WF" else 1 for c in text if category(c) not in ("Mn", "Me")
    )


def pad(text: str, width: int, *, right: bool = False) -> str:
    """用空格补齐表头和数值，避免按字符个数对齐时中文挤歪相邻列。"""
    spaces = " " * (width - display_width(text))
    return spaces + text if right else text + spaces


def take_columns(text: str, width: int) -> str:
    """从一行开头取能放进指定列数的最长片段，不切开双列字符。"""
    used = 0
    for i, char in enumerate(text):
        used += display_width(char)
        if used > width:
            return text[:i]
    return text


def _wrap(text: str, width: int) -> Iterable[str]:
    """只在需要时折行，中文尽量按标点断句，英文优先保留完整单词。"""
    while text:
        line = take_columns(text, width)
        if len(line) < len(text) and not text[len(line)].isspace():
            # 中文句中数字两边也有空格。能按标点断开且余下的文字放得下时，优先保留完整短句。
            marks = list(re.finditer(r"[，。；、！？]", line))
            space = line.rfind(" ")
            if marks and (
                marks[-1].end() >= len(line) // 2 or display_width(text[marks[-1].end() :]) <= width
            ):
                line = line[: marks[-1].end()]
            elif space > 0 and line[:space].strip():
                line = line[:space]
            elif len(line) > 1 and text[len(line)] in "，。；、！？,.!?":
                line = line[:-1]
        yield line.rstrip()
        text = text[len(line) :].lstrip()


def diagnostic(message: str) -> str:
    """交互终端的长报错按词换行，保留配置示例的分行。管道中的消息原样输出。"""
    if not sys.stderr.isatty():
        return message
    width = max(16, shutil.get_terminal_size().columns - 1)
    return "\n".join("\n".join(_wrap(line, width)) for line in message.split("\n"))


class Progress:
    """只在交互终端刷新一行计时。即使某一题很慢，也能看到已用时间在走。"""

    def __init__(self, total: int, zh: bool) -> None:
        """按命令确定总步骤数，重定向标准错误时不开计时线程。"""
        self.total = total
        self.zh = zh and codecs.lookup(sys.stderr.encoding or "utf-8").name == "utf-8"
        self.start = monotonic()
        self.message = ""
        self.stop = Event()
        self.lock = Lock()
        self.thread = Thread(target=self._tick, daemon=True) if sys.stderr.isatty() else None
        if self.thread:
            self.thread.start()

    def _tick(self) -> None:
        """等待期间每秒更新一次，退出时立即唤醒。"""
        while not self.stop.wait(1):
            self._draw()

    def _draw(self) -> None:
        """题名过长时从右侧截断，避免覆盖进度行时遗留半行文字。"""
        with self.lock:
            mins, secs = divmod(int(monotonic() - self.start), 60)
            elapsed = f"{mins:02}:{secs:02}"
            timer = f"已用 {elapsed}" if self.zh else f"Elapsed {elapsed}"
            text = f"  {timer}  {self.message}"
            width = shutil.get_terminal_size().columns
            print("\r\x1b[2K" + take_columns(text, width - 1), end="", file=sys.stderr, flush=True)

    def update(self, step: int, text: str) -> None:
        """切换步骤时立即重画，不等待下一次计时。"""
        if self.thread:
            prefix = f"第 {step}/{self.total} 步" if self.zh else f"Step {step}/{self.total}"
            encoding = sys.stderr.encoding or "utf-8"
            self.message = f"{prefix}  {text}".encode(encoding, "replace").decode(encoding)
            self._draw()

    def close(self) -> None:
        """等计时线程退出后再清行，中断和输入错误也走这里。"""
        if self.thread:
            self.stop.set()
            self.thread.join()
            print("\r\x1b[2K", end="", file=sys.stderr, flush=True)


class Page:
    """一次渲染共用同一列宽、语言和字符集，排好每一行后才加颜色。"""

    def __init__(self, lang: Language, width: int, color: bool) -> None:
        """保留左右页边距。非 UTF-8 输出用英文和单字节图例，调用者无需再探测编码。"""
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        self.ascii = codecs.lookup(encoding).name != "utf-8"
        self.zh = lang == "zh" and not self.ascii
        self.color = color and "NO_COLOR" not in os.environ
        self.width = max(16, width - 3)
        self.ink = ("#", "=", ".") if self.ascii else ("█", "▒", "·")
        self.lines: list[str] = []

    def clean(self, value: object) -> str:
        """所有外部文字先转成单行纯文本，避免控制终端或插入伪造的成绩行。"""
        text = _ESCAPE.sub("", str(value))
        text = "".join(c if c.isprintable() else " " for c in text)
        if self.ascii:
            text = text.encode("ascii", "replace").decode()
        return " ".join(text.split())

    def names(
        self, keys: Iterable[str], limit: int | None = None, *, entries: bool = False
    ) -> dict[str, str]:
        """清洗后重名时补序号。给定列宽时保留长名称的首尾，方阵则等排版时再折行。"""

        def shorten(name: str, size: int) -> str:
            """从首尾各取约一半，短名称保持原样。"""
            if display_width(name) <= size:
                return name
            sep = "~" if self.ascii else "…"
            left = take_columns(name, (size - 1) // 2)
            return left + sep + take_columns(name[::-1], size - 1 - display_width(left))[::-1]

        result = {}
        labels = {key: entry_name(key, self.zh) if entries else key for key in keys}
        if entries:
            # 给翻译后的方法名留足空间，其他成绩单沿用原列宽。
            translated = [display_width(v) for k, v in labels.items() if k != v]
            limit = max(
                9, min(20, self.width // 5), min(self.width // 3, max(translated, default=0))
            )
        for i, (key, label) in enumerate(labels.items(), 1):
            name = self.clean(label)
            if not name or (self.ascii and not name.strip("? ")):
                name = f"#{i}"
            result[key] = name if limit is None else shorten(name, limit)
        if len(set(result.values())) != len(result):
            for i, (key, name) in enumerate(result.items(), 1):
                suffix = f"#{i}"
                if limit is not None:
                    name = shorten(name, limit - len(suffix))
                result[key] = name + suffix
        return result

    def paint(self, text: str, style: str) -> str:
        """只用终端自带的粗体和基本色，关闭颜色时连重置指令也不输出。"""
        return f"\x1b[{style}m{text}\x1b[0m" if self.color and text else text

    def fits(self, text: str, *, indent: int = 0) -> bool:
        """先检查整行能否放下，便于把需要另起一行的说明和标题分开。"""
        return display_width(text) + indent <= min(self.width, 88)

    def add(self, text: str = "", *, indent: int = 0, bold: bool = False, style: str = "") -> None:
        """说明文字控制行长，横向多出的空间留给图。空行只用于分开相邻内容。"""
        if not text:
            if not self.lines or self.lines[-1]:
                self.lines.append("")
            return
        for part in _wrap(text, min(self.width, 88) - indent):
            self.lines.append(
                " " * (2 + indent) + (self.paint(part, style or "1") if style or bold else part)
            )

    def items(self, prefix: str, items: Iterable[str], separator: str) -> None:
        """让类别和图例在项目之间换行，避免把序号和它的答卷名分到两行。标题超过半行时独占一行。"""
        if 2 * display_width(prefix) > self.width:
            self.add(prefix.rstrip())
            prefix = "    "
        line = prefix
        for item in items:
            combined = line + (separator if line != prefix else "") + item
            if display_width(combined) > min(self.width, 88):
                self.add(line)
                line = " " * display_width(prefix) + item
            else:
                line = combined
        self.add(line)

    def table(self, headers: list[str], rows: list[list[str]], *, matrix: bool = False) -> None:
        """按显示宽度对齐首列名称和各数值列。优先折长名称，数字过多时再缩其他列。"""
        sizes = []
        for i, (header, *values) in enumerate(zip(headers, *rows, strict=True)):
            # 方阵的长表头先在空格处折行，短列节省的宽度留给不能拆开的单词。
            width = display_width(header)
            if matrix and i and width > self.width // len(headers) - 2:
                width = max(map(display_width, header.split()), default=0)
            sizes.append(max([width, *map(display_width, values)]))
        gap = 2 if sum(sizes) + 2 * (len(sizes) - 1) <= self.width else 1
        space = self.width - gap * (len(sizes) - 1)
        # 极窄终端可能连每列一个汉字都放不下，此时逐行给数值配标题。
        if space < len(sizes) * 2:
            for row in rows:
                self.add(row[0], bold=True)
                for key, value in zip(headers[1:], row[1:], strict=True):
                    self.add(f"{key}  {value}", indent=2)
            return
        while sum(sizes) > space:
            sizes[sizes.index(max(sizes))] -= 1
        cells = [headers, *rows]
        notes = []
        if matrix:
            # 只有单词仍然放不下时才截短，行列用同一简称。序号区分前缀相同的条件。
            cells = [row.copy() for row in cells]
            for i, name in enumerate(headers[1:], 1):
                limit = min(sizes[0], sizes[i])
                if any(display_width(word) > limit for word in name.split()):
                    suffix = ("~" if self.ascii else "…") + str(i)
                    short = take_columns(name, limit - len(suffix)).rstrip() + suffix
                    cells[0][i] = cells[i][0] = short
                    notes.append(f"{short}  {name}")
        for index, row in enumerate(cells):
            wrapped = [_wrap(value, size) for value, size in zip(row, sizes, strict=True)]
            for parts in zip_longest(*wrapped, fillvalue=""):
                line = (
                    (" " * gap)
                    .join(pad(part, sizes[i], right=i > 0) for i, part in enumerate(parts))
                    .rstrip()
                )
                self.lines.append("  " + (line if index else self.paint(line, "1")))
        for note in notes:
            self.add(note)

    def bar(self, size: int, value: Interval, ceiling: float) -> str:
        """在百分制上用八分之一格显示得分，区间端点就近落格。"""
        solid, shade, dot = self.ink
        units = 1 if self.ascii else 8
        score = max(0, min(size * units, round(value.estimate * size * units)))
        whole, fraction = divmod(score, units)
        boundary = whole + bool(fraction)
        end = max(boundary, min(size, round(ceiling * size)))
        left = list(solid * whole)
        if fraction:
            left.append("▏▎▍▌▋▊▉"[fraction - 1])
        cells = left + [shade] * (end - boundary) + [dot] * (size - end)
        if not self.ascii:
            # 区间超出刻度时只标仍在图内的端点，完整区间始终印在图旁。
            marks = {}
            for edge, char in ((value.low, "├"), (value.high, "┤")):
                if 0 <= edge <= 1:
                    pos = round(edge * (size - 1))
                    marks[pos] = "│" if pos in marks else char
            for pos, char in marks.items():
                cells[pos] = char
        return (
            self.paint("".join(cells[:boundary]), "32")
            + self.paint("".join(cells[boundary:end]), "33")
            + self.paint("".join(cells[end:]), "2")
        )
