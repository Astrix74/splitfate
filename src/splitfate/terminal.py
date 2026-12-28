"""把已判好的成绩排成终端可直接打印的文本，分数、结论和提醒与网页共用。"""

import codecs
import os
import re
import shutil
import sys
from collections import defaultdict
from collections.abc import Iterable
from itertools import zip_longest
from threading import Event, Lock, Thread
from time import monotonic
from unicodedata import category, east_asian_width

from . import wording
from .types import Conclusion, Interval, Language, Result, StudyResult, TimeResult, WarningCode
from .wording import span

# 先清除成串的颜色、光标和窗口标题指令，余下的单个控制字符再按 Unicode 类别过滤。
_ESCAPE = re.compile(
    r"(?:\x1b\]|\x9d)[^\x07\x1b\x9c]*(?:\x07|\x1b\\|\x9c|$)"
    r"|(?:\x1b\[|\x9b)[0-?]*[ -/]*[@-~]"
)


def _columns(text: str) -> int:
    """按终端的显示列宽计算，中文和全角字符占两列，组合附标不单占一列。"""
    return sum(
        2 if east_asian_width(c) in "WF" else 1 for c in text if category(c) not in ("Mn", "Me")
    )


def pad(text: str, width: int, *, right: bool = False) -> str:
    """用空格补齐表头和数值，避免按字符个数对齐时中文挤歪相邻列。"""
    spaces = " " * (width - _columns(text))
    return spaces + text if right else text + spaces


def _take(text: str, width: int) -> str:
    """从一行开头取能放进指定列数的最长片段，不切开双列字符。"""
    used = 0
    for i, char in enumerate(text):
        used += _columns(char)
        if used > width:
            return text[:i]
    return text


def _wrap(text: str, width: int) -> Iterable[str]:
    """只在需要时折行，中文尽量按标点断句，英文优先保留完整单词。"""
    while text:
        line = _take(text, width)
        if len(line) < len(text) and not text[len(line)].isspace():
            # 中文句中数字两边也有空格。能按标点断开且余下的文字放得下时，优先保留完整短句。
            marks = list(re.finditer(r"[，。；、！？]", line))
            space = line.rfind(" ")
            if marks and (
                marks[-1].end() >= len(line) // 2 or _columns(text[marks[-1].end() :]) <= width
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
            print("\r\x1b[2K" + _take(text, width - 1), end="", file=sys.stderr, flush=True)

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

    def names(self, keys: Iterable[str], limit: int | None = None) -> dict[str, str]:
        """清洗后重名时补序号。给定列宽时保留长名称的首尾，方阵则等排版时再折行。"""

        def shorten(name: str, size: int) -> str:
            """从首尾各取约一半，短名称保持原样。"""
            if _columns(name) <= size:
                return name
            sep = "~" if self.ascii else "…"
            left = _take(name, (size - 1) // 2)
            return left + sep + _take(name[::-1], size - 1 - _columns(left))[::-1]

        result = {}
        for i, key in enumerate(keys, 1):
            name = self.clean(key)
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
        return _columns(text) + indent <= min(self.width, 88)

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
        if 2 * _columns(prefix) > self.width:
            self.add(prefix.rstrip())
            prefix = "    "
        line = prefix
        for item in items:
            combined = line + (separator if line != prefix else "") + item
            if _columns(combined) > min(self.width, 88):
                self.add(line)
                line = " " * _columns(prefix) + item
            else:
                line = combined
        self.add(line)

    def table(self, headers: list[str], rows: list[list[str]], *, matrix: bool = False) -> None:
        """按显示宽度对齐首列名称和各数值列。优先折长名称，数字过多时再缩其他列。"""
        sizes = []
        for i, (header, *values) in enumerate(zip(headers, *rows, strict=True)):
            # 方阵的长表头先在空格处折行，短列节省的宽度留给不能拆开的单词。
            width = _columns(header)
            if matrix and i and width > self.width // len(headers) - 2:
                width = max(map(_columns, header.split()), default=0)
            sizes.append(max([width, *map(_columns, values)]))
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
                if any(_columns(word) > limit for word in name.split()):
                    suffix = ("~" if self.ascii else "…") + str(i)
                    short = _take(name, limit - len(suffix)).rstrip() + suffix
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

    def bar(self, size: int, value: Interval, ceiling: float | None = None) -> str:
        """在百分制上用八分之一格显示得分，区间端点就近落格。时序图只画上限。"""
        solid, shade, dot = self.ink
        units = 1 if self.ascii else 8
        score = max(0, min(size * units, round(value.estimate * size * units)))
        whole, fraction = divmod(score, units)
        boundary = whole + bool(fraction)
        end = boundary if ceiling is None else max(boundary, min(size, round(ceiling * size)))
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
            self.paint("".join(cells[:boundary]), "32" if ceiling is not None else "1")
            + self.paint("".join(cells[boundary:end]), "33")
            + self.paint("".join(cells[end:]), "2")
        )


def _time(point: TimeResult) -> str:
    """时间沿用输入中的单位和精度，只去掉整数后多余的小数点。"""
    return "" if point.time is None else wording.time_label(point.time)


def _header(page: Page, result: Result, study: bool) -> None:
    """先交代问题和重复次数。按实际评估组数分支，不把同一分支的多条记录当作重复。"""
    zh = page.zh
    first = result.timepoints[0]
    question = page.clean(result.bench.question)
    if page.ascii and not result.bench.question.isascii():
        question = "How much can we predict from the start?"
    page.add(question, bold=True)
    counts = [p.counts.graded for p in result.timepoints]
    branches = [[len(g.branches) for g in p.groups] for p in result.timepoints]

    def extent(values: list[int]) -> str:
        """各时刻使用不同样本时，写出实际范围，不把第一个时刻当作全部。"""
        low, high = min(values), max(values)
        return str(low) if low == high else f"{low}-{high}"

    prefix = ""
    if len(counts) > 1:
        prefix = "每个时刻  " if zh else "At each time  "
    elif first.time is not None:
        prefix = ("时刻 " if zh else "Time ") + _time(first) + "  "
    starts = extent(counts)
    summary = f"{starts} 个起点" if zh else f"{starts} starting points"
    if all(branches):
        total = extent([sum(row) for row in branches])
        per = extent([n for row in branches for n in row])
        summary += (
            f"，每个起点 {per} 份结局，共 {total} 份"
            if zh
            else f", {per} outcomes per start, {total} in total"
        )
    page.add(prefix + summary)
    # 类别名称与份额放在同一张表中，避免在成绩条前再列一遍长名单。
    if result.bench.unit:
        unit = page.clean(result.bench.unit)
        if page.ascii and not result.bench.unit.isascii():
            unit = "See study.json" if study else "See result.json"
        page.add(("结局单位  " if zh else "Outcome unit  ") + unit)
    shared = page.clean(result.bench.shared)
    if page.ascii and not result.bench.shared.isascii():
        shared = "See study.json" if study else "See result.json"
    page.add(("共同条件  " if zh else "Shared conditions  ") + shared)
    page.add()


def _axis(size: int) -> str:
    """把零和满分贴在图的左右端点，宽度随终端而变。"""
    return "0" + " " * (size - 4) + "100"


def _single(page: Page, point: TimeResult, names: dict[str, str], study: bool) -> None:
    """在同一行对照得分、得分区间和距上限的差，末段对全部答卷相同，只标一次。"""
    zh = page.zh
    ceiling = point.ceiling
    label = "起点上限" if zh else "Ceiling"
    ci = "95% 误差范围" if zh else "95% interval"
    page.add(
        f"{label}  {wording.points(ceiling.estimate)}    {ci}  {span(ceiling.low, ceiling.high)}",
        bold=True,
    )
    if not names:
        page.add("没有提交答卷，无法比较得分。" if zh else "No predictions were submitted.")
        label = "起点决定不了" if zh else "Uncertain"
        page.add(
            f"{label}  {wording.points(point.undecided.estimate)}  {span(point.undecided.low, point.undecided.high)}"
        )
        return
    tracks = wording.track_titles({names[k]: e.source for k, e in point.entries.items()}, zh, study)
    page.add()
    headers = ("答卷", "得分", ci, "差距") if zh else ("Entry", "Score", ci, "Gap")
    rows = [
        (
            names[k],
            wording.points(e.score.estimate),
            span(e.score.low, e.score.high),
            wording.points(e.missed.estimate),
        )
        for k, e in point.entries.items()
    ]
    sizes = [max(map(_columns, col)) for col in zip(headers, *rows, strict=True)]
    estimates = [e.score for e in point.entries.values()]
    gap = 2 if page.width - sum(sizes) >= 18 else 1
    size = page.width - sum(sizes) - 4 * gap
    for i, (name, score, interval, missed) in enumerate([headers, *rows]):
        if i and name in tracks:
            if i > 1:
                page.add()
            page.add(tracks[name], bold=True)
        if size < 5:
            # 极长的小数或极窄的终端中，数字另占一行，不能为给图腾地方而删掉精度。
            if i:
                page.add(name, bold=True)
                page.add(f"{headers[1]} {score}  {interval}  {headers[3]} {missed}")
                page.lines.append("  " + page.bar(page.width, estimates[i - 1], ceiling.estimate))
            continue
        bar = page.bar(size, estimates[i - 1], ceiling.estimate) if i else _axis(size)
        score = pad(score, sizes[1], right=True)
        fields = (
            pad(name, sizes[0]),
            page.paint(score, "32") if i else score,
            pad(interval, sizes[2], right=True),
            bar,
            page.paint(pad(missed, sizes[3], right=True), "33")
            if i
            else pad(missed, sizes[3], right=True),
        )
        page.lines.append("  " + (" " * gap).join(fields))
    solid, shade, dot = page.ink
    rest = wording.points(point.undecided.estimate)
    page.add()
    legend = (
        (f"{solid} 预测到了", f"{shade} 还没预测到", f"{dot} 起点决定不了 {rest} 分")
        if zh
        else (f"{solid} Predicted", f"{shade} Missed (gap)", f"{dot} Uncertain {rest} points")
    )
    if page.fits("  ".join(legend)):
        page.lines.append(
            "  "
            + "  ".join(
                page.paint(label, style)
                for label, style in zip(legend, ("32", "33", "2"), strict=True)
            )
        )
    else:
        page.add("  ".join(legend))


def _timeline(page: Page, times: tuple[TimeResult, ...], names: dict[str, str]) -> None:
    """每个时刻一行，只画上限。优先写全答卷名，窄屏改用带对照表的序号。"""
    zh = page.zh
    if not names:
        page.add("没有提交答卷，无法比较得分。" if zh else "No predictions were submitted.")
    page.add()
    headings = ["时刻", "上限", "95% 误差范围"] if zh else ["Time", "Ceiling", "95% interval"]
    rows = [
        [
            _time(p),
            wording.points(p.ceiling.estimate),
            span(p.ceiling.low, p.ceiling.high),
            *(wording.points(p.entries[k].score.estimate) for k in names),
        ]
        for p in times
    ]
    cols = list(zip(*rows, strict=True))
    widths = [max(map(len, col)) for col in cols]
    for i, label in enumerate(headings):
        widths[i] = max(widths[i], _columns(label))
    codes = [f"[{i}]" for i in range(1, len(names) + 1)]
    titles = list(names.values())
    full = [max(w, _columns(s)) for w, s in zip(widths[3:], titles, strict=True)]
    if sum(widths[:3]) + sum(full) + len(widths) + 11 <= page.width:
        widths[3:] = full
    else:
        titles = codes
        widths[3:] = [max(w, len(s)) for w, s in zip(widths[3:], codes, strict=True)]
    # 极多答卷时横向分批，每批都保留时刻、上限和误差范围。
    start = 3
    while True:
        stop = start
        base = sum(widths[:3]) + 3
        while stop < len(widths) and base + widths[stop] + 1 + 5 <= page.width:
            base += widths[stop] + 1
            stop += 1
        if start == stop and start < len(widths):
            stop += 1
        indices = [0, 1, 2, *range(start, stop)]
        free = page.width - sum(widths[i] for i in indices)
        gap = 2 if free >= len(indices) * 2 + 12 else 1
        size = free - gap * len(indices)
        if size < 5:
            # 极端数值使固定列放不下时，仍为每个时刻完整保留原始分数。
            for t, row in zip(times, rows, strict=True):
                page.add(f"{headings[0]} {row[0]}  {headings[1]} {row[1]}  {row[2]}")
                page.lines.append("  " + page.bar(page.width, t.ceiling))
                for key, entry in t.entries.items():
                    page.add(f"{names[key]}  {wording.points(entry.score.estimate)}", indent=2)
            return
        for j, row in enumerate([headings + titles, *rows]):
            cells = [pad(row[i], widths[i], right=True) for i in indices]
            if j == 0:
                bar = _axis(size)
            else:
                bar = page.bar(size, times[j - 1].ceiling)
                cells[1] = page.paint(cells[1], "1")
            cells.insert(3, bar)
            page.lines.append("  " + (" " * gap).join(cells))
        if stop == len(widths):
            break
        page.add()
        start = stop
    if codes and titles == codes:
        page.add()
        page.items(
            "", (f"{code} {name}" for code, name in zip(codes, names.values(), strict=True)), "  "
        )


def _when(page: Page, times: tuple[TimeResult, ...], indices: list[int]) -> str:
    """相邻时刻合成起止范围，不把中间出现别的结论的时刻也算进去。"""
    if len(times) == 1:
        return ""
    if len(indices) == len(times):
        return "所有时刻" if page.zh else "All times"
    spans: list[tuple[int, int]] = []
    for i in indices:
        if spans and spans[-1][1] + 1 == i:
            spans[-1] = spans[-1][0], i
        else:
            spans.append((i, i))
    sep = " 至 " if page.zh else " to "
    return ("时刻 " if page.zh else "Time ") + ", ".join(
        _time(times[a]) if a == b else _time(times[a]) + sep + _time(times[b]) for a, b in spans
    )


def _conclusions(page: Page, times: tuple[TimeResult, ...], names: dict[str, str]) -> None:
    """先按结论聚合，再列出每种结论适用的时刻和答卷，避免重复打印相同句子。"""
    grouped: dict[Conclusion, dict[tuple[str, ...], list[int]]] = {}
    for i, point in enumerate(times):
        by_code: dict[Conclusion, list[str]] = defaultdict(list)
        for name, entry in point.entries.items():
            by_code[entry.conclusion].append(names[name])
        for code, labels in by_code.items():
            grouped.setdefault(code, {}).setdefault(tuple(labels), []).append(i)
    for code, sources in grouped.items():
        page.add()
        for entries, indices in sources.items():
            scope = _when(page, times, indices)
            if len(entries) == len(names) and len(names) > 1:
                label = wording.text(wording.ALL_ENTRIES, page.zh)
            else:
                label = ("、" if page.zh else ", ").join(entries)
            page.add("  ".join(filter(None, [scope, label])), bold=True)
        page.add(wording.conclusion(code, page.zh), indent=2)


def _breakdown(page: Page, times: tuple[TimeResult, ...]) -> None:
    """列出可用的拆分和参与拆分的样本数，解释它们与整批评估组的差别。"""
    zh = page.zh
    time_width = max(len(_time(p)) for p in times)

    def prefix(point: TimeResult) -> str:
        """给多时刻明细保留等宽的时间列，避免整数和小数时间下的数字错开。"""
        if len(times) == 1:
            return ""
        label = "时刻" if zh else "Time"
        return f"{label} {_time(point):>{time_width}}  "

    parts = [(p, p.undecided_parts) for p in times if p.undecided_parts is not None]
    if parts:
        page.add()
        page.add("起点决定不了的部分" if zh else "Sources of uncertainty", bold=True)
        page.add(
            "从同一起点重复一次，就是一个分支。拆分按每个分支都有重复记录的组另算，两项之和不必与上面的总数相等。"
            if zh
            else "Each repeat from one start is a separate branch. This breakdown uses only groups with repeated records in every branch, so the sum may differ from the total above.",
            indent=2,
        )
        for point, split in parts:
            a, b = wording.points(split.within.estimate), wording.points(split.between.estimate)
            page.add(
                prefix(point)
                + (
                    f"{split.groups} 个起点  分支内混合 {a}  分支间差异 {b}"
                    if zh
                    else f"{split.groups} starts  Within branches {a}  Between {b}"
                ),
                indent=2,
            )
        if any(split.between.estimate < -wording.ZERO_TOLERANCE for _, split in parts):
            page.add(wording.text(wording.NEGATIVE_BETWEEN, zh), indent=2)


def _gains(page: Page, times: tuple[TimeResult, ...], names: dict[str, str]) -> None:
    """按是否测出涨幅归并说明，区间来自同批配对抽样。"""
    zh = page.zh
    gains = [
        (i, names[name], e.learning_curve.gain)
        for i, p in enumerate(times)
        for name, e in p.entries.items()
        if e.learning_curve is not None
    ]
    if not gains:
        return
    page.add()
    page.add(wording.text(wording.GAIN, zh), bold=True)
    width = max(_columns(label) for _, label, _ in gains)
    for improved in (True, False):
        selected = [(i, label, g) for i, label, g in gains if (g.low > 0) == improved]
        if not selected:
            continue
        if not improved and any(g.low > 0 for _, _, g in gains):
            page.add()
        for i, label, gain in selected:
            prefix = _when(page, times, [i]) + "  " if len(times) > 1 else ""
            page.add(
                f"{prefix}{pad(label, width)}  {wording.points(gain.estimate):>5}  {span(gain.low, gain.high)}",
                indent=2,
            )
        page.add(wording.gain_note(improved, zh), indent=2)


def _comparison(page: Page, point: TimeResult, names: dict[str, str]) -> None:
    """同一批组上与两个参照分别作差，区间沿用判卷时的配对抽样结果。"""
    if not any(e.versus_walk is not None for e in point.entries.values()):
        return
    page.add()
    page.add(
        "与两份参照答卷的得分差 · 正数表示更高"
        if page.zh
        else "Score differences - positive means higher",
        bold=True,
    )
    rows = []
    baseline = next(iter(names))
    for name, entry in point.entries.items():
        row = [names[name]]
        for reference, value in (
            (baseline, entry.versus_baseline),
            ("walk_fit", entry.versus_walk),
        ):
            if name == reference:
                row.append(wording.text(wording.REFERENCE, page.zh))
            else:
                row.append(
                    f"{wording.points(value.estimate)}  {span(value.low, value.high)}"
                    if value
                    else "-"
                )
        rows.append(row)
    page.table(["答卷" if page.zh else "Entry", names[baseline], "walk_fit"], rows)


def _classes(page: Page, times: tuple[TimeResult, ...], names: dict[str, str]) -> None:
    """逐类按份额降序列出主结果。多时刻共用列标题，罕见类型只报名称。"""
    if not any(p.by_class or p.rare_classes for p in times):
        return
    zh = page.zh
    page.add()
    page.add("每种类型" if zh else "By class", bold=True)
    headers = ["类型", "份额", "上限"] if zh else ["Class", "Share", "Ceiling"]
    if names:
        headers += ["最高得分", "答卷"] if zh else ["Best score", "Entry"]
    if len(times) > 1:
        headers.insert(0, "时刻" if zh else "Time")
    rows = []
    for point in times:
        labels = page.names((c.name for c in point.by_class), min(24, page.width // 3))
        for item in sorted(point.by_class, key=lambda c: -c.share):
            row = [_time(point)] if len(times) > 1 else []
            row.extend(
                [labels[item.name], f"{item.share:.1%}", wording.points(item.ceiling.estimate)]
            )
            if names:
                best = max(item.scores, key=lambda k: item.scores[k].estimate, default=None)
                if best is not None:
                    row.extend(
                        [
                            wording.points(item.scores[best].estimate),
                            names.get(best, page.clean(best)),
                        ]
                    )
                else:
                    row.extend(["-", "-"])
            rows.append(row)
    if rows:
        page.add(wording.class_share(any(p.rare_classes for p in times), zh))
        page.table(headers, rows)
    for i, point in enumerate(times):
        warning = wording.class_warning(
            ((page.clean(c.name), c.groups) for c in point.by_class), point.counts.graded, zh
        )
        if warning:
            scope = _when(page, times, [i])
            page.add((scope + "  " if scope else "") + warning)
        if point.rare_classes:
            label = "不足 20 组的类型" if zh else "Classes in fewer than 20 groups"
            scope = _when(page, times, [i])
            page.items(
                (scope + "  " if scope else "") + label + "  ",
                map(page.clean, point.rare_classes),
                ", ",
            )


def controls(page: Page, result: Result, *, study: bool) -> None:
    """只在做了对照时列出参照数字，明确打乱的是对应关系，得分仍用原始上限。"""
    zh = page.zh
    times = result.timepoints
    if not any(p.shuffled or p.adjusted or p.counts.unobserved_pairs for p in times):
        return
    page.add()
    for i, point in enumerate(times):
        prefix = _when(page, times, [i]) + "  " if len(times) > 1 else ""
        if point.counts.unobserved_pairs:
            pairs = point.counts.pairs
            label = (
                f"全部 {pairs} 个成对组的上限" if zh else f"Ceiling for all {pairs} paired groups"
            )
            page.add(
                f"{prefix}{label}  {wording.points(point.all_pairs_ceiling.estimate)}  {span(point.all_pairs_ceiling.low, point.all_pairs_ceiling.high)}"
            )
        if adjusted := point.adjusted:
            label = "扣除环境差异后的上限" if zh else "Ceiling adjusted for environment"
            ref = "仅供参考" if zh else "for reference"
            page.add(
                f"{prefix}{label}  {wording.points(adjusted.estimate)}  {span(adjusted.low, adjusted.high)}  {ref}"
            )
        if shuffled := point.shuffled:
            label = "打乱克隆" if study else "打乱组号"
            if not zh:
                label = "Shuffle clones" if study else "Shuffle groups"
            count = page.clean(result.settings["shuffles"]) if "shuffles" in result.settings else ""
            if count:
                label += f" {count} 次" if zh else f" {count} times"
            page.add(
                f"{prefix}{label}  " + wording.control(shuffled.mean, shuffled.sd, shuffled.p, zh)
            )


def notes(page: Page, result: Result) -> None:
    """合并同一题各个时间点重复的提醒。"""
    zh = page.zh
    warnings: dict[WarningCode, list[int]] = defaultdict(list)
    for i, p in enumerate(result.timepoints):
        for code in p.warnings:
            warnings[code].append(i)
    if warnings:
        page.add()
        page.add("提醒" if zh else "Notes", bold=True)
        for code, indices in warnings.items():
            when = _when(page, result.timepoints, indices)
            page.add("  ".join(filter(None, [when, wording.warning(code, zh)])), indent=2)


def footer(page: Page, result: Result | StudyResult) -> None:
    """整份成绩只打印一次复现参数和文件名，条件对照没有逐组数据。"""
    zh = page.zh
    page.add()
    if isinstance(result, StudyResult) and not any(q.result for q in result.questions):
        page.add(
            "各条件的克隆数和误差范围见结果文件。"
            if zh
            else "See the result file for clone counts and intervals."
        )
    else:
        page.add(
            "完整分数、误差范围和逐组明细见结果文件。"
            if zh
            else "See the result files for all scores, intervals and individual groups."
        )
    version = page.clean(result.software["splitfate"])
    seed, draws = page.clean(result.settings["seed"]), page.clean(result.settings["draws"])
    settings = f"种子 {seed}  抽样 {draws} 次" if zh else f"seed {seed}  {draws} resamples"
    files = "result.json  groups.csv"
    if isinstance(result, StudyResult):
        groups = [f"groups-{page.clean(q.key)}.csv" for q in result.questions if q.result]
        files = "  ".join(["study.json", *groups])
    footer = f"splitfate {version}  {settings}  {files}"
    if _columns(footer) > page.width:
        short = f"种子{seed} 抽样{draws}次" if zh else f"seed {seed} {draws} draws"
        footer = f"splitfate {version} {short} " + " ".join(files.split())
    page.add(footer)


def question(page: Page, result: Result, *, study: bool) -> dict[str, str]:
    """先画上限和成绩条，再解释差距与训练量。后续分层与对照沿用同一份答卷简称。"""
    times = result.timepoints
    first = times[0]
    names = page.names(first.entries, max(9, min(20, page.width // 5)))
    _header(page, result, study)
    if len(times) == 1:
        _single(page, first, names, study)
        if errors := first.typical_errors:
            unit = result.bench.unit
            items = wording.errors(
                errors.mean_guess,
                ((names[k], e.typical_error) for k, e in first.entries.items()),
                errors.full_start,
                page.zh,
            )
            shown = page.clean(unit) if unit and (not page.ascii or unit.isascii()) else None
            label = wording.error_label(shown, page.zh)
            page.add()
            page.items(label + "  ", items, "，" if page.zh else ", ")
            page.add(wording.text(wording.ERROR_GUIDE, page.zh), indent=2)
    else:
        _timeline(page, times, names)
        page.add("横条表示起点上限。" if page.zh else "Each bar shows the ceiling.")
        page.add()
    if not page.ascii and (names or len(times) > 1):
        page.add(
            "├ ┤ 标出 95% 误差范围，重合时画成 │。"
            if page.zh
            else "├ and ┤ mark the 95% interval. Overlapping ends appear as │.",
            style="2",
        )
    if not study:
        page.add(wording.scale(not first.classes, page.zh))
        page.add(wording.text(wording.INTERVAL, page.zh), style="2")
    if "walk_fit" in first.entries and first.entries["walk_fit"].source == "walk":
        page.add(wording.text(wording.WALK, page.zh))
    if any(e.source in ("walk", "fates") for e in first.entries.values()):
        page.add(wording.text(wording.LATE_CELLS, page.zh))
    fates = [names[k] for k, e in first.entries.items() if e.source == "fates"]
    if fates:
        page.add(", ".join(fates) + "  " + wording.text(wording.FATES, page.zh))
    external = [names[k] for k, entry in first.entries.items() if entry.source == "predictions"]
    if external:
        label = "预测表（训练过程未核验）  " if page.zh else "From tables (training unverified)  "
        listed = ("、" if page.zh else ", ").join(external)
        # 预测表排在模型之后。名字列不下时，区分全部交表和只有末尾几份交表。
        if _columns(label + listed) > min(page.width, 88):
            if len(external) == len(names):
                listed = f"全部 {len(external)} 份" if page.zh else f"all {len(external)} entries"
            elif external == list(names.values())[-len(external) :]:
                listed = f"最后 {len(external)} 份" if page.zh else f"last {len(external)} entries"
        page.add(label + listed)
    tol = wording.ZERO_TOLERANCE
    if any(p.ceiling.estimate < -tol for p in times):
        page.add(wording.text(wording.NEGATIVE, page.zh))
    if any(
        not -tol <= p.ceiling.estimate <= 1 + tol
        or any(not -tol <= e.score.estimate <= p.ceiling.estimate + tol for e in p.entries.values())
        for p in times
    ):
        page.add(
            "图形只画 0 到 100 分，完整数值见结果文件。"
            if page.zh
            else "Bars are clipped to 0-100. See the result files for full precision."
        )
    if names and not study:
        page.add(wording.text(wording.MISSED, page.zh))
    if len(times) == 1 and not study:
        page.add(wording.text(wording.UNCERTAIN, page.zh))
    if names:
        _conclusions(page, times, names)
    if len(times) == 1:
        _comparison(page, first, names)
    _breakdown(page, times)
    _classes(page, times, names)
    if study and any(
        e.missed.estimate > wording.ZERO_TOLERANCE or e.learning_curve
        for e in first.entries.values()
    ):
        page.add()
        page.add("差距从哪里来" if page.zh else "What explains the gap?", bold=True)
    _gains(page, times, names)
    return names


def render(result: Result, lang: Language, width: int, color: bool) -> str:
    """生成独立试题的成绩单，按输出设备选择颜色和字符集。"""
    page = Page(lang, width, color)
    question(page, result, study=False)
    controls(page, result, study=False)
    notes(page, result)
    footer(page, result)
    return "\n".join(page.lines)
