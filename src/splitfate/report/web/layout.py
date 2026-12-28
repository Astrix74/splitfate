"""用 time_title、estimate 和 table 排版网页各节的时间、区间和表格，输入文字由各节转义。"""

from collections.abc import Sequence
from html import escape

from ...types import Interval, TimeResult, time_label
from ..wording import points, span


def estimate(value: Interval) -> str:
    """把估计值及其误差范围放在一起，以便表格换行时也能找到对应的数字。"""
    return f"{points(value.estimate)} <small>{span(value.low, value.high)}</small>"


def time_title(point: TimeResult, zh: bool) -> str:
    """时间点用原表的数值表示，不假设天、秒等时间单位。"""
    assert point.time is not None
    return ("时刻 " if zh else "Time ") + time_label(point.time)


def table(headers: tuple[str, ...], rows: Sequence[tuple[str, ...]]) -> str:
    """给已转义的内容加上行列标题，让读屏软件能对应每个数字和它的含义。"""
    columns = "".join(f'<th scope="col">{label}</th>' for label in headers)
    body = "".join(
        f'<tr><th scope="row">{name}</th>'
        + "".join(
            f'<td data-label="{escape(header)}">{cell}</td>'
            for header, cell in zip(headers[1:], cells, strict=True)
        )
        + "</tr>"
        for name, *cells in rows
    )
    table = '<table class="wide">' if len(headers) > 3 else "<table>"
    return f"{table}<thead><tr>{columns}</tr></thead><tbody>{body}</tbody></table>"
