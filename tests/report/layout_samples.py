"""计算终端示例的显示宽度，提取得分条，并生成多答卷成绩。"""

import re
from dataclasses import replace
from unicodedata import category, east_asian_width

from splitfate.types import Result
from tests.data.samples import multi_result

# 只认可基本色、粗体和重置。其他转义序列即使在彩色模式下也必须被发现。
STYLE_PATTERN = re.compile(r"\x1b\[(?:0|1|2|3[0-7])m")
BAR_PATTERN = re.compile(r"[█▒·▏▎▍▌▋▊▉├┤│]{5,}")


def display_width(text: str) -> int:
    """独立按显示单元计数，检查英文、中文和带组合附标的名称是否在同一列结束。"""
    return (
        len(text)
        + sum(east_asian_width(c) in {"W", "F"} for c in text)
        - sum(category(c) in {"Mn", "Me"} for c in text)
    )


def score_bars(text: str) -> list[str]:
    """只挑出连续的成绩条，排除条下的单字符图例。"""
    return [line for line in text.splitlines() if BAR_PATTERN.search(line)]


def eleven_entries() -> Result:
    """按十一时刻、四份答卷构造两段相同结论，中间有一个不同的时刻，避免跨段误并。"""
    result = multi_result()
    times = []
    for i in range(11):
        p = result.timepoints[int(i == 5)]
        entries = {
            key: replace(e, learning_curve=None)
            for key, e in {**p.entries, "观察者": p.entries["forest"]}.items()
        }
        times.append(
            replace(
                p,
                time=i * 1.5,
                entries=entries,
                undecided_parts=None,
                warnings=("few_replicates", "branch_order_suspect"),
            )
        )
    return replace(result, timepoints=tuple(times))
