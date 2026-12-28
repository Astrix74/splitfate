"""计算终端示例的显示宽度，提取得分条，并生成多答卷成绩。"""

import re
from dataclasses import replace
from unicodedata import category, east_asian_width

from splitfate.types import Result
from tests.data.samples import single_result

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
    """扩充答卷，检查窄屏能否列全每份成绩。"""
    result = single_result()
    return replace(result, entries={f"模型{i}": result.entries["forest"] for i in range(11)})
