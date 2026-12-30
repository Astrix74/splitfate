"""保留输入和预测错误的中英文说明及出错位置。"""

from typing import NamedTuple


class InputError(ValueError):
    """输入有误时同时保留两种说法。Python 调用者看到两句，命令行自行选用其一。"""

    def __init__(self, zh: str, en: str) -> None:
        """把两条原文作为异常参数保留，方便调用者按语言取用。"""
        super().__init__(zh, en)
        self.zh = zh
        self.en = en

    def __str__(self) -> str:
        """调试时两种说法各占一行。"""
        return f"{self.zh}\n{self.en}"


class ScaleError(InputError):
    """数值题的量纲超出可靠范围。可选子集可以单独停止，保留主结果。"""


class Location(NamedTuple):
    """保留实际读到的位置。构造中英文错误时都可以引用同一行、同一张表。"""

    zh: str
    en: str


class PredictionError(ValueError):
    """保留预测输出的错误和行号，答卷名和当前步骤由判卷流程补上。"""

    def __init__(self, zh: str, en: str) -> None:
        """行号从本折交给 predict 的第一条观测开始计数。"""
        self.zh = zh
        self.en = en
        super().__init__(zh, en)
