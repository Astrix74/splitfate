"""用独立计算的抽样结果检查分数及其误差范围。"""

import pytest

from splitfate.types import Interval


def compare_interval(actual: Interval, expected: Interval) -> None:
    """对照独立求出的点估计、两端分位数和同批有效样本的标准误。"""
    assert (actual.estimate, actual.low, actual.high, actual.se) == pytest.approx(
        (expected.estimate, expected.low, expected.high, expected.se), abs=1e-12
    )
