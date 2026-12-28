"""核对结论的优先顺序和判零边界。"""

import pytest

from splitfate import Interval
from splitfate.scoring.rules import classify_score


@pytest.mark.parametrize(
    ("lower", "missed", "expected"),
    [
        (-0.2, Interval(-0.31, -0.5, -0.1, 0.1), "above_ceiling"),
        (0, Interval(0.4, 0.1, 0.7, 0.15), "no_evidence"),
        (0.1, Interval(0.4, 0.1, 0.7, 0.15), "room_to_improve"),
        (0.1, Interval(0.2, 0.0, 0.4, 0.1), "near_ceiling"),
        # 刚好三个标准误不触发报警，使用二进制可精确表示的数检验边界。
        (0.1, Interval(-0.375, -0.6, -0.1, 0.125), "near_ceiling"),
        (1e-9, Interval(-1e-9, -1e-9, -1e-9, 0), "no_evidence"),
        (2e-9, Interval(1e-9, 1e-9, 1e-9, 0), "near_ceiling"),
        (2e-9, Interval(2e-9, 2e-9, 2e-9, 0), "room_to_improve"),
        (0, Interval(-2e-9, -2e-9, -2e-9, 0), "above_ceiling"),
    ],
)
def test_conclusion_priority(lower: float, missed: Interval, expected: str) -> None:
    """逐条检查 docs/specs/grading.md，特别是上限接近零也应优先发现泄漏。"""
    assert classify_score(Interval(0.3, lower, 0.6, 0.15), missed) == expected
