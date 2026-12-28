"""为通用表测试构造试卷，核对内存与文件输入的结果及错误位置。"""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from splitfate.data.config import load_bench
from splitfate.errors import InputError
from splitfate.types import Bench, Exam, Table
from tests.data.paths import HAND

# 一张测试表可以混合字符串列和数值列，行序测试还需要能反转每一列。
type TableColumns = dict[str, Sequence[object]]

BENCH_CONFIG = (HAND / "bench.toml").read_text(encoding="utf-8")
OUTCOME_HEADER = "group,branch,outcome\n"
PAIRED_ROWS = "01,A,a\n01,B,a\n1,A,b\n1,B,b\n"


def sample_bench(outcomes: Table, observations: Table | None = None) -> Bench:
    """让小表与手算试题共用说明，便于一次只改变一种输入条件。"""
    return replace(load_bench(HAND / "bench.toml"), outcomes=outcomes, observations=observations)


def write_table(folder: Path, text: str, name: str = "data.csv") -> Path:
    """原样写入测试指定的字节，避免系统替换换行符。"""
    path = folder / name
    path.write_bytes(text.encode())
    return path


def check_error(error: pytest.ExceptionInfo[InputError], *parts: str) -> None:
    """逐项检查错误中的位置、原因和修改建议，不依赖整句措辞。"""
    assert str(error.value) == error.value.zh + "\n" + error.value.en
    assert error.value.en and "请" not in error.value.en
    for part in (*parts, "请"):
        assert part in str(error.value)


def compare_exams(actual: Exam, expected: Exam) -> None:
    """逐项比较两份试卷，包括变长的分支数组以及评估组以外的空预测。"""
    assert (actual.time, actual.groups, actual.classes) == (
        expected.time,
        expected.groups,
        expected.classes,
    )
    assert actual.branch_names == expected.branch_names
    assert actual.unmatched_observations == expected.unmatched_observations
    assert actual.unobserved_pair_examples == expected.unobserved_pair_examples
    assert actual.unmatched_observation_examples == expected.unmatched_observation_examples
    assert actual.ignored_predictions == expected.ignored_predictions
    assert tuple(actual.predictions) == tuple(expected.predictions)
    for key in expected.predictions:
        np.testing.assert_array_equal(actual.predictions[key], expected.predictions[key])
    for left, right in zip(actual.branches, expected.branches, strict=True):
        np.testing.assert_array_equal(left, right)
    assert (actual.records is None) == (expected.records is None)
    for left, right in zip(actual.records or (), expected.records or (), strict=True):
        np.testing.assert_array_equal(left, right, strict=True)
    np.testing.assert_array_equal(actual.graded, expected.graded, strict=True)
    np.testing.assert_array_equal(actual.rows, expected.rows, strict=True)
    np.testing.assert_array_equal(actual.features, expected.features, strict=True)


def check_line(message: str, line: int | None) -> None:
    """能确定位置的错误应保留行号。整表问题不能让读者误以为某一行有错。"""
    if line is None:
        assert " 行" not in message
    else:
        assert f"第 {line} 行" in message
