"""核对结局权重、类别与数值量纲及分支精度。"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from splitfate.data.config import load_bench
from splitfate.data.tables import read_exams
from splitfate.errors import InputError
from tests.data.table_samples import (
    BENCH_CONFIG,
    OUTCOME_HEADER,
    PAIRED_ROWS,
    TableColumns,
    check_error,
    check_line,
    compare_exams,
    sample_bench,
    write_table,
)


def test_weighted_proportions() -> None:
    """同一分支按权重汇总到类别，不按记录数或组内其他分支的总量分配。"""
    data: TableColumns = {
        "group": list("aaaabb"),
        "branch": [1, 1, 1, 2, 1, 2],
        "outcome": list("aababa"),
        "weight": [1, 2, 6, 1, 1, 1],
    }
    (exam,), _ = read_exams(sample_bench(data), {})
    assert exam.records is None
    np.testing.assert_allclose(exam.branches[0], [[1 / 3, 2 / 3], [1.0, 0.0]])


@pytest.mark.parametrize(
    "text,line,column,reason",
    [
        ("", None, "group", "为空"),
        (OUTCOME_HEADER, None, "group", "没有数据"),
        ("group,outcome\n1,a\n", 1, "branch", "缺少"),
        ("group,branch\n1,A\n", 1, "outcome", "缺少"),
        ("group,branch,outcome,group\n1,A,a,2\n", 1, "group", "重复"),
        (OUTCOME_HEADER + "1,A\n", 2, "表头", "列数"),
        (OUTCOME_HEADER + "1,A,a,b\n", 2, "表头", "列数"),
        (OUTCOME_HEADER + '1,A,"a\n', 2, "CSV", "引号"),
        (OUTCOME_HEADER + ",A,a\n", 2, "group", "为空"),
        (OUTCOME_HEADER + "1,,a\n", 2, "branch", "为空"),
        (OUTCOME_HEADER + "\r\n01,A,\n", 3, "outcome", "为空"),
        (OUTCOME_HEADER + '1,A,"类\n别"\n2,B,\n', 3, "outcome", "为空"),
        (OUTCOME_HEADER + " 01,A,a\n", 2, "group", "空格"),
        (OUTCOME_HEADER + "01 ,A,a\n", 2, "group", "空格"),
        ("group,branch,outcome,weight\n1,A,a,0\n", 2, "weight", "正数"),
        ("group,branch,outcome,weight\n1,A,a,-2\n", 2, "weight", "正数"),
        ("group,branch,outcome,weight\n1,A,a,NaN\n", 2, "weight", "有限"),
        ("group,branch,outcome,weight\n1,A,a,inf\n", 2, "weight", "有限"),
        ("group,branch,outcome,time\n1,A,a,-inf\n", 2, "time", "有限"),
        (
            OUTCOME_HEADER + "1,A,a\n1,A,b\n2,A,a\n2,B,b\n",
            None,
            "branch",
            "没有重复就算不出起点上限",
        ),
    ],
)
def test_outcome_errors(
    tmp_path: Path, text: str, line: int | None, column: str, reason: str
) -> None:
    """损坏的结局表、无效数值和成对组不足都要能从报错找到原文件和位置。"""
    with pytest.raises(InputError) as error:
        read_exams(sample_bench(write_table(tmp_path, text)), {})
    check_error(error, "data.csv", column, reason)
    check_line(str(error.value), line)


def test_variation_only_in_graded_groups(tmp_path: Path) -> None:
    """其他时间、单分支和没有观测的成对组都有 b，也不能给时间 2 的评估组带来变异。"""
    text = "group,branch,outcome,time\n1,A,a,1\n1,B,a,1\n2,A,b,1\n2,B,b,1\n"
    text += "1,A,a,2\n1,B,a,2\n2,A,a,2\n2,B,a,2\n3,A,b,2\n4,A,b,2\n4,B,b,2\n"
    with pytest.raises(InputError) as error:
        read_exams(
            sample_bench(write_table(tmp_path, text), {"group": [1, 2, 3], "x": [1, 1, 1]}), {}
        )
    check_error(error, "data.csv", "outcome", "时间点 2", "没有变异可以计分")
    assert "第 6 行" not in str(error.value)


def test_stable_weight_sum() -> None:
    """先加大权重再逐笔加小权重会丢精度，反转记录后仍应得到相同的分支比例。"""
    data: TableColumns = {
        "group": [1] * 5 + [2, 2],
        "branch": [1, 1, 1, 1, 2, 1, 2],
        "outcome": list("aaababb"),
        "weight": [1e12, 1, 1, 1e12, 1, 1, 1],
    }
    (original,), _ = read_exams(sample_bench(data), {})
    (reversed_exam,), _ = read_exams(sample_bench({k: v[::-1] for k, v in data.items()}), {})
    compare_exams(original, reversed_exam)
    assert original.branches[0][0, 0] > original.branches[0][0, 1]


@pytest.mark.parametrize("weight", ["3e-324", "1e-101", "1e101", "1e308"])
def test_weight_magnitude(tmp_path: Path, weight: str) -> None:
    """即使同支权重完全一样，也要在换单位丢失精度前拦下过小或过大的值。"""
    data = "group,branch,outcome,weight\n" + "".join(
        f"{row},{weight}\n" for row in PAIRED_ROWS.splitlines()
    )
    with pytest.raises(InputError) as error:
        read_exams(sample_bench(write_table(tmp_path, data)), {})
    check_error(error, "data.csv", "第 2 行", "weight", "1e-100", "1e100")


@pytest.mark.parametrize(("a", "b"), [(1e100, 1e-100), (1e-13, 1), (1, 1e12 + 1100)])
def test_extreme_weights(tmp_path: Path, a: float, b: float) -> None:
    """同一分支跨类别比较极值，指出首次超出比值上限的行。"""
    data = f"group,branch,outcome,weight\n1,A,a,{a}\n1,B,a,1\n2,A,b,1\n2,B,b,1\n1,A,b,{b}\n"
    with pytest.raises(InputError) as error:
        read_exams(sample_bench(write_table(tmp_path, data)), {})
    check_error(error, "data.csv", "第 6 行", "weight", "1e12")


@pytest.mark.parametrize(("small", "large"), [(1, 1e12), (1e-16, 1e-4), (1, 1e12 + 999)])
def test_weight_limit_applies_only_within_a_branch(small: float, large: float) -> None:
    """单支内的比值允许 1e-9 的相对误差，分支间各自允许取到绝对范围的两个端点。"""
    data = {
        "group": list("aaabb"),
        "branch": list("AABAB"),
        "outcome": list("ababb"),
        "weight": [small, large, 1e-100, 1e100, 1],
    }
    (exam,), _ = read_exams(sample_bench(data), {})
    assert exam.branches[0][0, 0] == pytest.approx(small / (large + small), rel=1e-14, abs=0)


def test_numeric_weights_and_alignment() -> None:
    """权重只影响所在分支。只有单分支的第三组不计分，预测应留空，重复值仍计作多条记录。"""
    outcomes = {
        "group": list("aaabbbc"),
        "branch": list("AABABBA"),
        "value": [10, 14, 0, -2, 6, 6, 1],
        "weight": [1, 3, 1, 1, 1, 1, 1],
        "outcom": [0] * 7,
    }
    table = {"group": list("bca"), "value": [-1e8, 1e100, 1e8]}
    (exam,), _ = read_exams(sample_bench(outcomes), {"预测": table})
    assert not exam.classes and exam.records is None
    np.testing.assert_array_equal(exam.branches[0], [13, 0])
    np.testing.assert_array_equal(exam.spreads[0], [3, 0])
    np.testing.assert_array_equal(exam.spreads[1], [0, 0])
    np.testing.assert_array_equal(exam.predictions["预测"], [1e8, -1e8, np.nan])
    assert exam.ignored_predictions == {"预测": 1}
    outcomes.pop("weight")
    (plain,), _ = read_exams(sample_bench(outcomes), {})
    np.testing.assert_array_equal(plain.records[1], [1, 2])
    np.testing.assert_array_equal(plain.spreads[0], [4, 0])


@pytest.mark.parametrize("bad", ["inf", "NaN", "-1.01e100", "1.01e100", ""])
@pytest.mark.parametrize("forecast", [True, False])
def test_invalid_values(tmp_path: Path, bad: str, forecast: bool) -> None:
    """数值结局和预测都拒绝缺值、非有限值和越界值，并标明行列位置。"""
    valid = {"group": list("aabb"), "branch": list("ABAB"), "value": [1, 2, 3, 4]}
    if forecast:
        bench = sample_bench(valid)
        answers = {"预测": write_table(tmp_path, f"group,value\na,0\nb,{bad}\n")}
    else:
        bench = sample_bench(write_table(tmp_path, f"group,branch,value\na,A,1\na,B,{bad}\n"))
        answers = {}
    with pytest.raises(InputError) as error:
        read_exams(bench, answers)
    check_error(error, "data.csv", "第 3 行", "value", "1e100" if "100" in bad else "有限")


def test_numeric_headers_and_units(tmp_path: Path) -> None:
    """同一张表不能混用题型。已有结局列时，另一种题型的近似拼写不应误报。"""
    values = {"group": list("aabb"), "branch": list("ABAB"), "value": [1, 2, 3, 4]}
    categorical = {"group": list("aabb"), "branch": list("ABAB"), "outcome": list("0011")}
    with pytest.raises(InputError) as error:
        read_exams(sample_bench({**values, **categorical}), {})
    check_error(error, "outcome", "value", "同时")
    with pytest.raises(InputError, match="vlaue.*value"):
        read_exams(sample_bench(write_table(tmp_path, "group,branch,vlaue\na,A,3\n")), {})
    read_exams(
        sample_bench({**categorical, "vlaue": [0] * 4}, {"group": list("ab"), "value": [0, 1]}), {}
    )
    with pytest.raises(InputError, match="unit"):
        read_exams(replace(sample_bench(categorical), unit="米"), {})
    with pytest.raises(InputError, match="unit"):
        load_bench(write_table(tmp_path, BENCH_CONFIG + '\nunit = ""\n', "bench.toml"))
    for column in ["value", "Va lue"]:
        with pytest.raises(InputError, match=column):
            read_exams(sample_bench(values, {"group": list("ab"), column: [0, 1]}), {})
    for columns in ["other", "value,x", "vlaue"]:
        fields = ",".join("1" for _ in columns.split(","))
        path = write_table(tmp_path, f"group,{columns}\na,{fields}\n")
        with pytest.raises(InputError) as error:
            read_exams(sample_bench(values), {"预测": path})
        check_error(error, "data.csv", "第 1 行", "value", columns.split(",")[-1])


def test_numeric_constant_at_one_time() -> None:
    """只看评估组的记录。缺观测组有变化也不能救活这个时刻，分支内有变化却足以判卷。"""
    data = {
        "group": list("aabbcc") * 2,
        "branch": list("AB" * 6),
        "value": [1, 2, 3, 4, 5, 6, 1, 1, 1, 1, 1, 2],
        "time": [0] * 6 + [2] * 6,
    }
    obs = {"group": ["a", "b"], "x": [1, 2]}
    with pytest.raises(InputError) as error:
        read_exams(sample_bench(data, obs), {})
    check_error(error, "value", "时间点 2", "没有变异")
    data = {
        "group": list("aaaabbbb"),
        "branch": list("AABBAABB"),
        "value": [0, 2] * 4,
    }
    (exam,), _ = read_exams(sample_bench(data), {})
    np.testing.assert_array_equal(exam.branches, np.ones((2, 2)))
    np.testing.assert_array_equal(exam.spreads, np.ones((2, 2)))


def test_tiny_training_values() -> None:
    """线性回归选参数时，极小的验证误差平方后会变成零。读表时就要拒绝这种单位。"""
    x = np.arange(30)
    table = {"group": x.repeat(2), "branch": list("AB" * 30), "value": x.repeat(2) * 1e-200}
    with pytest.raises(InputError) as error:
        read_exams(sample_bench(table, {"group": x, "x": x}), {})
    check_error(error, "value", "单位", "unit")


@pytest.mark.parametrize(
    ("offset", "step", "advice"),
    [(2**52, 1, "减去"), (1e6, 2**-33, "减去"), (0, 2**-600, "单位"), (0, 1e-200, "单位")],
)
def test_numeric_branch_precision(offset: float, step: float, advice: str) -> None:
    """大平移会抹掉分支平均里的半格差别，极小单位会把分支方差变成零。"""
    table = {
        "group": list("aaabbb"),
        "branch": list("AABAAB"),
        "value": [offset + step * x for x in (0, 1, 0, 2, 3, 2)],
    }
    with pytest.raises(InputError) as error:
        read_exams(
            sample_bench(table),
            {"预测": {"group": ["a", "b"], "value": [offset, offset + 2 * step]}},
        )
    check_error(error, "value", advice, "subtract" if advice == "减去" else "unit")


def test_tiny_branch_difference() -> None:
    """所有组的分支差异都相同，不能让它在置换检验中因平方而消失。"""
    table = {
        "group": np.arange(60).repeat(2),
        "branch": list("AB" * 60),
        "value": [0, 1e-200] * 60,
    }
    with pytest.raises(InputError, match="单位"):
        read_exams(sample_bench(table), {})


def test_numeric_scale_uses_graded_records_at_each_time() -> None:
    """第二个时刻只有低权重记录不同。缺观测组和其他时刻的变异不能掩盖这一点。"""
    table = {
        "group": list("aaabbcc") * 2,
        "branch": list("AABABAB") * 2,
        "value": [0, 1, 0, 1, 1, 0, 1, 0, 1e-44, 0, 0, 0, 0, 1],
        "time": [1] * 7 + [2] * 7,
        "weight": [1e12, 1, 1, 1, 1, 1, 1] * 2,
    }
    with pytest.raises(InputError) as error:
        read_exams(sample_bench(table, {"group": ["a", "b"], "x": [0, 1]}), {})
    check_error(error, "value", "时间点 2", "单位", "time 2")


def test_numeric_mean_with_cancellation() -> None:
    """正负两条大记录恰好相抵时，分支平均仍要保留中间那条小记录。"""
    table = {
        "group": list("aaaabb"),
        "branch": list("AAABAB"),
        "value": [-1e100, 1, 1e100, 0, 1, 2],
    }
    (exam,), _ = read_exams(sample_bench(table), {})
    assert exam.branches[0][0] == 1 / 3
    assert exam.spreads[0][0] == pytest.approx(2e200 / 3)


def test_prediction_limit_by_time_and_row(tmp_path: Path) -> None:
    """第一时刻的预测恰好踩线。第二时刻的变化幅度减半，同样的预测超界，要指明原表行号。"""
    data = {
        "group": list("aabb" * 2),
        "branch": list("ABAB" * 2),
        "time": [1] * 4 + [2] * 4,
        "value": [0, 0, 2, 2, 0, 0, 1, 1],
    }
    path = write_table(tmp_path, "group,time,value\na,1,1e9\nb,1,0\na,2,1e9\nb,2,0\n", "pred.csv")
    with pytest.raises(InputError) as error:
        read_exams(sample_bench(data), {"试算": path})
    check_error(error, "pred.csv", "第 4 行", "时间点 2", "value", "减去", "subtract")


def test_training_limit_checks_each_raw_record(tmp_path: Path) -> None:
    """训练专用组有两个相抵的大数，须按原始记录检查。去掉该组观测后，它不再参加计算。"""
    path = write_table(
        tmp_path, "group,branch,value\na,A,0\na,B,0\nb,A,2\nb,B,2\nc,A,1e16\nc,A,-1e16\n"
    )
    with pytest.raises(InputError) as error:
        read_exams(sample_bench(path, {"group": list("abc"), "x": [0] * 3}), {})
    check_error(error, "data.csv", "第 6 行", "value", "减去")
    read_exams(sample_bench(path, {"group": list("ab"), "x": [0] * 2}), {})
