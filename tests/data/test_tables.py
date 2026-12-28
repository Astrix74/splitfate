"""从配置、文件和内存三条路径核对试卷内容，逐项检查输入错误是否指向用户能修改的位置。"""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from splitfate.data.config import load_bench
from splitfate.data.tables import read_exams
from splitfate.errors import InputError
from splitfate.types import InputFile
from tests.data.paths import HAND, QUICKSTART
from tests.data.table_samples import (
    OUTCOME_HEADER,
    PAIRED_ROWS,
    TableColumns,
    check_error,
    check_line,
    compare_exams,
    sample_bench,
    write_table,
)


def test_hand() -> None:
    """无观测表时全部成对组参与评估，四组手算表应逐分支对应两类独热向量。"""
    bench = load_bench(str(HAND / "bench.toml"))
    assert (bench.seed, bench.folds, bench.repeats) == (0, 5, 5)
    assert bench.observations is None
    (exam,), _ = read_exams(bench, {"各半": str(HAND / "predictions.csv")})
    assert exam.time is None and exam.classes == ("a", "b")
    assert exam.groups == ("1", "2", "3", "4")
    assert exam.branch_names == (("A", "B"),) * 4
    assert exam.rows.shape == (0,) and exam.rows.dtype.kind == "i"
    assert exam.features.shape == (0, 0)
    assert exam.graded.dtype == np.bool_ and exam.graded.all()
    a, b = [1, 0], [0, 1]
    expected = [[a, a], [a, a], [b, b], [a, b]]
    np.testing.assert_array_equal(exam.branches, expected)
    np.testing.assert_array_equal(exam.records, expected)
    np.testing.assert_array_equal(exam.predictions["各半"], np.full((4, 2), 0.5))


def test_quickstart_and_inputs() -> None:
    """抽查随机模拟的第一组，核对三个文件的实际字节、行数和稳定次序。"""
    bench = load_bench(QUICKSTART / "bench.toml")
    assert (bench.folds, bench.repeats, bench.license) == (5, 5, "Apache-2.0")
    assert bench.observations == QUICKSTART / "observations.csv"
    (exam,), files = read_exams(bench, {"只看表达": QUICKSTART / "predictions.csv"})
    assert len(exam.groups) == 115 and exam.graded.sum() == 89
    assert exam.groups[0] == "g0001"
    assert exam.records is not None
    np.testing.assert_array_equal(exam.records[0], [[0, 0, 2], [0, 0, 1]])
    np.testing.assert_array_equal(exam.branches[0], [[0, 0, 1], [0, 0, 1]])
    np.testing.assert_array_equal(exam.features[0, :2], [0.1257302165031433, -0.011515077203512192])
    np.testing.assert_array_equal(
        exam.predictions["只看表达"][0], [0.398350673, 0.212444680, 0.389204647]
    )
    assert files == tuple(
        InputFile(name, sha256((QUICKSTART / name).read_bytes()).hexdigest(), n)
        for name, n in [("outcomes.csv", 425), ("observations.csv", 252), ("predictions.csv", 89)]
    )


def test_times_weights_and_order() -> None:
    """各时刻共享类别和观测，分别选择评估组。任一权重不是 1 时，整张表都不再做计数拆分。"""
    outcomes: TableColumns = {
        "group": list("aabbaaacc"),
        "branch": list("212111212"),
        "outcome": list("xxxyyyzzz"),
        "time": [10] * 4 + [-2] * 5,
        "weight": [1] * 4 + [1e100, 1e100, 1, 1, 1],
    }
    features: TableColumns = {"group": list("cba"), "x": [3, 2, 1]}
    answers: TableColumns = {
        "time": [10, -2, 10, -2, 10],
        "group": list("baacc"),
        "x": [0, 0, 1, 0, 0],
        "y": [0, 1, 0, 0, 0],
        "z": [1, 0, 0, 1, 1],
    }
    (early, late), _ = read_exams(sample_bench(outcomes, features), {"预测": answers})
    assert (early.time, late.time) == (-2, 10)
    assert early.groups == ("a", "c") and late.groups == ("a", "b")
    assert early.classes == late.classes == ("x", "y", "z")
    assert early.records is late.records is None
    assert early.unmatched_observations == late.unmatched_observations == 1
    assert early.unmatched_observation_examples == ("b",)
    assert late.unmatched_observation_examples == ("c",)
    assert early.ignored_predictions == {"预测": 0} and late.ignored_predictions == {"预测": 1}
    np.testing.assert_array_equal(early.features, [[1], [3]])
    np.testing.assert_array_equal(late.features, [[1], [2]])
    np.testing.assert_array_equal(early.branches[0], [[0, 1, 0], [0, 0, 1]])
    np.testing.assert_array_equal(early.predictions["预测"], [[0, 1, 0], [0, 0, 1]])
    np.testing.assert_array_equal(late.predictions["预测"], [[1, 0, 0], [0, 0, 1]])
    shuffled, _ = read_exams(
        sample_bench(
            {k: v[::-1] for k, v in outcomes.items()}, {k: v[::-1] for k, v in features.items()}
        ),
        {"预测": {k: v[::-1] for k, v in answers.items()}},
    )
    compare_exams(shuffled[0], early)
    compare_exams(shuffled[1], late)


@pytest.mark.parametrize(
    "text,line,column,reason",
    [
        ("x\n1", 1, "group", "缺少"),
        ("group\n1", 1, "group", "至少一列"),
        ("group,time,x\n1,0,1", 1, "time", "删除"),
        ("group,x\n1,0\n,1", 3, "group", "为空"),
        ("group,x\n1,0\n2,inf", 3, "x", "有限"),
        ("group,x\n1,NaN", 2, "x", "有限"),
        ("group,x\n1,hello", 2, "x", "有限"),
        ("group,x\n1,1\n1,2\n9,3", None, "group", "成对组里有观测的太少"),
    ],
)
def test_observation_errors(
    tmp_path: Path, text: str, line: int | None, column: str, reason: str
) -> None:
    """观测缺失看的是成对组数量，多行观测和无结局组不能凑足评估组数。"""
    with pytest.raises(InputError) as error:
        read_exams(sample_bench(HAND / "outcomes.csv", write_table(tmp_path, text)), {})
    check_error(error, "data.csv", column, reason)
    check_line(str(error.value), line)


@pytest.mark.parametrize(
    "text,line,column,reason",
    [
        ("a,b\n0.5,0.5", 1, "group", "缺少"),
        ("group,a\n1,1", 1, "b", "类别"),
        ("group,a,b,c\n1,1,0,0", 1, "c", "类别"),
        ("group,a,b\n1,1,0\n1,0,1", 3, "group", "重复"),
        ("group,a,b\n,1,0", 2, "group", "为空"),
        ("group,a,b\n1,1.1,-0.1", 2, "b", "为负"),
        ("group,a,b\n1,nan,1", 2, "a", "有限"),
        ("group,a,b\n1,1,0.0000011", 2, "a、b", "概率和"),
        ("group,a,b\n1,0.9,0.0999989", 2, "a、b", "概率和"),
        ("group,a,b\n1,1e308,1e308", 2, "a、b", "概率和"),
    ],
)
def test_prediction_errors(
    tmp_path: Path, text: str, line: int | None, column: str, reason: str
) -> None:
    """答卷的列必须与类别完全对应，每组只交一行非负、有限且总和合格的概率。"""
    with pytest.raises(InputError) as error:
        read_exams(load_bench(HAND / "bench.toml"), {"外部": write_table(tmp_path, text)})
    check_error(error, "data.csv", column, reason)
    check_line(str(error.value), line)


def test_probability_tolerance(tmp_path: Path) -> None:
    """误差恰好等于容差时两端都可接受，读表不改写提交的概率。"""
    pred: TableColumns = {"group": ["1", "01"], "a": [0, 1], "b": [0.999999, 0.000001]}
    (exam,), _ = read_exams(
        sample_bench(write_table(tmp_path, OUTCOME_HEADER + PAIRED_ROWS)), {"外部": pred}
    )
    np.testing.assert_array_equal(exam.predictions["外部"], [[1, 0.000001], [0, 0.999999]])


def test_missing_groups_preview(tmp_path: Path) -> None:
    """缺八十九组时总数不能被截断，预览只列按组编号排序后的前五项。"""
    pred = write_table(tmp_path, "group,A,B,C\noutside,1,0,0\n")
    with pytest.raises(InputError) as error:
        read_exams(load_bench(QUICKSTART / "bench.toml"), {"答卷": pred})
    check_error(
        error,
        "data.csv",
        "group",
        "缺少 89 个评估组",
        "g0001、g0002、g0003、g0004、g0005",
    )
    assert "g0006" not in str(error.value)


@pytest.mark.parametrize(
    "text,line,column,reason",
    [
        ("group,a,b\n1,1,0", 1, "time", "多个时间点"),
        ("group,a,b,time\n1,1,0,9", 2, "time", "不存在"),
        ("group,a,b,time\n1,1,0,NaN", 2, "time", "有限"),
        ("group,a,b,time\n1,1,0,1\n1,0,1,1.0", 3, "group", "重复"),
        ("group,a,b,time\n1,1,0,1\n2,0,1,1", None, "group", "时间点 2.0，group 列缺少 2 个评估组"),
    ],
)
def test_prediction_time_errors(
    tmp_path: Path, text: str, line: int | None, column: str, reason: str
) -> None:
    """答卷必须分时刻覆盖各自的评估组，写法不同的同一数值仍算一个时刻。"""
    data: TableColumns = {
        "group": list("1122") * 2,
        "branch": list("ABAB") * 2,
        "outcome": list("aabb") * 2,
        "time": [1] * 4 + [2] * 4,
    }
    with pytest.raises(InputError) as error:
        read_exams(sample_bench(data), {"答卷": write_table(tmp_path, text)})
    check_error(error, "data.csv", column, reason)
    check_line(str(error.value), line)


def test_probability_column_named_time() -> None:
    """单时刻答卷可以省略时刻，若有名为 time 的类别，该列唯一的含义是概率。"""
    outcomes: TableColumns = {
        "group": [1, 1, 2, 2],
        "branch": [1, 2, 1, 2],
        "outcome": ["a", "a", "time", "time"],
        "time": [4] * 4,
    }
    answers = {"group": [2, 1], "time": [1, 0], "a": [0, 1]}
    (exam,), _ = read_exams(sample_bench(outcomes), {"外部": answers})
    assert exam.time == 4 and exam.classes == ("a", "time")
    np.testing.assert_array_equal(exam.predictions["外部"], [[1, 0], [0, 1]])


def test_conflicting_label() -> None:
    """类别和组编号同名时，指出应修改两张表的类别名。"""
    data: TableColumns = {
        "group": [1, 1, 2, 2],
        "branch": [1, 2, 1, 2],
        "outcome": ["a", "group"] * 2,
    }
    with pytest.raises(InputError) as error:
        read_exams(sample_bench(data), {"外部": {"group": [1, 2], "a": [0, 1]}})
    check_error(error, "内存预测表「外部」", "group", "重名", "更改类别名")
