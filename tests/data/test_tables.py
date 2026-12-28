"""从配置、文件和内存三条路径核对试卷内容，逐项检查输入错误是否指向用户能修改的位置。"""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from splitfate.data.config import load_bench
from splitfate.data.tables import read_exam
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
    """无观测表时全部成对克隆参与评估，四个克隆手算表应逐分支对应两类独热向量。"""
    bench = load_bench(str(HAND / "bench.toml"))
    assert (bench.seed, bench.folds, bench.repeats) == (0, 5, 5)
    assert bench.observations is None
    exam, _ = read_exam(bench, {"各半": str(HAND / "predictions.csv")})
    assert exam.classes == ("a", "b")
    assert exam.clones == ("1", "2", "3", "4")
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
    """抽查随机模拟的第一个克隆，核对三个文件的实际字节、行数和稳定次序。"""
    bench = load_bench(QUICKSTART / "bench.toml")
    assert (bench.folds, bench.repeats, bench.license) == (5, 5, "Apache-2.0")
    assert bench.observations == QUICKSTART / "observations.csv"
    exam, files = read_exam(bench, {"只看表达": QUICKSTART / "predictions.csv"})
    assert len(exam.clones) == 115 and exam.graded.sum() == 89
    assert exam.clones[0] == "g0001"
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


def test_weights_and_order() -> None:
    """核对权重、缺席类别、额外观测和乱序预测。"""
    outcomes = {
        "clone": list("aaacc"),
        "branch": list("11212"),
        "outcome": list("yyzzx"),
        "weight": [1e100, 1e100, 1, 1, 1],
    }
    features = {"clone": list("cba"), "x": [3, 2, 1]}
    answers = {"clone": list("ca"), "x": [0, 0], "y": [0, 1], "z": [1, 0]}
    exam, _ = read_exam(sample_bench(outcomes, features), {"预测": answers})
    assert exam.clones == ("a", "c") and exam.classes == ("x", "y", "z")
    assert exam.records is None
    assert exam.unmatched_observation_examples == ("b",)
    np.testing.assert_array_equal(exam.features, [[1], [3]])
    np.testing.assert_array_equal(exam.branches[0], [[0, 1, 0], [0, 0, 1]])
    np.testing.assert_array_equal(exam.predictions["预测"], [[0, 1, 0], [0, 0, 1]])
    shuffled, _ = read_exam(
        sample_bench(
            {k: v[::-1] for k, v in outcomes.items()}, {k: v[::-1] for k, v in features.items()}
        ),
        {"预测": {k: v[::-1] for k, v in answers.items()}},
    )
    compare_exams(shuffled, exam)


@pytest.mark.parametrize(
    "text,line,column,reason",
    [
        ("x\n1", 1, "clone", "缺少"),
        ("clone\n1", 1, "clone", "至少一列"),
        ("clone,x\n1,0\n,1", 3, "clone", "为空"),
        ("clone,x\n1,0\n2,inf", 3, "x", "有限"),
        ("clone,x\n1,NaN", 2, "x", "有限"),
        ("clone,x\n1,hello", 2, "x", "有限"),
        ("clone,x\n1,1\n1,2\n9,3", None, "clone", "成对克隆里有观测的太少"),
    ],
)
def test_observation_errors(
    tmp_path: Path, text: str, line: int | None, column: str, reason: str
) -> None:
    """观测缺失看的是成对克隆数量，多行观测和无结局克隆不能凑足评估克隆数。"""
    with pytest.raises(InputError) as error:
        read_exam(sample_bench(HAND / "outcomes.csv", write_table(tmp_path, text)), {})
    check_error(error, "data.csv", column, reason)
    check_line(str(error.value), line)


@pytest.mark.parametrize(
    "text,line,column,reason",
    [
        ("a,b\n0.5,0.5", 1, "clone", "缺少"),
        ("clone,a\n1,1", 1, "b", "类别"),
        ("clone,a,b,c\n1,1,0,0", 1, "c", "类别"),
        ("clone,a,b\n1,1,0\n1,0,1", 3, "clone", "重复"),
        ("clone,a,b\n,1,0", 2, "clone", "为空"),
        ("clone,a,b\n1,1.1,-0.1", 2, "b", "为负"),
        ("clone,a,b\n1,nan,1", 2, "a", "有限"),
        ("clone,a,b\n1,1,0.0000011", 2, "a、b", "概率和"),
        ("clone,a,b\n1,0.9,0.0999989", 2, "a、b", "概率和"),
        ("clone,a,b\n1,1e308,1e308", 2, "a、b", "概率和"),
    ],
)
def test_prediction_errors(
    tmp_path: Path, text: str, line: int | None, column: str, reason: str
) -> None:
    """答卷的列必须与类别完全对应，每个克隆只交一行非负、有限且总和合格的概率。"""
    with pytest.raises(InputError) as error:
        read_exam(load_bench(HAND / "bench.toml"), {"外部": write_table(tmp_path, text)})
    check_error(error, "data.csv", column, reason)
    check_line(str(error.value), line)


def test_probability_tolerance(tmp_path: Path) -> None:
    """误差恰好等于容差时两端都可接受，读表不改写提交的概率。"""
    pred: TableColumns = {"clone": ["1", "01"], "a": [0, 1], "b": [0.999999, 0.000001]}
    exam, _ = read_exam(
        sample_bench(write_table(tmp_path, OUTCOME_HEADER + PAIRED_ROWS)), {"外部": pred}
    )
    np.testing.assert_array_equal(exam.predictions["外部"], [[1, 0.000001], [0, 0.999999]])


def test_missing_clones_preview(tmp_path: Path) -> None:
    """缺八十九个克隆时总数不能被截断，预览只列按克隆编号排序后的前五项。"""
    pred = write_table(tmp_path, "clone,A,B,C\noutside,1,0,0\n")
    with pytest.raises(InputError) as error:
        read_exam(load_bench(QUICKSTART / "bench.toml"), {"答卷": pred})
    check_error(
        error,
        "data.csv",
        "clone",
        "缺少 89 个评估克隆",
        "g0001、g0002、g0003、g0004、g0005",
    )
    assert "g0006" not in str(error.value)


def test_conflicting_label() -> None:
    """类别和克隆编号同名时，指出应修改两张表的类别名。"""
    data: TableColumns = {
        "clone": [1, 1, 2, 2],
        "branch": [1, 2, 1, 2],
        "outcome": ["a", "clone"] * 2,
    }
    with pytest.raises(InputError) as error:
        read_exam(sample_bench(data), {"外部": {"clone": [1, 2], "a": [0, 1]}})
    check_error(error, "内存预测表「外部」", "clone", "重名", "更改类别名")


def test_outcome_time() -> None:
    """同一克隆在不同天的结局不能混在一起。"""
    data = {"clone": list("aabb"), "branch": list("1212"), "outcome": list("xxyy"), "time": [1] * 4}
    with pytest.raises(InputError) as error:
        read_exam(sample_bench(data), {})
    check_error(error, "time", "每天各出一道题", "each day")


def test_observation_time() -> None:
    """不能把采样日当作普通数值特征。"""
    obs = {"clone": [1, 2], "time": [1, 2], "x": [0, 1]}
    with pytest.raises(InputError) as error:
        read_exam(sample_bench(HAND / "outcomes.csv", obs), {})
    check_error(error, "time", "每天各出一道题", "each day")


def test_prediction_time() -> None:
    """即使只交了一天的预测，也要告诉提交人如何拆题。"""
    pred = {"clone": [1, 2, 3, 4], "a": [1] * 4, "b": [0] * 4, "time": [1] * 4}
    with pytest.raises(InputError) as error:
        read_exam(load_bench(HAND / "bench.toml"), {"答卷": pred})
    check_error(error, "time", "每天各出一道题", "each day")


def test_time_before_missing_clone(tmp_path: Path) -> None:
    """旧表可能还缺少克隆编号列。先提示分天出题，避免用户只改列名。"""
    path = tmp_path / "outcomes.csv"
    path.write_text("id,branch,outcome,time\na,1,x,2\n", encoding="utf-8")
    with pytest.raises(InputError) as error:
        read_exam(sample_bench(path), {})
    check_error(error, "time", "每天各出一道题", "each day")
