"""从内存和文件核对列名、输入格式和拼写。"""

from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from splitfate.data.tables import read_exam
from splitfate.errors import InputError
from splitfate.types import InputFile
from tests.data.paths import HAND
from tests.data.samples import example_exam
from tests.data.table_samples import (
    OUTCOME_HEADER,
    PAIRED_ROWS,
    TableColumns,
    check_error,
    compare_exams,
    sample_bench,
    write_table,
)


class _Frame:
    """只提供数据框必需的两个接口，每列只能遍历一次。"""

    def __init__(self, **columns: Iterable[object]) -> None:
        """将列转成迭代器，保证读表过程不假设列支持下标。"""
        self.columns = {key: iter(values) for key, values in columns.items()}

    def keys(self) -> Iterable[str]:
        """按传入顺序给出列名。"""
        return self.columns.keys()

    def __getitem__(self, key: str) -> Iterable[object]:
        """按名称给出一整列数据。"""
        return self.columns[key]


def test_example_from_columns() -> None:
    """将固定样例的计数还原成乱序记录，反转观测、答卷行和概率列，读回后仍应逐项相同。"""
    expected = example_exam()
    assert expected.records is not None
    rows = [
        (clone, branch, category)
        for clone, names, counts in zip(
            expected.clones, expected.branch_names, expected.records, strict=True
        )
        for branch, items in zip(names, counts, strict=True)
        for category, n in zip(expected.classes, items, strict=True)
        for _ in range(n)
    ]
    np.random.default_rng(42).shuffle(rows)
    clones, branches, categories = zip(*rows, strict=True)
    bench = sample_bench(
        _Frame(clone=clones, branch=branches, outcome=categories, weight=np.ones(len(rows))),
        {"clone": expected.clones[::-1], "signal": expected.features[::-1, 0]},
    )
    forecast = expected.predictions["按荧光预测"][::-1]
    answers = _Frame(clone=expected.clones[::-1], red=forecast[:, 1], blue=forecast[:, 0])
    exam, files = read_exam(bench, {"按荧光预测": answers})
    assert files == ()
    compare_exams(exam, expected)


def test_mixed_clones_and_csv_dialects(tmp_path: Path) -> None:
    """核对训练用单分支、无观测成对克隆和两类忽略计数，保留前导零并按特征数值排序。"""
    text = OUTCOME_HEADER + PAIRED_ROWS + "\n10,B,c\n2,B,b\n2,A,b\n01,C,a\n"
    path = write_table(tmp_path, "\ufeff" + text.replace("\n", "\r\n"))
    observations: TableColumns = {
        "clone": ["1", "01", "10", "01", "9", "9", "01"],
        "z": [0, 2, 1, 10, 3, 4, 2],
        "a": [0, 9, 5, 1, 4, 5, 3],
    }
    bench = sample_bench(path, observations)
    all_rows: TableColumns = {
        "clone": ["10", "1", "2", "01", "9"],
        "c": [0] * 5,
        "a": [1, 0, 1, 1, 1],
        "b": [0, 1, 0, 0, 0],
    }
    only_graded: TableColumns = {"clone": ["01", "1"], "b": [0, 1], "a": [1, 0], "c": [0, 0]}
    exam, files = read_exam(bench, {"全交": all_rows, "只交评估": only_graded})
    assert files == (InputFile("data.csv", sha256(path.read_bytes()).hexdigest(), 8),)
    assert exam.clones == ("01", "1", "10", "2")
    assert exam.classes == ("a", "b", "c")
    assert exam.branch_names == (("A", "B", "C"), ("A", "B"), ("B",), ("A", "B"))
    np.testing.assert_array_equal(exam.graded, [True, True, False, False])
    np.testing.assert_array_equal(exam.rows, [0, 0, 0, 1, 2])
    np.testing.assert_array_equal(exam.features, [[2, 3], [2, 9], [10, 1], [0, 0], [1, 5]])
    assert exam.unmatched_observations == 1
    assert exam.unobserved_pair_examples == ("2",)
    assert exam.unmatched_observation_examples == ("9",)
    assert tuple(exam.predictions) == ("全交", "只交评估")
    assert exam.ignored_predictions == {"全交": 3, "只交评估": 0}
    for p in exam.predictions.values():
        np.testing.assert_array_equal(p[:2], [[1, 0, 0], [0, 1, 0]])
        assert np.isnan(p[2:]).all()


def test_missing_or_unreadable_file(tmp_path: Path) -> None:
    """读取失败和解码失败也应作为输入问题处理，提示路径或编码的修正方式。"""
    path = tmp_path / "invalid.csv"
    with pytest.raises(InputError) as error:
        read_exam(sample_bench(path), {})
    check_error(error, "invalid.csv", "路径")
    assert "clone" not in str(error.value) and "第 1 行" not in str(error.value)
    path.write_bytes(OUTCOME_HEADER.encode() + b"1,A,\xff")
    with pytest.raises(InputError) as error:
        read_exam(sample_bench(path), {})
    check_error(error, "invalid.csv", "第 2 行", "UTF-8")
    assert "clone" not in str(error.value)


@pytest.mark.parametrize(
    "values,reason",
    [([None, 1], "为空"), ([np.nan, 1], "为空"), (["  ", 1], "为空"), ([1], "长度相同")],
)
def test_memory_errors(values: list[object], reason: str) -> None:
    """内存表的缺失编号不能被转成普通字符串，列长不同时也不能截断其他列。"""
    bench = sample_bench(HAND / "outcomes.csv", _Frame(clone=values, x=[1, 2]))
    with pytest.raises(InputError) as error:
        read_exam(bench, {})
    check_error(error, "内存观测表", f"第 {1 if len(values) == 2 else 2} 条数据", "clone", reason)


@pytest.mark.parametrize("column", ["outcome", "branch", "weight"])
def test_answer_columns_in_observations(tmp_path: Path, column: str) -> None:
    """即便标准答案列数值化后能训练，模型也不应拿到这一列。"""
    observations = {"clone": ["01", "1"], column: [0, 1]}
    with pytest.raises(InputError) as error:
        read_exam(
            sample_bench(write_table(tmp_path, OUTCOME_HEADER + PAIRED_ROWS), observations), {}
        )
    check_error(error, "观测表", column, "答案")


def test_same_data_as_observations(tmp_path: Path) -> None:
    """先检查是否同一张表，符号链接和不同路径写法也不能把结局当观测。"""
    path = write_table(tmp_path, "clone,branch,outcome\na,1,0\na,2,0\nb,1,1\nb,2,1\n")
    alias = tmp_path / "alias.csv"
    alias.symlink_to(path)
    memory = {"clone": list("aabb"), "branch": [1, 2] * 2, "outcome": [0, 0, 1, 1]}
    for bench in (sample_bench(path, str(alias)), sample_bench(memory, memory)):
        with pytest.raises(InputError) as error:
            read_exam(bench, {})
        check_error(error, "同一", "答案", "观测", "结局")


@pytest.mark.parametrize(
    ("column", "typo"),
    [
        ("weight", "Weight"),
        ("weight", "wieght"),
        ("time", "tim"),
        ("time", "ti me"),
        ("clone", "clnoe"),
        ("branch", "bracnch"),
        ("outcome", "outcom"),
    ],
)
def test_reserved_typos(column: str, typo: str) -> None:
    """拼错的必填列应指明疑似原名，拼错的可选列不能静默降级为默认值。"""
    data = {"clone": list("aabb"), "branch": [1, 2] * 2, "outcome": list("xxyy")}
    data[typo] = data.pop(column, [1] * 4)
    with pytest.raises(InputError) as error:
        read_exam(sample_bench(data), {})
    check_error(error, typo, column, "拼写")
    if column == "time":
        check_error(error, "每天各出一道题", "each day")


@pytest.mark.parametrize("feature", ["Outcome", "BrAnch", "WEIGHT", "ti me"])
def test_reserved_feature_names(feature: str) -> None:
    """观测表只拦截大小写或空格不同的保留列名。"""
    observations = {"clone": list("1234"), feature: [1, 2, 3, 4]}
    with pytest.raises(InputError) as error:
        read_exam(sample_bench(HAND / "outcomes.csv", observations), {})
    check_error(error, feature, "拼写")


def test_features_and_classes_can_look_like_reserved_names() -> None:
    """特征 height、类别 Time 及已有 weight 时的附加列不应被误当成拼写错误。"""
    data = {
        "clone": list("aabb"),
        "branch": [1, 2] * 2,
        "outcome": ["Time", "x"] * 2,
        "weight": [1] * 4,
        "Weight": [2] * 4,
        "note": ["info"] * 4,
    }
    observations = {"clone": list("ab"), "height": [42, 43], "timer": [4, 7]}
    predictions = {"clone": list("ab"), "Time": [0.1, 0.2], "x": [0.9, 0.8]}
    exam, _ = read_exam(sample_bench(data, observations), {"预测": predictions})
    assert exam.records is not None and exam.features.shape == (2, 2)


@pytest.mark.parametrize("prediction", [False, True])
def test_numpy_complex_values(prediction: bool) -> None:
    """NumPy 复数在转为 float 前就应被拒绝，不能只留下实部。"""
    x = {"clone": ["1", "3"], "signal": [np.complex64(1 + 2j), 0]}
    p = {"clone": ["1", "2", "3", "4"], "a": [np.complex128(0.5 + 1j)] * 4, "b": [0.5] * 4}
    with pytest.raises(InputError) as error:
        read_exam(
            sample_bench(HAND / "outcomes.csv", None if prediction else x),
            {"模型": p} if prediction else {},
        )
    check_error(error, "a" if prediction else "signal", "实数")


@pytest.mark.parametrize("column", ["height", "tile", "tide", "timy"])
def test_ignore_replaced_letter(column: str) -> None:
    """只替换一个字母常常得到另一个正常单词，不能据此拒绝额外的描述列。"""
    data = {"clone": list("aabb"), "branch": [1, 2] * 2, "outcome": list("xxyy"), column: [1] * 4}
    observations = {"clone": list("ab"), "outocme": [1, 2], "branh": [0, 1]}
    exam, _ = read_exam(sample_bench(data, observations), {})
    assert exam.features.shape == (2, 2)
