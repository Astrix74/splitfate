"""从配置、文件和内存三条路径核对试卷内容，逐项检查输入错误是否指向用户能修改的位置。"""

from collections.abc import Iterable, Sequence
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from splitfate.data.config import load_bench
from splitfate.data.tables import read_exams
from splitfate.errors import InputError
from splitfate.types import Bench, Exam, InputFile, Table
from tests.data.samples import example_exam

# 一张测试表可以混合字符串列和数值列，行序测试还需要能反转每一列。
type _Columns = dict[str, Sequence[object]]

_HAND = Path(__file__).parent / "data" / "hand"
_QUICK = Path(__file__).parents[1] / "benches" / "quickstart"
_CONFIG = (_HAND / "bench.toml").read_text(encoding="utf-8")
_HEADER = "group,branch,outcome\n"
_PAIRS = "01,A,a\n01,B,a\n1,A,b\n1,B,b\n"


def _bench(outcomes: Table, observations: Table | None = None) -> Bench:
    """让小表与手算试题共用说明，便于一次只改变一种输入条件。"""
    return replace(load_bench(_HAND / "bench.toml"), outcomes=outcomes, observations=observations)


def _file(folder: Path, text: str, name: str = "data.csv") -> Path:
    """原样写入测试指定的字节，避免系统替换换行符。"""
    path = folder / name
    path.write_bytes(text.encode())
    return path


def _check_error(error: pytest.ExceptionInfo[InputError], *parts: str) -> None:
    """逐项检查错误中的位置、原因和修改建议，不依赖整句措辞。"""
    assert str(error.value) == error.value.zh + "\n" + error.value.en
    assert error.value.en and "请" not in error.value.en
    for part in (*parts, "请"):
        assert part in str(error.value)


def test_hand() -> None:
    """无观测表时全部成对组参与评估，四组手算表应逐分支对应两类独热向量。"""
    bench = load_bench(str(_HAND / "bench.toml"))
    assert (bench.seed, bench.folds, bench.repeats) == (0, 5, 5)
    assert bench.observations is None
    (exam,), _ = read_exams(bench, {"各半": str(_HAND / "predictions.csv")})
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
    bench = load_bench(_QUICK / "bench.toml")
    assert (bench.folds, bench.repeats, bench.license) == (5, 5, "Apache-2.0")
    assert bench.observations == _QUICK / "observations.csv"
    (exam,), files = read_exams(bench, {"只看表达": _QUICK / "predictions.csv"})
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
        InputFile(name, sha256((_QUICK / name).read_bytes()).hexdigest(), n)
        for name, n in [("outcomes.csv", 425), ("observations.csv", 252), ("predictions.csv", 89)]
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


def _compare(actual: Exam, expected: Exam) -> None:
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


def test_example_from_columns() -> None:
    """将固定样例的计数还原成乱序记录，反转观测、答卷行和概率列，读回后仍应逐项相同。"""
    expected = example_exam()
    assert expected.records is not None
    rows = [
        (group, branch, category)
        for group, names, counts in zip(
            expected.groups, expected.branch_names, expected.records, strict=True
        )
        for branch, items in zip(names, counts, strict=True)
        for category, n in zip(expected.classes, items, strict=True)
        for _ in range(n)
    ]
    np.random.default_rng(42).shuffle(rows)
    groups, branches, categories = zip(*rows, strict=True)
    bench = _bench(
        _Frame(group=groups, branch=branches, outcome=categories, weight=np.ones(len(rows))),
        {"group": expected.groups[::-1], "signal": expected.features[::-1, 0]},
    )
    forecast = expected.predictions["跟着试抽猜"][::-1]
    answers = _Frame(group=expected.groups[::-1], red=forecast[:, 1], blue=forecast[:, 0])
    (exam,), files = read_exams(bench, {"跟着试抽猜": answers})
    assert files == ()
    _compare(exam, expected)


def test_mixed_groups_and_csv_dialects(tmp_path: Path) -> None:
    """核对训练用单分支、无观测成对组和两类忽略计数，保留前导零并按特征数值排序。"""
    text = _HEADER + _PAIRS + "\n10,B,c\n2,B,b\n2,A,b\n01,C,a\n"
    path = _file(tmp_path, "\ufeff" + text.replace("\n", "\r\n"))
    observations: _Columns = {
        "group": ["1", "01", "10", "01", "9", "9", "01"],
        "z": [0, 2, 1, 10, 3, 4, 2],
        "a": [0, 9, 5, 1, 4, 5, 3],
    }
    bench = _bench(path, observations)
    all_rows: _Columns = {
        "group": ["10", "1", "2", "01", "9"],
        "c": [0] * 5,
        "a": [1, 0, 1, 1, 1],
        "b": [0, 1, 0, 0, 0],
    }
    only_graded: _Columns = {"group": ["01", "1"], "b": [0, 1], "a": [1, 0], "c": [0, 0]}
    (exam,), files = read_exams(bench, {"全交": all_rows, "只交评估": only_graded})
    assert files == (InputFile("data.csv", sha256(path.read_bytes()).hexdigest(), 8),)
    assert exam.groups == ("01", "1", "10", "2")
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


def test_times_weights_and_order() -> None:
    """各时刻共享类别和观测，分别选择评估组。任一权重不是 1 时，整张表都不再做计数拆分。"""
    outcomes: _Columns = {
        "group": list("aabbaaacc"),
        "branch": list("212111212"),
        "outcome": list("xxxyyyzzz"),
        "time": [10] * 4 + [-2] * 5,
        "weight": [1] * 4 + [1e100, 1e100, 1, 1, 1],
    }
    features: _Columns = {"group": list("cba"), "x": [3, 2, 1]}
    answers: _Columns = {
        "time": [10, -2, 10, -2, 10],
        "group": list("baacc"),
        "x": [0, 0, 1, 0, 0],
        "y": [0, 1, 0, 0, 0],
        "z": [1, 0, 0, 1, 1],
    }
    (early, late), _ = read_exams(_bench(outcomes, features), {"预测": answers})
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
        _bench(
            {k: v[::-1] for k, v in outcomes.items()}, {k: v[::-1] for k, v in features.items()}
        ),
        {"预测": {k: v[::-1] for k, v in answers.items()}},
    )
    _compare(shuffled[0], early)
    _compare(shuffled[1], late)


def test_weighted_proportions() -> None:
    """同一分支按权重汇总到类别，不按记录数或组内其他分支的总量分配。"""
    data: _Columns = {
        "group": list("aaaabb"),
        "branch": [1, 1, 1, 2, 1, 2],
        "outcome": list("aababa"),
        "weight": [1, 2, 6, 1, 1, 1],
    }
    (exam,), _ = read_exams(_bench(data), {})
    assert exam.records is None
    np.testing.assert_allclose(exam.branches[0], [[1 / 3, 2 / 3], [1.0, 0.0]])


@pytest.mark.parametrize("field", ["name", "question", "same_start", "shared", "outcomes"])
def test_missing_setting(tmp_path: Path, field: str) -> None:
    """每个必填项都要明确指出缺失的字段，缺项无法定位到某一行。"""
    text = "\n".join(line for line in _CONFIG.splitlines() if not line.startswith(field))
    with pytest.raises(InputError) as error:
        load_bench(_file(tmp_path, text, "bench.toml"))
    _check_error(error, "bench.toml", field, "缺少")
    assert "第 1 行" not in str(error.value)


@pytest.mark.parametrize(
    "setting,key,reason",
    [
        ('observatons = "oops"', "observatons", "未知字段"),
        ("folds = true", "folds", "整数"),
        ("folds = 1", "folds", "整数"),
        ("seed = -1", "seed", "整数"),
        ("repeats = 0", "repeats", "整数"),
        ("source = 2", "source", "字符串"),
        ('observations = "  "', "observations", "字符串"),
        ("license = [", "license", "TOML"),
        ("name = 2", "name", "TOML"),
    ],
)
def test_invalid_setting(tmp_path: Path, setting: str, key: str, reason: str) -> None:
    """配置错误应指向实际的赋值行，包括无法解析的末行。"""
    with pytest.raises(InputError) as error:
        load_bench(_file(tmp_path, _CONFIG + setting, "bench.toml"))
    _check_error(error, "bench.toml", "第 7 行", key, reason)


def test_config_is_data(tmp_path: Path) -> None:
    """有效字段里的代码样文本原样保留，额外的执行指令直接拒绝。"""
    marker = tmp_path / "marker"
    code = f'__import__("pathlib").Path("{marker}").touch()'
    config = _file(tmp_path, "\ufeff" + _CONFIG + f"source = '{code}'", "bench.toml")
    assert load_bench(config).source == code
    with pytest.raises(InputError) as error:
        load_bench(_file(tmp_path, _CONFIG + f"run = '{code}'", "bench.toml"))
    _check_error(error, "bench.toml", "第 7 行", "run", "未知字段")
    assert not marker.exists()


@pytest.mark.parametrize("field", ["outcomes", "observations"])
@pytest.mark.parametrize(
    "case", ["absolute", "windows", "parent", "back", "file_link", "directory_link"]
)
def test_path_boundary(tmp_path: Path, case: str, field: str) -> None:
    """绝对路径、先退出又返回目录的路径、文件和目录链接都不能越过试题目录。"""
    folder = tmp_path / "bench"
    folder.mkdir()
    outside = _file(tmp_path, _HEADER + _PAIRS)
    (folder / "link.csv").symlink_to(outside)
    (folder / "link").symlink_to(tmp_path, target_is_directory=True)
    target = {
        "absolute": str(outside),
        "windows": r"C:\outside.csv",
        "parent": "../data.csv",
        "back": "nested/../answers.csv",
        "file_link": "link.csv",
        "directory_link": "link/data.csv",
    }[case]
    setting = f"{field} = '{target}'"
    text = (
        _CONFIG.replace('outcomes = "outcomes.csv"', setting)
        if field == "outcomes"
        else _CONFIG + setting
    )
    with pytest.raises(InputError) as error:
        load_bench(_file(folder, text, "bench.toml"))
    _check_error(
        error, "bench.toml", "第 6 行" if field == "outcomes" else "第 7 行", field, "路径"
    )


def test_local_subdirectory_and_external_config_link(tmp_path: Path) -> None:
    """允许目录内的子目录，相同配置若从目录外经符号链接引入则拒绝。"""
    folder = tmp_path / "data"
    folder.mkdir()
    source = _file(folder, _HEADER + _PAIRS)
    config = _file(tmp_path, _CONFIG.replace("outcomes.csv", "data/data.csv"), "bench.toml")
    assert load_bench(config).outcomes == source
    link = folder / "bench.toml"
    link.symlink_to(config)
    with pytest.raises(InputError) as error:
        load_bench(link)
    _check_error(error, "bench.toml", "配置文件", "路径")


@pytest.mark.parametrize(
    "text,line,column,reason",
    [
        ("", None, "group", "为空"),
        (_HEADER, None, "group", "没有数据"),
        ("group,outcome\n1,a\n", 1, "branch", "缺少"),
        ("group,branch\n1,A\n", 1, "outcome", "缺少"),
        ("group,branch,outcome,group\n1,A,a,2\n", 1, "group", "重复"),
        (_HEADER + "1,A\n", 2, "表头", "列数"),
        (_HEADER + "1,A,a,b\n", 2, "表头", "列数"),
        (_HEADER + '1,A,"a\n', 2, "CSV", "引号"),
        (_HEADER + ",A,a\n", 2, "group", "为空"),
        (_HEADER + "1,,a\n", 2, "branch", "为空"),
        (_HEADER + "\r\n01,A,\n", 3, "outcome", "为空"),
        (_HEADER + '1,A,"类\n别"\n2,B,\n', 3, "outcome", "为空"),
        (_HEADER + " 01,A,a\n", 2, "group", "空格"),
        (_HEADER + "01 ,A,a\n", 2, "group", "空格"),
        ("group,branch,outcome,weight\n1,A,a,0\n", 2, "weight", "正数"),
        ("group,branch,outcome,weight\n1,A,a,-2\n", 2, "weight", "正数"),
        ("group,branch,outcome,weight\n1,A,a,NaN\n", 2, "weight", "有限"),
        ("group,branch,outcome,weight\n1,A,a,inf\n", 2, "weight", "有限"),
        ("group,branch,outcome,time\n1,A,a,-inf\n", 2, "time", "有限"),
        (_HEADER + "1,A,a\n1,A,b\n2,A,a\n2,B,b\n", None, "branch", "没有重复就算不出起点上限"),
    ],
)
def test_outcome_errors(
    tmp_path: Path, text: str, line: int | None, column: str, reason: str
) -> None:
    """损坏的结局表、无效数值和成对组不足都要能从报错找到原文件和位置。"""
    with pytest.raises(InputError) as error:
        read_exams(_bench(_file(tmp_path, text)), {})
    _check_error(error, "data.csv", column, reason)
    _check_line(str(error.value), line)


def _check_line(message: str, line: int | None) -> None:
    """能确定位置的错误应保留行号。整表问题不能让读者误以为某一行有错。"""
    if line is None:
        assert " 行" not in message
    else:
        assert f"第 {line} 行" in message


def test_missing_or_unreadable_file(tmp_path: Path) -> None:
    """读取失败和解码失败也应作为输入问题处理，提示路径或编码的修正方式。"""
    path = tmp_path / "invalid.csv"
    with pytest.raises(InputError) as error:
        read_exams(_bench(path), {})
    _check_error(error, "invalid.csv", "路径")
    assert "group" not in str(error.value) and "第 1 行" not in str(error.value)
    path.write_bytes(_HEADER.encode() + b"1,A,\xff")
    with pytest.raises(InputError) as error:
        read_exams(_bench(path), {})
    _check_error(error, "invalid.csv", "第 2 行", "UTF-8")
    assert "group" not in str(error.value)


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
        read_exams(_bench(_HAND / "outcomes.csv", _file(tmp_path, text)), {})
    _check_error(error, "data.csv", column, reason)
    _check_line(str(error.value), line)


def test_variation_only_in_graded_groups(tmp_path: Path) -> None:
    """其他时间、单分支和没有观测的成对组都有 b，也不能给时间 2 的评估组带来变异。"""
    text = "group,branch,outcome,time\n1,A,a,1\n1,B,a,1\n2,A,b,1\n2,B,b,1\n"
    text += "1,A,a,2\n1,B,a,2\n2,A,a,2\n2,B,a,2\n3,A,b,2\n4,A,b,2\n4,B,b,2\n"
    with pytest.raises(InputError) as error:
        read_exams(_bench(_file(tmp_path, text), {"group": [1, 2, 3], "x": [1, 1, 1]}), {})
    _check_error(error, "data.csv", "outcome", "时间点 2", "没有变异可以计分")
    assert "第 6 行" not in str(error.value)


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
        read_exams(load_bench(_HAND / "bench.toml"), {"外部": _file(tmp_path, text)})
    _check_error(error, "data.csv", column, reason)
    _check_line(str(error.value), line)


def test_probability_tolerance(tmp_path: Path) -> None:
    """误差恰好等于容差时两端都可接受，读表不改写提交的概率。"""
    pred: _Columns = {"group": ["1", "01"], "a": [0, 1], "b": [0.999999, 0.000001]}
    (exam,), _ = read_exams(_bench(_file(tmp_path, _HEADER + _PAIRS)), {"外部": pred})
    np.testing.assert_array_equal(exam.predictions["外部"], [[1, 0.000001], [0, 0.999999]])


def test_missing_groups_preview(tmp_path: Path) -> None:
    """缺八十九组时总数不能被截断，预览只列按组编号排序后的前五项。"""
    pred = _file(tmp_path, "group,A,B,C\noutside,1,0,0\n")
    with pytest.raises(InputError) as error:
        read_exams(load_bench(_QUICK / "bench.toml"), {"答卷": pred})
    _check_error(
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
    data: _Columns = {
        "group": list("1122") * 2,
        "branch": list("ABAB") * 2,
        "outcome": list("aabb") * 2,
        "time": [1] * 4 + [2] * 4,
    }
    with pytest.raises(InputError) as error:
        read_exams(_bench(data), {"答卷": _file(tmp_path, text)})
    _check_error(error, "data.csv", column, reason)
    _check_line(str(error.value), line)


@pytest.mark.parametrize(
    "values,reason",
    [([None, 1], "为空"), ([np.nan, 1], "为空"), (["  ", 1], "为空"), ([1], "长度相同")],
)
def test_memory_errors(values: list[object], reason: str) -> None:
    """内存表的缺失编号不能被转成普通字符串，列长不同时也不能截断其他列。"""
    bench = _bench(_HAND / "outcomes.csv", _Frame(group=values, x=[1, 2]))
    with pytest.raises(InputError) as error:
        read_exams(bench, {})
    _check_error(error, "内存观测表", f"第 {1 if len(values) == 2 else 2} 条数据", "group", reason)


def test_probability_column_named_time() -> None:
    """单时刻答卷可以省略时刻，若有名为 time 的类别，该列唯一的含义是概率。"""
    outcomes: _Columns = {
        "group": [1, 1, 2, 2],
        "branch": [1, 2, 1, 2],
        "outcome": ["a", "a", "time", "time"],
        "time": [4] * 4,
    }
    answers = {"group": [2, 1], "time": [1, 0], "a": [0, 1]}
    (exam,), _ = read_exams(_bench(outcomes), {"外部": answers})
    assert exam.time == 4 and exam.classes == ("a", "time")
    np.testing.assert_array_equal(exam.predictions["外部"], [[1, 0], [0, 1]])


def test_conflicting_label() -> None:
    """类别和组编号同名时，指出应修改两张表的类别名。"""
    data: _Columns = {"group": [1, 1, 2, 2], "branch": [1, 2, 1, 2], "outcome": ["a", "group"] * 2}
    with pytest.raises(InputError) as error:
        read_exams(_bench(data), {"外部": {"group": [1, 2], "a": [0, 1]}})
    _check_error(error, "内存预测表「外部」", "group", "重名", "更改类别名")


def test_stable_weight_sum() -> None:
    """先加大权重再逐笔加小权重会丢精度，反转记录后仍应得到相同的分支比例。"""
    data: _Columns = {
        "group": [1] * 5 + [2, 2],
        "branch": [1, 1, 1, 1, 2, 1, 2],
        "outcome": list("aaababb"),
        "weight": [1e12, 1, 1, 1e12, 1, 1, 1],
    }
    (original,), _ = read_exams(_bench(data), {})
    (reversed_exam,), _ = read_exams(_bench({k: v[::-1] for k, v in data.items()}), {})
    _compare(original, reversed_exam)
    assert original.branches[0][0, 0] > original.branches[0][0, 1]


@pytest.mark.parametrize("column", ["outcome", "branch", "weight"])
def test_answer_columns_in_observations(tmp_path: Path, column: str) -> None:
    """即便标准答案列数值化后能训练，模型也不应拿到这一列。"""
    observations = {"group": ["01", "1"], column: [0, 1]}
    with pytest.raises(InputError) as error:
        read_exams(_bench(_file(tmp_path, _HEADER + _PAIRS), observations), {})
    _check_error(error, "观测表", column, "答案")


def test_same_data_as_observations(tmp_path: Path) -> None:
    """先检查是否同一张表，符号链接和不同路径写法也不能把结局当观测。"""
    path = _file(tmp_path, "group,branch,outcome\na,1,0\na,2,0\nb,1,1\nb,2,1\n")
    alias = tmp_path / "alias.csv"
    alias.symlink_to(path)
    memory = {"group": list("aabb"), "branch": [1, 2] * 2, "outcome": [0, 0, 1, 1]}
    for bench in (_bench(path, str(alias)), _bench(memory, memory)):
        with pytest.raises(InputError) as error:
            read_exams(bench, {})
        _check_error(error, "同一", "答案", "观测", "结局")


@pytest.mark.parametrize("across_tables", [False, True])
@pytest.mark.parametrize("start", [2**53, 1700000000000000000])
def test_time_collision(start: int, across_tables: bool) -> None:
    """下一纳秒落到相同的浮点数时，既不能合并结局，也不能接收错时的预测。"""
    outcomes = {
        "group": list("aabb"),
        "branch": [1, 2] * 2,
        "outcome": list("xxyy"),
        "time": [str(start)] * 4,
    }
    if across_tables:
        predictions = {
            "迟交": {"group": list("ab"), "x": [1, 0], "y": [0, 1], "time": [start + 1] * 2}
        }
    else:
        predictions = {}
        outcomes = {k: v * 2 for k, v in outcomes.items()}
        outcomes["time"][4:] = [start + 1] * 4
    with pytest.raises(InputError) as error:
        read_exams(_bench(outcomes), predictions)
    _check_error(error, "time", str(start + 1), "浮点", "相对时间")


@pytest.mark.parametrize(
    "time", ["0.12345678901234567", "0.10000000000000001", 2**53 + 1, np.int64(2**53 + 1)]
)
def test_unstable_time_on_its_own(time: object) -> None:
    """即使只有一个时刻，原值也必须能从导出表里的浮点写法还原。"""
    data = {
        "group": list("aabb"),
        "branch": [1, 2] * 2,
        "outcome": list("xxyy"),
        "time": [time] * 4,
    }
    with pytest.raises(InputError) as error:
        read_exams(_bench(data), {})
    _check_error(error, "time", str(time), "相对时间")


def test_native_float_time() -> None:
    """已经是浮点数的时间按其实际值读取，不检查它的短显示形式。"""
    time = np.float32(0.1)
    data = {
        "group": list("aabb"),
        "branch": [1, 2] * 2,
        "outcome": list("xxyy"),
        "time": [time] * 4,
    }
    predictions = {"group": list("ab"), "x": [1, 0], "y": [0, 1], "time": [str(float(time))] * 2}
    (exam,), _ = read_exams(_bench(data), {"预测": predictions})
    assert exam.time == float(time)


def test_equivalent_time_spellings() -> None:
    """不同表内相同数值的时间可混用整数、小数和科学记数法。"""
    outcomes = {
        "group": list("aabb"),
        "branch": [1, 2] * 2,
        "outcome": list("xxyy"),
        "time": [1, "1.0", "1e0", 1.0],
    }
    forecast = {"group": list("ab"), "x": [1, 0], "y": [0, 1], "time": ["1.00", 1]}
    (exam,), _ = read_exams(_bench(outcomes), {"预测": forecast})
    assert exam.time == 1
    np.testing.assert_array_equal(exam.predictions["预测"], np.eye(2))


@pytest.mark.parametrize(
    ("column", "typo"),
    [
        ("weight", "Weight"),
        ("weight", "wieght"),
        ("time", "tim"),
        ("time", "ti me"),
        ("group", "gruop"),
        ("branch", "bracnch"),
        ("outcome", "outcom"),
    ],
)
def test_reserved_typos(column: str, typo: str) -> None:
    """拼错的必填列应指明疑似原名，拼错的可选列不能静默降级为默认值。"""
    data = {"group": list("aabb"), "branch": [1, 2] * 2, "outcome": list("xxyy")}
    data[typo] = data.pop(column, [1] * 4)
    with pytest.raises(InputError) as error:
        read_exams(_bench(data), {})
    _check_error(error, typo, column, "拼写")


@pytest.mark.parametrize("feature", ["Outcome", "BrAnch", "WEIGHT", "ti me"])
def test_reserved_feature_names(feature: str) -> None:
    """观测表只拦截大小写或空格不同的保留列名。"""
    observations = {"group": list("1234"), feature: [1, 2, 3, 4]}
    with pytest.raises(InputError) as error:
        read_exams(_bench(_HAND / "outcomes.csv", observations), {})
    _check_error(error, feature, "拼写")


def test_features_and_classes_can_look_like_reserved_names() -> None:
    """特征 height、类别 Time 及已有 weight 时的附加列不应被误当成拼写错误。"""
    data = {
        "group": list("aabb"),
        "branch": [1, 2] * 2,
        "outcome": ["Time", "x"] * 2,
        "weight": [1] * 4,
        "Weight": [2] * 4,
        "note": ["info"] * 4,
    }
    observations = {"group": list("ab"), "height": [42, 43], "timer": [4, 7]}
    predictions = {"group": list("ab"), "Time": [0.1, 0.2], "x": [0.9, 0.8]}
    (exam,), _ = read_exams(_bench(data, observations), {"预测": predictions})
    assert exam.records is not None and exam.features.shape == (2, 2)


@pytest.mark.parametrize("key", ["folds", "repeats"])
@pytest.mark.parametrize("value", [1001, 2**64])
def test_split_limits(tmp_path: Path, key: str, value: int) -> None:
    """配置和直接构造的试题都要在生成分组表之前拦截过大的整数。"""
    with pytest.raises(InputError) as error:
        load_bench(_file(tmp_path, _CONFIG + f"{key} = {value}", "bench.toml"))
    _check_error(error, key, "1000", "第 7 行")
    with pytest.raises(InputError) as error:
        read_exams(replace(load_bench(_HAND / "bench.toml"), **{key: value}), {})
    _check_error(error, key, "1000")


def test_inclusive_split_limits(tmp_path: Path) -> None:
    """分组参数最大值可用，种子不受同一上限约束。"""
    config = _file(tmp_path, _CONFIG + "seed=123456\nfolds=1000\nrepeats=1000", "bench.toml")
    bench = load_bench(config)
    assert bench.seed == 123456 and bench.folds == bench.repeats == 1000
    read_exams(replace(bench, outcomes=_HAND / "outcomes.csv"), {})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", ""),
        ("question", "   "),
        ("shared", ""),
        ("same_start", None),
        ("source", 42),
        ("license", " "),
        ("folds", True),
        ("repeats", 0),
        ("seed", -1),
        ("folds", 1001),
        ("repeats", 1001),
    ],
)
def test_direct_bench_validation(field: str, value: object) -> None:
    """直接交给程序的试题也不能略过必填说明、可选字段类型或分组参数检查。"""
    with pytest.raises(InputError) as error:
        read_exams(replace(load_bench(_HAND / "bench.toml"), **{field: value}), {})
    _check_error(error, field)


@pytest.mark.parametrize("weight", ["3e-324", "1e-101", "1e101", "1e308"])
def test_weight_magnitude(tmp_path: Path, weight: str) -> None:
    """即使同支权重完全一样，也要在换单位丢失精度前拦下过小或过大的值。"""
    data = "group,branch,outcome,weight\n" + "".join(
        f"{row},{weight}\n" for row in _PAIRS.splitlines()
    )
    with pytest.raises(InputError) as error:
        read_exams(_bench(_file(tmp_path, data)), {})
    _check_error(error, "data.csv", "第 2 行", "weight", "1e-100", "1e100")


@pytest.mark.parametrize(("a", "b"), [(1e100, 1e-100), (1e-13, 1), (1, 1e12 + 1100)])
def test_extreme_weights(tmp_path: Path, a: float, b: float) -> None:
    """同一分支跨类别比较极值，指出首次超出比值上限的行。"""
    data = f"group,branch,outcome,weight\n1,A,a,{a}\n1,B,a,1\n2,A,b,1\n2,B,b,1\n1,A,b,{b}\n"
    with pytest.raises(InputError) as error:
        read_exams(_bench(_file(tmp_path, data)), {})
    _check_error(error, "data.csv", "第 6 行", "weight", "1e12")


@pytest.mark.parametrize(("small", "large"), [(1, 1e12), (1e-16, 1e-4), (1, 1e12 + 999)])
def test_weight_limit_applies_only_within_a_branch(small: float, large: float) -> None:
    """单支内的比值允许 1e-9 的相对误差，分支间各自允许取到绝对范围的两个端点。"""
    data = {
        "group": list("aaabb"),
        "branch": list("AABAB"),
        "outcome": list("ababb"),
        "weight": [small, large, 1e-100, 1e100, 1],
    }
    (exam,), _ = read_exams(_bench(data), {})
    assert exam.branches[0][0, 0] == pytest.approx(small / (large + small), rel=1e-14, abs=0)


@pytest.mark.parametrize("prediction", [False, True])
def test_numpy_complex_values(prediction: bool) -> None:
    """NumPy 复数在转为 float 前就应被拒绝，不能只留下实部。"""
    x = {"group": ["1", "3"], "signal": [np.complex64(1 + 2j), 0]}
    p = {"group": ["1", "2", "3", "4"], "a": [np.complex128(0.5 + 1j)] * 4, "b": [0.5] * 4}
    with pytest.raises(InputError) as error:
        read_exams(
            _bench(_HAND / "outcomes.csv", None if prediction else x),
            {"模型": p} if prediction else {},
        )
    _check_error(error, "a" if prediction else "signal", "实数")


@pytest.mark.parametrize("column", ["height", "tile", "tide", "timy"])
def test_ignore_replaced_letter(column: str) -> None:
    """只替换一个字母常常得到另一个正常单词，不能据此拒绝额外的描述列。"""
    data = {"group": list("aabb"), "branch": [1, 2] * 2, "outcome": list("xxyy"), column: [1] * 4}
    observations = {"group": list("ab"), "outocme": [1, 2], "branh": [0, 1]}
    (exam,), _ = read_exams(_bench(data, observations), {})
    assert exam.features.shape == (2, 2) and exam.time is None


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
    (exam,), _ = read_exams(_bench(outcomes), {"预测": table})
    assert not exam.classes and exam.records is None
    np.testing.assert_array_equal(exam.branches[0], [13, 0])
    np.testing.assert_array_equal(exam.spreads[0], [3, 0])
    np.testing.assert_array_equal(exam.spreads[1], [0, 0])
    np.testing.assert_array_equal(exam.predictions["预测"], [1e8, -1e8, np.nan])
    assert exam.ignored_predictions == {"预测": 1}
    outcomes.pop("weight")
    (plain,), _ = read_exams(_bench(outcomes), {})
    np.testing.assert_array_equal(plain.records[1], [1, 2])
    np.testing.assert_array_equal(plain.spreads[0], [4, 0])


@pytest.mark.parametrize("bad", ["inf", "NaN", "-1.01e100", "1.01e100", ""])
@pytest.mark.parametrize("forecast", [True, False])
def test_invalid_values(tmp_path: Path, bad: str, forecast: bool) -> None:
    """数值结局和预测都拒绝缺值、非有限值和越界值，并标明行列位置。"""
    valid = {"group": list("aabb"), "branch": list("ABAB"), "value": [1, 2, 3, 4]}
    if forecast:
        bench = _bench(valid)
        answers = {"预测": _file(tmp_path, f"group,value\na,0\nb,{bad}\n")}
    else:
        bench = _bench(_file(tmp_path, f"group,branch,value\na,A,1\na,B,{bad}\n"))
        answers = {}
    with pytest.raises(InputError) as error:
        read_exams(bench, answers)
    _check_error(error, "data.csv", "第 3 行", "value", "1e100" if "100" in bad else "有限")


def test_numeric_headers_and_units(tmp_path: Path) -> None:
    """同一张表不能混用题型。已有结局列时，另一种题型的近似拼写不应误报。"""
    values = {"group": list("aabb"), "branch": list("ABAB"), "value": [1, 2, 3, 4]}
    categorical = {"group": list("aabb"), "branch": list("ABAB"), "outcome": list("0011")}
    with pytest.raises(InputError) as error:
        read_exams(_bench({**values, **categorical}), {})
    _check_error(error, "outcome", "value", "同时")
    with pytest.raises(InputError, match="vlaue.*value"):
        read_exams(_bench(_file(tmp_path, "group,branch,vlaue\na,A,3\n")), {})
    read_exams(
        _bench({**categorical, "vlaue": [0] * 4}, {"group": list("ab"), "value": [0, 1]}), {}
    )
    with pytest.raises(InputError, match="unit"):
        read_exams(replace(_bench(categorical), unit="米"), {})
    with pytest.raises(InputError, match="unit"):
        load_bench(_file(tmp_path, _CONFIG + '\nunit = ""\n', "bench.toml"))
    for column in ["value", "Va lue"]:
        with pytest.raises(InputError, match=column):
            read_exams(_bench(values, {"group": list("ab"), column: [0, 1]}), {})
    for columns in ["other", "value,x", "vlaue"]:
        fields = ",".join("1" for _ in columns.split(","))
        path = _file(tmp_path, f"group,{columns}\na,{fields}\n")
        with pytest.raises(InputError) as error:
            read_exams(_bench(values), {"预测": path})
        _check_error(error, "data.csv", "第 1 行", "value", columns.split(",")[-1])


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
        read_exams(_bench(data, obs), {})
    _check_error(error, "value", "时间点 2", "没有变异")
    data = {
        "group": list("aaaabbbb"),
        "branch": list("AABBAABB"),
        "value": [0, 2] * 4,
    }
    (exam,), _ = read_exams(_bench(data), {})
    np.testing.assert_array_equal(exam.branches, np.ones((2, 2)))
    np.testing.assert_array_equal(exam.spreads, np.ones((2, 2)))


def test_tiny_training_values() -> None:
    """线性回归选参数时，极小的验证误差平方后会变成零。读表时就要拒绝这种单位。"""
    x = np.arange(30)
    table = {"group": x.repeat(2), "branch": list("AB" * 30), "value": x.repeat(2) * 1e-200}
    with pytest.raises(InputError) as error:
        read_exams(_bench(table, {"group": x, "x": x}), {})
    _check_error(error, "value", "单位", "unit")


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
            _bench(table), {"预测": {"group": ["a", "b"], "value": [offset, offset + 2 * step]}}
        )
    _check_error(error, "value", advice, "subtract" if advice == "减去" else "unit")


def test_tiny_branch_difference() -> None:
    """所有组的分支差异都相同，不能让它在置换检验中因平方而消失。"""
    table = {
        "group": np.arange(60).repeat(2),
        "branch": list("AB" * 60),
        "value": [0, 1e-200] * 60,
    }
    with pytest.raises(InputError, match="单位"):
        read_exams(_bench(table), {})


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
        read_exams(_bench(table, {"group": ["a", "b"], "x": [0, 1]}), {})
    _check_error(error, "value", "时间点 2", "单位", "time 2")


def test_numeric_mean_with_cancellation() -> None:
    """正负两条大记录恰好相抵时，分支平均仍要保留中间那条小记录。"""
    table = {
        "group": list("aaaabb"),
        "branch": list("AAABAB"),
        "value": [-1e100, 1, 1e100, 0, 1, 2],
    }
    (exam,), _ = read_exams(_bench(table), {})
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
    path = _file(tmp_path, "group,time,value\na,1,1e9\nb,1,0\na,2,1e9\nb,2,0\n", "pred.csv")
    with pytest.raises(InputError) as error:
        read_exams(_bench(data), {"试算": path})
    _check_error(error, "pred.csv", "第 4 行", "时间点 2", "value", "减去", "subtract")


def test_training_limit_checks_each_raw_record(tmp_path: Path) -> None:
    """训练专用组有两个相抵的大数，须按原始记录检查。去掉该组观测后，它不再参加计算。"""
    path = _file(tmp_path, "group,branch,value\na,A,0\na,B,0\nb,A,2\nb,B,2\nc,A,1e16\nc,A,-1e16\n")
    with pytest.raises(InputError) as error:
        read_exams(_bench(path, {"group": list("abc"), "x": [0] * 3}), {})
    _check_error(error, "data.csv", "第 6 行", "value", "减去")
    read_exams(_bench(path, {"group": list("ab"), "x": [0] * 2}), {})
