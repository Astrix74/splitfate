"""核对试题配置、路径边界和折数设置。"""

from dataclasses import replace
from pathlib import Path

import pytest

from splitfate.data.config import load_bench
from splitfate.data.tables import read_exams
from splitfate.errors import InputError
from tests.data.paths import HAND
from tests.data.table_samples import (
    BENCH_CONFIG,
    OUTCOME_HEADER,
    PAIRED_ROWS,
    check_error,
    write_table,
)


@pytest.mark.parametrize("field", ["name", "question", "same_start", "shared", "outcomes"])
def test_missing_setting(tmp_path: Path, field: str) -> None:
    """每个必填项都要明确指出缺失的字段，缺项无法定位到某一行。"""
    text = "\n".join(line for line in BENCH_CONFIG.splitlines() if not line.startswith(field))
    with pytest.raises(InputError) as error:
        load_bench(write_table(tmp_path, text, "bench.toml"))
    check_error(error, "bench.toml", field, "缺少")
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
        load_bench(write_table(tmp_path, BENCH_CONFIG + setting, "bench.toml"))
    check_error(error, "bench.toml", "第 7 行", key, reason)


def test_config_is_data(tmp_path: Path) -> None:
    """有效字段里的代码样文本原样保留，额外的执行指令直接拒绝。"""
    marker = tmp_path / "marker"
    code = f'__import__("pathlib").Path("{marker}").touch()'
    config = write_table(tmp_path, "\ufeff" + BENCH_CONFIG + f"source = '{code}'", "bench.toml")
    assert load_bench(config).source == code
    with pytest.raises(InputError) as error:
        load_bench(write_table(tmp_path, BENCH_CONFIG + f"run = '{code}'", "bench.toml"))
    check_error(error, "bench.toml", "第 7 行", "run", "未知字段")
    assert not marker.exists()


@pytest.mark.parametrize("field", ["outcomes", "observations"])
@pytest.mark.parametrize(
    "case", ["absolute", "windows", "parent", "back", "file_link", "directory_link"]
)
def test_path_boundary(tmp_path: Path, case: str, field: str) -> None:
    """绝对路径、先退出又返回目录的路径、文件和目录链接都不能越过试题目录。"""
    folder = tmp_path / "bench"
    folder.mkdir()
    outside = write_table(tmp_path, OUTCOME_HEADER + PAIRED_ROWS)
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
        BENCH_CONFIG.replace('outcomes = "outcomes.csv"', setting)
        if field == "outcomes"
        else BENCH_CONFIG + setting
    )
    with pytest.raises(InputError) as error:
        load_bench(write_table(folder, text, "bench.toml"))
    check_error(error, "bench.toml", "第 6 行" if field == "outcomes" else "第 7 行", field, "路径")


def test_local_subdirectory_and_external_config_link(tmp_path: Path) -> None:
    """允许目录内的子目录，相同配置若从目录外经符号链接引入则拒绝。"""
    folder = tmp_path / "data"
    folder.mkdir()
    source = write_table(folder, OUTCOME_HEADER + PAIRED_ROWS)
    config = write_table(
        tmp_path, BENCH_CONFIG.replace("outcomes.csv", "data/data.csv"), "bench.toml"
    )
    assert load_bench(config).outcomes == source
    link = folder / "bench.toml"
    link.symlink_to(config)
    with pytest.raises(InputError) as error:
        load_bench(link)
    check_error(error, "bench.toml", "配置文件", "路径")


@pytest.mark.parametrize("key", ["folds", "repeats"])
@pytest.mark.parametrize("value", [1001, 2**64])
def test_split_limits(tmp_path: Path, key: str, value: int) -> None:
    """配置和直接构造的试题都要在生成分组表之前拦截过大的整数。"""
    with pytest.raises(InputError) as error:
        load_bench(write_table(tmp_path, BENCH_CONFIG + f"{key} = {value}", "bench.toml"))
    check_error(error, key, "1000", "第 7 行")
    with pytest.raises(InputError) as error:
        read_exams(replace(load_bench(HAND / "bench.toml"), **{key: value}), {})
    check_error(error, key, "1000")


def test_inclusive_split_limits(tmp_path: Path) -> None:
    """分组参数最大值可用，种子不受同一上限约束。"""
    config = write_table(
        tmp_path, BENCH_CONFIG + "seed=123456\nfolds=1000\nrepeats=1000", "bench.toml"
    )
    bench = load_bench(config)
    assert bench.seed == 123456 and bench.folds == bench.repeats == 1000
    read_exams(replace(bench, outcomes=HAND / "outcomes.csv"), {})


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
        read_exams(replace(load_bench(HAND / "bench.toml"), **{field: value}), {})
    check_error(error, field)
