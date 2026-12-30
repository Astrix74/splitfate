"""核对谱系字段转换、缺失写法和特征对齐。"""

import gzip
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from splitfate.data.bench import make_bench
from splitfate.data.cells import load_study
from splitfate.errors import InputError
from tests.data.study_samples import (
    CELL_IDS,
    CELLS_CSV,
    FEATURE_CONFIG,
    FEATURE_VALUES,
    QUESTION_CONFIG,
    STUDY_CONFIG,
    check_bilingual_error,
    memory_study,
    write_study,
)


@pytest.mark.parametrize(
    ("before", "after", "field", "line", "setting"),
    [
        ("cell,clone", "cell,clnoe", "clone", 1, ""),
        ("cell,clone", "cell,cell", "cell", 1, ""),
        ("cell,clone", "cell,id", "clone", 1, ""),
        ("type,well", "note,well", "type", 1, ""),
        ("c1,1", "c0,1", "cell", 3, ""),
        ("c1,1", ",1", "cell", 3, ""),
        ("c1,1", "c1,1 ", "clone", 3, ""),
        ("c1,1,2", "c1,1,inf", "day", 3, ""),
        ("c1,1,2", "c1,1,", "day", 3, ""),
        ("c4,01,4,B,a", "c4,01,4,B,", "well", 6, ""),
        ("L2,U,0.6", "L2,,0.6", "batch", 6, "batch='batch'\n"),
        ("L2,U,0.6", ",U,0.6", "lab", 6, "library='lab'\n"),
        ("0.6,m", "0.6,", "rep", 6, "repeat='rep'"),
        ("0.6,m", "NaN,m", "progress", 6, "outcome='progress'"),
        ("0.6,m", "1e101,m", "progress", 6, "outcome='progress'"),
    ],
)
def test_csv_errors(
    tmp_path: Path, before: str, after: str, field: str, line: int, setting: str
) -> None:
    """数值列、分支、批次和文库的错误行号都从原始 CSV 的表头算起。"""
    config = STUDY_CONFIG + (
        setting + QUESTION_CONFIG if setting.endswith("\n") else QUESTION_CONFIG + setting
    )
    with pytest.raises(InputError) as error:
        load_study(write_study(tmp_path, config, CELLS_CSV.replace(before, after)))
    check_bilingual_error(error, "cells.csv", field)
    assert f"第 {line} 行" in error.value.zh and f"line {line}" in error.value.en


def test_optional_rows(tmp_path: Path) -> None:
    """分支在被过滤的行可空，但如果要估计撞车，所有带条码的结局行都需要分支。"""
    text = CELLS_CSV.replace("4,B,a", "4,B,")
    config = QUESTION_CONFIG + "keep=['A']"
    load_study(write_study(tmp_path, STUDY_CONFIG + config, text))
    with pytest.raises(InputError) as error:
        load_study(write_study(tmp_path, STUDY_CONFIG + "batch='batch'\n" + config, text))
    check_bilingual_error(error, "cells.csv", "well")


def test_broken_inputs(tmp_path: Path) -> None:
    """报错应指出是配置文件、谱系表还是压缩格式出了问题。"""
    with pytest.raises(InputError) as error:
        load_study(write_study(tmp_path, STUDY_CONFIG + "x=["))
    check_bilingual_error(error, "study.toml", "TOML")
    for text in ("", "cell,clone,day,type,well\n"):
        with pytest.raises(InputError) as error:
            load_study(write_study(tmp_path, text=text))
        check_bilingual_error(error, "cells.csv", "cell")
        assert "clone" not in error.value.en
    config = STUDY_CONFIG.replace("cells.csv", "cells.csv.gz") + QUESTION_CONFIG
    (tmp_path / "cells.csv.gz").write_bytes(gzip.compress(CELLS_CSV.encode())[:-5])
    with pytest.raises(InputError) as error:
        load_study(write_study(tmp_path, config))
    check_bilingual_error(error, "cells.csv.gz", "gzip")


@pytest.mark.parametrize(
    ("ids", "reason", "first"),
    [
        (CELL_IDS[6:], "missing", "c0, c1, c2, c3, c4"),
        (np.r_[CELL_IDS, CELL_IDS[:6]], "duplicate", "c0, c1, c2, c3, c4"),
        (np.r_[CELL_IDS, ["z5", "z4", "z3", "z2", "z1", "z0"]], "extra", "z0, z1, z2, z3, z4"),
    ],
)
def test_feature_ids(tmp_path: Path, ids: np.ndarray, reason: str, first: str) -> None:
    """编号不匹配时，即使有六项错误，也只列出按编号排序的前五项。"""
    np.savez(tmp_path / "features.npz", cell=ids, values=np.ones((len(ids), 1)))
    with pytest.raises(InputError) as error:
        load_study(write_study(tmp_path, STUDY_CONFIG + FEATURE_CONFIG + QUESTION_CONFIG))
    check_bilingual_error(error, "features.npz", "cell", "6", first)
    assert reason in error.value.en and "z5" not in error.value.en and "c5" not in error.value.en


@pytest.mark.parametrize(
    "values",
    [
        FEATURE_VALUES.ravel(),
        FEATURE_VALUES[:-1],
        FEATURE_VALUES[:, :0],
        FEATURE_VALUES.astype(int),
        FEATURE_VALUES.astype(object),
        FEATURE_VALUES.astype(complex),
    ],
)
def test_feature_shape(tmp_path: Path, values: np.ndarray) -> None:
    """每个细胞有一行浮点特征。对象数组即使只装数字也不能启用 pickle。"""
    np.savez(tmp_path / "features.npz", cell=CELL_IDS, values=values)
    with pytest.raises(InputError) as error:
        load_study(write_study(tmp_path, STUDY_CONFIG + FEATURE_CONFIG + QUESTION_CONFIG))
    check_bilingual_error(error, "features.npz", "values")


def test_bad_features(tmp_path: Path) -> None:
    """依次核对缺文件、非压缩包、缺数组、错误的编号形状和非有限特征。"""
    path = write_study(tmp_path, STUDY_CONFIG + FEATURE_CONFIG + QUESTION_CONFIG)
    file = tmp_path / "features.npz"
    for data in (
        None,
        b"bad",
        {"cell": CELL_IDS},
        {"cell": CELL_IDS[:, None], "values": FEATURE_VALUES},
        {"cell": CELL_IDS.astype(object), "values": FEATURE_VALUES},
    ):
        if isinstance(data, bytes):
            file.write_bytes(data)
        elif data:
            np.savez(file, **data)
        with pytest.raises(InputError) as error:
            load_study(path)
        check_bilingual_error(error, "features.npz")
    values = FEATURE_VALUES.copy()
    values[3, 1] = np.nan
    np.savez(file, cell=CELL_IDS, values=values)
    with pytest.raises(InputError) as error:
        load_study(path)
    check_bilingual_error(error, "features.npz", "values", "4", "2")


@pytest.mark.parametrize(
    ("field", "value"), [("cell", "a"), ("clone", " 1"), ("day", float("inf")), ("type", "B ")]
)
def test_memory_location(field: str, value: object) -> None:
    """内存错误从第一个细胞开始数，不把 CSV 的表头算进去。"""
    study = memory_study()
    column = getattr(study.cells, field)
    if field != "day":
        column = column.astype("U5")
    column[1] = value
    study = replace(study, cells=replace(study.cells, **{field: column}))
    with pytest.raises(InputError) as error:
        make_bench(study, study.questions[0])
    check_bilingual_error(error, field)
    assert "第 2 个细胞" in error.value.zh and "cell 2" in error.value.en


def test_direct_cells() -> None:
    """内存列也不能缺行、缺特征或在结局行缺少分支。"""
    study = memory_study()
    for key, change in [
        ("day", {"day": np.array([2.0])}),
        ("features", {"features": None}),
        ("values", {"features": FEATURE_VALUES}),
        ("type", {"type": np.zeros(7)}),
    ]:
        with pytest.raises(InputError) as error:
            make_bench(replace(study, cells=replace(study.cells, **change)), study.questions[0])
        check_bilingual_error(error, key)
    study.cells.columns["well"][4] = ""
    with pytest.raises(InputError) as error:
        make_bench(study, study.questions[0])
    check_bilingual_error(error, "well", "5")


def test_missing_column_hint_and_fate_day(tmp_path: Path) -> None:
    """按配置取不到列或日期时列出原表可选项，错拼列名再给出拼写提示。"""
    for original, new, label, option in [
        ("well", "wel", "wel", "well"),
        ("[4, 6]", "[9]", "9.0", "6.0"),
    ]:
        with pytest.raises(InputError) as error:
            load_study(write_study(tmp_path, STUDY_CONFIG + QUESTION_CONFIG.replace(original, new)))
        check_bilingual_error(error, label, option)
        if label == "wel":
            assert "spelling" in error.value.en and "progress" in error.value.en


def test_duplicate_cell_before_features(tmp_path: Path) -> None:
    """两个文件都出现同名细胞时，优先提示修正谱系表里的编号。"""
    ids = CELL_IDS.copy()
    ids[1] = ids[0]
    np.savez(tmp_path / "features.npz", cell=ids, values=FEATURE_VALUES)
    with pytest.raises(InputError) as error:
        load_study(
            write_study(
                tmp_path,
                STUDY_CONFIG + FEATURE_CONFIG + QUESTION_CONFIG,
                CELLS_CSV.replace("c1,1", "c0,1"),
            )
        )
    check_bilingual_error(error, "cells.csv", "c0", "cell")
    assert "line 3" in error.value.en


@pytest.mark.parametrize(
    "setting",
    [
        "columns = 1",
        'columns = { cell = "id" }',
        'columns = { clone = "" }',
        "columns = { day = 2 }",
        'days = ["2"]',
        'days = { "2" = "2" }',
        'days = { "2" = false }',
        'days = { "2" = inf }',
        'days = { "" = 2 }',
        'missing = "NA"',
        "missing = [1]",
        'missing = [""]',
        'coordinates = "everything"',
        "coordinates = 1",
    ],
)
def test_mapping_settings(tmp_path: Path, setting: str) -> None:
    """配置本身有误时，应在读表之前指出字段和所在行。"""
    with pytest.raises(InputError) as error:
        load_study(write_study(tmp_path, STUDY_CONFIG + setting + QUESTION_CONFIG))
    check_bilingual_error(error, "study.toml", "3", setting.split()[0])


@pytest.mark.parametrize(
    "setting", ["columns = {}", "days = {}", "missing = []", 'coordinates = "all"']
)
def test_mapping_at_top_level(tmp_path: Path, setting: str) -> None:
    """题目段里的读表规则要移到研究顶层，示例也要给出正确的位置。"""
    with pytest.raises(InputError) as error:
        load_study(write_study(tmp_path, STUDY_CONFIG + QUESTION_CONFIG + setting))
    check_bilingual_error(error, setting.split()[0], "[[questions]]")


@pytest.mark.parametrize("marker", ["nan", "NaN", "NA", "N/A", "null", "None", "unassigned", "-1"])
def test_undeclared_missing(tmp_path: Path, marker: str) -> None:
    """只对未声明的可疑克隆报错，建议的配置要保留先前已经确认的缺失写法。"""
    csv = CELLS_CSV.replace("cell,clone", "cell,tag").replace("c2,,", f"c2,{marker},")
    config = STUDY_CONFIG + 'columns = {clone="tag"}\nmissing = ["empty"]\n'
    path = write_study(tmp_path, config + QUESTION_CONFIG, csv)
    with pytest.raises(InputError) as error:
        load_study(path)
    suggestion = f'missing = ["empty", "{marker}"]'
    check_bilingual_error(error, "cells.csv", "4", "tag", suggestion)
    path.write_text(config.replace('missing = ["empty"]', suggestion) + QUESTION_CONFIG)
    assert load_study(path).cells.clone[2] == ""


def test_csv_aliases_and_days(tmp_path: Path) -> None:
    """列名映射支持只填部分列，漏写的日期要一次列全，缺失规则不能清空分支名。"""
    text = (
        CELLS_CSV.replace("day,type", "time,kind")
        .replace(",2,", ",Day 2,")
        .replace(",4,", ",Day 4,")
        .replace(",6,", ",Day 6,")
    )
    text = text.replace("Day 4,B,a", "Day 4,NA,a")
    config = (
        STUDY_CONFIG
        + 'columns = {day="time",type="kind"}\nmissing = ["NA","a"]\ndays = {"Day 2"=2}\n'
    )
    path = write_study(tmp_path, config + QUESTION_CONFIG, text)
    with pytest.raises(InputError) as error:
        load_study(path)
    check_bilingual_error(error, "cells.csv", "time", "days", "Day 4", "Day 6")
    path.write_text(config.replace('"Day 2"=2', '"Day 2"=2,"Day 4"=4,"Day 6"=6') + QUESTION_CONFIG)
    cells = load_study(path).cells
    assert cells.day[4] == 4 and cells.day[5] == 6
    assert cells.type[4] == "" and cells.columns["well"][4] == "a"


@pytest.mark.parametrize("marker", ["NA", "nan", "-1"])
def test_memory_missing(marker: str) -> None:
    """直接交内存表时不能把未测到条码的细胞聚成一个大克隆。"""
    from splitfate import Cells, Question, Study

    c = Cells(
        np.array(list("abcdef")),
        np.repeat(["clone1", "clone2", marker], 2),
        np.ones(6),
        np.array(list("AABBAB")),
        {"well": np.array(list("121212"))},
    )
    q = Question("fate", "类型", "观察什么", "两孔", (1,), "well")
    with pytest.raises(InputError, match="空字符串"):
        make_bench(Study("样例", c, (q,)), q)
