"""检查谱系配置中的日期、列名、字段归属和选题条件。"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from splitfate.data.bench import make_bench, start_cells
from splitfate.data.cells import load_study
from splitfate.errors import InputError
from tests.data.study_samples import (
    CELL_IDS,
    FEATURE_CONFIG,
    FEATURE_VALUES,
    QUESTION_CONFIG,
    STUDY_CONFIG,
    check_bilingual_error,
    memory_study,
    write_study,
)


@pytest.mark.parametrize(
    "field",
    [
        "name",
        "same_start",
        "cells",
        "questions",
        "key",
        "title",
        "question",
        "shared",
        "branch",
        "fate_days",
    ],
)
def test_required(tmp_path: Path, field: str) -> None:
    """研究名和题名各自必填，不能相互替代。"""
    if field == "questions":
        text = STUDY_CONFIG
    elif field in ("name", "same_start", "cells"):
        text = (
            "\n".join(
                line for line in STUDY_CONFIG.splitlines() if not line.startswith(field + " ")
            )
            + QUESTION_CONFIG
        )
    else:
        field = "name" if field == "title" else field
        text = STUDY_CONFIG + "\n".join(
            line for line in QUESTION_CONFIG.splitlines() if not line.startswith(field + " ")
        )
    with pytest.raises(InputError) as error:
        load_study(write_study(tmp_path, text))
    check_bilingual_error(error, "study.toml", field)
    assert "missing required" in error.value.en


@pytest.mark.parametrize(
    ("setting", "field"),
    [
        ("namex='x'", "namex"),
        ("seed=-1", "seed"),
        ("folds=1", "folds"),
        ("folds=1001", "folds"),
        ("repeats=true", "repeats"),
        ("repeats=1001", "repeats"),
        ("source=''", "source"),
        ("license=3", "license"),
        ("batch=[]", "batch"),
        ("library=' '", "library"),
        ("accepted=['x']", "accepted"),
        ("accepted={fake='x'}", "fake"),
        ("accepted={similarity=' '}", "similarity"),
        ("inputs=[]", "inputs"),
        ("features=0", "features"),
    ],
)
def test_study_settings(tmp_path: Path, setting: str, field: str) -> None:
    """未知配置、空放行理由和错误的分组参数都应指向配置行。"""
    with pytest.raises(InputError) as error:
        load_study(write_study(tmp_path, STUDY_CONFIG + setting + "\n" + QUESTION_CONFIG))
    check_bilingual_error(error, "study.toml", field)
    assert "line 4" in error.value.en


@pytest.mark.parametrize(
    ("before", "after", "field"),
    [
        ("key =", "keys =", "keys"),
        ("day_6", "D-6", "key"),
        ('"成熟类型"', '""', "name"),
        ("[4, 6]", "[]", "fate_days"),
        ("[4, 6]", "4", "fate_days"),
        ("[4, 6]", "[nan]", "fate_days"),
        ("[4, 6]", "[true]", "fate_days"),
        ("[4, 6]", "[4]\nstart_days=[2,4]", "fate_days"),
        ("[4, 6]", "[4]\nstart_days=[2]", "start_days"),
        ("[4, 6]", "[4]\nunit='h'", "unit"),
        ("[4, 6]", "[4]\nkeep=['B']\ndrop=['A']", "drop"),
        ("[4, 6]", "[4]\nstrata='lab'", "strata"),
        ("[4, 6]", "[4]\nstrata=['start_cells']", "strata"),
        ("[4, 6]", "[4]\nkeep=[1]", "keep"),
        ("[4, 6]", "[4]\ndrop=[false]", "drop"),
        ("[4, 6]", "[4]\noutcome='progress'\nrepeat='rep'", "repeat"),
    ],
)
def test_question_fields(tmp_path: Path, before: str, after: str, field: str) -> None:
    """两道题有同名字段时，错误应定位到第二道题的实际配置行。"""
    second = QUESTION_CONFIG.replace(before, after).replace("day_6", "second")
    config = STUDY_CONFIG + QUESTION_CONFIG + second
    with pytest.raises(InputError) as error:
        load_study(write_study(tmp_path, config))
    check_bilingual_error(error, "study.toml", field, "questions[2]")
    line = max(i for i, text in enumerate(config.splitlines(), 1) if text.startswith(field))
    assert f"line {line}" in error.value.en


@pytest.mark.parametrize(
    "questions", ["questions=[]", "questions=1", "questions=[1]", QUESTION_CONFIG + QUESTION_CONFIG]
)
def test_question_list(tmp_path: Path, questions: str) -> None:
    """研究必须有题目，每题是一个表，短名在整项研究中唯一。"""
    with pytest.raises(InputError) as error:
        load_study(write_study(tmp_path, STUDY_CONFIG + questions))
    check_bilingual_error(error, "study.toml", "questions")


@pytest.mark.parametrize(
    ("setting", "field", "available"),
    [
        ("keep=['bad']", "bad", "B"),
        ("drop=['bad']", "bad", "A"),
        ("strata=['bad']", "bad", "batch"),
        ("repeat='bad'", "bad", "rep"),
        ("outcome='bad'", "bad", "progress"),
        ("start_days=[1]", "1.0", "2.0"),
    ],
)
def test_available(tmp_path: Path, setting: str, field: str, available: str) -> None:
    """配错列名、日期或类型时列出实际可选项。"""
    np.savez(tmp_path / "features.npz", cell=CELL_IDS, values=FEATURE_VALUES)
    with pytest.raises(InputError) as error:
        load_study(write_study(tmp_path, STUDY_CONFIG + FEATURE_CONFIG + QUESTION_CONFIG + setting))
    check_bilingual_error(error, field, available)


def test_unsafe_and_code(tmp_path: Path) -> None:
    """配置只能引用目录内文件，来源中的代码样文字仍是文字。"""
    folder = tmp_path / "study"
    folder.mkdir()
    outside = tmp_path / "elsewhere"
    outside.write_text("outside")
    (folder / "external").symlink_to(outside)
    for path in ("../elsewhere", str(outside), "external", "C:/data/x"):
        for key in ("cells", "features"):
            config = (
                STUDY_CONFIG.replace("cells.csv", path)
                if key == "cells"
                else STUDY_CONFIG + f"features='{path}'\n"
            )
            with pytest.raises(InputError) as error:
                load_study(write_study(folder, config + QUESTION_CONFIG))
            check_bilingual_error(error, "study.toml", key)
            assert "unsafe path" in error.value.en and "study folder" in error.value.en
    code = "open('anything')"
    assert (
        load_study(
            write_study(folder, STUDY_CONFIG + f'source="{code}"\n' + QUESTION_CONFIG)
        ).source
        == code
    )
    with pytest.raises(InputError) as error:
        load_study(write_study(folder, STUDY_CONFIG + f'run="{code}"\n' + QUESTION_CONFIG))
    check_bilingual_error(error, "study.toml", "run")


@pytest.mark.parametrize("field", ["keep", "drop"])
def test_empty_filter(tmp_path: Path, field: str) -> None:
    """省略筛选项才表示不筛选，写空数组要指明哪一题需要修改。"""
    with pytest.raises(InputError) as error:
        load_study(write_study(tmp_path, STUDY_CONFIG + QUESTION_CONFIG + f"{field} = []\n"))
    check_bilingual_error(error, "study.toml", "questions[1]", field)


def test_empty_comparison(tmp_path: Path) -> None:
    """C 是存在的类型，但只出现在无条码细胞里。条件对照不能把空结果当作成功。"""
    config = STUDY_CONFIG + QUESTION_CONFIG + 'repeat = "rep"\nkeep = ["C"]\n'
    with pytest.raises(InputError) as error:
        load_study(write_study(tmp_path, config))
    check_bilingual_error(error, "study.toml", "questions[1]", "4", "6")
    assert "筛选后没有结局" in error.value.zh and "no outcomes" in error.value.en.lower()


@pytest.mark.parametrize(
    ("field", "setting", "top"),
    [
        ("fate_days", "[4, 6]", True),
        ("branch", '"well"', True),
        ("features", '"features.npz"', False),
        ("cells", '"cells.csv"', False),
    ],
)
def test_misplaced_setting(tmp_path: Path, field: str, setting: str, top: bool) -> None:
    """把字段整行挪错段，连必填项也要优先指出正确位置，并给出两行示例。"""
    line = f"{field} = {setting}\n"
    text = (STUDY_CONFIG + QUESTION_CONFIG).replace(line, "")
    with pytest.raises(InputError) as error:
        load_study(write_study(tmp_path, line + text if top else text + line))
    check_bilingual_error(error, "study.toml", field, "[[questions]]")
    for message in (error.value.zh, error.value.en):
        example = message.splitlines()[-2:]
        assert example[int(top)].startswith(f"{field} = ")
        assert example[int(not top)] == "[[questions]]"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", ""),
        ("same_start", None),
        ("source", 7),
        ("license", False),
        ("seed", True),
        ("folds", 1001),
        ("repeats", 0),
        ("library", "missing"),
        ("batch", "missing"),
        ("questions", ()),
        ("accepted", {"libraries": ""}),
    ],
)
def test_direct_study(field: str, value: object) -> None:
    """绕过配置文件也不能放宽研究字段的检查。"""
    study = memory_study()
    with pytest.raises(InputError) as error:
        make_bench(replace(study, **{field: value}), study.questions[0])
    check_bilingual_error(error, "missing" if value == "missing" else field)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("key", "A"),
        ("name", ""),
        ("question", None),
        ("shared", {}),
        ("branch", "bad"),
        ("start_days", (4,)),
        ("fate_days", (4, float("inf"))),
        ("outcome", "bad"),
        ("keep", ("bad",)),
        ("drop", ("bad",)),
        ("repeat", "bad"),
        ("strata", ("bad",)),
        ("unit", "cm"),
    ],
)
def test_direct_question(field: str, value: object) -> None:
    """直接创建题目同样检查日期、类型、单位、列名和必填说明。"""
    study = memory_study()
    q = replace(study.questions[0], **{field: value})
    with pytest.raises(InputError) as error:
        start_cells(replace(study, questions=(q,)), q)
    check_bilingual_error(
        error,
        "bad" if value in ("bad", ("bad",)) else "fate_days" if field == "start_days" else field,
    )
