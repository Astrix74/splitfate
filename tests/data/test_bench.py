"""检查谱系试卷对齐以及逐细胞命运答卷的限制。"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from splitfate.data.bench import make_bench, read_fates
from splitfate.data.cells import load_study
from splitfate.data.config import load_bench
from splitfate.errors import InputError
from splitfate.grading.analysis import run
from splitfate.grading.checks import inspect
from tests.data.study_samples import (
    FEATURE_CONFIG,
    QUESTION_CONFIG,
    START_DAYS,
    STUDY_CONFIG,
    check_bilingual_error,
    memory_study,
    write_study,
)


def test_bitwise_equivalence(tmp_path: Path) -> None:
    """独立写两张通用表和同内容的谱系表。特征次序改变后，体检、上限、所有得分和区间仍逐位一致。"""
    groups = np.arange(16)
    features = np.column_stack([groups % 2, groups % 3]).astype(float)
    cells, observations, outcomes = (
        ["cell,clone,day,type,well"],
        ["group,z,w"],
        ["group,branch,outcome"],
    )
    for i in groups:
        observations.append(f"{i},{i % 2},{i % 3}")
        cells.append(f"e{i},{i},2,,")
        for j, well in enumerate(["x", "y"]):
            label = "AB"[(i + j * (i % 5 == 0)) % 2]
            cells.append(f"{well}{i},{i},4,{label},{well}")
            outcomes.append(f"{i},{well},{label}")
    for name, lines in [("o", observations), ("f", outcomes)]:
        (tmp_path / f"{name}.csv").write_text("\n".join(lines))
    direct = tmp_path / "bench.toml"
    direct.write_text("""name="试卷"
same_start="同一祖先"
question="会变成什么？"
shared="一起培养"
observations="o.csv"
outcomes="f.csv"
folds=2
repeats=1
""")
    config = (
        STUDY_CONFIG
        + FEATURE_CONFIG
        + "folds=2\nrepeats=1\n"
        + QUESTION_CONFIG.replace("[4, 6]", "[4]")
        + START_DAYS
    )
    path = write_study(tmp_path, config, "\n".join(cells))
    ids = np.array([line.split(",")[0] for line in cells[1:]])
    matrix = np.repeat(features, 3, axis=0)
    answers = {"各半": {"group": groups.astype(str), "A": [0.5] * 16, "B": [0.5] * 16}}
    expected = run(load_bench(direct), predictions=answers, learning_curve=False)
    assert set(expected.entries) == {"logistic", "forest", "各半"}
    checks = []
    for order in (np.arange(len(ids)), np.random.default_rng(0).permutation(len(ids))):
        np.savez(tmp_path / "features.npz", cell=ids[order], values=matrix[order])
        study = load_study(path)
        checks.append(inspect(study))
        actual = run(
            make_bench(study, study.questions[0]), predictions=answers, learning_curve=False
        )
        assert actual.ceiling == expected.ceiling
        assert actual.entries == expected.entries
    assert checks[0] == checks[1]


def test_read_fates() -> None:
    """按细胞和类别同时调序。只有观测的组可以缺席，单分支训练组必须有预测。"""
    study = memory_study()
    table = {"cell": ["b", "a"], "B": [0.25, 0.7], "A": [0.75, 0.3]}
    actual = read_fates(table, study, study.questions[0], [])
    np.testing.assert_array_equal(actual, [[0.3, 0.7], [0.75, 0.25], [np.nan, np.nan]])


@pytest.mark.parametrize(
    ("text", "field", "reason"),
    [
        ("cell,A,B\na,0,1", "b", "missing"),
        ("cell,A,B\na,0,1\na,1,0", "cell", "Duplicate"),
        ("cell,A,C\na,0,1", "B", "probability"),
        ("cell,A,B\na,inf,1", "A", "finite"),
        ("cell,A,B\na,-1,2", "A", "nonnegative"),
        ("cell,A,B\na,0,0.9", "1e-6", "sum"),
        ("cel,A,B\na,0,1", "cell", "spelling"),
    ],
)
def test_fate_errors(tmp_path: Path, text: str, field: str, reason: str) -> None:
    """逐细胞答卷和预测表遵守相同的概率规则，文件错误要保留实际位置。"""
    study = memory_study()
    file = tmp_path / "fates.csv"
    file.write_text(text)
    with pytest.raises(InputError) as error:
        read_fates(file, study, study.questions[0], [])
    check_bilingual_error(error, "fates.csv", field)
    assert reason in error.value.en


def test_fates_require_prediction_question() -> None:
    """只算上限、比较条件或按数值判卷的题目不能提交类型概率，也不能让类别占用编号列。"""
    study = memory_study()
    q = study.questions[0]
    study.cells.columns["number"] = np.full(len(study.cells.cell), "1")
    for change in ({"start_days": ()}, {"repeat": "well"}, {"outcome": "number"}):
        question = replace(q, **change)
        with pytest.raises(InputError) as error:
            read_fates({}, replace(study, questions=(question,)), question, [])
        check_bilingual_error(error, "start_days")
    labels = study.cells.type.astype("U4")
    labels[3] = "cell"
    with pytest.raises(InputError) as error:
        read_fates(
            {"cell": ["a"], "A": [1]},
            replace(study, cells=replace(study.cells, type=labels)),
            q,
            [],
        )
    check_bilingual_error(error, "cell")
