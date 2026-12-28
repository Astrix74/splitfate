"""检验谱系研究、内存数组与通用表使用同一套输入规则，按真实细胞编号核对打分。"""

import gzip
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from splitfate.data.bench import make_bench, start_cells
from splitfate.data.cells import cells_from_anndata, load_study
from splitfate.errors import InputError
from splitfate.grading.analysis import run
from splitfate.types import InputFile, Question, Study
from tests.data.study_samples import (
    CELL_IDS,
    CELLS_CSV,
    FEATURE_CONFIG,
    FEATURE_VALUES,
    QUESTION_CONFIG,
    START_DAYS,
    STUDY_CONFIG,
    check_bilingual_error,
    memory_study,
    write_study,
)


def test_gzip_and_questions(tmp_path: Path) -> None:
    """核对原始压缩文件的指纹及一项研究中三道题各自的筛法、观测、说明和分组设置。"""
    config = (
        STUDY_CONFIG.replace("cells.csv", "cells.csv.gz")
        + FEATURE_CONFIG
        + """
batch = "batch"
library = "lab"
accepted = { similarity = "核对过原始记录" }
source = "实验记录"
license = "Apache-2.0"
seed = 7
folds = 3
repeats = 2
"""
    )
    config += QUESTION_CONFIG + START_DAYS + 'drop = ["C"]\nstrata = ["batch","start_cells"]\n'
    config += (
        QUESTION_CONFIG.replace("day_6", "progress")
        + 'outcome = "progress"\nunit = "小时"\nkeep = ["A"]\n'
    )
    config += QUESTION_CONFIG.replace("day_6", "condition") + 'repeat = "rep"\n'
    path = write_study(tmp_path, config)
    csv = tmp_path / "cells.csv.gz"
    csv.write_bytes(gzip.compress(CELLS_CSV.encode("utf-8-sig")))
    npz = tmp_path / "features.npz"
    np.savez_compressed(npz, cell=CELL_IDS[::-1], values=FEATURE_VALUES[::-1])
    study = load_study(path)
    assert study.inputs == tuple(
        InputFile(p.name, sha256(p.read_bytes()).hexdigest(), 12) for p in (csv, npz)
    )
    assert study.accepted == {"similarity": "核对过原始记录"}
    assert study.batch == "batch" and study.library == "lab"
    assert set(study.cells.columns) == {"lab", "batch", "well", "progress", "rep"}
    np.testing.assert_array_equal(study.cells.features, FEATURE_VALUES)
    first, numeric, condition = study.questions
    assert first.strata == ("batch", "start_cells") and first.fate_days == (4, 6)
    assert condition.repeat == "rep"
    bench = make_bench(study, first)
    assert bench.name == "血细胞 · 成熟类型"
    assert (bench.question, bench.shared, bench.same_start) == (
        "会变成什么？",
        "一起培养",
        "来自同一祖先",
    )
    assert (bench.source, bench.license, bench.seed, bench.folds, bench.repeats) == (
        "实验记录",
        "Apache-2.0",
        7,
        3,
        2,
    )
    np.testing.assert_array_equal(bench.outcomes["group"], ["01", "01", "01", "1", "1"])
    np.testing.assert_array_equal(bench.outcomes["branch"], ["a", "a", "b", "a", "b"])
    np.testing.assert_array_equal(bench.outcomes["outcome"], ["B", "A", "A", "B", "A"])
    np.testing.assert_array_equal(start_cells(study, first), [0, 1, 3, 11])
    np.testing.assert_array_equal(bench.observations["group"], ["01", "1", "3", "01"])
    np.testing.assert_array_equal(bench.observations["x1"], [0, 2, 6, 22])
    second = make_bench(study, numeric)
    assert second.observations is None and second.unit == "小时"
    assert not len(start_cells(study, numeric))
    np.testing.assert_array_equal(second.outcomes["value"], [0.9, 0.8])


def test_minimal_study(tmp_path: Path) -> None:
    """只填写必填项时按类型算上限。观测为空，额外列不读也不校验。"""
    study = load_study(str(write_study(tmp_path)))
    (q,) = study.questions
    assert q.outcome == "type"
    assert (study.seed, study.folds, study.repeats) == (0, 5, 5)
    assert set(study.cells.columns) == {"well"}
    assert study.cells.features is None and study.accepted == {}
    assert make_bench(study, q).observations is None


def test_anndata() -> None:
    """只有 obs_names 和 obs 时也能读表，有坐标时按原次序配给每个细胞。"""
    study = memory_study()
    cells = study.cells
    assert cells.clone.tolist() == ["01", "1", "", "01", "1", "01", "3"]
    assert cells.type.tolist()[:3] == ["", "", ""]
    np.testing.assert_array_equal(cells.features, FEATURE_VALUES[:7])
    assert start_cells(study, study.questions[0]).tolist() == [0, 1, 6]
    data = SimpleNamespace(obs_names=["e"], obs={"x": ["01"], "y": [1], "z": [""]})
    assert cells_from_anndata(data, clone="x", day="y", type="z").features is None
    with pytest.raises(InputError) as error:
        cells_from_anndata(data, clone="bad", day="y", type="z")
    check_bilingual_error(error, "bad", "x", "AnnData.obs")
    with pytest.raises(InputError) as error:
        cells_from_anndata(data, clone="x", day="y", type="z", features="bad")
    check_bilingual_error(error, "bad", "AnnData.obsm")


def test_anndata_cannot_replace_clone() -> None:
    """24 个克隆的两孔结局本来完全一致。错用另一列会把每个克隆配给相反类型。"""
    ids = np.arange(24)
    obs = {
        "barcode": np.tile(ids, 2).astype(str),
        "clone": np.r_[ids, ids ^ 1].astype(str),
        "well": np.repeat(["a", "b"], 24),
        "day": np.full(48, 6),
        "type": np.tile(["A", "B"], 24),
    }
    adata = SimpleNamespace(obs_names=np.arange(48).astype(str), obs=obs)
    question = Question("fate", "类型", "成熟类型是什么？", "同一祖先", (6,), "well")

    def ceiling(source: str, *extra: str) -> float:
        """直接用转换后的细胞组装题目，检查判卷实际使用的克隆。"""
        cells = cells_from_anndata(
            adata, clone=source, day="day", type="type", columns=("well", *extra)
        )
        study = Study("两孔", "同一祖先", cells, (question,))
        return run(make_bench(study, question)).ceiling.estimate

    assert ceiling("barcode") == 1
    assert ceiling("clone") == -1
    with pytest.raises(InputError) as error:
        ceiling("barcode", "clone")
    check_bilingual_error(error, "AnnData.obs", "barcode", "clone", "columns")
    assert "改名" in error.value.zh and "rename" in error.value.en.lower()


@pytest.mark.parametrize("key", ["cell", "clone", "day", "type"])
def test_anndata_reserved_columns(key: str) -> None:
    """细胞编号只取 obs_names。其余三列即使指定的是同一个来源，也要提示去掉重复项。"""
    obs = {"cell": ["x"], "clone": ["g"], "day": [6], "type": ["A"]}
    adata = SimpleNamespace(obs_names=["c"], obs=obs)
    with pytest.raises(InputError) as error:
        cells_from_anndata(adata, clone="clone", day="day", type="type", columns=(key,))
    check_bilingual_error(error, "AnnData.obs", "columns", key)
    if key == "cell":
        check_bilingual_error(error, "obs_names")
        assert "改名" in error.value.zh
    else:
        assert "不必重复" in error.value.zh and "again" in error.value.en
