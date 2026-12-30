"""核验按克隆保留早期观测、分孔计数和两种坐标对齐的规则。"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from benches.cohort import Cohort, aligned, cohort, describe
from splitfate import Cells, Check, Question, Study


def _study() -> Study:
    """合成四个有结局的克隆和一个仅测早期的克隆，故意交错批次和细胞行序。"""
    early = "aabce"
    late = "aaabbcdd"
    cells = Cells(
        cell=np.array(list("baecdfghijklm")),
        clone=np.array(list(early + late)),
        day=np.array([1.0] * len(early) + [2.0] * len(late)),
        type=np.array([""] * len(early) + list("XYXXYXYX")),
        columns={"well": np.array(list("-----11212112")), "batch": np.array(list("1211111111111"))},
        features=np.arange(26, dtype=float).reshape(-1, 2),
    )
    q = Question("fate", "各孔", "命运", "共同", (2.0,), "well", (1.0,), keep=("X", "Y"))
    return Study("观察", cells, (q,), batch="batch", coordinates="unbarcoded")


def test_cohort_counts() -> None:
    """双孔与单孔训练、双早评估、无早期和无结局样本都有独立计数。"""
    c = cohort(_study(), ("X", "Y"))
    assert c.ids.tolist() == ["a", "b", "c"]
    assert c.counts.tolist() == [[[1, 1], [1, 0]], [[1, 0], [0, 1]], [[1, 0], [0, 0]]]
    np.testing.assert_allclose(c.targets, [[0.75, 0.25], [0.5, 0.5], [1, 0]])
    assert c.batches[0].tolist() == ["2", "1"]
    assert c.xs[0].tolist() == [[2, 3], [0, 1]]
    assert c.paired.tolist() == [True, True, False]
    assert c.take(c.sizes >= 2).ids.tolist() == ["a"]
    info = describe(c)
    assert (info["all_pairs"], info["graded"], info["single"], info["early_only"]) == (3, 2, 1, 1)
    assert info["without_early"] == 1 and info["double_graded"] == 1
    assert info["graded_support"] == [2, 2]
    assert info["double_mixed"] == 1


def test_cohort_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """入选名单、分支和正式体检都能拦下不符合预设的任务。"""
    study = _study()
    with pytest.raises(ValueError, match="类别"):
        cohort(study, ("X", "Z"))
    cols = dict(study.cells.columns)
    cols["well"] = np.array(["1"] * len(study.cells.cell))
    with pytest.raises(ValueError):
        cohort(replace(study, cells=replace(study.cells, columns=cols)), ("X", "Y"))
    monkeypatch.setattr("benches.cohort.inspect_study", lambda _: (Check("fictitious", "stop"),))
    with pytest.raises(ValueError, match="体检"):
        cohort(study, ("X", "Y"))


def test_cohort_isolation() -> None:
    """无论晚期表达如何替换，送给后续模型的观测都没有任何晚期行。"""
    study = _study()
    x = study.cells.features.copy()
    x[5:] += 100
    changed = replace(study, cells=replace(study.cells, features=x))
    a, b = (cohort(s, ("X", "Y")) for s in (study, changed))
    for left, right in zip(a.xs, b.xs, strict=True):
        np.testing.assert_array_equal(left, right)
        assert np.max(left) < 10
    with pytest.raises(ValueError):
        a.take(np.array([True]))


def test_aligned_coordinates(tmp_path: Path) -> None:
    """特征次序可重排，重复编号、错误维度和非有限值不能被悄悄填补。"""
    study = _study()
    path = tmp_path / "alt.npz"
    ids = study.cells.cell[::-1].copy()
    values = study.cells.features[::-1].copy()
    np.savez(path, cell=ids, values=values)
    np.testing.assert_array_equal(aligned(study, path).cells.features, study.cells.features)
    for bad in (values[:-1], values[:, :1], values * np.nan):
        np.savez(path, cell=ids, values=bad)
        with pytest.raises(ValueError):
            aligned(study, path)
    ids[0] = ids[1]
    np.savez(path, cell=ids, values=values)
    with pytest.raises(ValueError):
        aligned(study, path)


def test_single_branch_task() -> None:
    """辅助任务可以给出逐克隆目标，绝不把仅有的一支重复使用来计算上限。"""
    c = cohort(_study(), ("X", "Y"))
    one = Cohort(c.ids, c.xs, c.batches, c.counts[:, :1], c.classes, ("single",))
    assert not one.paired.any()
    np.testing.assert_allclose(one.targets, [[0.5, 0.5], [1, 0], [1, 0]])
    with pytest.raises(ValueError, match="两"):
        one.proportions()
    with pytest.raises(ValueError):
        replace(one, counts=one.counts * 0)
    with pytest.raises(ValueError):
        replace(one, ids=np.array(["a", "a", "c"]))
