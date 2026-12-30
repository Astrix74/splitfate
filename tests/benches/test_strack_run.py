"""用模拟谱系检查 STRACK 的体检、题目、对照以及评分门槛。"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from splitfate import load_study, write_clone_study


def sample(tmp_path: Path):
    """将模拟克隆分到两个供体，给部分来自不同供体的克隆设置相同的原始条码。"""
    path = write_clone_study(tmp_path / "culture", seed=7, clones=100)
    study = load_study(path)
    cells = study.cells
    names = sorted(set(cells.clone) - {""})
    batches = {c: "rep" + str(i % 2 + 1) for i, c in enumerate(names)}
    raw = {c: str(i // 2) for i, c in enumerate(names)}
    clones = np.array([raw[c] + "_" + batches[c] if c else "" for c in cells.clone])
    batch = np.array([batches.get(c, "rep1") for c in cells.clone])
    changed = replace(cells, clone=clones, columns={**cells.columns, "batch": batch})
    q = replace(study.questions[0], key="fate")
    return replace(
        study,
        cells=changed,
        batch="batch",
        questions=(q, replace(q, key="fate_all")),
        folds=2,
        repeats=1,
    )


def test_strack_checks(tmp_path: Path) -> None:
    """去后缀检查揭示跨供体同名，绝不改变原始身份。低于门槛或体检停止时禁止进入模型。"""
    from benches.strack.run import preflight

    study = sample(tmp_path)
    before = study.cells.clone.copy()
    with pytest.raises(ValueError, match="100"):
        preflight(study)
    with pytest.raises(ValueError, match="停止"):
        preflight(study, minimum=1)
    np.testing.assert_array_equal(before, study.cells.clone)


def test_fast_forest_scope(request: pytest.FixtureRequest) -> None:
    """仅对明确选用的小型集成测试缩小树数，已造好的模型和默认配置保持原样。"""
    from splitfate.models.baselines import CLASSIFIERS, REGRESSORS

    for methods in (CLASSIFIERS, REGRESSORS):
        assert methods["forest"]().estimator.n_estimators == 400
    existing = CLASSIFIERS["forest"]()
    request.getfixturevalue("small_forest")
    assert existing.estimator.n_estimators == 400
    for methods in (CLASSIFIERS, REGRESSORS):
        estimator = methods["forest"]().estimator
        assert (estimator.n_estimators, estimator.n_jobs) == (8, 1)
        assert (estimator.random_state, estimator.min_samples_leaf) == (0, 10)


@pytest.mark.usefixtures("small_forest")
def test_strack_report(tmp_path: Path) -> None:
    """主、次题和独立坐标对照均由实测留出分数生成，汇总不带细胞编号。"""
    from benches.strack.run import evaluate

    study = sample(tmp_path)
    cells = study.cells
    study = replace(
        study,
        cells=replace(
            cells,
            clone=np.array(
                [
                    str(c).replace("_", "x" + str(batch) + "_") if c else ""
                    for c, batch in zip(cells.clone, cells.columns["batch"], strict=True)
                ]
            ),
        ),
    )
    path = tmp_path / "early.npz"
    np.savez(path, cell=cells.cell, values=cells.features)
    report = evaluate(study, path, minimum=1, details=tmp_path / "details")
    assert (tmp_path / "details/clones-fate_all.csv").is_file()
    assert [q["key"] for q in report["questions"]] == ["fate", "fate_all"]
    assert report["sensitivity"]["early_only"]["forest"]["all_days_minus_early"]["estimate"] == 0
    assert report["sensitivity"]["barcode"]["status"] == "pass"
    assert "forecasts" not in str(report)
    for q in report["questions"]:
        assert q["result"]["entries"]["logistic"]["learning_curve"] is not None
        assert any(v["rule"] == "min2" for v in q["variants"])
