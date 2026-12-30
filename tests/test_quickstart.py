"""核对仓库自带的小研究能重建，且从两张通用表判卷会得到完全相同的分数。"""

import gzip
import re
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from benches.quickstart.prepare import prepare
from splitfate import load_bench, load_study, run, run_study

_QUICK = Path(__file__).parents[1] / "benches" / "quickstart"


@pytest.mark.parametrize("name", ["README.md", "README.en.md"])
def test_readme_study(tmp_path: Path, name: str) -> None:
    """从首页只复制谱系表和配置。四个克隆与手算题相同，不需要特征就能得到上限。"""
    text = (Path(__file__).parents[1] / name).read_text(encoding="utf-8")
    for suffix, file in (("csv", "cells.csv"), ("toml", "study.toml")):
        block = re.search(rf"```{suffix}\n(.*?)\n```", text, re.DOTALL)
        assert block is not None
        (tmp_path / file).write_text(block[1] + "\n", encoding="utf-8")
    report = run_study(load_study(tmp_path / "study.toml"))
    assert report.study.clones == 4
    result = report.questions[0].result
    assert result and result.ceiling.estimate == pytest.approx(4 / 7)


def test_quickstart_language() -> None:
    """只替换英语读者看到的四项文字，不能改筛法、细胞表或特征。"""
    translated = _QUICK / "study.en.toml"
    assert "benches/quickstart/study.en.toml" in (_QUICK.parents[1] / "README.en.md").read_text()
    actual = tomllib.loads(translated.read_text())
    original = tomllib.loads((_QUICK / "study.toml").read_text())
    for a, b, key in [
        (actual, original, "name"),
        *(
            (actual["questions"][0], original["questions"][0], k)
            for k in ("name", "question", "shared")
        ),
    ]:
        assert a[key].isascii() and a[key] != b[key]
        a[key] = b[key]
    assert actual == original
    assert load_study(translated).name == "Simulated clones"


def test_rebuild_quickstart(tmp_path: Path) -> None:
    """重建全部文件。不同平台的压缩头和压缩算法可能不同，按解压后的原文和数组逐位比较。"""
    prepare(tmp_path)
    assert sum(p.stat().st_size for p in _QUICK.iterdir() if p.is_file()) <= 200_000
    assert {p.name for p in tmp_path.iterdir()} == {
        "study.toml",
        "cells.csv.gz",
        "features.npz",
        "bench.toml",
        "outcomes.csv",
        "observations.csv",
        "predictions.csv",
    }
    for path in tmp_path.iterdir():
        original = _QUICK / path.name
        if path.suffix == ".npz":
            with np.load(original) as saved, np.load(path) as rebuilt:
                assert saved.files == rebuilt.files == ["cell", "values"]
                for key in saved.files:
                    np.testing.assert_array_equal(saved[key], rebuilt[key], strict=True)
        elif path.suffix == ".gz":
            assert gzip.decompress(original.read_bytes()) == gzip.decompress(path.read_bytes())
        else:
            assert original.read_bytes() == path.read_bytes()


def test_same_scores_and_forecasts() -> None:
    """两种输入用同一份试交表和相同分组，保留真实的逻辑回归和森林，逐位比较整份成绩。"""
    study = load_study(_QUICK / "study.toml")
    bench = load_bench(_QUICK / "bench.toml")
    assert (study.seed, study.folds, study.repeats) == (bench.seed, bench.folds, bench.repeats)
    predictions = {"只看表达": _QUICK / "predictions.csv"}
    # 两折一轮就足以发现特征精度改变、观测错位以及遗漏单分支训练克隆。
    summary = run_study(
        replace(study, folds=2, repeats=1),
        predictions=predictions,
        walk=False,
        learning_curve=False,
    )
    assert (summary.study.cells, summary.study.clones, summary.study.days) == (2422, 120, (2, 6))
    result = summary.questions[0].result
    direct = run(replace(bench, folds=2, repeats=1), predictions=predictions, learning_curve=False)
    assert result is not None and list(result.entries) == ["logistic", "forest", "只看表达"]
    assert result == replace(direct, inputs=result.inputs, bench=result.bench)
    assert summary.inputs == result.inputs == (*study.inputs, direct.inputs[-1])
