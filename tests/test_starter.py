"""从缺少选项的列清单走到可直接检查的研究，核对两种文件的命令和逐题提醒。"""

import shlex
import tomllib
from pathlib import Path
from shutil import copyfile

import h5py
import pytest

from splitfate import load_study, run_study
from splitfate.cli import main
from splitfate.overview import render
from splitfate.wording import warning

_SAMPLE = Path(__file__).parent / "data/anndata-0.14.0.h5ad"
_CSV = """cell,clone_id,time,cell_type,well
a,01,Day 2,NA,
b,02,Day 2,NA,
c,01,Day 4,A,a
d,01,Day 4,A,b
e,02,Day 4,B,a
f,02,Day 4,B,b
g,unassigned,Day 4,B,
"""


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_csv_init(tmp_path: Path, lang: str, capsys: pytest.CaptureFixture[str]) -> None:
    """从日期和缺失写法生成可运行的配置。命令和 TOML 都必须正确转义带空格、引号的名字。"""
    path = tmp_path / "study data.csv"
    path.write_text(_CSV.replace("well", "we'll"))
    args = ["init", str(path), "--lang", lang, "--branch", "we'll", "--fate-days", "4"]
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "clone_id" in out and "Day 2" in out and "days =" in out and "missing =" in out
    assert ("2 种取值，缺失 1 个" if lang == "zh" else "2 distinct, 1 missing") in out
    config = tmp_path / "study.toml"
    assert shlex.split(out.splitlines()[-1])[:3] == ["splitfate", "run", str(config)]
    text = config.read_text()
    settings = tomllib.loads(text)
    assert settings["columns"] == {"day": "time", "type": "cell_type", "clone": "clone_id"}
    assert settings["days"] == {"Day 2": 2, "Day 4": 4}
    assert settings["missing"] == ["NA", "unassigned"]
    assert settings["questions"][0]["branch"] == "we'll"
    assert "coordinates" not in settings
    assert "#" in text and "same_start" in text and "shared" in text
    assert main(["check", str(config), "--lang", lang]) == 0
    assert "coordinates" not in capsys.readouterr().out
    assert main(args) == 2
    assert "--out" in capsys.readouterr().err and config.read_text() == text
    assert main(args + ["--out", "new.toml"]) == 0
    assert (tmp_path / "new.toml").read_text() == text


def test_h5ad_missing_options(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """有两列像条码时不能猜。补全提示须保留已选项，填入缺少的值即可直接执行。"""
    path = tmp_path / "my sample.h5ad"
    copyfile(_SAMPLE, path)
    with h5py.File(path, "r+") as file:
        file["obs/clone"] = file["obs/clone_id"]
    args = ["init", str(path), "--lang", "en", "--start-days", "2", "--out", "other.toml"]
    assert main(args) == 2
    out = capsys.readouterr().out
    assert "X_pca (7 x 2)" in out and "7 distinct" in out and "notes" in out
    assert "Selected clone" not in out and "Selected well" in out
    assert not (tmp_path / "other.toml").exists()
    command = shlex.split(out.splitlines()[-1])
    assert command[:3] == ["splitfate", "init", str(path)]
    for flag, expected in [
        ("--clone", "COLUMN"),
        ("--features", "FEATURES"),
        ("--fate-days", "DAY"),
    ]:
        assert command[command.index(flag) + 1] == expected
    values = {"COLUMN": "clone_id", "DAY": "4", "FEATURES": "X_pca"}
    assert main([values.get(v, v) for v in command[1:]]) == 0
    assert main(["check", str(tmp_path / "other.toml")]) == 0


def test_bad_columns_and_dates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """不能确定列或日期时要给补救方法。生成后不能通过检查的文件不应留在磁盘上。"""
    path = tmp_path / "cells.csv"
    args = ["init", str(path), "--fate-days", "4"]
    path.write_text(_CSV.replace("well", "where"))
    assert main(args) == 2
    assert "--branch" in capsys.readouterr().out
    assert main(args + ["--branch", "absent"]) == 2
    assert "where" in capsys.readouterr().err
    for label in ("early", "Day 2-3"):
        path.write_text(_CSV.replace("Day 2", label))
        assert main(args) == 2
        error = capsys.readouterr().err
        assert "days" in error and label in error and "time" in error
    path.write_text(_CSV)
    assert main(args + ["--out", str(tmp_path.parent / "elsewhere.toml")]) == 2
    assert "--out" in capsys.readouterr().err
    assert main(args + ["--start-days", "2", "--features", "absent.npz"]) == 2
    assert "absent.npz" in capsys.readouterr().err
    path.write_text(_CSV.replace("B", "A"))
    assert main(args) == 2
    assert not (tmp_path / "study.toml").exists()


@pytest.mark.parametrize("source", [None, "all", "unbarcoded", "early", "fixed"])
def test_warning_by_question(
    tmp_path: Path,
    source: str | None,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """同一研究共用特征，只有使用特征打分的题才可能提醒。检查和成绩单使用相同文案。"""
    path = tmp_path / "sample.h5ad"
    copyfile(_SAMPLE, path)
    assert (
        main(["init", str(path), "--features", "X_pca", "--start-days", "2", "--fate-days", "4"])
        == 0
    )
    capsys.readouterr()
    config = tmp_path / "study.toml"
    top, question = config.read_text().split("[[questions]]")
    if source:
        top += f'coordinates = "{source}"\n'
    other = question.replace('"fate"', '"ceiling"').split("start_days")[0]
    config.write_text(top + "[[questions]]" + question + "[[questions]]" + other)
    expected = int(source in (None, "all"))
    monkeypatch.setattr("splitfate.analysis.CLASSIFIERS", {})
    report = run_study(load_study(config), walk=False, learning_curve=False)
    scored, ceiling = report.questions
    code = "coordinate_leakage"
    assert scored.result.timepoints[0].warnings.count(code) == expected
    assert code not in ceiling.result.timepoints[0].warnings
    for lang in ("zh", "en"):
        assert main(["check", str(config), "--lang", lang]) == 0
        prefix = warning(code, lang == "zh")[:12]
        assert capsys.readouterr().out.count(prefix) == expected
        assert render(report, lang, 150, False).count(prefix) == expected
        assert main(["check", str(config), "--question", "ceiling", "--lang", lang]) == 0
        assert prefix not in capsys.readouterr().out


def test_published_studies() -> None:
    """用各份已提交配置核对主坐标来源。移植和细胞因子的坐标只用于体检，不能引入提醒。"""
    benches = Path(__file__).parents[1] / "benches"
    for name in (
        "larry/culture",
        "celltag/culture",
        "larry/transplant",
        "larry/cytokines",
        "quickstart",
    ):
        data = tomllib.loads((benches / name / "study.toml").read_text())
        if name.endswith("culture"):
            assert data["coordinates"] == "unbarcoded"
        elif name == "quickstart":
            assert data["coordinates"] == "fixed"
        else:
            assert "features" in data and "coordinates" not in data
            assert not any(q.get("start_days") for q in data["questions"])


def test_h5ad_text_dates_and_sentinels(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """在真实 h5ad 中换用文字日期和缺失标记，检查 init 和正式读取都按原列名处理。"""
    path = tmp_path / "sample.h5ad"
    copyfile(_SAMPLE, path)
    with h5py.File(path, "r+") as file:
        del file["obs/time"]
        file["obs/time"] = [b"D2.5"] * 2 + [b"Day 4"] * 5
        del file["obs/clone_id"]
        file["obs/clone_id"] = [b"01", b"02", b"01", b"01", b"02", b"02", b"nan"]
    assert main(["init", str(path), "--fate-days", "4"]) == 0
    out = capsys.readouterr().out
    assert "D2.5" in out and "days =" in out and 'missing = ["nan"]' in out
    config = tmp_path / "study.toml"
    study = load_study(config)
    assert study.cells.clone[-1] == "" and study.cells.day[0] == 2.5
    assert study.cells.features is None
    config.write_text(config.read_text().replace('missing = ["nan"]', ""))
    assert main(["check", str(config)]) == 2
    assert 'missing = ["nan"]' in capsys.readouterr().err


def test_quickstart_init_csv(tmp_path: Path) -> None:
    """标准 CSV 列名无需映射，生成的配置可直接交给独立方法脚本。"""
    quick = Path(__file__).parents[1] / "benches/quickstart"
    for name in ("cells.csv.gz", "features.npz"):
        copyfile(quick / name, tmp_path / name)
    path = tmp_path / "cells.csv.gz"
    args = [
        "init",
        str(path),
        "--start-days",
        "2",
        "--fate-days",
        "6",
        "--features",
        "features.npz",
        "--drop",
        "未分化",
    ]
    assert main(args) == 0
    config = tmp_path / "study.toml"
    settings = tomllib.loads(config.read_text())
    assert not {"columns", "days", "missing", "coordinates"} & settings.keys()
    assert settings["questions"][0]["drop"] == ["未分化"]
    assert main(["check", str(config)]) == 0
