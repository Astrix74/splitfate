"""从缺少选项的列清单走到可直接检查的研究，核对两种文件的命令和逐题提醒。"""

import shlex
import tomllib
from pathlib import Path
from shutil import copyfile

import h5py
import pytest

from splitfate import load_study, run_study
from splitfate.cli.main import main
from splitfate.report.layout import display_width
from splitfate.report.overview import render
from splitfate.report.wording import warning
from splitfate.scoring.rules import RULES

_SAMPLE = Path(__file__).parents[1] / "data/anndata-0.14.0.h5ad"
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
    clone = next(line for line in out.splitlines() if line.strip().startswith("clone_id "))
    assert clone.split()[:3] == ["clone_id", "2", "1"]
    config = tmp_path / "study.toml"
    assert shlex.split(out.splitlines()[-1])[:3] == ["splitfate", "run", str(config)]
    text = config.read_text()
    settings = tomllib.loads(text)
    assert settings["columns"] == {"day": "time", "type": "cell_type", "clone": "clone_id"}
    assert settings["days"] == {"Day 2": 2, "Day 4": 4}
    assert '"Day 2" = 2,' in text and '"Day 4" = 4 }' in text
    assert "fate_days = [4]" in text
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
    assert "X_pca (7 x 2)" in out and "Row names (cell IDs)" in out and "notes" in out
    assert "Selected clone" not in out and "Selected well" in out
    assert not (tmp_path / "other.toml").exists()
    command = shlex.split(out.splitlines()[-1])
    assert command[:3] == ["splitfate", "init", str(path)]
    assert command[command.index("--start-days") + 1] == "2"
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
    """配置读不通时删除新文件。读通后才发现数据没有变异时仍留给用户核对。"""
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
    assert not (tmp_path / "study.toml").exists()
    path.write_text(_CSV.replace("B", "A"))
    assert main(args) == 2
    assert (tmp_path / "study.toml").exists()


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
    monkeypatch.setattr("splitfate.grading.analysis.CLASSIFIERS", {})
    report = run_study(load_study(config), walk=False, learning_curve=False)
    scored, ceiling = report.questions
    code = "coordinate_leakage"
    assert scored.result.timepoints[0].warnings.count(code) == expected
    assert code not in ceiling.result.timepoints[0].warnings
    for lang in ("zh", "en"):
        assert main(["check", str(config), "--lang", lang]) == 0
        prefix = warning(code, lang == "zh")[:12]
        assert capsys.readouterr().out.count(prefix) == expected
        assert render(RULES, report, lang, 150, False).count(prefix) == expected
        assert main(["check", str(config), "--question", "ceiling", "--lang", lang]) == 0
        assert prefix not in capsys.readouterr().out


def test_published_studies() -> None:
    """用各份已提交配置核对主坐标来源。移植和细胞因子的坐标只用于体检，不能引入提醒。"""
    benches = Path(__file__).parents[2] / "benches"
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
    error = capsys.readouterr().err
    assert 'missing = ["nan"]' in error and "obs 第 7 条数据" in error


def test_quickstart_init_csv(tmp_path: Path) -> None:
    """标准 CSV 列名无需映射，生成的配置可直接交给独立方法脚本。"""
    quick = Path(__file__).parents[2] / "benches/quickstart"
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
    assert "start_days = [2]" in config.read_text() and "fate_days = [6]" in config.read_text()
    assert main(["check", str(config)]) == 0


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_inspection_stop_keeps_config(
    tmp_path: Path, lang: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """每对姐妹都分属不同类型，触发相似度停止。保留的配置可按原命令复查。"""
    path = tmp_path / "cells.csv"
    path.write_text(
        "cell,clone,day,type,well\n"
        + "".join(f"a{i},g{i},6,A,1\nb{i},g{i},6,B,2\n" for i in range(120))
    )
    target = tmp_path / "check me.toml"
    args = ["init", str(path), "--lang", lang, "--fate-days", "6", "--out", target.name]
    assert main(args) == 3
    assert target.is_file()
    out = capsys.readouterr().out
    assert "accepted" in out and "splitfate run" not in out
    assert ("请先核对" if lang == "zh" else "Review") in out
    command = shlex.split(out.splitlines()[-1])
    assert command[:3] == ["splitfate", "check", str(target)]
    assert main(command[1:]) == 3
    assert main(args) == 2 and "--out" in capsys.readouterr().err


def test_integer_clone_ids(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """整数数组里的 -1 表示未测到条码，零号克隆正常参加统计和检查。"""
    path = tmp_path / "sample.h5ad"
    copyfile(_SAMPLE, path)
    with h5py.File(path, "r+") as file:
        del file["obs/clone_id"]
        file["obs/clone_id"] = [0, -1, 0, 0, 1, 1, -1]
    assert main(["init", str(path), "--fate-days", "4"]) == 0
    out = capsys.readouterr().out
    assert 'missing = ["-1"]' in out
    assert '最大克隆 "0" 有 3 个细胞，占带条码细胞的 60.0%' in out
    config = tmp_path / "study.toml"
    assert load_study(config).cells.clone.tolist() == ["0", "", "0", "0", "1", "1", ""]
    config.write_text(config.read_text().replace('missing = ["-1"]', ""))
    assert main(["check", str(config)]) == 2
    assert 'missing = ["-1"]' in capsys.readouterr().err


@pytest.mark.parametrize("n", [9, 10, 11])
@pytest.mark.parametrize("lang", ["zh", "en"])
def test_clone_share_threshold(
    tmp_path: Path, n: int, lang: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """即使只看清单也显示最大克隆。占比只按带条码细胞计算，刚好一成不提醒。"""
    path = tmp_path / "cells.csv"
    path.write_text(
        "cell,clone,day,type,well\n"
        + "".join(f"{i},{i // 2},6,A,1\n" for i in range(n * 2))
        + "blank,,6,B,1\nna,NA,6,B,1\nother,-1,6,B,1\n"
    )
    assert main(["init", str(path), "--lang", lang]) == 2
    out = capsys.readouterr().out
    assert (
        '最大克隆 "0" 有 2 个细胞' if lang == "zh" else 'largest clone, "0", has 2 cells'
    ) in out
    assert f"{1 / n:.1%}" in out
    assert (("请确认" if lang == "zh" else "Confirm") in out) == (n < 10)


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_column_width_and_index(
    tmp_path: Path, lang: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """中文、组合附标和长例子共用显示列宽。h5ad 的行名不用磁盘里的保留名。"""
    path = tmp_path / "sample.h5ad"
    copyfile(_SAMPLE, path)
    with h5py.File(path, "r+") as file:
        file.move("obs/barcode", "obs/_index")
        file["obs"].attrs["_index"] = "_index"
        file["obs/名字e\u0301"] = ["表达" * 100] * 7
    assert main(["init", str(path), "--lang", lang]) == 2
    out = capsys.readouterr().out
    rows = out.splitlines()
    index = "行名（细胞编号）" if lang == "zh" else "Row names (cell IDs)"
    start = next(i for i, line in enumerate(rows) if index in line)
    body = rows[start : start + 8]
    assert "_index" not in "\n".join(body)
    assert len(body) == 8 and all(display_width(line) <= 80 for line in body)
    assert "名字e\u0301" in body[-1] and body[-1].endswith("…")
    assert len({display_width(line[: line.index('"')]) for line in body}) == 1


def test_day_precision_in_suggestion(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """补全命令中整天去掉小数点，小数日期保留原精度。"""
    path = tmp_path / "cells.csv"
    path.write_text(_CSV.replace("well", "where"))
    assert main(["init", str(path), "--start-days", "2.50123456", "--fate-days", "4", "6.0"]) == 2
    line = capsys.readouterr().out.splitlines()[-1]
    assert "--start-days 2.50123456 --fate-days 4 6 " in line


@pytest.mark.parametrize("lang", ["zh", "en"])
@pytest.mark.parametrize(
    ("option", "label", "number"),
    [("--start-days", "Day 2", "2"), ("--fate-days", "Day 4.5", "4.5")],
)
def test_day_arguments(
    lang: str, option: str, label: str, number: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """日期列允许文字，命令行只收数字。报错要点明错在哪个值并给出可照抄的改法。"""
    assert main(["init", "sample.h5ad", "--lang", lang, option, "1", label]) == 2
    error = capsys.readouterr().err
    assert ("数字" if lang == "zh" else "number") in error
    assert label in error and f"{option} {number}" in error
