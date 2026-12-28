"""核对训练前检查、克隆数、漏交的观测与分折文件。"""

from pathlib import Path
from unicodedata import east_asian_width

import pytest

from splitfate import load_bench, run
from splitfate.cli.main import main
from tests.cli.examples import read_csv, write_tiny_bench
from tests.data.paths import HAND, QUICKSTART


def test_check(capsys: pytest.CaptureFixture[str]) -> None:
    """先说能否判卷，再列克隆数和下一步。少量评估克隆只提醒一次，不输出 Python 警告。"""
    assert main(["check", str(QUICKSTART / "bench.toml")]) == 0
    output = capsys.readouterr()
    assert not output.err
    assert output.out.startswith("  检查通过")
    assert "评估克隆 89" in output.out and "训练的克隆 115" in output.out
    assert "全部成对克隆 89" in output.out and "不足 50" not in output.out
    assert "check" in output.out.splitlines()[-1] and "--out" in output.out.splitlines()[-1]
    assert "splitfate run" not in output.out
    assert "未参与评估 31 个克隆" in output.out and "缺少观测的成对克隆 0" in output.out
    assert "只有观测没有结局的克隆 5（g0011、g0035、g0048、g0083、g0106）" in output.out
    assert main(["check", str(HAND / "bench.toml")]) == 0
    output = capsys.readouterr()
    assert not output.err and output.out.count("评估克隆不足 50 个") == 1
    assert main(["check", str(HAND / "bench.toml"), "--lang", "en"]) == 0
    output = capsys.readouterr()
    assert not output.err and output.out.count("Fewer than 50 clones qualify for scoring") == 1


@pytest.mark.parametrize(
    ("total", "rare", "warn"),
    [
        (50, 1, True),
        (50, 19, True),
        (50, 20, False),
        (100, 20, False),
        (101, 20, True),
        (246, 49, True),
        (300, 50, False),
    ],
)
def test_rare_outcomes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], total: int, rare: int, warn: bool
) -> None:
    """逐一跨过 20 个克隆、五分之一和 50 个克隆的边界。每个克隆两条同类记录，上限范围窄到一个点。"""
    config = tmp_path / "bench.toml"
    config.write_bytes((HAND / "bench.toml").read_bytes())
    labels = "a" * (total - rare) + "b" * rare
    rows = "".join(f"{i},{b},{label}\n" for i, label in enumerate(labels) for b in "AB")
    (tmp_path / "outcomes.csv").write_text("clone,branch,outcome\n" + rows)
    for lang, phrase in [("zh", "五分之一"), ("en", "one fifth")]:
        assert main(["check", str(config), "--lang", lang]) == 0
        assert (phrase in capsys.readouterr().out) == warn
    point = run(load_bench(config))
    assert point.ceiling.low == point.ceiling.high == 1
    assert ("rare_outcomes" in point.warnings) == warn


def test_rare_outcomes_use_only_scored_clones(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """少见的两类出现在同一批 20 个克隆里，其中一个克隆缺观测。其余每个克隆只能算一次。"""
    rows = "".join(f"{i},A,c\n{i},B,c\n" for i in range(51))
    mixed = "".join(f"{i},A,a\n{i},A,b\n" for i in range(20))
    config = write_tiny_bench(tmp_path, "clone,branch,outcome\n" + rows + mixed)
    for start in (1, 0):
        (tmp_path / "x.csv").write_text("clone,x\n" + "".join(f"{i},0\n" for i in range(start, 51)))
        assert main(["check", str(config)]) == 0
        assert ("五分之一" in capsys.readouterr().out) == (start == 1)


@pytest.mark.parametrize("lang", ["zh", "en"])
@pytest.mark.parametrize("width", [60, 80])
def test_check_shows_unmatched_clone_ids(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    lang: str,
    width: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """部分组缺观测仍能判卷。每项只列前五个不同克隆编号，保留前导零，不把单分支克隆算作缺观测。"""
    config = write_tiny_bench(
        tmp_path,
        "clone,branch,outcome\nsingle,A,1\n"
        + "".join(f"{i:03d},{b},{i % 2}\n" for i in range(20, 0, -1) for b in "AB"),
    )
    (tmp_path / "x.csv").write_text(
        "clone,x\n101,0\n" + "".join(f"{i:03d},1\n" for i in [*range(7, 21), *range(106, 100, -1)]),
        encoding="utf-8",
    )
    monkeypatch.setenv("COLUMNS", str(width))
    assert main(["check", str(config), "--lang", lang]) == 0
    output = capsys.readouterr()
    assert not output.err
    assert all(
        sum(1 + (east_asian_width(c) in "WF") for c in line) <= width
        for line in output.out.splitlines()
    )
    joined = " ".join(output.out.split())
    if lang == "zh":
        assert "评估克隆 14" in output.out and "未参与评估 13 个克隆" in output.out
        assert "缺少观测的成对克隆 6（001、002、003、004、005）" in output.out
        assert "只有观测没有结局的克隆 6（101、102、103、104、105）" in output.out
    else:
        assert "Clones to score 14" in output.out and "Not scored 13" in output.out
        assert "Pairs missing observations 6 (001, 002, 003, 004, 005)" in joined
        assert "Observations without outcomes 6 (101, 102, 103, 104, 105)" in joined
    assert "006" not in output.out and "106" not in output.out


@pytest.mark.parametrize(
    ("first", "second", "prediction"), [("0", "1e-200", "1"), ("1e-55", "1e-50", "1e100")]
)
def test_tiny_numeric_scale(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], first: str, second: str, prediction: str
) -> None:
    """前一题原样本就会溢出，后一题重抽两次第一个克隆才溢出。检查和判卷都要在读表时报错。"""
    config = tmp_path / "bench.toml"
    config.write_bytes((HAND / "bench.toml").read_bytes())
    (tmp_path / "outcomes.csv").write_text(
        f"clone,branch,value\na,A,0\na,B,{first}\nb,A,{second}\nb,B,{second}\n"
    )
    answer = tmp_path / "answer.csv"
    answer.write_text(f"clone,value\na,{prediction}\nb,{prediction}\n")
    out = tmp_path / "out"
    for cmd in [
        ["check", str(config)],
        ["run", str(config), "--predictions", f"p={answer}", "--out", str(out)],
    ]:
        for lang, advice in [("zh", "单位"), ("en", "unit")]:
            assert main([*cmd, "--lang", lang]) == 2
            output = capsys.readouterr()
            assert not output.out and not out.exists()
            assert "outcomes.csv" in output.err and "value" in output.err and advice in output.err
            assert "Traceback" not in output.err


def test_bad_row(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """命令行原样保留读表模块指出的文件、列名、行号和改法。"""
    path = write_tiny_bench(tmp_path, "clone,branch,outcome\na,A,1\nb,,0\n")
    assert main(["check", str(path)]) == 2
    output = capsys.readouterr()
    assert not output.out and "outcomes.csv 第 3 行" in output.err and "branch" in output.err
    assert "请" in output.err and "Traceback" not in output.err


def test_split_flags(tmp_path: Path) -> None:
    """单分支的克隆只训练，导出时须与评估克隆区分。"""
    config = write_tiny_bench(
        tmp_path,
        "clone,branch,outcome\na,A,0\na,B,0\nb,A,1\nc,A,1\nc,B,1\n",
    )
    path = tmp_path / "nested" / "splits.csv"
    assert main(["split", str(config), "--out", str(path)]) == 0
    rows = read_csv(path)
    assert list(rows[0]) == ["clone", "graded", "repeat", "fold"]
    assert len(rows) == 15
    assert {r["clone"] for r in rows if r["graded"] == "1"} == {"a", "c"}


@pytest.mark.parametrize(("seed", "valid"), [(5, False), (2, True), (1, False)])
def test_check_empty_training_fold(
    seed: int, valid: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """四个克隆只有前两个克隆有观测，种子 5 首轮就无克隆可训，种子 1 到学习曲线第二轮才遇到。"""
    config = tmp_path / "bench.toml"
    config.write_text(
        (HAND / "bench.toml").read_text(encoding="utf-8")
        + f'\nobservations="x.csv"\nseed={seed}\nfolds=2\nrepeats=1\n',
        encoding="utf-8",
    )
    (tmp_path / "outcomes.csv").write_text(
        "clone,branch,outcome\n1,A,a\n1,B,a\n2,A,b\n2,B,b\n3,A,a\n3,B,b\n4,A,b\n4,B,a\n",
        encoding="utf-8",
    )
    (tmp_path / "x.csv").write_text("clone,x\n1,1\n2,2\n", encoding="utf-8")
    code = main(["check", str(config)])
    output = capsys.readouterr()
    target = tmp_path / "split.csv"
    assert main(["split", str(config), "--out", str(target)]) == code
    assert target.exists() == valid
    assert capsys.readouterr().err == output.err
    if valid:
        assert code == 0 and not output.err
    else:
        assert main(["run", str(config), "--out", str(tmp_path)]) == code
        assert capsys.readouterr().err == output.err
        assert code == 2 and not output.out
        assert "折" in output.err and "训练克隆" in output.err and "请" in output.err
        assert "Traceback" not in output.err
        if seed == 1:
            assert "学习曲线" in output.err
            assert main(["run", str(config), "--no-learning-curve", "--out", str(tmp_path)]) == 0


@pytest.mark.parametrize(
    ("column", "code", "word"),
    [("value", "dominant_clone", "四分之一"), ("outcome", "numeric_classes", "改为 value")],
)
def test_check_and_run_warnings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], column: str, code: str, word: str
) -> None:
    """检查命令与正式判卷应同时提示异常大克隆或误用数字类别，不能自动替出题人改题型。"""
    config = tmp_path / "bench.toml"
    config.write_bytes((HAND / "bench.toml").read_bytes())
    values = [0] * 11 + [100] if column == "value" else range(12)
    rows = "".join(f"{i},{b},{x}\n" for i, x in enumerate(values) for b in "AB")
    (tmp_path / "outcomes.csv").write_text(f"clone,branch,{column}\n" + rows)
    assert main(["check", str(config)]) == 0
    assert word in capsys.readouterr().out
    point = run(load_bench(config))
    assert code in point.warnings
    assert bool(point.classes) == (column == "outcome")


def test_study_split(tmp_path: Path, study_path: Path) -> None:
    """同一题两种输入导出的全部折号应逐字节相同，多题时指明一道即可。"""
    for name in ("study", "bench"):
        assert main(["split", str(QUICKSTART / f"{name}.toml"), "--out", str(tmp_path / name)]) == 0
    assert (tmp_path / "study").read_bytes() == (tmp_path / "bench").read_bytes()
    path = tmp_path / "selected.csv"
    assert main(["split", str(study_path), "--question", "fate", "--out", str(path)]) == 0
    rows = read_csv(path)
    assert len(rows) == 115 and sum(int(row["graded"]) for row in rows) == 89
