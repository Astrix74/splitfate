"""核对命令分发、提交答卷、体检停止和写出成绩的行为。"""

import csv
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from splitfate import Array, load_bench, load_study, run
from splitfate.cli.main import main
from splitfate.simulation import write_study
from tests.cli.examples import read_csv, write_tiny_bench
from tests.data.paths import HAND, QUICKSTART


@pytest.mark.parametrize("study", [False, True])
def test_shared_scale_command(
    study: bool,
    study_path: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    small_forest: None,
) -> None:
    """两种配置都能启用共用尺度，终端和网页显示本地化名称，文件保留原键名。"""
    monkeypatch.setenv("COLUMNS", "80")
    config = study_path if study else HAND.parent / "numeric/bench.toml"
    key = "logistic_shared" if study else "ridge_shared"
    label = "逻辑回归（共用尺度）" if study else "Ridge (shared scale)"
    args = ["run", str(config), "--shared-scale", "--no-learning-curve", "--no-walk"]
    args += ["--lang", "zh" if study else "en", "--out", str(tmp_path), "--view", "both"]
    assert main(args) == 0
    assert label in capsys.readouterr().out
    html = (tmp_path / "report.html").read_text()
    assert label in html and f'data-entry="{key}"' in html
    path = tmp_path / ("study.json" if study else "result.json")
    result = json.loads(path.read_text())
    if study:
        assert not result["questions"][1]["result"]["entries"]
        result = result["questions"][0]["result"]
    assert result["entries"][key]["source"] == "builtin"


class _Frequency:
    """只按训练克隆里的结局比例猜，可完全用分组表在框架外重做。"""

    def fit(self, x: Array, y: Array, weight: Array) -> None:
        """从训练折按克隆等权估计总体比例。"""
        self.p = np.average(y, axis=0, weights=weight)

    def predict(self, x: Array) -> Array:
        """为留出的每条观测返回同一份训练比例。"""
        return np.tile(self.p, (len(x), 1))


@pytest.mark.parametrize("tty", [True, False])
def test_progress(
    tty: bool, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """交互判卷只在标准错误的同一行显示当前进度，重定向时不污染结果。"""
    monkeypatch.setattr(sys.stderr, "isatty", Mock(return_value=tty))
    config = write_tiny_bench(
        tmp_path,
        "clone,branch,outcome\na,A,0\na,B,0\nb,A,1\nb,B,1\n",
    )
    assert main(["run", str(config), "--out", str(tmp_path), "--no-learning-curve"]) == 0
    output = capsys.readouterr()
    assert "正在" not in output.out and "起点" in output.out
    if tty:
        assert "判卷" in output.err
        for i in (1, 2, 3):
            assert f"第 {i}/3 步" in output.err
        assert "00:" in output.err
        assert "\n" not in output.err and output.err.endswith("\r\x1b[2K")
    else:
        assert not output.err


def test_progress_cleared_on_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """判卷遇到输入错误时也要先清除进度，避免错误提示被覆盖。"""
    monkeypatch.setattr(sys.stderr, "isatty", Mock(return_value=True))
    assert main(["run", str(tmp_path / "missing.toml"), "--out", str(tmp_path)]) == 2
    output = capsys.readouterr()
    assert not output.out and "\r\x1b[2Kmissing.toml" in output.err
    assert output.err.count("\n") == 1


def test_external_submission(tmp_path: Path, render: Mock) -> None:
    """真实导出五轮分组，独立逐折训练并平均预测，走命令行回交 CSV，与直接交模型对分。"""
    config = write_tiny_bench(tmp_path, "clone,branch,outcome\na,A,0\na,B,0\nb,A,1\nb,B,1\nc,A,1\n")
    splits = tmp_path / "splits.csv"
    subprocess.run(
        [sys.executable, "-m", "splitfate", "split", str(config), "--out", str(splits)],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = read_csv(splits)
    assert list(rows[0]) == ["clone", "graded", "repeat", "fold"] and len(rows) == 15
    assert {r["clone"] for r in rows if r["graded"] == "0"} == {"c"}
    x = {r["clone"]: float(r["x"]) for r in read_csv(tmp_path / "x.csv")}
    labels: dict[str, list[int]] = defaultdict(list)
    for row in read_csv(tmp_path / "outcomes.csv"):
        labels[row["clone"]].append(int(row["outcome"]))
    forecasts: dict[str, list[Array]] = defaultdict(list)
    for repeat in range(5):
        current = [r for r in rows if int(r["repeat"]) == repeat]
        for fold in range(2):
            training = [r["clone"] for r in current if int(r["fold"]) != fold]
            held = [r["clone"] for r in current if int(r["fold"]) == fold and r["graded"] == "1"]
            model = _Frequency()
            model.fit(
                np.array([[x[g]] for g in training]),
                np.stack([np.eye(2)[labels[g]].mean(axis=0) for g in training]),
                np.ones(len(training)),
            )
            for clone, f in zip(held, model.predict(np.array([[x[g]] for g in held])), strict=True):
                forecasts[clone].append(f)
    assert all(len(f) == 5 for f in forecasts.values())
    # 预测确实随轮次变化，误用某一轮或平均各轮得分都过不了比较。
    assert len(np.unique(forecasts["b"], axis=0)) > 1
    answer = tmp_path / "external.csv"
    with answer.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["clone", "0", "1"])
        for clone, values in forecasts.items():
            writer.writerow([clone, *np.mean(values, axis=0)])
    output = tmp_path / "out"
    assert (
        main(
            [
                "run",
                str(config),
                "--out",
                str(output),
                "--no-learning-curve",
                "--predictions",
                f"外部={answer}",
            ]
        )
        == 0
    )
    assert render.call_count == 1
    entries = json.loads((output / "result.json").read_bytes())["entries"]
    direct = run(load_bench(config), models={"直接": _Frequency}, learning_curve=False)
    assert list(direct.entries) == ["logistic", "forest", "直接"]
    assert list(entries) == ["logistic", "forest", "外部"]
    assert entries["外部"]["score"]["estimate"] == pytest.approx(
        direct.entries["直接"].score.estimate, abs=1e-12
    )
    for clone, exported in zip(direct.clones, read_csv(output / "clones.csv"), strict=True):
        assert clone.clone == exported["clone"]
        np.testing.assert_allclose(
            clone.forecasts["直接"], json.loads(exported["forecasts"])["外部"], rtol=0, atol=1e-12
        )


@pytest.mark.parametrize(("lang", "message"), [("zh", "已中断"), ("en", "Interrupted")])
def test_cancel(
    lang: str,
    message: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """在演示数据准备阶段收到中断，清进度后仅提示本次成绩不完整，保留标准退出码。"""
    monkeypatch.setattr(sys.stderr, "isatty", Mock(return_value=True))
    monkeypatch.setattr("splitfate.simulation.write_study", Mock(side_effect=KeyboardInterrupt))
    assert main(["demo", "--lang", lang, "--out", str(tmp_path)]) == 130
    output = capsys.readouterr()
    assert not output.out and "\r\x1b[2K" + message in output.err
    assert "Traceback" not in output.err and output.err.count("\n") == 1


def test_study_commands(
    tmp_path: Path,
    study_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """检查列出全部题，判卷按配置顺序只跑所选题，计分题和条件对照共用一份网页。"""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("splitfate.grading.forecasts.cross_fit", Mock(side_effect=AssertionError))
    assert main(["check", str(study_path)]) == 0
    checks = capsys.readouterr().out
    assert "数据体检" in checks and "训练的克隆 115" in checks and checks.count("评估克隆 89") == 2
    assert "3 / 3  比较两孔" in checks and "115 个克隆，2 个条件" in checks
    assert "比较两孔" in checks.split("1 / 3")[0] and "pair" not in checks.split("1 / 3")[0]
    assert main(["check", str(study_path), "--question", "limit", "--lang", "en"]) == 0
    checks = capsys.readouterr().out
    assert "Data checks" in checks and "Clones to score 89" in checks and "1 / 1" in checks
    assert "(fate)" not in checks and "(pair)" not in checks

    out = tmp_path / "results"
    args = ["run", str(study_path), "--question", "pair", "--question", "limit", "--out", str(out)]
    monkeypatch.setattr(sys.stderr, "isatty", Mock(return_value=True))
    assert main([*args, "--view", "both"]) == 0
    output = capsys.readouterr()
    assert "第 1/2 题  只算上限" in output.err and "第 2/2 题  比较两孔" in output.err
    assert output.err.endswith("\r\x1b[2K") and "\n" not in output.err
    assert {p.name for p in out.iterdir()} == {
        "study.json",
        "clones-limit.csv",
        "report.html",
    }
    assert (
        all(os.path.relpath(p) in output.out for p in out.iterdir())
        and "report-pair" not in output.out
    )
    assert "clones-pair.csv" not in output.out and "clones-<key>" not in output.out
    limit, pair = json.loads((out / "study.json").read_bytes())["questions"]
    assert limit["key"] == "limit" and len(read_csv(out / "clones-limit.csv")) == 89
    assert limit["branch"] == "well" and limit["question"] == "起点能决定多少？"
    assert pair["key"] == "pair" and pair["conditions"] and pair["result"] is None

    page = out / "report.html"
    saved = page.read_bytes()
    assert "<span>孔 1</span><span>孔 2</span>".encode() in saved
    assert "每个克隆 2 个孔" in output.out
    assert main([*args, "--lang", "en"]) == 0
    assert "report.html was not updated" in capsys.readouterr().out
    assert page.read_bytes() == saved


def test_study_submissions(
    tmp_path: Path,
    study_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """同时交逐克隆预测和两份逐细胞概率，关闭游走后仍要逐折校准两份概率。"""
    monkeypatch.setattr("splitfate.grading.analysis.CLASSIFIERS", {})
    monkeypatch.setattr(
        "splitfate.grading.study.fate_probabilities", Mock(side_effect=AssertionError)
    )
    cells = load_study(study_path).cells
    ids = cells.cell[(cells.day == 2) & (cells.clone != "")]
    fates = tmp_path / "fates.csv"
    fates.write_text(
        "cell,A,B,C\n"
        + "".join(
            f"{cell},{0.75 * (i % 2)},{0.5 * (1 - i % 2)},{0.5 - 0.25 * (i % 2)}\n"
            for i, cell in enumerate(ids)
        )
    )
    out = tmp_path / "out"
    args = [
        "run",
        str(study_path),
        "--out",
        str(out),
        "--question",
        "fate",
        "--no-walk",
        "--predictions",
        f"trial={QUICKSTART / 'predictions.csv'}",
        "--fates",
        f"mine={fates}",
        "--fates",
        f"other={fates}",
        "--no-learning-curve",
    ]
    assert main(args) == 0
    assert not capsys.readouterr().err
    report = json.loads((out / "study.json").read_bytes())
    assert not report["settings"]["walk"] and not report["settings"]["learning_curve"]
    (question,) = report["questions"]
    entries = question["result"]["entries"]
    assert {name: e["source"] for name, e in entries.items()} == {
        "trial": "predictions",
        "mine": "fates",
        "mine_fit": "fates",
        "other": "fates",
        "other_fit": "fates",
    }


def test_stop_before_writing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """注入错行，两个命令都打印体检并退出。写理由后保留停止原判，再打印克隆数和成绩。"""
    config = write_study(tmp_path, 0, clones=400, fault="shift")
    out = tmp_path / "scores"
    # 去掉预测，只查阅上限。
    text = (
        config.read_text().replace("start_days = [2]", "").replace('strata = ["start_cells"]', "")
    )
    config.write_text(text)
    check = ["check", str(config)]
    score = ["run", str(config), "--out", str(out), "--view", "both"]
    for args, word in [(check, "停止"), ([*score, "--lang", "en"], "Stop")]:
        assert main(args) == 3
        output = capsys.readouterr()
        assert word in output.out and not output.err
        assert "第 6 天的成熟类型" in output.out and "fate" not in output.out
        assert "评估克隆" not in output.out and "study.json" not in output.out and not out.exists()
    config.write_text('accepted = { similarity = "专门核对错行影响" }\n' + text)
    # 错行也把同一条码分到了不同批次。只放行相似性检查时仍应停止。
    assert main(score) == 3 and not out.exists()
    partial = capsys.readouterr().out
    assert "已放行" in partial and "停止" in partial
    config.write_text(
        'accepted = { similarity = "专门核对错行影响", collisions = "错行导致跨批次混合" }\n' + text
    )
    for args in [check, score]:
        assert main(args) == 0
        assert "专门核对错行影响" in capsys.readouterr().out
    report = json.loads((out / "study.json").read_bytes())
    assert any(c["status"] == "stop" for c in report["checks"]) and report["questions"]
    assert [c["question"] for c in report["checks"] if c["code"] == "collisions"] == ["fate"]
