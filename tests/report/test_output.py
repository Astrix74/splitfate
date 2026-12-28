"""用公共样例核对终端参数、可选网页和两份可复现的数据文件。"""

import csv
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from splitfate import save, show
from splitfate.scoring.rules import RULES
from tests.data.samples import large_study_result, multi_result, single_result, study_result


def test_show(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """把成绩打印到管道时沿用可用列宽且关闭颜色，不能打印数据类的内部表示。"""
    render = Mock(return_value="试抽成绩")
    monkeypatch.setattr("splitfate.report.output.render_text", render)
    monkeypatch.setenv("COLUMNS", "76")
    result = single_result()
    show(result)
    render.assert_called_once_with(RULES, result, "zh", 76, False)
    assert capsys.readouterr().out == "试抽成绩\n"


@pytest.mark.parametrize("multiple", [False, True])
def test_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, multiple: bool) -> None:
    """隔离网页渲染，核对三份文件的内容、顺序、语言选择和重复写入的一致性。"""
    render = Mock(return_value="<html>成绩单</html>")
    monkeypatch.setattr("splitfate.report.output.render_html", render)
    result = multi_result() if multiple else single_result()
    folder = tmp_path / "reports" / "result"
    save(result, folder)
    render.assert_not_called()
    assert {p.name for p in folder.iterdir()} == {"result.json", "groups.csv"}
    summary = (folder / "result.json").read_bytes()
    details = (folder / "groups.csv").read_bytes()
    save(result, folder, html=True)
    render.assert_called_once_with(RULES, result, "zh")
    assert (folder / "report.html").read_text(encoding="utf-8") == render.return_value
    save(result, str(folder), html=True, lang="en")
    render.assert_called_with(RULES, result, "en")
    assert summary == (folder / "result.json").read_bytes()
    assert details == (folder / "groups.csv").read_bytes()
    data = json.loads(summary)
    assert set(data) == {"schema_version", "software", "bench", "settings", "inputs", "timepoints"}
    assert data["schema_version"] == 2
    with (folder / "groups.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == sum(t.counts.graded for t in result.timepoints)
    offset = 0
    for point, saved in zip(result.timepoints, data["timepoints"], strict=True):
        assert "groups" not in saved
        assert saved["undecided_parts"]["groups"] == point.counts.graded
        assert saved["ceiling"]["estimate"] == point.ceiling.estimate
        assert list(saved["entries"]) == list(point.entries)
        for name, entry in saved["entries"].items():
            assert set(entry) == {
                "score",
                "missed",
                "accuracy",
                "typical_error",
                "versus_baseline",
                "versus_walk",
                "source",
                "conclusion",
                "learning_curve",
            }
            assert entry["conclusion"] == point.entries[name].conclusion
            assert set(entry["score"]) == {"estimate", "low", "high", "se"}
        for group in point.groups:
            row = rows[offset]
            offset += 1
            assert ("time" in row) == multiple
            if multiple:
                assert float(row["time"]) == point.time
            assert row["group"] == group.group
            assert float(row["agreement"]) == group.agreement
            assert json.loads(row["branches"]) == {k: list(v) for k, v in group.branches.items()}
            assert json.loads(row["forecasts"]) == {k: list(v) for k, v in group.forecasts.items()}
            assert json.loads(row["clues"]) == group.clues


def test_study_files(tmp_path: Path) -> None:
    """按文件重读整份研究。每题只留时间点的汇总，条件对照只展示方阵，不生成逐组数据。"""
    study = study_result()
    save(study, tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {
        "study.json",
        "groups-fate.csv",
    }
    data = json.loads((tmp_path / "study.json").read_bytes())
    assert set(data) == {
        "study",
        "schema_version",
        "inputs",
        "software",
        "settings",
        "checks",
        "accepted",
        "questions",
    }
    assert data["schema_version"] == 2
    assert data["checks"][1]["values"]["pairs"] == 120
    fate, compare = data["questions"]
    assert set(fate) == {"name", "key", "result", "strata", "variants", "conditions"}
    assert fate["strata"][1]["groups"] == 12 and fate["variants"][1]["ceiling"] is None
    point = fate["result"]
    assert not {"groups", "timepoints", "bench", "inputs", "settings", "software"}.intersection(
        point
    )
    assert point["entries"]["walk_fit"]["versus_walk"]["estimate"] == 0
    assert point["by_class"][0]["name"] == "粒细胞" and point["shuffled"]["p"] == 1 / 201
    assert compare["result"] is None and compare["conditions"][-1]["groups"] == 11
    with (tmp_path / "groups-fate.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == point["counts"]["graded"]
    assert list(json.loads(rows[0]["forecasts"])) == list(point["entries"])
    save(study, tmp_path, html=True, lang="en")
    files = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert "groups-conditions.csv" not in files
    assert "report-conditions.html" not in files and b"Data checks" in files["report.html"]
    save(study, tmp_path, html=True, lang="en")
    assert files == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


def test_only_conditions(tmp_path: Path) -> None:
    """只有条件对照时，网页镜像同一对条件，不足门槛的格子只列克隆数。"""
    study = study_result()
    save(replace(study, questions=study.questions[1:]), tmp_path, html=True)
    assert {p.name for p in tmp_path.iterdir()} == {"study.json", "report.html"}
    page = (tmp_path / "report.html").read_text()
    assert 'class="matrix"' in page and "— 11 个克隆" in page
    assert page.count('class="pair">40.6') == 2 and 'class="ruler"' not in page
    assert (
        len(json.loads((tmp_path / "study.json").read_bytes())["questions"][0]["conditions"]) == 3
    )


def test_stopped_study(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """停止时保留可追查的体检记录，不能写出看似完成的成绩或空网页。"""
    study = study_result()
    stopped = replace(
        study,
        questions=(),
        checks=(
            replace(
                study.checks[1], status="stop", values={"pairs": 120, "p": 0.5, "probability": 0.51}
            ),
        ),
    )
    show(stopped)
    output = capsys.readouterr().out
    assert (
        "停止" in output and "错行" in output and "最高得分" not in output and "\x1b" not in output
    )
    save(stopped, tmp_path, html=True)
    assert list(tmp_path.iterdir()) == [tmp_path / "study.json"]
    assert json.loads((tmp_path / "study.json").read_bytes())["checks"][0]["status"] == "stop"


def test_six_questions_one_report(tmp_path: Path) -> None:
    """逐题检查大样例的成绩条、类型和逐组表，防止汇总时把同名答卷或不同题互相覆盖。"""
    study = large_study_result()
    save(study, tmp_path, html=True)
    assert len(list(tmp_path.glob("*.html"))) == 1
    report = (tmp_path / "report.html").read_text()
    assert report.count('class="settings"') == 1
    assert report.count('<a href="#q') == 6
    assert len(list(tmp_path.glob("*.csv"))) == 6
    for i, q in enumerate(study.questions, 1):
        page = (
            report.split(f'id="q{i}"')[1]
            .split('<div class="question"')[0]
            .split('<details class="settings">')[0]
        )
        assert q.name in page and page.count("<article>") == 6
        assert page.count('<th scope="row">类型-') == 10
        assert "逐细胞命运表由提交者提供" in page
        assert f"条码撞车 · {q.name}" in report
        assert all(other.name not in page for other in study.questions if other != q)
        with (tmp_path / f"groups-{q.key}.csv").open(encoding="utf-8", newline="") as stream:
            row = next(csv.DictReader(stream))
        assert len(json.loads(row["forecasts"])) == 6
        assert all(len(b) == 10 for b in json.loads(row["branches"]).values())


@pytest.mark.parametrize("lang", ["zh", "en"])
def test_numbers_agree_across_outputs(
    tmp_path: Path, lang: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """从落盘的汇总独立换算每份成绩、区间和差距，逐行核对终端与网页。"""
    study = study_result()
    save(study, tmp_path, html=True, lang=lang)
    show(study, lang=lang)
    lines = capsys.readouterr().out.splitlines()
    result = json.loads((tmp_path / "study.json").read_text())["questions"][0]["result"]
    page = (tmp_path / "report.html").read_text()

    def display(value: float) -> str:
        """汇总中的一分等于显示的一百分。"""
        return f"{value * 100:z.1f}"

    ceiling = display(result["ceiling"]["estimate"])
    assert any(ceiling in line for line in lines) and f"<strong>{ceiling}</strong>" in page
    for name, entry in result["entries"].items():
        score = entry["score"]
        gap = display(entry["missed"]["estimate"])
        interval = f"[{display(score['low'])}, {display(score['high'])}]"
        (line,) = [
            s for s in lines if s.split()[:1] == [name] and interval in s and s.endswith(gap)
        ]
        assert line.split()[1] == display(score["estimate"])
        row = page.split(f'class="entry" data-entry="{name}"')[1].split("</div>")[0]
        assert (
            f"<strong>{display(score['estimate'])}</strong><span>{gap}</span>" in row
            and interval in row
        )
