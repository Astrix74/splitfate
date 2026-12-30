"""用模拟答卷验证五次判卷，再从两份汇总逐行核对研究记录。"""

import csv
import json
import sys
from hashlib import sha256
from pathlib import Path

import pytest

from benches import sampling
from methods.common import read_study
from splitfate import write_clone_study

_ROOT = Path(__file__).parents[2]
_NAMES = {"cellrank": "CellRank", "cospar": "CoSpar", "transport": "最优传输"}


@pytest.mark.usefixtures("small_forest")
def test_sampling_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """三种方法交相同的均匀概率，检查抽样与分折、缺表保护、缺答数、输入指纹和配对分差。"""
    data = tmp_path / "larry"
    config = write_clone_study(data / "culture", seed=7, clones=60)
    config.write_text("folds = 2\nrepeats = 1\n" + config.read_text())
    fates = tmp_path / "fates"
    monkeypatch.setattr(sampling, "_BENCHES", tmp_path)
    monkeypatch.setattr(sampling, "MAX_CELLS", 400)
    monkeypatch.setattr(
        sys, "argv", ["sampling.py", "larry", "--data", str(data), "--fates", str(fates)]
    )
    output = data / "results/sampling.json"
    output.parent.mkdir()
    output.write_text("旧成绩")
    for seed in range(5):
        folder = fates / str(seed)
        folder.mkdir(parents=True)
        _, rows, classes, _ = read_study(config, "fate", 400, sample_seed=seed)
        omitted = next(row for row in rows if not row.required)
        for name in _NAMES:
            with (folder / f"{name}.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["cell", *classes])
                for row in rows:
                    if name != "cospar" or row != omitted:
                        writer.writerow([row.cell, *([1 / len(classes)] * len(classes))])
    last = fates / "4/transport.csv"
    saved = last.read_bytes()
    last.unlink()
    with pytest.raises(SystemExit, match="2"):
        sampling.main()
    assert "缺少命运表" in capsys.readouterr().err
    assert output.read_text() == "旧成绩"
    last.write_bytes(saved)
    first = fates / "0/cellrank.csv"
    original = first.read_bytes()
    for wrong, reason in (
        (last.read_bytes(), "本次抽样以外"),
        (original.splitlines(keepends=True)[0], "带条码早期细胞"),
    ):
        first.write_bytes(wrong)
        with pytest.raises(SystemExit, match="2"):
            sampling.main()
        assert reason in capsys.readouterr().err
        assert output.read_text() == "旧成绩"
    first.write_bytes(original)
    sampling.main()
    report = json.loads(output.read_bytes())
    assert report["settings"]["seed"] == 7
    assert report["max_cells"] == 400
    assert str(tmp_path) not in output.read_text()
    assert len(report["samples"]) == 5
    for seed, sample in enumerate(report["samples"]):
        assert sample["sample_seed"] == seed
        assert sample["unanswered"] == {"cellrank": 0, "cospar": 1, "transport": 0}
        assert len(sample["inputs"]) == 5
        for info in sample["inputs"][2:]:
            table = fates / str(seed) / info["name"]
            assert sha256(table.read_bytes()).hexdigest() == info["sha256"]
        for name in _NAMES:
            assert sample["versus_raw_walk"][name] == sample["versus_raw_walk"]["cellrank"]
            assert sample["entries"][name + "_fit"] == sample["entries"]["cellrank_fit"]


@pytest.mark.parametrize("dataset", ["larry", "celltag"])
def test_sampling_record(dataset: str) -> None:
    """种子 0 的每个得分、配对分差及其区间和标准误必须精确重现首页来源。"""
    folder = _ROOT / "benches" / dataset / "results"
    reference = json.loads((folder / "methods.json").read_bytes())
    report = json.loads((folder / "sampling.json").read_bytes())
    assert report["max_cells"] == 9000
    assert report["settings"]["seed"] == reference["settings"]["seed"] == 0
    for field in ("folds", "repeats", "draws"):
        assert report["settings"][field] == reference["settings"][field]
    samples = report["samples"]
    assert [s["sample_seed"] for s in samples] == list(range(5))
    first = samples[0]
    assert first["inputs"] == reference["inputs"]
    assert first["versus_raw_walk"] == reference["versus_raw_walk"]
    entries = reference["questions"][0]["result"]["entries"]
    assert first["entries"] == {
        key: {field: row[field] for field in ("score", "versus_baseline", "versus_walk")}
        for key, row in entries.items()
    }
    for name in _NAMES:
        assert len(
            {
                item["sha256"]
                for sample in samples
                for item in sample["inputs"]
                if item["name"] == f"{name}.csv"
            }
        ) == len(samples)
    for sample in samples:
        assert sample["inputs"][:2] == reference["inputs"][:2]
        assert sample["entries"].keys() == entries.keys()
        assert (
            len(
                {
                    item["rows"] + sample["unanswered"][Path(item["name"]).stem]
                    for item in sample["inputs"][2:]
                }
            )
            == 1
        )
        for name in ("logistic", "forest"):
            assert sample["entries"][name]["score"] == entries[name]["score"]
        for name in _NAMES:
            scores = sample["entries"]
            assert sample["versus_raw_walk"][name]["estimate"] == pytest.approx(
                scores[name]["score"]["estimate"] - scores["walk"]["score"]["estimate"]
            )
            for key, base in (("versus_baseline", "logistic"), ("versus_walk", "walk_fit")):
                fit = scores[name + "_fit"]
                assert fit[key]["estimate"] == pytest.approx(
                    fit["score"]["estimate"] - scores[base]["score"]["estimate"]
                )


def _shown(interval: dict[str, float]) -> str:
    """研究记录只在显示时转成分数，正负号保留到区间两端。"""
    estimate, low, high = (100 * interval[k] for k in ("estimate", "low", "high"))
    return f"{estimate:+.1f} [{low:+.1f}, {high:+.1f}]"


@pytest.mark.parametrize(("dataset", "title"), [("larry", "LARRY"), ("celltag", "CellTag-multi")])
def test_sampling_table(dataset: str, title: str) -> None:
    """逐行对照研究记录与五次判卷的三种配对分差，防止混用原始和校准游走。"""
    report = json.loads((_ROOT / "benches" / dataset / "results/sampling.json").read_bytes())
    text = (_ROOT / "docs/research/sampling.md").read_text(encoding="utf-8")
    section = text.split(f"### {title}\n")[1].split("\n##")[0]
    rows = [line for line in section.splitlines() if line.startswith("| ")][1:]
    expected = []
    for sample in report["samples"]:
        for key, label in _NAMES.items():
            fit = sample["entries"][key + "_fit"]
            intervals = (fit["versus_baseline"], fit["versus_walk"], sample["versus_raw_walk"][key])
            expected.append(
                f"| {sample['sample_seed']} | {label} | "
                + " | ".join(map(_shown, intervals))
                + " |"
            )
    assert rows == expected
    if dataset == "celltag":
        skipped = [sample["unanswered"]["cospar"] for sample in report["samples"]]
        assert skipped[:2] == [0, 0]
        assert "、".join(map(str, skipped[2:])) + " 个无条码早期细胞" in text
    else:
        fitted = [sample["entries"]["cellrank_fit"] for sample in report["samples"]]
        assert fitted[0]["versus_walk"]["low"] < 0 < fitted[0]["versus_walk"]["high"]
        for row in fitted[1:]:
            assert row["versus_walk"]["low"] > 0
            assert row["versus_baseline"]["low"] < 0 < row["versus_baseline"]["high"]
    assert all(
        sample["entries"][key + "_fit"]["versus_baseline"]["estimate"] < 0
        for sample in report["samples"]
        for key in _NAMES
    )
    for name in ("README.md", "README.en.md"):
        assert "(docs/research/sampling.md)" in (_ROOT / name).read_text()
    assert "(sampling.md)" in (_ROOT / f"docs/research/{dataset}.md").read_text()
