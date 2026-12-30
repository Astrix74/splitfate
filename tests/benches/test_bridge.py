"""用同一合成抽样的命运表核验公平配对，并用历史汇总验证旧表账目。"""

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from benches.bridge import evaluate, ledger
from benches.method_comparison import METHODS
from methods.common import read_study
from splitfate import load_study, write_clone_study


@pytest.mark.usefixtures("small_forest")
def test_bridge(tmp_path: Path) -> None:
    """三份表和游走的原始与校准结果必须使用同一批克隆，打乱一个答案不改变自身预测。"""
    path = write_clone_study(tmp_path / "data", seed=0, clones=60)
    study = replace(load_study(path), folds=2, repeats=1)
    _, rows, classes, _ = read_study(path, "fate", 400, sample_seed=0)
    fates = {}
    for name in METHODS:
        table = tmp_path / (name + ".csv")
        fates[name] = table
        with table.open("w") as file:
            w = csv.writer(file)
            w.writerow(["cell", *classes])
            for row in rows:
                w.writerow([row.cell, *([1 / len(classes)] * len(classes))])
    stats, raw = evaluate(study, fates, 400)
    assert stats["n"] == len(raw.clones) == stats["metrics"]["clones"]
    assert set(stats["calibration"]) == {"walk", *METHODS}
    assert len(stats["models"]) == 10
    assert stats["raw_walk"]["cospar"]["estimate"] == pytest.approx(
        stats["models"]["cospar"]["score"]["estimate"]
        - stats["models"]["walk"]["score"]["estimate"]
    )
    label = raw.clones[0].clone
    cells = study.cells
    changed = cells.type.copy()
    mask = (cells.clone == label) & (cells.day == 6)
    changed[mask] = np.where(changed[mask] == "A", "B", "A")
    revised = replace(study, cells=replace(cells, type=changed))
    _, other = evaluate(revised, fates, 400)
    row = next(r for r in other.clones if r.clone == label)
    assert row.branches != raw.clones[0].branches
    for name, p in raw.clones[0].forecasts.items():
        np.testing.assert_allclose(p, row.forecasts[name], rtol=0, atol=1e-10)
    with pytest.raises(ValueError):
        evaluate(study, {"cospar": fates["cospar"]}, 400)


def test_bridge_ledger() -> None:
    """实际历史数据有两套五次汇总，单项分差或三表指纹被改写不能通过核对。"""
    for study in ("larry", "celltag"):
        root = Path(__file__).resolve().parents[2] / "benches" / study / "results"
        source = json.loads((root / "sampling.json").read_text())
        primary = json.loads((root / "methods.json").read_text())
        info = ledger(source, primary)
        assert info["batches"] == 5 and info["max_error"] < 1e-10
        source["samples"][1]["entries"]["cospar"]["versus_baseline"]["estimate"] += 0.1
        with pytest.raises(ValueError):
            ledger(source, primary)
        source = json.loads((root / "sampling.json").read_text())
        source["samples"][0]["inputs"][-1]["sha256"] = "0" * 64
        with pytest.raises(ValueError):
            ledger(source, primary)
