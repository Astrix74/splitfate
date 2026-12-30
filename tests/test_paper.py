"""验证论文图表、配对区间和结论都来自同一批已保存的汇总。"""

import json
from pathlib import Path

import pytest

from tools.paper import load_reports, render


def test_manuscript() -> None:
    """只读真实汇总并按完整精度换算，补充指标保持原单位。"""
    reports = load_reports(Path(__file__).resolve().parents[1])
    html = render(reports)
    assert html.count("<article>") == 5
    assert html.count("内部初稿 · 未发表") == 5
    assert "<script" not in html and "file:///" not in html
    assert "10.1016/j.stem.2025.01.012" in html
    for study in reports.values():
        network = study["network"]
        assert f"{network['ceiling']['estimate'] * 100:.1f}" in html
        delta = network["entries"]["network"]["versus_baseline"]
        assert f"{delta['low'] * 100:.1f}, {delta['high'] * 100:.1f}" in html
    metrics = reports["strack"]["network"]["metrics"]
    assert f"{metrics['entries']['logistic']['tv']:.3f}" in html
    metrics["entries"]["logistic"]["tv"] = 0.13728
    assert "0.137" in render(reports) and html != render(reports)


def test_paper_inputs(tmp_path: Path) -> None:
    """缺一项就停止，避免旧网络配新数据或把无效值画成零。"""
    data = load_reports(Path(__file__).resolve().parents[1])
    for dataset, study in data.items():
        directory = tmp_path / "benches" / dataset / "results"
        directory.mkdir(parents=True)
        for name, value in study.items():
            (directory / f"{name}.json").write_text(json.dumps(value))
    network = tmp_path / "benches/strack/results/network.json"
    real = network.read_text()
    for key, value in [
        ("graded", 1),
        ("inputs", []),
        ("ceiling", {"estimate": float("nan")}),
    ]:
        network.write_text(json.dumps({**json.loads(real), key: value}))
        with pytest.raises(ValueError):
            load_reports(tmp_path)
    bad_rows = json.loads(real)
    bad_rows["metrics"]["clones"] += 1
    network.write_text(json.dumps(bad_rows))
    with pytest.raises(ValueError):
        load_reports(tmp_path)
    network.write_text(real)
    sampling = tmp_path / "benches/celltag/results/sampling.json"
    original = sampling.read_text()
    sampling.write_text(json.dumps({**json.loads(original), "max_cells": 1}))
    with pytest.raises(ValueError):
        load_reports(tmp_path)
    sampling.write_text(original)
    network.write_text(json.dumps({**json.loads(real), "recipe": {}}))
    with pytest.raises(ValueError):
        load_reports(tmp_path)
    network.unlink()
    with pytest.raises(FileNotFoundError):
        load_reports(tmp_path)


def test_strack_paired_intervals() -> None:
    """区分两套游走差值的参照方向，主得分保留原始精度直至展示。"""
    reports = load_reports(Path(__file__).resolve().parents[1])
    html = render(reports)
    assert "13.3 [7.6, 18.1]" in html
    assert "1.5 [-2.5, 5.8]" in html
    assert "-0.061 [-0.130, 0.027]" in html
    assert "522 个克隆" in html and "21.6 [17.1, 26.4]" in html
