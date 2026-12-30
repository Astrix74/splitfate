"""从 STRACK 汇总复核正式题、配对对照、探索性指标与研究记录。"""

import json
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_REPORTS = _ROOT / "benches/strack/results"


def _interval(values: dict[str, float], *, scale: int = 100) -> str:
    """主判卷用分数表示，排序指标保留 0 到 1 的原单位。"""
    digits = 1 if scale == 100 else 3
    p, lo, hi = (values[k] * scale for k in ("estimate", "low", "high"))
    return f"{p:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def test_strack_results() -> None:
    """核对实际筛选、每份内置答卷、各自区间和主要敏感性分析的引用。"""
    raw = (_REPORTS / "culture.json").read_text()
    report = json.loads(raw)
    assert "forecasts" not in raw and "/Users/" not in raw
    assert report["study"]["cells"] == 36352
    assert report["settings"]["coordinates"] == "unbarcoded"
    assert all(c["status"] == "pass" for c in report["checks"])
    assert report["sensitivity"]["barcode"]["values"]["rate"] == 0
    text = (_ROOT / "docs/research/strack.md").read_text()
    questions = {q["key"]: q for q in report["questions"]}
    for key, training, graded, pairs, minimum in (
        ("fate", 1136, 188, 280, 41),
        ("fate_all", 1903, 522, 912, 233),
    ):
        question = questions[key]
        result = question["result"]
        assert [result["counts"][k] for k in ("training", "graded", "pairs")] == [
            training,
            graded,
            pairs,
        ]
        variant = next(v for v in question["variants"] if v["rule"] == "min2")
        assert variant["clones"] == minimum
        assert _interval(variant["ceiling"]) in text
        assert _interval(result["ceiling"]) in text
        for name, entry in result["entries"].items():
            assert (
                f"| {key} | {name} | {_interval(entry['score'])} | {_interval(entry['missed'])} |"
                in text
            )
    early = report["sensitivity"]["early_only"]
    assert early["input"]["rows"] == report["study"]["cells"]
    for name in ("logistic", "forest"):
        assert _interval(early[name]["all_days_minus_early"]) in text


def test_strack_metrics() -> None:
    """Brier 除以同一总体误差应还原主分数，所有方法共用有唯一主类的克隆。"""
    report = json.loads((_REPORTS / "network.json").read_bytes())
    metrics = report["metrics"]
    text = (_ROOT / "docs/research/metrics.md").read_text()
    assert metrics["clones"] == report["graded"] == metrics["ties"] + metrics["ranked"]
    assert sum(metrics["positives"].values()) == metrics["ranked"]
    assert set(metrics["entries"]) == set(report["entries"])
    scale = None
    for name, m in metrics["entries"].items():
        score = report["entries"][name]["score"]["estimate"]
        if scale is None:
            scale = m["brier"] / (1 - score)
        assert 1 - m["brier"] / scale == pytest.approx(score, abs=1e-13)
        expected = f"| {name} | {m['brier']:.3f} | {m['tv']:.3f} |"
        expected += (
            f" {_interval(m['macro_auc'], scale=1)} | {_interval(m['versus_walk'], scale=1)} |"
        )
        assert expected in text
