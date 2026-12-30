"""独立枚举排序、分支误差和比例距离，核对同行指标的纳入范围。"""

from dataclasses import replace

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from splitfate import Bench, run


def example():
    """前四个克隆主导类型明确，最后一个恰好并列，第一孔与第二孔的细胞数不相等。"""
    bench = Bench(
        "四加一",
        "主导类型",
        "独立孔",
        {
            "clone": list("aaabbccddee"),
            "branch": list("11212121212"),
            "outcome": list("AAAAABBBBAB"),
        },
    )
    p = np.array([0.8, 0.4, 0.4, 0.1, 0.5])
    answers = {
        name: {"clone": list("abcde"), "A": v, "B": 1 - v}
        for name, v in (("walk0", p), ("other", 1 - p))
    }
    result = run(bench, predictions=answers)
    return replace(
        result,
        clones=tuple(
            replace(c, forecasts={"walk": c.forecasts["walk0"], "other": c.forecasts["other"]})
            for c in result.clones
        ),
    )


def test_peer_metrics() -> None:
    """并列预测给半分，真实主类并列只退出排序。用独立实现核对同一批重抽下的配对差。"""
    from benches.metrics import peer_metrics

    result = example()
    report = peer_metrics(result, seed=4, draws=100)
    assert report["positives"] == {"A": 2, "B": 2} and report["ties"] == 1
    entry = report["entries"]["walk"]
    p = np.array([0.8, 0.4, 0.4, 0.1, 0.5])
    expected = np.array([1, 1, 0, 0, 0.5])
    assert entry["tv"] == pytest.approx(abs(p - expected).mean())
    assert entry["brier"] == pytest.approx(np.mean(2 * (p - expected) ** 2) + 0.1)
    assert entry["macro_auc"]["estimate"] == roc_auc_score(expected[:4], p[:4]) == 0.875
    assert entry["versus_walk"]["low"] == entry["versus_walk"]["high"] == 0
    rng = np.random.default_rng(4)
    idx = np.column_stack([rng.choice(pool, (100, 2)) for pool in ([0, 1], [2, 3])])
    diffs = [1 - 2 * roc_auc_score(expected[row], p[row]) for row in idx]
    delta = report["entries"]["other"]["versus_walk"]
    assert [delta["low"], delta["high"]] == pytest.approx(np.quantile(diffs, [0.025, 0.975]))


def test_missing_classes() -> None:
    """只有一种主导类型时不制造零分，仍应保留所有克隆的概率误差。"""
    from benches.metrics import peer_metrics

    r = example()
    one = replace(r, clones=r.clones[:2])
    entry = peer_metrics(one, seed=0)["entries"]["other"]
    assert entry["macro_auc"] is None and entry["versus_walk"] is None and entry["brier"] > 0


def test_prediction_alignment():
    """直接传入概率表时，拒绝缺少克隆的答卷。"""
    from benches.metrics import prediction_metrics

    targets = np.eye(2)
    with pytest.raises(ValueError, match="错位"):
        prediction_metrics(("A", "B"), targets, {"logistic": targets[:-1]}, 0)
