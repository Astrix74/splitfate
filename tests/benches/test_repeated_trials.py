"""用解析解、直接枚举与留出反例检验模拟生成器及统计验证入口。"""

from dataclasses import replace

import numpy as np
import pytest

from benches.repeated_trials import (
    Scenario,
    calibration,
    cases,
    experiment,
    generate,
    product_forecasts,
    truth,
)


def test_trial_population() -> None:
    """独立同分布分孔时，起点和观测的最优得分有解析解。"""
    for s in (Scenario("base"), Scenario("imbalance", pi=0.07, m=1)):
        result = truth(s)
        assert result["H"] == pytest.approx(s.s**2)
        assert result["R"] == pytest.approx(s.s**2)
        assert result["F"] == pytest.approx((s.s * s.a) ** 2)
        assert result["constant"] == pytest.approx(0)
        assert result["G"] == pytest.approx(result["H"] - result["F"])
        assert result["pool"] == pytest.approx(0, abs=1e-10)
        assert result["threshold"] == pytest.approx(result["G"] / (1 - result["F"]))


def test_trial_violations() -> None:
    """逐孔冲击只影响混合参照，跨孔共享、错配、筛选分别改变不同目标。"""
    s = Scenario("template")
    assert truth(replace(s, shared=0.6))["R"] == pytest.approx(s.s**2 + (1 - s.s**2) * 0.36)
    assert truth(replace(s, mismatch=0.4))["R"] == pytest.approx(0.6 * s.s**2)
    assert truth(replace(s, mismatch=0.4))["H"] == pytest.approx((0.8 * s.s) ** 2)
    assert truth(replace(s, shift=0.15))["R"] == pytest.approx(s.s**2 - 0.09)
    assert truth(replace(s, opposed=0.15))["R"] == pytest.approx(s.s**2 - 0.09)
    for m in (1, 4, 12):
        b = truth(replace(s, local=0.6, m=m))
        assert b["R"] == pytest.approx(s.s**2)
        assert b["pool"] == pytest.approx((m - 1) / (2 * m - 1) * 0.36 * (1 - s.s**2))
    b = truth(replace(s, s=0, m=1, select=True))
    assert b["R"] == pytest.approx(0.6)
    assert b["H"] == pytest.approx(0)
    assert b["pool"] == pytest.approx(0)


def test_trial_generator() -> None:
    """模拟逐条独立掷币；枚举联合律的代码不能替代生成器。"""
    for i, s in enumerate(cases()):
        z, x, b = generate(replace(s, n=20000), np.random.default_rng(i))
        assert b.shape == (20000, 2)
        assert z.shape == x.shape == (20000,)
        assert np.all((b >= 0) & (b <= 1))
        expected = truth(s)
        d = (b[:, 0] + b[:, 1] - 2 * b.prod(1)).mean()
        assert d == pytest.approx((1 - expected["R"]) * expected["T"], abs=0.013)


def test_trial_small_run() -> None:
    """所有对照都输出，首次试验用公开公式核对独立实现。"""
    s = Scenario("small", n=75)
    result = experiment(s, 0, repeats=3, draws=100)
    assert result["replicates"] == 3
    assert result["checks"] > 0
    assert result["metrics"]["F"]["valid"] == 3
    assert result["metrics"]["U"]["rmse"] >= 0
    assert result["metrics"]["threshold"]["coverage"] >= 0
    assert "oracle" in result["metrics"] and "constant" in result["metrics"]


def test_fold_product() -> None:
    """五折乘积预测不依赖待预测标签，五份分差仍完全相关。"""
    y = np.random.default_rng(1).choice([-1, 1], size=(5, 60))
    f = product_forecasts(y)
    changed = y.copy()
    changed[3, 4] *= -1
    assert product_forecasts(changed)[3, 4] == f[3, 4]
    assert np.all(f * y == (f * y)[0])
    assert set(calibration(2, 100)) >= {"grouped", "independent", "naive"}
