"""只为显式选择的跨模块测试提供较小的模拟模型。"""

import pytest


@pytest.fixture
def small_forest(monkeypatch: pytest.MonkeyPatch) -> None:
    """保留真实的训练、分折和预测路径。只缩小树数，避免为几行模拟数据反复建线程。"""
    from splitfate.models import baselines

    monkeypatch.setattr(baselines, "_FOREST", {**baselines._FOREST, "n_estimators": 8, "n_jobs": 1})
